# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Dense 3D-conv decoder from the sparse-structure latent to an occupancy grid."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from trellis2_lite.modules.norm import ChannelLayerNorm32
from trellis2_lite.modules.spatial import pixel_shuffle_3d
from trellis2_lite.modules.utils import convert_module_to_f16, zero_module


def norm_layer(norm_type: str, channels: int) -> nn.Module:
    """Channel LayerNorm (the only norm type the release checkpoints use)."""
    if norm_type == "layer":
        return ChannelLayerNorm32(channels)
    raise ValueError(f"Invalid norm type {norm_type}")


class ResBlock3d(nn.Module):
    """Pre-norm residual block of two 3x3x3 convs."""

    def __init__(
        self, channels: int, out_channels: int | None = None, norm_type: str = "layer"
    ) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels

        self.norm1 = norm_layer(norm_type, channels)
        self.norm2 = norm_layer(norm_type, self.out_channels)
        self.conv1 = nn.Conv3d(channels, self.out_channels, 3, padding=1)
        self.conv2 = zero_module(
            nn.Conv3d(self.out_channels, self.out_channels, 3, padding=1)
        )
        self.skip_connection = (
            nn.Conv3d(channels, self.out_channels, 1)
            if channels != self.out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        h = h + self.skip_connection(x)
        return h


class UpsampleBlock3d(nn.Module):
    """2x upsampling by conv + 3D pixel shuffle."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return pixel_shuffle_3d(x, 2)


class SparseStructureDecoder(nn.Module):
    """Decoder for the sparse-structure latent (TRELLIS D_S).

    Args:
        out_channels: Channels of the output (occupancy logits).
        latent_channels: Channels of the latent.
        num_res_blocks: Residual blocks per resolution.
        channels: Channels per resolution, coarse to fine.
        num_res_blocks_middle: Residual blocks in the middle.
        norm_type: Must be "layer".
        use_fp16: Run the torso in float16.
    """

    def __init__(
        self,
        out_channels: int,
        latent_channels: int,
        num_res_blocks: int,
        channels: list[int],
        num_res_blocks_middle: int = 2,
        norm_type: str = "layer",
        use_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.latent_channels = latent_channels
        self.num_res_blocks = num_res_blocks
        self.channels = channels
        self.num_res_blocks_middle = num_res_blocks_middle
        self.norm_type = norm_type
        self.use_fp16 = use_fp16
        self.dtype = torch.float16 if use_fp16 else torch.float32

        self.input_layer = nn.Conv3d(latent_channels, channels[0], 3, padding=1)

        self.middle_block = nn.Sequential(
            *[
                ResBlock3d(channels[0], channels[0])
                for _ in range(num_res_blocks_middle)
            ]
        )

        self.blocks = nn.ModuleList([])
        for i, ch in enumerate(channels):
            self.blocks.extend([ResBlock3d(ch, ch) for _ in range(num_res_blocks)])
            if i < len(channels) - 1:
                self.blocks.append(UpsampleBlock3d(ch, channels[i + 1]))

        self.out_layer = nn.Sequential(
            norm_layer(norm_type, channels[-1]),
            nn.SiLU(),
            nn.Conv3d(channels[-1], out_channels, 3, padding=1),
        )

        if use_fp16:
            self.convert_to_fp16()

    def convert_to_fp16(self) -> None:
        """Convert the torso of the model to float16."""
        self.use_fp16 = True
        self.dtype = torch.float16
        self.blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        h = h.type(self.dtype)
        h = self.middle_block(h)
        for block in self.blocks:
            h = block(h)
        h = h.type(x.dtype)
        h = self.out_layer(h)
        return h
