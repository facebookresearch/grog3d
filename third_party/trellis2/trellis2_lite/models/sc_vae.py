# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""TRELLIS.2's sparse-conv VAEs (`sc_vaes/sparse_unet_vae.py`, `fdg_vae.py`), inference only.

* `FlexiDualGridVaeEncoder`: an O-Voxel (dual vertices + edge flags) -> the shape SLat.
* `SparseUnetVaeDecoder`: a SLat -> per-voxel channels. With `pred_subdiv` it predicts
  each 2x upsampling's children itself; without, it follows `guide_subs` from a paired
  decoder (the PBR decoder follows the shape decoder on the same lattice).
* `FlexiDualGridVaeDecoder`: the shape decoder; its 7 channels become a triangle mesh.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from trellis2_lite.models.mesh_extraction import flexible_dual_grid_to_mesh, Mesh
from trellis2_lite.modules.norm import LayerNorm32
from trellis2_lite.modules.sparse.conv import SparseConv3d
from trellis2_lite.modules.sparse.linear import SparseLinear
from trellis2_lite.modules.sparse.spatial import SparseChannel2Spatial, SparseSpatial2Channel
from trellis2_lite.modules.sparse.tensor import SparseTensor
from trellis2_lite.modules.utils import convert_module_to_f16, zero_module

_AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]


class SparseResBlockS2C3d(nn.Module):
    """Residual block that downsamples 2x (spatial-to-channel)."""

    def __init__(self, channels: int, out_channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = SparseConv3d(channels, out_channels // 8, 3)
        self.conv2 = zero_module(SparseConv3d(out_channels, out_channels, 3))
        self.updown = SparseSpatial2Channel(2)

    def skip_connection(self, x: SparseTensor) -> SparseTensor:
        feats = x.feats.reshape(
            x.feats.shape[0], self.out_channels, self.channels * 8 // self.out_channels
        )
        return x.replace(feats.mean(dim=-1))

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = x.replace(self.norm1(x.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv1(h)
        h = self.updown(h)
        x = self.updown(x)
        h = h.replace(self.norm2(h.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        return h + self.skip_connection(x)


class SparseResBlockC2S3d(nn.Module):
    """Residual block that upsamples 2x (channel-to-spatial), keeping the children its own
    prediction (`pred_subdiv`) or the given `subdiv` marks."""

    def __init__(
        self, channels: int, out_channels: int, pred_subdiv: bool = True
    ) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.pred_subdiv = pred_subdiv

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = SparseConv3d(channels, self.out_channels * 8, 3)
        self.conv2 = zero_module(SparseConv3d(self.out_channels, self.out_channels, 3))
        if pred_subdiv:
            self.to_subdiv = SparseLinear(channels, 8)
        self.updown = SparseChannel2Spatial(2)

    def skip_connection(self, x: SparseTensor) -> SparseTensor:
        return x.replace(
            x.feats.repeat_interleave(self.out_channels // (self.channels // 8), dim=1)
        )

    def forward(
        self, x: SparseTensor, subdiv: SparseTensor | None = None
    ) -> SparseTensor | tuple[SparseTensor, SparseTensor]:
        if self.pred_subdiv:
            subdiv = self.to_subdiv(x)
        h = x.replace(self.norm1(x.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv1(h)
        subdiv_binarized = (
            subdiv.replace(subdiv.feats > 0) if subdiv is not None else None
        )
        h = self.updown(h, subdiv_binarized)
        x = self.updown(x, subdiv_binarized)
        h = h.replace(self.norm2(h.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)
        if self.pred_subdiv:
            return h, subdiv
        return h


class SparseConvNeXtBlock3d(nn.Module):
    """Sparse ConvNeXt block: 3x3x3 sparse conv, LayerNorm, MLP, residual."""

    def __init__(self, channels: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.channels = channels
        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.conv = SparseConv3d(channels, channels, 3)
        self.mlp = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.SiLU(),
            zero_module(nn.Linear(int(channels * mlp_ratio), channels)),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = self.conv(x)
        h = h.replace(self.norm(h.feats))
        h = h.replace(self.mlp(h.feats))
        return h + x


_BLOCKS: dict[str, type[nn.Module]] = {
    "SparseConvNeXtBlock3d": SparseConvNeXtBlock3d,
    "SparseResBlockC2S3d": SparseResBlockC2S3d,
    "SparseResBlockS2C3d": SparseResBlockS2C3d,
}


def _xavier_init(module: nn.Module) -> None:
    """The research init; overwritten by the checkpoint, kept so construction consumes the
    global RNG exactly like the research model."""

    def init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    module.apply(init)


class SparseUnetVaeEncoder(nn.Module):
    """Sparse-conv UNet encoder: per-voxel input channels -> the SLat posterior mean."""

    def __init__(
        self,
        in_channels: int,
        model_channels: list[int],
        latent_channels: int,
        num_blocks: list[int],
        block_type: list[str],
        down_block_type: list[str],
        block_args: list[dict[str, float]],
        use_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.input_layer = SparseLinear(in_channels, model_channels[0])
        self.to_latent = SparseLinear(model_channels[-1], 2 * latent_channels)
        self.blocks = nn.ModuleList([])
        for i in range(len(num_blocks)):
            self.blocks.append(nn.ModuleList([]))
            for _ in range(num_blocks[i]):
                self.blocks[-1].append(
                    _BLOCKS[block_type[i]](model_channels[i], **block_args[i])
                )
            if i < len(num_blocks) - 1:
                self.blocks[-1].append(
                    _BLOCKS[down_block_type[i]](
                        model_channels[i], model_channels[i + 1], **block_args[i]
                    )
                )
        _xavier_init(self)
        if use_fp16:
            self.blocks.apply(convert_module_to_f16)

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = self.input_layer(x)
        h = h.type(self.dtype)
        for res in self.blocks:
            for block in res:
                h = block(h)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.to_latent(h)
        mean, _logvar = h.feats.chunk(2, dim=-1)
        return h.replace(mean)


class FlexiDualGridVaeEncoder(SparseUnetVaeEncoder):
    """Shape SC-VAE encoder: an O-Voxel's dual vertices and edge flags -> shape SLat."""

    def __init__(self, **args: object) -> None:
        super().__init__(6, **args)

    def forward(
        self, vertices: SparseTensor, intersected: SparseTensor
    ) -> SparseTensor:
        x = vertices.replace(
            torch.cat([vertices.feats - 0.5, intersected.feats.float() - 0.5], dim=1)
        )
        return super().forward(x)


class SparseUnetVaeDecoder(nn.Module):
    """Sparse-conv UNet decoder: a SLat -> `out_channels` per voxel of the upsampled
    lattice, predicting its own subdivisions or following `guide_subs`."""

    def __init__(
        self,
        out_channels: int,
        model_channels: list[int],
        latent_channels: int,
        num_blocks: list[int],
        block_type: list[str],
        up_block_type: list[str],
        block_args: list[dict[str, float]],
        use_fp16: bool = False,
        pred_subdiv: bool = True,
    ) -> None:
        super().__init__()
        self.pred_subdiv = pred_subdiv
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.output_layer = SparseLinear(model_channels[-1], out_channels)
        self.from_latent = SparseLinear(latent_channels, model_channels[0])
        self.blocks = nn.ModuleList([])
        for i in range(len(num_blocks)):
            self.blocks.append(nn.ModuleList([]))
            for _ in range(num_blocks[i]):
                self.blocks[-1].append(
                    _BLOCKS[block_type[i]](model_channels[i], **block_args[i])
                )
            if i < len(num_blocks) - 1:
                self.blocks[-1].append(
                    _BLOCKS[up_block_type[i]](
                        model_channels[i],
                        model_channels[i + 1],
                        pred_subdiv=pred_subdiv,
                        **block_args[i],
                    )
                )
        _xavier_init(self)
        if use_fp16:
            self.blocks.apply(convert_module_to_f16)

    def decode(
        self, x: SparseTensor, guide_subs: list[SparseTensor] | None = None
    ) -> tuple[SparseTensor, list[SparseTensor]]:
        """``(per-voxel channels, the subdivision of each upsampling)``."""
        h = self.from_latent(x)
        h = h.type(self.dtype)
        subs = []
        for i, res in enumerate(self.blocks):
            for j, block in enumerate(res):
                if i < len(self.blocks) - 1 and j == len(res) - 1:
                    if self.pred_subdiv:
                        h, sub = block(h)
                        subs.append(sub)
                    else:
                        h = block(h, subdiv=guide_subs[i] if guide_subs else None)
                else:
                    h = block(h)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        return self.output_layer(h), subs

    def forward(
        self, x: SparseTensor, guide_subs: list[SparseTensor] | None = None
    ) -> SparseTensor:
        return self.decode(x, guide_subs)[0]


class FlexiDualGridVaeDecoder(SparseUnetVaeDecoder):
    """Shape SC-VAE decoder: SLat -> per-voxel dual vertices/flags -> `Mesh`."""

    def __init__(
        self, resolution: int, voxel_margin: float = 0.5, **args: object
    ) -> None:
        super().__init__(7, **args)
        self.resolution = resolution
        self.voxel_margin = voxel_margin

    def set_resolution(self, resolution: int) -> None:
        """Set the output grid resolution used for mesh extraction."""
        self.resolution = resolution

    def forward(self, x: SparseTensor) -> list[Mesh]:
        """Decode a batch of shape latents into one `Mesh` per sample."""
        h, _subs = self.decode(x)
        vertices = h.replace(
            (1 + 2 * self.voxel_margin) * F.sigmoid(h.feats[..., 0:3])
            - self.voxel_margin
        )
        intersected = h.replace(h.feats[..., 3:6] > 0)
        quad_lerp = h.replace(F.softplus(h.feats[..., 6:7]))
        return [
            Mesh(
                *flexible_dual_grid_to_mesh(
                    v.coords[:, 1:],
                    v.feats,
                    i.feats,
                    q.feats,
                    aabb=_AABB,
                    grid_size=self.resolution,
                )
            )
            for v, i, q in zip(vertices, intersected, quad_lerp)
        ]
