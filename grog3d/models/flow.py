# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions adapted from TRELLIS.2's sparse_structure_flow.py and structured_latent_flow.py,
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).

"""The flow DiTs: sparse structure (SS, dense 16^3 latent) and the structured latent (SLat,
sparse), the latter run as the geometry DiT and, on the shape latent, as the texture DiT.

Both are TRELLIS.2's image-conditioned flow transformers with two additions:

* the cross-attention context is K views of DINOv3 tokens, each view's tokens offset by an
  embedding of its VGGT-Omega camera token and packed without padding (`camera`); with a
  patch mask, a view keeps only its prefix tokens and the patches a chunk projects to;
* a per-voxel Perceiver over the VGGT points in the cube feeds a residual into the first
  block(s) (`point_conditioning`).

Module names match the training checkpoints, which load strictly.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from grog3d.models.camera import pack_view_context, ViewCameraEmbedding
from grog3d.models.point_conditioning import build_point_conditioning
from trellis2_lite.modules.attention import PackedContext, RotaryPositionEmbedder
from trellis2_lite.modules.sparse.linear import SparseLinear
from trellis2_lite.modules.sparse.tensor import SparseTensor
from trellis2_lite.modules.sparse.transformer import (
    ModulatedSparseTransformerCrossBlock,
)
from trellis2_lite.modules.transformer import ModulatedTransformerCrossBlock


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep features through a two-layer MLP."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(
            -np.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class MultiViewContextMixin(nn.Module):
    """The packed K-view context and the per-voxel point branch shared by both DiTs."""

    num_prefix_tokens: int

    def _init_conditioning(self, resolution: int, args: dict[str, object]) -> None:
        self.num_prefix_tokens = int(args["num_prefix_tokens"])
        self.point_conditioning = build_point_conditioning(
            resolution, int(args["model_channels"]), args
        )
        self.view_camera = ViewCameraEmbedding(
            int(args["camera_token_channels"]),
            int(args["image_cond_channels"]),
            int(args["camera_hidden_channels"]),
        )

    def view_context(
        self,
        cond: torch.Tensor,
        view_counts: torch.Tensor,
        camera_tokens: torch.Tensor,
        cond_patch_mask: torch.Tensor | None,
    ) -> PackedContext:
        """``(B, V, N, C)`` DINO tokens -> the packed cross-attention context."""
        keep = None
        if cond_patch_mask is not None:
            batch, views, tokens = (int(n) for n in cond.shape[:3])
            patches = cond_patch_mask.reshape(batch * views, -1) > 0
            head = torch.ones(
                (batch * views, self.num_prefix_tokens),
                dtype=torch.bool,
                device=patches.device,
            )
            keep = torch.cat([head, patches], dim=1).reshape(batch, views, tokens)
        return pack_view_context(
            cond, view_counts, self.view_camera(camera_tokens), keep
        )

    def point_residual(self, h: torch.Tensor, index: int) -> torch.Tensor | None:
        if index >= len(self.point_conditioning.block_adapters):
            return None
        return self.point_conditioning.residual(self._point_state, index)


class SSFlowModel(MultiViewContextMixin):
    """Dense SS DiT over the ``R^3`` latent of the sparse-structure VAE."""

    def __init__(self, resolution: int, latent_channels: int, **args: object) -> None:
        super().__init__()
        channels, heads = int(args["model_channels"]), int(args["num_heads"])
        self.resolution = resolution
        self.latent_channels = latent_channels
        self.t_embedder = TimestepEmbedder(channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(channels, 6 * channels, bias=True)
        )
        coords = torch.meshgrid(*[torch.arange(resolution)] * 3, indexing="ij")
        coords = torch.stack(coords, dim=-1).reshape(-1, 3)
        self.register_buffer(
            "rope_phases", RotaryPositionEmbedder(channels // heads, 3)(coords)
        )
        self.input_layer = nn.Linear(latent_channels, channels)
        self.blocks = nn.ModuleList(
            ModulatedTransformerCrossBlock(
                channels,
                int(args["image_cond_channels"]),
                num_heads=heads,
                mlp_ratio=float(args["mlp_ratio"]),
                use_rope=True,
                qk_rms_norm=True,
                qk_rms_norm_cross=True,
                share_mod=True,
            )
            for _ in range(int(args["num_blocks"]))
        )
        self.out_layer = nn.Linear(channels, latent_channels)
        self._init_conditioning(resolution, args)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        view_counts: torch.Tensor,
        camera_tokens: torch.Tensor,
        voxel_point_features: torch.Tensor,
        voxel_point_lengths: torch.Tensor,
        cond_patch_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x`` ``(B, C, R, R, R)`` noisy latent -> its flow velocity."""
        context = self.view_context(cond, view_counts, camera_tokens, cond_patch_mask)
        self._point_state = self.point_conditioning.encode(
            voxel_point_features, voxel_point_lengths
        )
        h = x.reshape(*x.shape[:2], -1).permute(0, 2, 1).contiguous()
        h = self.input_layer(h)
        t_emb = self.adaLN_modulation(self.t_embedder(t))
        for index, block in enumerate(self.blocks):
            residual = self.point_residual(h, index)
            if residual is not None:
                h = h + residual
            h = block(h, t_emb, context, self.rope_phases)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)
        return h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[self.resolution] * 3)


class SLatFlowModel(MultiViewContextMixin):
    """Sparse DiT over the occupied cells of the ``R^3`` SLat lattice.

    Geo samples the shape SLat. Tex samples the PBR SLat with ``in_channels`` doubled: the
    (standardised) shape latent arrives as ``concat_cond`` and is concatenated to the input.
    """

    def __init__(
        self,
        resolution: int,
        latent_channels: int,
        in_channels: int | None = None,
        **args: object,
    ) -> None:
        super().__init__()
        channels, heads = int(args["model_channels"]), int(args["num_heads"])
        self.resolution = resolution
        self.latent_channels = latent_channels
        self.t_embedder = TimestepEmbedder(channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(channels, 6 * channels, bias=True)
        )
        self.input_layer = SparseLinear(in_channels or latent_channels, channels)
        self.blocks = nn.ModuleList(
            ModulatedSparseTransformerCrossBlock(
                channels,
                int(args["image_cond_channels"]),
                num_heads=heads,
                mlp_ratio=float(args["mlp_ratio"]),
                use_rope=True,
                qk_rms_norm=True,
                qk_rms_norm_cross=True,
                share_mod=True,
            )
            for _ in range(int(args["num_blocks"]))
        )
        self.out_layer = SparseLinear(channels, latent_channels)
        self._init_conditioning(resolution, args)

    def forward(
        self,
        x: SparseTensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        view_counts: torch.Tensor,
        camera_tokens: torch.Tensor,
        voxel_point_features: torch.Tensor,
        voxel_point_lengths: torch.Tensor,
        cond_patch_mask: torch.Tensor | None = None,
        concat_cond: SparseTensor | None = None,
    ) -> SparseTensor:
        """``x`` noisy SLat on lattice coords ``(b, i, j, k)`` -> its flow velocity."""
        context = self.view_context(cond, view_counts, camera_tokens, cond_patch_mask)
        dense = self.point_conditioning.encode(
            voxel_point_features, voxel_point_lengths
        ).reshape(x.shape[0], *[self.resolution] * 3, -1)
        coords = x.coords.long()
        self._point_state = dense[
            coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
        ]
        if concat_cond is not None:
            x = x.replace(torch.cat([x.feats, concat_cond.feats], dim=-1))
        h = self.input_layer(x)
        t_emb = self.adaLN_modulation(self.t_embedder(t))
        for index, block in enumerate(self.blocks):
            residual = self.point_residual(h.feats, index)
            if residual is not None:
                h = h.replace(h.feats + residual)
            h = block(h, t_emb, context)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        return self.out_layer(h)
