# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-voxel VGGT point conditioning: a Perceiver per voxel, then per-block residuals.

Each voxel of the DiT lattice has one query (a sinusoidal embedding of its centre) that
cross-attends to the voxel's packed points (RGB, bounded confidence, position features),
and zero-initialised adapters turn the result into a residual added to the DiT's tokens
before its first blocks.
"""

from __future__ import annotations

import flash_attn
import torch
import torch.nn as nn
import torch.nn.functional as F
from trellis2_lite.modules.norm import LayerNorm32

# RGB (3) + bounded confidence (1) + position (3 + 24 sinusoidal), `grog3d.utils.points`.
POINT_FEATURE_CHANNELS = 31


def voxel_cell_centers(resolution: int) -> torch.Tensor:
    """Flattened XYZ cell centres in the ``[-1, 1]`` cube."""
    axis = (
        2.0 * (torch.arange(resolution, dtype=torch.float32) + 0.5) / resolution - 1.0
    )
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack((x, y, z), dim=-1).reshape(-1, 3)


class CoordinateEmbedding(nn.Module):
    """A linear projection of NeRF-style sinusoidal features of normalised coordinates."""

    def __init__(
        self, output_dim: int, num_frequencies: int, input_dim: int = 3
    ) -> None:
        super().__init__()
        frequencies = 2 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.linear = nn.Linear(input_dim * (2 * num_frequencies + 1), output_dim)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        coordinates = coordinates.to(dtype=self.linear.weight.dtype)
        features = (
            coordinates[..., None] * self.frequencies.to(dtype=coordinates.dtype)
        ).flatten(-2)
        return self.linear(torch.cat((coordinates, features.sin(), features.cos()), -1))


class CrossAttnBlock(nn.Module):
    """Pre-norm cross-attention of fixed-length queries to packed context, plus an MLP."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm_q = LayerNorm32(dim)
        self.norm_kv = LayerNorm32(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_mlp = LayerNorm32(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )

    def forward(
        self, q: torch.Tensor, ctx: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """``q`` ``(N, Q, D)`` attends to ``ctx`` ``(sum(lengths), D)``, ``lengths[n]``
        rows each (FlashAttention varlen)."""
        h = self.norm_q(q)
        kv = self.norm_kv(ctx)
        q_weight, k_weight, v_weight = self.attn.in_proj_weight.chunk(3)
        q_bias, k_bias, v_bias = self.attn.in_proj_bias.chunk(3)
        heads, head_dim = self.attn.num_heads, self.attn.head_dim
        query = F.linear(h, q_weight, q_bias).reshape(-1, heads, head_dim)
        key = F.linear(kv, k_weight, k_bias).reshape(-1, heads, head_dim)
        value = F.linear(kv, v_weight, v_bias).reshape(-1, heads, head_dim)
        cu_q = torch.arange(
            0,
            (q.shape[0] + 1) * q.shape[1],
            q.shape[1],
            dtype=torch.int32,
            device=q.device,
        )
        cu_k = F.pad(torch.cumsum(lengths, dim=0, dtype=torch.int32), (1, 0))
        attended = flash_attn.flash_attn_varlen_func(
            query, key, value, cu_q, cu_k, q.shape[1], int(lengths.max()), dropout_p=0.0
        )
        q = q + self.attn.out_proj(attended.reshape_as(q))
        return q + self.mlp(self.norm_mlp(q))


class PerceiverVoxelPointAggregator(nn.Module):
    """One feature per voxel: its centre query cross-attends to the voxel's points."""

    def __init__(
        self,
        resolution: int,
        point_channels: int,
        output_channels: int,
        heads: int,
        num_blocks: int,
        query_frequencies: int,
    ) -> None:
        super().__init__()
        self.output_channels = output_channels
        self.input_projection = nn.Linear(point_channels, output_channels, bias=False)
        self.register_buffer(
            "query_coordinates", voxel_cell_centers(resolution), persistent=False
        )
        self.query_embedding = CoordinateEmbedding(output_channels, query_frequencies)
        self.cross_blocks = nn.ModuleList(
            CrossAttnBlock(output_channels, heads) for _ in range(num_blocks)
        )

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Packed ``(P, C_point)`` features, ``(B, R^3)`` per-voxel counts -> ``(B, R^3,
        C)``; empty voxels are zero."""
        tokens = self.query_embedding(self.query_coordinates).unsqueeze(0)
        tokens = tokens.expand(lengths.shape[0], -1, -1)
        context = self.input_projection(
            features.to(dtype=self.input_projection.weight.dtype)
        )
        flat = lengths.reshape(-1)
        occupied = torch.nonzero(flat, as_tuple=False).flatten()
        for block in self.cross_blocks:
            if not occupied.numel():
                break
            flat_tokens = tokens.reshape(-1, self.output_channels)
            updates = block(flat_tokens[occupied, None], context, flat[occupied])[:, 0]
            tokens = torch.index_copy(flat_tokens, 0, occupied, updates).reshape_as(
                tokens
            )
        return tokens * (lengths > 0).unsqueeze(-1)


class VoxelPointResidual(nn.Module):
    """Aggregated point features and the zero-initialised residual adapter of each block."""

    def __init__(
        self,
        aggregator: PerceiverVoxelPointAggregator,
        model_channels: int,
        num_blocks: int,
        conditioning_width: int,
        adapter_rank: int,
    ) -> None:
        super().__init__()
        self.aggregator = aggregator
        width = aggregator.output_channels
        self.block_adapters = nn.ModuleList(
            nn.Sequential(
                LayerNorm32(width, elementwise_affine=False, eps=1e-6),
                nn.Linear(width, conditioning_width, bias=False),
                nn.SiLU(),
                nn.Linear(conditioning_width, adapter_rank, bias=False),
                nn.SiLU(),
                nn.Linear(adapter_rank, model_channels, bias=False),
            )
            for _ in range(num_blocks)
        )

    def encode(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.aggregator(features, lengths)

    def residual(self, state: torch.Tensor, block_index: int) -> torch.Tensor:
        return self.block_adapters[block_index](state)


def build_point_conditioning(
    resolution: int, model_channels: int, args: dict[str, object]
) -> VoxelPointResidual:
    """The point branch of a flow DiT from the release model args (`grog3d.config`)."""
    aggregator = PerceiverVoxelPointAggregator(
        resolution=resolution,
        point_channels=POINT_FEATURE_CHANNELS,
        output_channels=int(args["point_channels"]),
        heads=int(args["point_heads"]),
        num_blocks=int(args["point_perceiver_blocks"]),
        query_frequencies=int(args["point_query_frequencies"]),
    )
    return VoxelPointResidual(
        aggregator,
        model_channels,
        num_blocks=int(args["point_residual_blocks"]),
        conditioning_width=int(args["point_conditioning_width"]),
        adapter_rank=int(args["point_adapter_rank"]),
    )
