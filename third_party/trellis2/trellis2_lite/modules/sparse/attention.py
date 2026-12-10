# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Sparse (varlen) multi-head attention on xformers, with RoPE."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import xformers.ops as xops
from trellis2_lite.modules.attention import PackedContext
from trellis2_lite.modules.sparse.tensor import SparseTensor, VarLenTensor


def _seqlens(x: VarLenTensor) -> list[int]:
    return [x.layout[i].stop - x.layout[i].start for i in range(x.shape[0])]


def _packed_kv(x: VarLenTensor | torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    """Packed `[T, ...]` rows and per-sample lengths of a varlen or dense `[N, L, ...]` input."""
    if isinstance(x, VarLenTensor):
        return x.feats, _seqlens(x)
    N, L = x.shape[:2]
    return x.reshape(N * L, *x.shape[2:]), [L] * N


def sparse_scaled_dot_product_attention(
    *args: VarLenTensor | torch.Tensor,
) -> VarLenTensor:
    """Attention over packed sequences (xformers with a block-diagonal mask, the backend
    the model was evaluated with).

    Accepts `(qkv)` with qkv `[N, *, 3, H, C]`, `(q, kv)` with kv `[N, *, 2, H, C]`,
    or `(q, k, v)`. `q`/`qkv` are VarLenTensors (or SparseTensors); `kv`/`k`/`v` may
    also be dense `[N, L, ...]` tensors. Returns `q` with the attention output as
    features.
    """
    if len(args) == 1:
        (qkv,) = args
        assert len(qkv.shape) == 4 and qkv.shape[1] == 3, (
            f"Invalid shape for qkv, got {qkv.shape}, expected [N, *, 3, H, C]"
        )
        q_seqlen = kv_seqlen = _seqlens(qkv)
        q, k, v = qkv.feats.unbind(dim=1)
        out_of = qkv
    elif len(args) in (2, 3):
        out_of = args[0]
        assert isinstance(out_of, VarLenTensor) and len(out_of.shape) == 3
        assert all(a.shape[0] == out_of.shape[0] for a in args[1:]), (
            "Batch size mismatch"
        )
        q, q_seqlen = out_of.feats, _seqlens(out_of)
        if len(args) == 2:
            kv, kv_seqlen = _packed_kv(args[1])
            k, v = kv.unbind(dim=1)
        else:
            k, kv_seqlen = _packed_kv(args[1])
            v, _ = _packed_kv(args[2])
    else:
        raise ValueError(f"Invalid number of arguments, got {len(args)}, expected 1-3")
    mask = xops.fmha.BlockDiagonalMask.from_seqlens(q_seqlen, kv_seqlen)
    out = xops.memory_efficient_attention(q[None], k[None], v[None], mask)[0]
    return out_of.replace(out)


class SparseRotaryPositionEmbedder(nn.Module):
    """Rotary embedding of sparse queries/keys by their voxel coordinates."""

    def __init__(
        self,
        head_dim: int,
        dim: int = 3,
        rope_freq: tuple[float, float] = (1.0, 10000.0),
    ) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "Head dim must be divisible by 2"
        self.head_dim = head_dim
        self.dim = dim
        self.rope_freq = rope_freq
        self.freq_dim = head_dim // 2 // dim
        self.freqs = torch.arange(self.freq_dim, dtype=torch.float32) / self.freq_dim
        self.freqs = rope_freq[0] / (rope_freq[1] ** (self.freqs))

    def _get_phases(self, indices: torch.Tensor) -> torch.Tensor:
        self.freqs = self.freqs.to(indices.device)
        phases = torch.outer(indices, self.freqs)
        phases = torch.polar(torch.ones_like(phases), phases)
        return phases

    def _rotary_embedding(self, x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        x_rotated = x_complex * phases.unsqueeze(-2)
        x_embed = (
            torch.view_as_real(x_rotated).reshape(*x_rotated.shape[:-1], -1).to(x.dtype)
        )
        return x_embed

    def forward(
        self, q: SparseTensor, k: SparseTensor
    ) -> tuple[SparseTensor, SparseTensor]:
        """Rotate `q` and `k` (`[T, H, D]` features); phases are cached on `q`."""
        assert q.coords.shape[-1] == self.dim + 1, (
            "Last dimension of coords must be equal to dim+1"
        )
        phases_cache_name = (
            f"rope_phase_{self.dim}d_freq{self.rope_freq[0]}-{self.rope_freq[1]}"
            f"_hd{self.head_dim}"
        )
        phases = q.get_spatial_cache(phases_cache_name)
        if phases is None:
            coords = q.coords[..., 1:]
            phases = self._get_phases(coords.reshape(-1)).reshape(
                *coords.shape[:-1], -1
            )
            if phases.shape[-1] < self.head_dim // 2:
                padn = self.head_dim // 2 - phases.shape[-1]
                phases = torch.cat(
                    [
                        phases,
                        torch.polar(
                            torch.ones(*phases.shape[:-1], padn, device=phases.device),
                            torch.zeros(*phases.shape[:-1], padn, device=phases.device),
                        ),
                    ],
                    dim=-1,
                )
            q.register_spatial_cache(phases_cache_name, phases)
        q_embed = q.replace(self._rotary_embedding(q.feats, phases))
        k_embed = k.replace(self._rotary_embedding(k.feats, phases))
        return q_embed, k_embed


def _packed_context_to_varlen(context: PackedContext) -> VarLenTensor:
    """View packed per-sample key bags as one independent KV sequence per sample."""
    return VarLenTensor(
        context.feats, layout=VarLenTensor.layout_from_seqlen(list(context.seqlens))
    )


class SparseMultiHeadRMSNorm(nn.Module):
    """Per-head RMS norm with a learned `(heads, dim)` gain, on varlen features."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: VarLenTensor | torch.Tensor) -> VarLenTensor | torch.Tensor:
        x_type = x.dtype
        x = x.float()
        if isinstance(x, VarLenTensor):
            x = x.replace(F.normalize(x.feats, dim=-1) * self.gamma * self.scale)
        else:
            x = F.normalize(x, dim=-1) * self.gamma * self.scale
        return x.to(x_type)


class SparseMultiHeadAttention(nn.Module):
    """Full self-attention over a SparseTensor, or cross-attention to a varlen context."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        ctx_channels: int | None = None,
        type: Literal["self", "cross"] = "self",
        qkv_bias: bool = True,
        use_rope: bool = False,
        rope_freq: tuple[float, float] = (1.0, 10000.0),
        qk_rms_norm: bool = False,
    ) -> None:
        super().__init__()
        assert channels % num_heads == 0
        assert type in ["self", "cross"], f"Invalid attention type: {type}"
        assert type == "self" or use_rope is False, (
            "Rotary position embeddings only supported for self-attention"
        )
        self.channels = channels
        self.head_dim = channels // num_heads
        self.ctx_channels = ctx_channels if ctx_channels is not None else channels
        self.num_heads = num_heads
        self._type = type
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm

        if self._type == "self":
            self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        else:
            self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
            self.to_kv = nn.Linear(self.ctx_channels, channels * 2, bias=qkv_bias)

        if self.qk_rms_norm:
            self.q_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)

        self.to_out = nn.Linear(channels, channels)

        if use_rope:
            self.rope = SparseRotaryPositionEmbedder(self.head_dim, rope_freq=rope_freq)

    def _fused_pre(
        self, x: VarLenTensor | torch.Tensor, num_fused: int
    ) -> VarLenTensor | torch.Tensor:
        x_feats = x.feats.unsqueeze(0) if isinstance(x, VarLenTensor) else x
        x_feats = x_feats.reshape(*x_feats.shape[:2], num_fused, self.num_heads, -1)
        return x.replace(x_feats.squeeze(0)) if isinstance(x, VarLenTensor) else x_feats

    def forward(
        self,
        x: SparseTensor,
        context: VarLenTensor | torch.Tensor | PackedContext | None = None,
    ) -> SparseTensor:
        if self._type == "self":
            qkv = x.replace(self.to_qkv(x.feats))
            qkv = self._fused_pre(qkv, num_fused=3)
            if self.qk_rms_norm or self.use_rope:
                q, k, v = qkv.unbind(dim=-3)
                if self.qk_rms_norm:
                    q = self.q_rms_norm(q)
                    k = self.k_rms_norm(k)
                if self.use_rope:
                    q, k = self.rope(q, k)
                qkv = qkv.replace(torch.stack([q.feats, k.feats, v.feats], dim=1))
            h = sparse_scaled_dot_product_attention(qkv)
        else:
            if isinstance(context, PackedContext):
                context = _packed_context_to_varlen(context)
            q = x.replace(self.to_q(x.feats))
            q = q.reshape(self.num_heads, -1)
            if isinstance(context, VarLenTensor):
                kv = context.replace(self.to_kv(context.feats))
            else:
                kv = self.to_kv(context)
            kv = self._fused_pre(kv, num_fused=2)
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                k, v = kv.unbind(dim=-3)
                k = self.k_rms_norm(k)
                h = sparse_scaled_dot_product_attention(q, k, v)
            else:
                h = sparse_scaled_dot_product_attention(q, kv)
        h = h.reshape(-1)
        h = h.replace(self.to_out(h.feats))
        return h
