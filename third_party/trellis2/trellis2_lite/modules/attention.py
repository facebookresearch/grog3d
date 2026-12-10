# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Dense multi-head attention (SDPA), with RoPE and packed cross-attention (FlashAttention
varlen)."""

from typing import Literal, NamedTuple

import flash_attn
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(*args: torch.Tensor) -> torch.Tensor:
    """Attention over dense batches (torch SDPA, the backend the model was evaluated with).

    Accepts `(qkv)` with qkv `[N, L, 3, H, C]`, `(q, kv)` with q `[N, L, H, C]` and kv
    `[N, L, 2, H, C]`, or `(q, k, v)` with each `[N, L, H, C]`. Returns `[N, L, H, C]`.
    """
    if len(args) == 1:
        q, k, v = args[0].unbind(dim=2)
    elif len(args) == 2:
        q, (k, v) = args[0], args[1].unbind(dim=2)
    elif len(args) == 3:
        q, k, v = args
    else:
        raise ValueError(f"Invalid number of arguments, got {len(args)}, expected 1-3")
    q, k, v = (x.permute(0, 2, 1, 3) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3)


class RotaryPositionEmbedder(nn.Module):
    """Rotary position phases for `dim`-D integer positions."""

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

    @staticmethod
    def apply_rotary_embedding(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        """Rotate the last axis of `x` (pairs of channels) by complex `phases`."""
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        x_rotated = x_complex * phases.unsqueeze(-2)
        x_embed = (
            torch.view_as_real(x_rotated).reshape(*x_rotated.shape[:-1], -1).to(x.dtype)
        )
        return x_embed

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Return complex phases `[..., N, head_dim // 2]` for positions `[..., N, dim]`."""
        assert indices.shape[-1] == self.dim, f"Last dim of indices must be {self.dim}"
        phases = self._get_phases(indices.reshape(-1)).reshape(*indices.shape[:-1], -1)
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
        return phases


class PackedContext(NamedTuple):
    """Unpadded per-sample key/value bags for variable-length cross-attention.

    Sample `b` owns `feats[sum(seqlens[:b]) : sum(seqlens[:b+1])]`.
    """

    feats: torch.Tensor  # (T_kv, C_ctx)
    seqlens: tuple[int, ...]

    def type(self, dtype: torch.dtype) -> "PackedContext":
        """Duck-type `Tensor.type` for the DiT's `manual_cast`."""
        return PackedContext(feats=self.feats.type(dtype), seqlens=self.seqlens)


def packed_cross_attention(
    attn: "MultiHeadAttention", x: torch.Tensor, context: PackedContext
) -> torch.Tensor:
    """Dense-query cross-attention over packed per-sample key bags (flash varlen)."""
    feats, seqlens = context
    batch, length, _ = x.shape
    if len(seqlens) != batch:
        raise ValueError(f"packed context has {len(seqlens)} samples for batch {batch}")
    q = attn.to_q(x).reshape(batch * length, attn.num_heads, -1)
    kv = attn.to_kv(feats).reshape(feats.shape[0], 2, attn.num_heads, -1)
    k, val = kv.unbind(dim=1)
    if attn.qk_rms_norm:
        q = attn.q_rms_norm(q)
        k = attn.k_rms_norm(k)
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"flash_attn needs fp16/bf16 inputs, got {q.dtype}")
    device = q.device
    cu_q = torch.arange(0, (batch + 1) * length, length, dtype=torch.int32)
    cu_kv = torch.cumsum(torch.tensor((0, *seqlens)), dim=0, dtype=torch.int32)
    h = flash_attn.flash_attn_varlen_func(
        q,
        k,
        val,
        cu_q.to(device),
        cu_kv.to(device),
        length,
        max(seqlens),
    )
    return attn.to_out(h.reshape(batch, length, -1))


class MultiHeadRMSNorm(nn.Module):
    """Per-head RMS norm with a learned `(heads, dim)` gain."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


class MultiHeadAttention(nn.Module):
    """Full self- or cross-attention over dense `(B, L, C)` tokens."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        ctx_channels: int | None = None,
        type: Literal["self", "cross"] = "self",
        qkv_bias: bool = True,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
    ) -> None:
        super().__init__()
        assert channels % num_heads == 0
        assert type in ["self", "cross"], f"Invalid attention type: {type}"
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
            self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)

        self.to_out = nn.Linear(channels, channels)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | PackedContext | None = None,
        phases: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, C = x.shape
        if self._type == "self":
            qkv = self.to_qkv(x)
            qkv = qkv.reshape(B, L, 3, self.num_heads, -1)
            if self.qk_rms_norm or self.use_rope:
                q, k, v = qkv.unbind(dim=2)
                if self.qk_rms_norm:
                    q = self.q_rms_norm(q)
                    k = self.k_rms_norm(k)
                if self.use_rope:
                    assert phases is not None, "Phases must be provided for RoPE"
                    q = RotaryPositionEmbedder.apply_rotary_embedding(q, phases)
                    k = RotaryPositionEmbedder.apply_rotary_embedding(k, phases)
                h = scaled_dot_product_attention(q, k, v)
            else:
                h = scaled_dot_product_attention(qkv)
        else:
            if isinstance(context, PackedContext):
                return packed_cross_attention(self, x, context)
            Lkv = context.shape[1]
            q = self.to_q(x)
            kv = self.to_kv(context)
            q = q.reshape(B, L, self.num_heads, -1)
            kv = kv.reshape(B, Lkv, 2, self.num_heads, -1)
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                k, v = kv.unbind(dim=2)
                k = self.k_rms_norm(k)
                h = scaled_dot_product_attention(q, k, v)
            else:
                h = scaled_dot_product_attention(q, kv)
        h = h.reshape(B, L, -1)
        h = self.to_out(h)
        return h
