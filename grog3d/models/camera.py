# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-view image context: per-view VGGT camera-token embeddings and packed DINO tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
from trellis2_lite.modules.attention import PackedContext


class ViewCameraEmbedding(nn.Module):
    """Expand one VGGT-Omega camera token per view to the DINO width (added to its tokens)."""

    def __init__(
        self,
        camera_channels: int = 2048,
        cond_channels: int = 1024,
        hidden_channels: int = 1024,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(camera_channels, hidden_channels),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_channels, cond_channels),
        )

    def forward(self, camera_tokens: torch.Tensor) -> torch.Tensor:
        """``(B, V, C_cam)`` -> ``(B, V, C_cond)``."""
        return self.mlp(camera_tokens.to(self.mlp[0].weight.dtype))


def pack_view_context(
    cond: torch.Tensor,
    view_counts: torch.Tensor,
    view_embedding: torch.Tensor,
    token_keep: torch.Tensor | None = None,
) -> PackedContext:
    """Pack each sample's first ``K_b`` views of ``(B, V, N, C)`` DINO tokens, unpadded.

    Each view's tokens get its camera embedding, except an all-zero view (the CFG null
    condition), which stays zero as in training. ``token_keep`` ``(B, V, N)`` then keeps
    only those tokens of each view (the patches a chunk projects to, plus the prefix).
    """
    tokens, channels = int(cond.shape[2]), int(cond.shape[3])
    rows = []
    for index, count in enumerate(int(c) for c in view_counts.tolist()):
        feats = cond[index, :count]
        active = feats.flatten(1).abs().amax(dim=1) > 0
        embedding = view_embedding[index, :count][:, None, :] * active[:, None, None]
        feats = feats + embedding.to(feats.dtype)
        if token_keep is None:
            rows.append(feats.reshape(count * tokens, channels))
        else:
            rows.append(feats[token_keep[index, :count].to(feats.device)])
    return PackedContext(
        feats=torch.cat(rows), seqlens=tuple(int(row.shape[0]) for row in rows)
    )
