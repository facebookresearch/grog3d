# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Farthest point sampling: ``pytorch3d.ops.sample_farthest_points`` with
``random_start_point=False``, on PyTorch3D's own kernel (vendored in ``csrc/fps``)."""

from __future__ import annotations

import torch
from grog3d.utils import _fps_C


def sample_farthest_points(
    points: torch.Tensor, lengths: torch.Tensor | None = None, K: int = 50
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(N, P, D)`` points -> ``(N, K, D)`` samples and their ``(N, K)`` indices (-1 and
    zeros past each cloud's length), starting every cloud at index 0."""
    n, p, _ = points.shape
    device = points.device
    if lengths is None:
        lengths = torch.full((n,), p, dtype=torch.int64, device=device)
    elif lengths.shape != (n,):
        raise ValueError("points and lengths must have the same batch dimension")
    elif lengths.max() > p:
        raise ValueError("a value in lengths is larger than P")
    lengths = lengths.to(torch.int64)
    counts = torch.full((n,), K, dtype=torch.int64, device=device)
    with torch.no_grad():
        idx = _fps_C.sample_farthest_points(
            points.float(), lengths, counts, torch.zeros_like(lengths), K
        )
    valid = idx >= 0
    gathered = torch.gather(
        points, 1, idx.clamp(min=0)[..., None].expand(-1, -1, points.shape[-1])
    )
    return gathered * valid[..., None], idx
