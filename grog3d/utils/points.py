# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""VGGT points in the camera-0 frame, the scene cube, and per-voxel packing for the DiTs.

Points are VGGT-Omega's depth unprojected into camera 0's frame at the precision training
cached them (fp16 depth and confidence). Each DiT gets, per voxel of its lattice over a
cube, up to `MAX_POINTS_PER_VOXEL` points: farthest-point sampled to `FPS_POINTS`
candidates, then the most confident, each as RGB, bounded confidence and position features.
"""

from __future__ import annotations

import dataclasses
import math

import torch
from grog3d.config import (
    CONF_THRESHOLD,
    FPS_MAX_GROUP,
    FPS_POINTS,
    MAX_POINTS_PER_VOXEL,
    PAD_FRAC,
)
from grog3d.models.encoders import Geometry
from grog3d.utils.fps import sample_farthest_points

# Sinusoidal position channels after the 3 raw coordinates (31 point features in total).
SINUSOIDAL_POSITION_CHANNELS = 24
FPS_VOXELS_PER_BATCH = 4096


@dataclasses.dataclass(frozen=True)
class Cube:
    """An axis-aligned cube ``[lo, lo + side)^3`` in the scene frame."""

    lo: torch.Tensor  # (3,)
    side: torch.Tensor  # ()

    def contains(self, points: torch.Tensor) -> torch.Tensor:
        unit = (points - self.lo.to(points.dtype)) / self.side.to(points.dtype)
        return torch.isfinite(points).all(-1) & ((unit >= 0) & (unit < 1)).all(-1)


def unproject(
    depth: torch.Tensor, extrinsics: torch.Tensor, intrinsics: torch.Tensor
) -> torch.Tensor:
    """``(V, H, W)`` depth -> ``(V, H, W, 3)`` VGGT world points."""
    _views, height, width = depth.shape
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=depth.dtype, device=depth.device),
        torch.arange(width, dtype=depth.dtype, device=depth.device),
        indexing="ij",
    )
    x = (xs[None] - intrinsics[:, 0, 2, None, None]) * depth
    x = x / intrinsics[:, 0, 0, None, None]
    y = (ys[None] - intrinsics[:, 1, 2, None, None]) * depth
    y = y / intrinsics[:, 1, 1, None, None]
    camera = torch.stack((x, y, depth), dim=-1)
    rotation, translation = extrinsics[:, :3, :3], extrinsics[:, None, None, :3, 3]
    return torch.einsum("vhwj,vjk->vhwk", camera - translation, rotation)


def observations(
    geometry: Geometry,
    conf_threshold: float | None = CONF_THRESHOLD,
    frame: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``((V, H, W, 3) points, (V, H, W) confidence)`` in camera 0's frame (float64),
    rotated by ``frame`` (rows = scene axes) if given; pixels at or below
    ``conf_threshold`` raw confidence are NaN."""
    extrinsics = geometry.extrinsics.to(torch.float64)
    intrinsics = geometry.intrinsics.to(torch.float64)
    depth = geometry.depth.to(torch.float64).to(torch.float16).to(torch.float64)
    confidence = geometry.confidence.to(torch.float16).to(torch.float32)
    world = unproject(depth, extrinsics, intrinsics)
    points = torch.einsum("vhwj,kj->vhwk", world, extrinsics[0, :3, :3])
    points = points + extrinsics[0, :3, 3]
    if frame is not None:
        points = points @ frame.to(points).T
    if conf_threshold is None:
        return points, confidence
    keep = confidence > float(conf_threshold)
    return points.masked_fill(~keep[..., None], torch.nan), confidence


def fit_cube(points: torch.Tensor) -> tuple[Cube, torch.Tensor]:
    """The cube over every finite point, padded by `PAD_FRAC` per side (the training rule),
    and those points flattened to ``(N, 3)`` float32."""
    flat = points.reshape(-1, 3)
    flat = flat[torch.isfinite(flat).all(-1)].float()
    lo, hi = flat.amin(dim=0), flat.amax(dim=0)
    side = (hi - lo).amax() * (1.0 + 2.0 * PAD_FRAC)
    return Cube(lo=(lo + hi) * 0.5 - side * 0.5, side=side), flat


def bounded_confidence(confidence: torch.Tensor) -> torch.Tensor:
    """Raw VGGT confidence mapped to ``[0, 1)``."""
    logged = torch.log(confidence.clamp_min(1.0))
    return logged / (1.0 + logged)


def position_features(position: torch.Tensor, resolution: int) -> torch.Tensor:
    """``[-1, 1]`` cube XYZ and a sinusoidal embedding of its voxel-index position, from
    one grid cycle up to Nyquist."""
    centered = position * (resolution / 2.0)
    base, extra = divmod(SINUSOIDAL_POSITION_CHANNELS // 2, 3)
    low = min(math.pi, 2.0 * math.pi / resolution)
    sines, cosines = [], []
    for axis in range(3):
        count = base + int(axis < extra)
        frequencies = torch.exp(
            torch.linspace(
                math.log(low), math.log(math.pi), count,
                dtype=centered.dtype, device=centered.device,
            )
        )  # fmt: skip
        phases = centered[..., axis : axis + 1] * frequencies
        sines.append(torch.sin(phases))
        cosines.append(torch.cos(phases))
    return torch.cat((position, *sines, *cosines), dim=-1)


def voxel_ids(
    points: torch.Tensor, cube: Cube, resolution: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(inside mask, voxel id)`` of every point on a ``resolution^3`` lattice over
    ``cube``; ids of points outside are meaningless."""
    unit = (points - cube.lo.to(points.dtype)) / cube.side.to(points.dtype)
    cell = torch.floor(unit * resolution).long()
    inside = torch.isfinite(points).all(-1) & ((cell >= 0) & (cell < resolution)).all(
        -1
    )
    return inside, (cell[:, 0] * resolution + cell[:, 1]) * resolution + cell[:, 2]


def confidence_order(
    ids: torch.Tensor, confidence: torch.Tensor, cells: int, keep: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(order, per-voxel counts)``: each voxel's ``keep`` most confident points, grouped
    by voxel, in one exact stable sort on ``id << 31 | (INT32_MAX - confidence bits)``."""
    bits = confidence.to(torch.float32).clamp_min(0.0).contiguous().view(torch.int32)
    keys = (ids.to(torch.int64) << 31) | (0x7FFFFFFF - bits).to(torch.int64)
    order = torch.sort(keys, stable=True).indices
    counts = torch.bincount(ids, minlength=cells)
    starts = torch.cumsum(counts, dim=0) - counts
    rank = torch.arange(order.numel(), device=ids.device) - starts[ids[order]]
    return order[rank < keep], counts.clamp(max=keep)


def _fps_candidates(
    points: torch.Tensor, voxel: torch.Tensor, crowded: torch.Tensor
) -> torch.Tensor:
    """Indices of up to `FPS_POINTS` farthest-point samples in each crowded voxel (voxels
    above `FPS_MAX_GROUP` points are first thinned at random)."""
    shuffle = torch.randperm(crowded.numel(), device=voxel.device)
    members = crowded[shuffle[torch.argsort(voxel[crowded[shuffle]], stable=True)]]
    _, counts = torch.unique_consecutive(voxel[members], return_counts=True)
    starts, lengths = torch.cumsum(counts, 0) - counts, counts.clamp(max=FPS_MAX_GROUP)
    points = points.float()
    chosen = []
    for first in range(0, int(lengths.numel()), FPS_VOXELS_PER_BATCH):
        group_starts = starts[first : first + FPS_VOXELS_PER_BATCH]
        group_lengths = lengths[first : first + FPS_VOXELS_PER_BATCH]
        width = int(group_lengths.max())
        slot = torch.arange(width, device=points.device)
        valid = slot[None] < group_lengths[:, None]
        index = members[
            (group_starts[:, None] + slot[None]).clamp(max=members.numel() - 1)
        ]
        padded = torch.where(
            valid[..., None], points[index], torch.zeros_like(points[index])
        )
        _, picked = sample_farthest_points(
            padded, lengths=group_lengths, K=min(FPS_POINTS, width)
        )
        rows = torch.arange(index.shape[0], device=points.device)[:, None]
        ok = picked >= 0
        chosen.append(index[rows.expand_as(picked)[ok], picked[ok]])
    return torch.cat(chosen)


def select(
    points: torch.Tensor, confidence: torch.Tensor, cube: Cube, resolution: int
) -> torch.Tensor:
    """Indices of the points a ``resolution^3`` lattice over ``cube`` keeps: per voxel,
    farthest-point candidates when crowded, then the most confident."""
    inside, voxel = voxel_ids(points, cube, resolution)
    index = torch.nonzero(inside & torch.isfinite(confidence)).flatten()
    voxel = voxel[index]
    cells = resolution**3
    crowded = torch.bincount(voxel, minlength=cells)[voxel] > FPS_POINTS
    candidates = torch.nonzero(~crowded).flatten()
    dense = torch.nonzero(crowded).flatten()
    if dense.numel():
        candidates = torch.cat(
            [candidates, _fps_candidates(points[index], voxel, dense)]
        )
    order, _ = confidence_order(
        voxel[candidates], confidence[index][candidates], cells, MAX_POINTS_PER_VOXEL
    )
    return index[candidates[order]]


def pack(
    points: torch.Tensor,
    confidence: torch.Tensor,
    rgb: torch.Tensor,
    cube: Cube,
    resolution: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``((P, 31) features, (1, R^3) per-voxel counts)``: the selected points grouped by
    voxel, as the DiTs' point branch reads them."""
    keep = select(points, confidence, cube, resolution)
    points, confidence, rgb = points[keep], confidence[keep], rgb[keep].float()
    finite = torch.isfinite(points).all(-1) & torch.isfinite(rgb).all(-1)
    finite &= torch.isfinite(confidence)
    unit = (points - cube.lo.to(points.dtype)) / cube.side.to(points.dtype)
    inside, ids = voxel_ids(points, cube, resolution)
    inside &= finite
    ids = ids[inside]
    position = (2.0 * unit[inside] - 1.0).to(torch.float32)
    features = torch.cat(
        [
            rgb[inside].clamp(0.0, 1.0),
            bounded_confidence(confidence[inside].float())[:, None],
            position_features(position, resolution),
        ],
        dim=-1,
    )
    lengths = torch.bincount(ids, minlength=resolution**3)[None]
    return features[torch.argsort(ids, stable=True)], lengths
