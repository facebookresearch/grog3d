# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in filters on VGGT-Omega's pixels for outdoor and unbounded scenes.

Both set the depth of the pixels they drop to NaN, so the gravity frame, the scene cube
and every point the DiTs see skip them. They run in camera 0's frame before anything
else reads the geometry, the radius cull first. Neither was used in the indoor
(SCRREAM, ScanNet++) evaluation; see the README.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from grog3d.config import (
    CONF_THRESHOLD,
    CULL_STATS_CONF_QUANTILE,
    CULL_STATS_MAX_PIXELS,
    FLOATER_GRID,
)
from grog3d.models.encoders import Geometry
from grog3d.utils.points import observations
from scipy import ndimage


def _drop(geometry: Geometry, drop: torch.Tensor) -> Geometry:
    return dataclasses.replace(
        geometry, depth=geometry.depth.masked_fill(drop, float("nan"))
    )


def _finite_observations(
    geometry: Geometry,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every pixel's ``(V, H, W, 3)`` point and ``(V, H, W)`` confidence, plus the mask of
    pixels whose point and confidence are both finite."""
    points, confidence = observations(geometry, conf_threshold=None)
    finite = torch.isfinite(points).all(-1) & torch.isfinite(confidence)
    return points, confidence, finite


def radius_cull(
    geometry: Geometry, radius: float
) -> tuple[Geometry, dict[str, object]]:
    """Drop pixels ``radius`` or more median distances from the median point.

    The median point (per axis) and the median distance to it come from the pixels at or
    above the 10th confidence percentile, so the scale is set by the scene, not the
    background.
    """
    points, confidence, finite = _finite_observations(geometry)
    floor = torch.quantile(
        confidence[finite].float()[:CULL_STATS_MAX_PIXELS], CULL_STATS_CONF_QUANTILE
    )
    stats = points[finite & (confidence >= floor)]
    centre = stats.median(dim=0).values
    scale = (stats - centre).norm(dim=-1).median().clamp(min=1e-6)
    outside = finite & ((points - centre).norm(dim=-1) / scale >= radius)
    return _drop(geometry, outside), {
        "radius": radius,
        "centre": centre.tolist(),
        "scale": float(scale),
        "kept_pixels": int((finite & ~outside).sum()),
        "culled_pixels": int(outside.sum()),
    }


def _pieces(
    cells: torch.Tensor, confident: torch.Tensor, grid: int
) -> tuple[torch.Tensor, int]:
    """Each pixel's 26-connected component label (0: a voxel with no confident point)
    over the occupancy of the confident pixels' ``cells``, and the component count."""
    occupied = np.zeros((grid,) * 3, dtype=bool)
    occupied[tuple(cells[confident].cpu().numpy().T)] = True
    labels, count = ndimage.label(occupied, structure=np.ones((3, 3, 3)))
    labels = torch.from_numpy(labels).to(cells.device)
    return labels[cells[..., 0], cells[..., 1], cells[..., 2]], int(count)


def drop_floaters(
    geometry: Geometry,
    min_frac: float,
    conf_threshold: float = CONF_THRESHOLD,
    grid: int = FLOATER_GRID,
) -> tuple[Geometry, dict[str, object]]:
    """Drop pixels in small disconnected pieces of the confident point cloud.

    Pieces are 26-connected components of a ``grid``^3 occupancy over the bound of the
    pixels with confidence >= ``conf_threshold``. A piece holding fewer than ``min_frac``
    of the confident pixels is dropped, with every pixel in its voxels. Less confident
    pixels are also dropped when they fall outside the confident bound.
    """
    points, confidence, finite = _finite_observations(geometry)
    confident = finite & (confidence >= conf_threshold)
    if not bool(confident.any()):
        raise ValueError(f"no VGGT pixel has confidence >= {conf_threshold}")
    lo, hi = points[confident].amin(dim=0), points[confident].amax(dim=0)
    size = (hi - lo).amax().clamp(min=1e-6) / grid
    inside = finite & ((points >= lo) & (points <= hi)).all(-1)
    safe = torch.where(finite[..., None], points, lo)
    cells = torch.floor((safe - lo) / size).long().clamp(0, grid - 1)
    piece, count = _pieces(cells, confident, grid)
    sizes = torch.bincount(piece[confident], minlength=count + 1)
    small = sizes < min_frac * int(confident.sum())
    small[0] = False
    drop = finite & (~inside | small[piece])
    return _drop(geometry, drop), {
        "min_frac": min_frac,
        "pieces": count,
        "dropped_pieces": int(small[1:].sum()),
        "dropped_pixels": int(drop.sum()),
        "dropped_confident_pixels": int((drop & confident).sum()),
        "confident_pixels": int(confident.sum()),
    }


def filter_points(
    geometry: Geometry,
    cull_radius: float | None = None,
    floater_frac: float | None = None,
) -> tuple[Geometry, dict[str, object]]:
    """``geometry`` after the requested filters (radius cull, then floater drop), and a
    record of what each dropped; with neither, ``geometry`` itself and ``{}``."""
    record: dict[str, object] = {}
    if cull_radius is not None:
        geometry, record["cull_radius"] = radius_cull(geometry, cull_radius)
    if floater_frac is not None:
        geometry, record["drop_floaters"] = drop_floaters(geometry, floater_frac)
    return geometry, record
