# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Which views, patches and reference camera condition one chunk (tile) cube.

The chunk-trained DiTs saw, per cube, only the DINO patches the cube projects to in each
kept view (prefix tokens always kept), the VGGT points inside the cube, and only the extra
views with enough patches and points in it; the reference view, whose camera VGGT ran
first, had the cube centre in its image. Each tile is conditioned the same way here.
"""

from __future__ import annotations

import dataclasses
import math

import torch
from grog3d.config import (
    CHUNK_MIN_VIEW_PATCHES,
    CHUNK_MIN_VIEW_POINTS,
    FAR_QUANTILE,
    IMAGE_HEIGHT,
    NEAR_M,
    PATCH_SIZE,
)
from grog3d.utils.points import Cube


@dataclasses.dataclass(frozen=True)
class ViewCameras:
    """VGGT-Omega's cameras of the K views and the gravity frame the cubes live in."""

    extrinsics: torch.Tensor  # (V, 3, 4) world -> camera, OpenCV
    intrinsics: torch.Tensor  # (V, 3, 3) pixels of the (H, W) VGGT grid
    image_size: tuple[int, int]
    frame: torch.Tensor | None = None


def camera_to_frame(cameras: ViewCameras) -> torch.Tensor:
    """``(V, 4, 3)`` row affines from each camera into the (gravity-rotated) camera-0
    frame the cubes and points live in."""
    extrinsics = cameras.extrinsics.double()
    rotation, translation = extrinsics[:, :3, :3], extrinsics[:, :3, 3]
    to_frame = rotation[0] @ rotation.transpose(1, 2)
    shift = translation[0] - (to_frame @ translation[..., None])[..., 0]
    affine = torch.cat([to_frame.transpose(1, 2), shift[:, None]], dim=1)
    if cameras.frame is None:
        return affine
    return affine @ cameras.frame.to(affine).T


def calibration(cameras: ViewCameras) -> list[tuple[float, float]]:
    """Per view ``(fov_y, aspect)`` (centred principal point, as VGGT-Omega predicts)."""
    height, width = cameras.image_size
    out = []
    for k in cameras.intrinsics.double():
        half_y, half_x = height / (2.0 * float(k[1, 1])), width / (2.0 * float(k[0, 0]))
        out.append((2.0 * math.atan(half_y), half_x / half_y))
    return out


def box_patch_mask(
    cube: Cube, fov_y: float, aspect: float, affine: torch.Tensor, width: int
) -> torch.Tensor:
    """``(512/16, W/16)`` DINO patches with a pixel ray (camera at the origin, ``+z``
    forward, ``+y`` down, mapped by the row ``affine`` into the cube's frame) that meets
    the cube."""
    device = cube.lo.device
    half_y = math.tan(fov_y / 2.0)
    half_x = aspect * half_y
    xs = ((torch.arange(width, device=device) + 0.5) * (2.0 / width) - 1.0) * half_x
    ys = (torch.arange(IMAGE_HEIGHT, device=device) + 0.5) * (2.0 / IMAGE_HEIGHT) - 1.0
    gy, gx = torch.meshgrid((ys * half_y).double(), xs.double(), indexing="ij")
    directions = torch.stack([gx, gy, torch.ones_like(gx)], dim=-1)
    affine = affine.to(device=device, dtype=torch.float64)
    directions = directions @ affine[:3]
    lo = cube.lo.double() - affine[3]
    hi = cube.lo.double() + cube.side.double() - affine[3]
    safe = torch.where(directions.abs() < 1e-12, 1e-12, directions)
    t0, t1 = lo / safe, hi / safe
    t_near = torch.minimum(t0, t1).amax(dim=-1)
    t_far = torch.maximum(t0, t1).amin(dim=-1)
    hit = t_far >= torch.clamp(t_near, min=0.0)
    pooled = torch.nn.functional.max_pool2d(
        hit[None, None].float(), kernel_size=PATCH_SIZE, stride=PATCH_SIZE
    )
    return pooled[0, 0] > 0


def patch_masks(cube: Cube, cameras: ViewCameras, patch_tokens: int) -> torch.Tensor:
    """``(V, 32, W/16)`` per-view DINO patches whose rays meet ``cube``; ``patch_tokens``
    is each view's patch count (32 rows on the 512-tall aspect-kept grid)."""
    rows = IMAGE_HEIGHT // PATCH_SIZE
    width = patch_tokens // rows * PATCH_SIZE
    return torch.stack(
        [
            box_patch_mask(cube, fov, aspect, affine, width)
            for (fov, aspect), affine in zip(
                calibration(cameras), camera_to_frame(cameras)
            )
        ]
    )


def view_coverage(
    cube: Cube, cameras: ViewCameras, view_points: torch.Tensor
) -> list[tuple[bool, float]]:
    """Per view: is the cube centre in front of it and inside its image, and the share of
    an ``8^3`` lattice of the cube inside its frustum (`NEAR_M` to the `FAR_QUANTILE` of
    its own point depths)."""
    lo, side = cube.lo.double(), cube.side.double()
    axis = (torch.arange(8, dtype=torch.float64, device=lo.device) + 0.5) / 8
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    samples = torch.cat([(lo + side / 2)[None], lo + grid.reshape(-1, 3) * side])
    out = []
    for (fov, aspect), affine, points in zip(
        calibration(cameras), camera_to_frame(cameras), view_points
    ):
        inverse = torch.linalg.inv(affine[:3])
        x, y, z = ((samples.to(affine) - affine[3]) @ inverse).unbind(-1)
        depth = ((points.reshape(-1, 3).to(affine) - affine[3]) @ inverse)[:, 2]
        depth = depth[torch.isfinite(depth) & (depth > NEAR_M)]
        far = float(torch.quantile(depth, FAR_QUANTILE)) if len(depth) else math.inf
        half_y = math.tan(fov / 2.0)
        inside = (
            (z > NEAR_M) & (x.abs() <= aspect * half_y * z) & (y.abs() <= half_y * z)
        )
        out.append(
            (bool(inside[0]), float((inside[1:] & (z[1:] <= far)).double().mean()))
        )
    return out


def tile_views(
    cube: Cube, cameras: ViewCameras, view_points: torch.Tensor, patch_tokens: int
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """``(views, masks, record)``: the views that condition ``cube``, reference first,
    and their patch masks. The reference has the cube centre in its image, then the
    largest frustum share, the most patches, the lowest index; an extra view needs
    `CHUNK_MIN_VIEW_PATCHES` patches and `CHUNK_MIN_VIEW_POINTS` points in the cube."""
    masks = patch_masks(cube, cameras, patch_tokens)
    patches = [int(n) for n in masks.flatten(1).sum(1).tolist()]
    coverage = view_coverage(cube, cameras, view_points)
    reference = max(
        range(len(coverage)),
        key=lambda v: (coverage[v][0], coverage[v][1], patches[v], -v),
    )
    points = [int(cube.contains(p.reshape(-1, 3)).sum()) for p in view_points]
    keep = [
        v
        for v in range(len(patches))
        if v == reference
        or (patches[v] >= CHUNK_MIN_VIEW_PATCHES and points[v] >= CHUNK_MIN_VIEW_POINTS)
    ]
    keep = [reference, *(v for v in keep if v != reference)]
    views = torch.tensor(keep, dtype=torch.long)
    record = {"reference": reference, "views": keep, "view_patches": patches,
              "view_points": points}  # fmt: skip
    return views, masks[views.to(masks.device)], record
