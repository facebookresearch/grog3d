# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Gravity alignment: a Manhattan frame of the VGGT points, vertical from the cameras.

GenRecon's Manhattan "mean-up" estimator: the two dominant normal clusters give the
Manhattan axes, and the axis closest to the mean "up" of all input cameras is vertical.
Normals come from the points' own pixel grid (a cross product of neighbouring pixels).

The frame is returned as a rotation ``G`` whose rows are its ``x``, ``down``, ``z`` axes
in the input frame (``p_frame = G @ p``): ``+y`` stays down, the camera convention the
checkpoints were trained in, and of the two horizontal Manhattan axes ``x`` is the one
nearest ``x_hint`` (camera 0's own ``x``), so camera 0 keeps facing roughly ``+z``.
"""

from __future__ import annotations

import torch
from grog3d.models.encoders import Geometry
from grog3d.utils.points import observations

# A normal votes for a candidate axis within 10 degrees of it, either sign.
COS_10_DEG = 0.9848
VOTE_CANDIDATES = 2000
VOTE_CHUNK = 256


def _unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / vector.norm().clamp_min(1e-12)


def grid_normals(points: torch.Tensor, stride: int = 2) -> torch.Tensor:
    """``(N, 3)`` unit normals of ``(V, H, W, 3)`` NaN-masked grid points, from the
    cross product of the ``±stride`` pixel differences; a pixel with a non-finite
    neighbour has none."""
    s = stride
    dx = points[:, s:-s, 2 * s :] - points[:, s:-s, : -2 * s]
    dy = points[:, 2 * s :, s:-s] - points[:, : -2 * s, s:-s]
    normals = torch.linalg.cross(dx, dy).reshape(-1, 3)
    length = normals.norm(dim=-1)
    keep = torch.isfinite(normals).all(dim=-1) & (length > 0)
    return normals[keep] / length[keep, None]


def dominant_axis(
    normals: torch.Tensor,
    generator: torch.Generator,
    perpendicular_to: torch.Tensor | None = None,
) -> torch.Tensor:
    """The strongest antipodally symmetric normal cluster (``scrream_align.
    _dominant_axis``), optionally among directions perpendicular to an axis found."""
    candidates = normals
    if perpendicular_to is not None:
        projected = (
            candidates
            - (candidates @ perpendicular_to)[:, None] * (perpendicular_to[None])
        )
        length = projected.norm(dim=-1)
        candidates = projected[length > 1e-6] / length[length > 1e-6, None]
        if not len(candidates):
            raise ValueError("no normal is off the first Manhattan axis")
    pick = torch.randperm(len(candidates), generator=generator)[:VOTE_CANDIDATES]
    sample = candidates[pick.to(candidates.device)]
    votes = torch.cat(
        [
            ((sample[i : i + VOTE_CHUNK] @ normals.T).abs() > COS_10_DEG).sum(dim=1)
            for i in range(0, len(sample), VOTE_CHUNK)
        ]
    )
    axis = sample[int(votes.argmax())]
    member = (normals @ axis).abs() > COS_10_DEG
    if int(member.sum()) >= 3:
        cluster = normals[member]
        axis = _unit((cluster * torch.sign(cluster @ axis)[:, None]).sum(dim=0))
    return axis


def gravity_frame(down: torch.Tensor, x_hint: torch.Tensor) -> torch.Tensor:
    """Rows ``[x, down, z]``: ``x`` is ``x_hint`` levelled onto the plane normal to
    ``down`` (``z`` if ``x_hint`` is vertical), ``z = x × down``."""
    down = _unit(down.double())
    x_hint = x_hint.to(down)
    if abs(float(x_hint @ down)) > 0.99:
        x_hint = torch.tensor([0.0, 0.0, 1.0], dtype=down.dtype, device=down.device)
    x = _unit(x_hint - (x_hint @ down) * down)
    return torch.stack([x, down, torch.linalg.cross(x, down)])


def manhattan_scene_frame(
    points: torch.Tensor,
    camera_up: torch.Tensor,
    *,
    x_hint: torch.Tensor | None = None,
    max_normals: int = 100_000,
    seed: int = 0,
) -> tuple[torch.Tensor, dict[str, float | list[int]]]:
    """``(G, info)`` for ``(V, H, W, 3)`` input points: ``G`` float64 rows ``[x, down,
    z]`` in the points' frame. ``camera_up`` (the summed up of the input cameras) only
    picks which Manhattan axis is vertical and its sign; ``x_hint`` (default camera 0's
    ``x``, ``(1, 0, 0)``) picks which horizontal axis is ``x`` and its sign."""
    generator = torch.Generator().manual_seed(seed)
    normals = grid_normals(points.float())
    if len(normals) < 3:
        raise ValueError(f"{len(normals)} grid normals: too few for a Manhattan frame")
    if len(normals) > max_normals:
        pick = torch.randperm(len(normals), generator=generator)[:max_normals]
        normals = normals[pick.to(normals.device)]
    a1 = dominant_axis(normals, generator)
    a2 = dominant_axis(normals, generator, perpendicular_to=a1)
    a2 = _unit(a2 - (a2 @ a1) * a1)
    axes = torch.stack([a1, a2, torch.linalg.cross(a1, a2)]).double()
    hint = _unit(camera_up.to(axes))
    dots = axes @ hint
    vertical = int(dots.abs().argmax())
    down = -axes[vertical] * torch.sign(dots[vertical])
    if x_hint is None:
        x_hint = torch.tensor([1.0, 0.0, 0.0], dtype=axes.dtype, device=axes.device)
    horizontal = axes[[i for i in range(3) if i != vertical]]
    reach = horizontal @ x_hint.to(axes)
    best = int(reach.abs().argmax())
    frame = gravity_frame(down, horizontal[best] * torch.sign(reach[best]))
    info: dict[str, float | list[int]] = {
        "up_hint_dot": float(dots[vertical].abs()),
        "axis_support": [
            int(((normals.double() @ axis).abs() > COS_10_DEG).sum()) for axis in axes
        ],
        "normals": int(len(normals)),
    }
    return frame, info


def estimate_gravity_frame(
    geometry: Geometry,
) -> tuple[torch.Tensor, dict[str, float | list[int]]]:
    """``(F, info)``: the scene frame ``F`` (float32 rows ``[x, down, z]`` in camera 0's
    frame, ``p_scene = F @ p``) of the confident VGGT points, with the summed up of every
    camera as the vertical hint and camera 0's ``x`` as the heading."""
    rotation = geometry.extrinsics[:, :3, :3].double()
    down = (rotation[:, 1, :] @ rotation[0].T).mean(0)
    points, _ = observations(geometry)
    frame, info = manhattan_scene_frame(points.cpu(), -down.cpu())
    return frame.to(geometry.extrinsics), info
