# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-chunk inference: an ``N x 1 x N`` grid of overlapping cubic tiles over the scene.

The reference's outdoor tiling (`counts_lattice`, ``grid_counts [N, 1, N]``,
``exact_overlap``): ``N`` tiles along ``x`` and ``z`` sharing a fixed 3 of their 16 cells,
one along ``y`` (down), fitted to the points' bound; the tiles shrink as ``N`` grows until
the vertical span sets their side. Per tile, the chunk-trained
DiTs see the views, patches and points of that tile (`tile_views`) and the single-cube
mesh's surface samples as extra SS points. SS runs per tile on its window of one shared
noise and the decoded occupancy logits merge by max; Geo runs as MultiDiffusion over the
merged token lattice (every step, each token's velocity averaged over the tiles covering
it), decoded once.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from grog3d import config
from grog3d.config import GEO_PER_SS_CELL, PAD_FRAC, SS_WINDOW
from grog3d.inference import sampler
from grog3d.inference.pipeline import (
    autocast,
    conditioning,
    decode_mesh,
    decode_structure,
    geo_tokens,
    Mesh,
    Models,
    point_inputs,
    Result,
    Scene,
)
from grog3d.inference.tile_views import tile_views, ViewCameras
from grog3d.utils.points import Cube
from scipy.spatial import cKDTree
from trellis2_lite.modules.sparse.tensor import SparseTensor


@dataclasses.dataclass(frozen=True)
class Grid:
    """Identical cubic tiles on one lattice: ``counts[k]`` tiles along axis ``k``,
    neighbours ``strides[k]`` SS cells apart."""

    origin: tuple[float, ...]
    tile_side: float
    strides: tuple[int, ...]
    counts: tuple[int, ...]
    device: torch.device = torch.device("cpu")

    @classmethod
    def fit(
        cls, points: torch.Tensor, count: int, overlap: int = config.CHUNK_OVERLAP_CELLS
    ) -> Grid:
        """``count`` tiles along ``x`` and ``z``, neighbours sharing exactly ``overlap``
        cells, and one tile along ``y`` (the camera's vertical), centred on the bound of
        ``points`` padded by `PAD_FRAC` per side. The side is the smallest whose ``count``
        tiles cover the longer horizontal span, so tiles shrink as ``count`` grows, but
        never below the vertical span the single tile must cover; past that the tiles
        overhang the points evenly."""
        counts = (count, 1, count)
        lo, hi = points.amin(0).double(), points.amax(0).double()
        span = ((hi - lo) * (1.0 + 2.0 * PAD_FRAC)).tolist()
        centre = ((lo + hi) * 0.5).tolist()
        stride = SS_WINDOW - overlap
        side = max(
            s * SS_WINDOW / (SS_WINDOW + (c - 1) * stride) for s, c in zip(span, counts)
        )
        strides = tuple(0 if c == 1 else stride for c in counts)
        origin = tuple(
            m - (SS_WINDOW + (c - 1) * st) * side / SS_WINDOW / 2
            for m, c, st in zip(centre, counts, strides)
        )
        return cls(origin, side, strides, counts, points.device)

    @property
    def cell(self) -> float:
        return self.tile_side / SS_WINDOW

    @property
    def cells(self) -> tuple[int, ...]:
        """SS cells per axis of the merged lattice."""
        return tuple(SS_WINDOW + (c - 1) * s for c, s in zip(self.counts, self.strides))

    def ijks(self) -> Iterator[tuple[int, ...]]:
        return itertools.product(*(range(c) for c in self.counts))

    def offset(self, ijk: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(i * s for i, s in zip(ijk, self.strides))

    def _cube(self, lo: list[float], side: float) -> Cube:
        return Cube(
            lo=torch.tensor(lo, device=self.device, dtype=torch.float32),
            side=torch.tensor(side, device=self.device, dtype=torch.float32),
        )

    def tile(self, ijk: tuple[int, ...]) -> Cube:
        lo = [o + k * self.cell for o, k in zip(self.origin, self.offset(ijk))]
        return self._cube(lo, self.tile_side)

    def frame(self) -> Cube:
        """The cube the merged lattice decodes in: its origin, ``max(cells)`` cells a side."""
        return self._cube(list(self.origin), self.cell * max(self.cells))


def surface_samples(mesh: Mesh, count: int, seed: int) -> np.ndarray:
    """``(count, 3)`` points uniform by area over ``mesh``."""
    tri = mesh.vertices[mesh.faces].astype(np.float64)
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    rng = np.random.default_rng(seed)
    face = rng.choice(len(mesh.faces), size=count, p=area / area.sum())
    u, v = rng.random((2, count))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[face]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def mesh_points(
    scene: Scene, mesh: Mesh, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The single-cube mesh as extra SS points ``(points, confidence, rgb)`` in the scene
    frame: surface samples with the colour of their nearest VGGT point and the scene's mean
    VGGT confidence."""
    samples = surface_samples(mesh, config.CHUNK_MESH_SAMPLES, seed)
    if scene.frame is not None:
        samples = samples @ scene.frame.double().cpu().numpy().T
    points = scene.view_points.reshape(-1, 3)
    confidence = scene.confidence.reshape(-1)
    valid = torch.isfinite(points).all(-1) & torch.isfinite(confidence)
    nearest = cKDTree(points[valid].double().cpu().numpy()).query(
        samples, k=1, workers=-1
    )[1]
    rgb = scene.rgb.reshape(-1, 3)[valid.to(scene.rgb.device)]
    mean = float(confidence[valid].float().mean())
    device = points.device
    return (
        torch.from_numpy(samples).float().to(device),
        torch.full((len(samples),), mean, device=device),
        rgb[torch.from_numpy(nearest).to(rgb.device)].float(),
    )


def gated_tiles(
    grid: Grid, points: torch.Tensor, samples: torch.Tensor
) -> list[tuple[int, ...]]:
    """Tiles holding `CHUNK_MIN_POINTS` of the VGGT points and mesh samples together, and
    `CHUNK_MIN_MESH_SAMPLES` mesh samples: where the single cube made no surface, VGGT
    points alone are outliers in a small tile."""
    both = torch.cat([points, samples])
    kept = []
    for ijk in grid.ijks():
        cube = grid.tile(ijk)
        lo, hi = cube.lo.to(both.dtype), cube.lo.to(both.dtype) + grid.tile_side
        count = int(((both >= lo) & (both < hi)).all(-1).sum())
        mesh = int(((samples >= lo) & (samples < hi)).all(-1).sum())
        if count >= config.CHUNK_MIN_POINTS and mesh >= config.CHUNK_MIN_MESH_SAMPLES:
            kept.append(ijk)
    return kept


def select_tile_views(
    scene: Scene, cube: Cube
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """``(views, their DINO patch masks, record)`` of the views that see ``cube``."""
    cameras = ViewCameras(
        scene.geometry.extrinsics, scene.geometry.intrinsics,
        tuple(scene.geometry.depth.shape[-2:]), scene.frame,
    )  # fmt: skip
    patch_tokens = int(scene.cond.shape[2]) - int(config.SS_MODEL["num_prefix_tokens"])
    return tile_views(cube, cameras, scene.view_points, patch_tokens)


def tile_inputs(
    scene: Scene,
    cube: Cube,
    reference_tokens: torch.Tensor,
    resolution: int,
    extra: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """One DiT's inputs for one tile: its views' tokens (camera tokens of VGGT run with
    the tile's reference first), patch masks and in-tile points."""
    views, masks, record = select_tile_views(scene, cube)
    kwargs = {
        **conditioning(scene, views, reference_tokens[int(views[0])]),
        **point_inputs(scene, cube, resolution, views, extra),
        "cond_patch_mask": masks[None],
    }
    return kwargs, record


def sample_structure(
    models: Models, grid: Grid, tiles: list[dict[str, Any]], seed: int
) -> torch.Tensor:
    """Merged occupancy, 4 cells per SS cell of the grid's lattice: each tile
    integrates its window of one shared noise and is decoded alone; a cell takes the max
    logit of the tiles covering it, and cells no tile covers are empty."""
    torch.manual_seed(seed)
    cells = grid.cells
    # CPU noise keeps the reference's RNG stream; drawing on the GPU breaks parity.
    x = torch.randn(1, models.ss.latent_channels, *cells).to(models.device)
    logits = None
    for tile in tiles:
        box = tuple(slice(o, o + SS_WINDOW) for o in tile["offset"])
        own = x[(..., *box)]
        for t, t_prev in sampler.schedule(config.SS_SAMPLER):
            v = sampler.velocity(models.ss, own, t, config.SS_SAMPLER, **tile["ss"])
            own = sampler.step(own, v.to(own.dtype), t, t_prev)
        decoded = decode_structure(models, own)
        scale = decoded.shape[0] // SS_WINDOW
        if logits is None:
            logits = torch.full(
                tuple(c * scale for c in cells), float("-inf"), device=models.device
            )
        fine = tuple(slice(o * scale, (o + SS_WINDOW) * scale) for o in tile["offset"])
        logits[fine] = torch.maximum(logits[fine], decoded)
    assert logits is not None, "no tile to sample"
    return logits > 0


def sample_geometry(
    models: Models, coords: torch.Tensor, tiles: list[dict[str, Any]]
) -> torch.Tensor:
    """Geo MultiDiffusion on the merged token lattice ``coords`` ``(N, 3)``: each step,
    every tile window predicts its tokens' velocity and a token moves by the mean over the
    windows covering it. Returns the final SLat features."""
    size = SS_WINDOW * GEO_PER_SS_CELL
    windows = []
    for tile in tiles:
        origin = torch.tensor(tile["offset"], device=coords.device) * GEO_PER_SS_CELL
        inside = ((coords >= origin) & (coords < origin + size)).all(-1)
        if bool(inside.any()):
            local = (coords[inside] - origin).int()
            batch = torch.cat([torch.zeros_like(local[:, :1]), local], 1)
            windows.append((torch.nonzero(inside).flatten(), batch, tile["geo"]))
    # CPU noise keeps the reference's RNG stream; drawing on the GPU breaks parity.
    x = torch.randn(coords.shape[0], models.geo.latent_channels).to(coords.device)
    for t, t_prev in sampler.schedule(config.GEO_SAMPLER):
        total = torch.zeros_like(x, dtype=torch.float32)
        count = torch.zeros(x.shape[0], 1, device=x.device)
        for index, batch, kwargs in windows:
            x_t = SparseTensor(feats=x[index], coords=batch)
            v = sampler.velocity(models.geo, x_t, t, config.GEO_SAMPLER, **kwargs)
            total[index] += v.feats.float()
            count[index] += 1
        x = sampler.step(x, (total / count).to(x.dtype), t, t_prev)
    return x


@torch.no_grad()
def reconstruct_chunked(
    models: Models, scene: Scene, single: Mesh, count: int, seed: int
) -> Result:
    """The scene on a ``count x 1 x count`` grid of tiles, guided by the ``single``-cube
    mesh."""
    torch.manual_seed(seed)
    grid = Grid.fit(scene.cube_points, count)
    extra = mesh_points(scene, single, seed)
    reference_tokens = models.vggt.reference_tokens(scene.pixels)
    tiles = []
    for ijk in gated_tiles(grid, scene.cube_points, extra[0]):
        cube = grid.tile(ijk)
        ss, record = tile_inputs(scene, cube, reference_tokens, SS_WINDOW, extra)
        geo, _ = tile_inputs(scene, cube, reference_tokens, SS_WINDOW * GEO_PER_SS_CELL)
        tiles.append({"ijk": ijk, "offset": grid.offset(ijk), "ss": ss, "geo": geo,
                      "record": record})  # fmt: skip
    with autocast():
        occupancy = sample_structure(models, grid, tiles, seed)
    coords = geo_tokens(occupancy)
    with autocast():
        feats = sample_geometry(models, coords, tiles)
    tokens = max(grid.cells) * GEO_PER_SS_CELL
    frame = grid.frame()
    vertices, faces = decode_mesh(models, coords, feats, 16 * tokens)
    boxes = [_normalized_box(grid.tile(t["ijk"]), frame) for t in tiles]
    record = {
        "grid": list(grid.counts),
        "tile_side": grid.tile_side,
        "strides": list(grid.strides),
        "cells": list(grid.cells),
        "geo_tokens": int(len(coords)),
        "faces": int(len(faces)),
        "tiles": [{"ijk": list(t["ijk"]), **t["record"]} for t in tiles],
    }
    return Result(vertices, faces, frame, scene.frame, 16 * tokens, record, boxes)


def _normalized_box(tile: Cube, frame: Cube) -> tuple[list[float], list[float]]:
    """``tile`` as ``(lo, hi)`` in ``frame``'s normalised ``[-0.5, 0.5]^3`` coordinates."""
    origin = np.asarray(frame.lo.tolist(), dtype=np.float64)
    side = float(frame.side)
    lo = (np.asarray(tile.lo.tolist()) - origin) / side - 0.5
    return lo.tolist(), (lo + float(tile.side) / side).tolist()
