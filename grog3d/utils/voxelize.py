# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A mesh -> the packed O-Voxel the shape encoder reads, on the GPU (texture stage only).

The training-target recipe (`multiview_targets.build_fused_target`): fit the prep cube
(the mesh's bound, padded 2% per side), weld, bisect triangles longer than 3 voxels, run
the bounded CUDA grid-crossing kernel (`grog3d.utils.grid_crossings`), keep the edge flags
whose four supporting cells exist, and quantise in-voxel offsets to uint8 as the corpus
stored them. Meshes whose subdivision passes the face cap are built in chunks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from grog3d.utils import grid_crossings

AABB: list[list[float]] = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]
RESOLUTION = 512
PAD_FRAC = 0.02
WELD_TOLERANCE = 1e-5
CHUNK_FACES = 500_000
MAX_SUBDIVIDED_FACES = 300_000_000
# The four cells around each axis' dual edge, beyond the cell itself.
_QUAD_SPAN = {
    0: ((0, 1, 0), (0, 0, 1)),
    1: ((1, 0, 0), (0, 0, 1)),
    2: ((1, 0, 0), (0, 1, 0)),
}


class UnbuildableMeshError(RuntimeError):
    """A mesh the bounded crossing kernel cannot voxelise within the subdivision limits."""


class SubdivisionFaceCapError(UnbuildableMeshError):
    """Subdivision ran past its face cap; fewer input faces at a time can still build."""


@dataclass(frozen=True)
class OVoxel:
    """Packed O-Voxels in a cube ``[origin, origin + side)^3`` of the mesh's frame."""

    coords: torch.Tensor  # (N, 3) int32 cells of the 512^3 lattice
    local_u8: torch.Tensor  # (N, 3) in-voxel dual-vertex offsets, uint8
    inter_u8: torch.Tensor  # (N, 1) the three edge flags as a bitfield
    origin: torch.Tensor  # (3,)
    side: torch.Tensor  # ()

    def encoder_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(coords, dual vertices in [0, 1], edge flags)`` as the encoder reads them."""
        flags = self.inter_u8
        intersected = torch.cat([flags % 2, flags // 2 % 2, flags // 4 % 2], -1).bool()
        return self.coords, (self.local_u8 / 255.0).float(), intersected


def _linear(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    values = coords.long()
    return (values[:, 0] * resolution + values[:, 1]) * resolution + values[:, 2]


def _occupied(
    sorted_keys: torch.Tensor, probe: torch.Tensor, resolution: int
) -> torch.Tensor:
    in_range = ((probe >= 0) & (probe < resolution)).all(dim=1)
    keys = _linear(probe, resolution)
    positions = torch.searchsorted(sorted_keys, keys).clamp(max=sorted_keys.numel() - 1)
    return in_range & (sorted_keys[positions] == keys)


def quad_feasible(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    """The three edge flags whose four supporting cells exist."""
    count = int(coords.shape[0])
    if count == 0:
        return torch.zeros((0, 3), dtype=torch.bool, device=coords.device)
    sorted_keys, _ = torch.sort(_linear(coords, resolution))
    base = coords.long()
    output = torch.zeros((count, 3), dtype=torch.bool, device=coords.device)
    for axis, (span_a, span_b) in _QUAD_SPAN.items():
        feasible = torch.ones(count, dtype=torch.bool, device=coords.device)
        for offset in (span_a, span_b, tuple(np.add(span_a, span_b))):
            shift = torch.as_tensor(offset, dtype=torch.long, device=coords.device)
            feasible &= _occupied(sorted_keys, base + shift, resolution)
        output[:, axis] = feasible
    return output


def weld_mesh(
    vertices: torch.Tensor, faces: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU vertex weld followed by duplicate and degenerate triangle removal."""
    quantized = torch.round(vertices / tolerance).to(torch.int64)
    unique_keys, inverse = torch.unique(quantized, dim=0, return_inverse=True)
    count = torch.bincount(inverse, minlength=unique_keys.shape[0]).to(vertices.dtype)
    welded = torch.zeros(
        (unique_keys.shape[0], 3), dtype=vertices.dtype, device=vertices.device
    )
    welded.index_add_(0, inverse, vertices)
    welded /= count[:, None]
    remapped = inverse[faces.long()]
    nondegenerate = (
        (remapped[:, 0] != remapped[:, 1])
        & (remapped[:, 1] != remapped[:, 2])
        & (remapped[:, 2] != remapped[:, 0])
    )
    remapped = remapped[nondegenerate]
    if remapped.shape[0] == 0:
        raise ValueError("welding removed every triangle")
    canonical = torch.sort(remapped, dim=1).values
    _, unique_faces = torch.unique(canonical, dim=0, return_inverse=True)
    first = torch.full(
        (int(unique_faces.max()) + 1,),
        remapped.shape[0],
        dtype=torch.int64,
        device=vertices.device,
    )
    rows = torch.arange(remapped.shape[0], device=vertices.device)
    first.scatter_reduce_(0, unique_faces, rows, reduce="amin", include_self=True)
    return welded, remapped[first]


def _bisect_long_faces(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    triangles: torch.Tensor,
    split: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bisect the selected triangles across their longest edge."""
    kept, selected = faces[~split], faces[split]
    chosen = triangles[split]
    lengths = torch.stack(
        [
            ((chosen[:, 1] - chosen[:, 0]) ** 2).sum(dim=1),
            ((chosen[:, 2] - chosen[:, 1]) ** 2).sum(dim=1),
            ((chosen[:, 0] - chosen[:, 2]) ** 2).sum(dim=1),
        ],
        dim=1,
    )
    pairs = torch.tensor([[0, 1], [1, 2], [2, 0]], device=vertices.device)[
        lengths.argmax(dim=1)
    ]
    rows = torch.arange(selected.shape[0], device=vertices.device)
    edge_a, edge_b = selected[rows, pairs[:, 0]], selected[rows, pairs[:, 1]]
    other = selected[rows, 3 - pairs[:, 0] - pairs[:, 1]]
    midpoint = (vertices[edge_a] + vertices[edge_b]) * 0.5
    midpoint_index = torch.arange(
        vertices.shape[0], vertices.shape[0] + midpoint.shape[0], device=vertices.device
    )
    child_a = torch.stack([edge_a, midpoint_index, other], dim=1)
    child_b = torch.stack([midpoint_index, edge_b, other], dim=1)
    return torch.cat([vertices, midpoint]), torch.cat([kept, child_a, child_b])


def subdivide_for_grid_crossings(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    resolution: int,
    max_axis_span_voxels: int = 3,
    max_iterations: int = 16,
    max_faces: int = 20_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bisect long triangles until the bounded CUDA crossing kernel is lossless."""
    output_vertices, output_faces = vertices, faces.long()
    for iterations in range(max_iterations + 1):
        triangles = output_vertices[output_faces]
        span = (triangles.amax(dim=1) - triangles.amin(dim=1)) * resolution
        split = span.amax(dim=1) > max_axis_span_voxels
        if not bool(split.any()):
            return output_vertices, output_faces
        if iterations == max_iterations:
            break
        output_vertices, output_faces = _bisect_long_faces(
            output_vertices, output_faces, triangles, split
        )
        if output_faces.shape[0] > max_faces:
            raise SubdivisionFaceCapError(f"subdivision exceeded {max_faces:,} faces")
    raise UnbuildableMeshError(
        f"triangles still exceed {max_axis_span_voxels} voxels after {max_iterations} passes"
    )


def _crossings_occupancy(
    vertices: torch.Tensor, faces: torch.Tensor, resolution: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``crossings_to_occupancy`` rows for a tessellated unit-cube mesh, in-grid only."""
    crossings = grid_crossings.mesh_to_grid_crossings(
        vertices, faces, aabb=AABB, grid_size=resolution
    )
    if crossings["num_overflow"]:
        raise RuntimeError(
            f"crossing kernel truncated {crossings['num_overflow']} triangles"
        )
    cells = crossings["cells"]
    written = cells[:, 0] >= 0
    in_range = ((cells[:, 1:] >= 0) & (cells[:, 1:] < resolution)).all(dim=1)
    keep = ~written | in_range
    for key in ("cells", "flag_axis", "points"):
        crossings[key] = crossings[key][keep]
    return grid_crossings.crossings_to_occupancy(crossings)


def _merge_cell_partials(
    parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    resolution: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One ``crossings_to_occupancy`` row per cell from several chunks' rows: counts add,
    mean points combine count-weighted, edge flags OR."""
    coords = torch.cat([part[0] for part in parts]).to(torch.int64)
    count = torch.cat([part[3] for part in parts]).to(torch.int64)
    weighted = torch.cat([part[2] * part[3][:, None].to(part[2]) for part in parts])
    flags = torch.cat([part[1] for part in parts])
    stride = resolution**3
    key = (
        coords[:, 0] * stride
        + (coords[:, 1] * resolution + coords[:, 2]) * resolution
        + coords[:, 3]
    )
    unique, inverse = torch.unique(key, return_inverse=True)
    rows = unique.shape[0]
    if rows == 0:
        return parts[0]
    within = unique % stride
    merged = torch.stack(
        [
            unique // stride,
            within // resolution**2,
            (within // resolution) % resolution,
            within % resolution,
        ],
        dim=1,
    ).to(torch.int32)
    total = torch.zeros(rows, dtype=torch.int64, device=key.device).index_add_(
        0, inverse, count
    )
    order = torch.argsort(inverse, stable=True)
    lengths = torch.bincount(inverse, minlength=rows)
    sums = torch.segment_reduce(weighted[order], "sum", lengths=lengths, unsafe=True)
    hits = torch.zeros(rows, 3, dtype=torch.int32, device=key.device).index_add_(
        0, inverse, flags.to(torch.int32)
    )
    return merged, hits > 0, sums / total[:, None].to(sums), total.to(torch.int32)


def _cell_rows(
    vertices: torch.Tensor, faces: torch.Tensor, resolution: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-cell crossing rows of the subdivided mesh; in chunks of input faces when the
    whole subdivision would pass its face cap."""
    try:
        split = subdivide_for_grid_crossings(vertices, faces, resolution)
    except SubdivisionFaceCapError:
        split = None
    if split is not None:
        return _crossings_occupancy(*split, resolution)
    pending = [
        faces[i : i + CHUNK_FACES] for i in range(0, faces.shape[0], CHUNK_FACES)
    ][::-1]
    parts, total = [], 0
    while pending:
        chunk = pending.pop()
        try:
            split_vertices, split_faces = subdivide_for_grid_crossings(
                vertices, chunk, resolution
            )
        except SubdivisionFaceCapError:
            if chunk.shape[0] == 1:
                raise
            half = chunk.shape[0] // 2
            pending += [chunk[half:], chunk[:half]]
            continue
        total += int(split_faces.shape[0])
        if total > MAX_SUBDIVIDED_FACES:
            raise UnbuildableMeshError(
                f"chunked subdivision exceeded {MAX_SUBDIVIDED_FACES:,} faces"
            )
        parts.append(_crossings_occupancy(split_vertices, split_faces, resolution))
    return _merge_cell_partials(parts, resolution)


def cull_faces_outside_unit_cube(
    vertices: torch.Tensor, faces: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mesh without faces wholly beyond one side of ``[-0.5, 0.5]^3`` (conservative: the
    voxeliser drops what still lands out of range), unused vertices dropped."""
    corners = vertices[faces]
    outside = ((corners < -0.5).all(dim=1) | (corners > 0.5).all(dim=1)).any(dim=1)
    kept = faces[~outside]
    if not kept.shape[0]:
        raise ValueError("no geometry inside the cube")
    used, remapped = torch.unique(kept, return_inverse=True)
    return vertices[used], remapped.reshape(kept.shape)


def mesh_to_ovoxel(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    cube: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> OVoxel:
    """``(V, 3)`` vertices and ``(F, 3)`` faces (any frame) -> the O-Voxel of the mesh at
    `RESOLUTION`, in its prep cube (bound padded `PAD_FRAC` per side) or in ``cube``
    ``(origin, side)``, clipped to it."""
    vertices, faces = vertices.float(), faces.long()
    if cube is None:
        lo, hi = vertices.amin(dim=0), vertices.amax(dim=0)
        side = (hi - lo).amax() * (1.0 + 2.0 * PAD_FRAC)
        origin = (lo + hi) * 0.5 - side * 0.5
        normalized = (vertices - origin) / side - 0.5
    else:
        origin, side = cube[0].to(vertices), cube[1].to(vertices).reshape(())
        normalized, faces = cull_faces_outside_unit_cube(
            (vertices - origin) / side - 0.5, faces
        )
    welded, welded_faces = weld_mesh(normalized, faces, WELD_TOLERANCE)
    batched, intersected, mean_point, _count = _cell_rows(
        welded, welded_faces, RESOLUTION
    )
    coords = batched[:, 1:]
    intersected = intersected & quad_feasible(coords, RESOLUTION)
    local = mean_point * RESOLUTION - coords
    local_u8 = (torch.clamp(local, 0, 1) * 255).to(torch.uint8)
    inter_u8 = (
        intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]
    ).to(torch.uint8)
    return OVoxel(coords.to(torch.int32), local_u8, inter_u8, origin, side)
