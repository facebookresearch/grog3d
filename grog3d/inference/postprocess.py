# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions adapted from O-Voxel's postprocess.py (TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).

"""GenRecon-style mesh repair of a decoded mesh in its normalised ``[-0.5, 0.5]^3`` cube.

Single cube: two hole fills, a narrow-band dual-contouring remesh at the output voxel size,
then cleanup (simplify, non-manifold repair, small components, orientation). Chunked: the
same repair per tile cube with no scene-wide step, each tile keeping the faces nearest its
centre, so whatever the repair does at a tile's cut boundary falls in its neighbour's share.
"""

from __future__ import annotations

import cumesh
import torch
import trimesh

INITIAL_HOLE_PERIMETER = 3e-2
GLOBAL_HOLE_PERIMETER = 1.0
REMESH_BAND = 1.0
REMESH_PROJECT = 0.9
# Largest narrow-band remesh grid; 2048 works on a 30M-face band mesh.
MAX_REMESH_RESOLUTION = 2048


def remesh_resolution(resolution: int) -> int:
    """The smallest resolution >= ``resolution`` that CuMesh's narrow-band remesh can
    coarsen: halved until <= 32, every intermediate value must be even."""
    step = 1
    while -(-resolution // step) > 32:
        step *= 2
    return -(-resolution // step) * step


def _mesh(vertices: torch.Tensor, faces: torch.Tensor) -> cumesh.CuMesh:
    mesh = cumesh.CuMesh()
    mesh.init(
        vertices.to("cuda", torch.float32).contiguous(),
        faces.to("cuda", torch.int32).contiguous(),
    )
    return mesh


def _fill_and_remesh(
    mesh: cumesh.CuMesh,
    lo: list[float],
    hi: list[float],
    resolution: int,
    perimeter_scale: float = 1.0,
) -> cumesh.CuMesh:
    """Both hole fills, then the narrow-band remesh of the box ``[lo, hi]`` at
    ``resolution`` voxels across its largest side."""
    mesh.fill_holes(max_hole_perimeter=INITIAL_HOLE_PERIMETER * perimeter_scale)
    mesh.fill_holes(max_hole_perimeter=GLOBAL_HOLE_PERIMETER * perimeter_scale)
    vertices, faces = mesh.read()
    scale = max(float(hi[i]) - float(lo[i]) for i in range(3))
    center = [(float(lo[i]) + float(hi[i])) / 2.0 for i in range(3)]
    vertices, faces = cumesh.remeshing.remesh_narrow_band_dc(
        vertices,
        faces,
        center=torch.tensor(center, dtype=torch.float32, device=vertices.device),
        scale=(resolution + 3 * REMESH_BAND) / resolution * scale,
        resolution=remesh_resolution(resolution),
        band=REMESH_BAND,
        project_back=REMESH_PROJECT,
        verbose=False,
        bvh=cumesh.cuBVH(vertices, faces),
    )
    mesh.init(vertices, faces)
    return mesh


def _cleanup(
    mesh: cumesh.CuMesh, target_faces: int, perimeter_scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """GenRecon's topology cleanup after the remesh."""
    hole = INITIAL_HOLE_PERIMETER * perimeter_scale
    for target in (target_faces * 3, target_faces):
        mesh.fill_holes(max_hole_perimeter=hole)
        mesh.simplify(target, verbose=False)
        mesh.remove_duplicate_faces()
        mesh.repair_non_manifold_edges()
        mesh.remove_small_connected_components(1e-5)
    mesh.fill_holes(max_hole_perimeter=hole)
    mesh.unify_face_orientations()
    return mesh.read()


def repair(
    vertices: torch.Tensor, faces: torch.Tensor, resolution: int, target_faces: int
) -> trimesh.Trimesh:
    """The whole-cube repair at ``resolution`` (capped at `MAX_REMESH_RESOLUTION`)."""
    resolution = min(resolution, MAX_REMESH_RESOLUTION)
    mesh = _fill_and_remesh(_mesh(vertices, faces), [-0.5] * 3, [0.5] * 3, resolution)
    v, f = _cleanup(mesh, target_faces)
    return trimesh.Trimesh(v.cpu().numpy(), f.cpu().numpy(), process=False)


def _tile_resolution(resolution: int, lo: list[float], hi: list[float]) -> int:
    """The remesh grid of a tile box at the whole cube's voxel size."""
    scale = max(hi[i] - lo[i] for i in range(3))
    return min(max(round(resolution * scale), 32), MAX_REMESH_RESOLUTION)


def repair_tiles(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    resolution: int,
    tile_faces: int,
    boxes: list[tuple[list[float], list[float]]],
) -> trimesh.Trimesh:
    """The repair per tile box ``(lo, hi)`` (normalised frame) at the cube's voxel size,
    hole perimeters scaled to the tile, each tile keeping the faces nearest its centre."""
    vertices, faces = _mesh(vertices, faces).read()
    centroids = vertices[faces.long()].mean(dim=1)
    centres = torch.tensor(
        [[(a + b) / 2 for a, b in zip(lo, hi)] for lo, hi in boxes],
        device=vertices.device,
    )
    parts = []
    for k, (lo, hi) in enumerate(boxes):
        lo_t, hi_t = (torch.tensor(c, device=vertices.device) for c in (lo, hi))
        inside = ((centroids >= lo_t) & (centroids <= hi_t)).all(dim=1)
        if not bool(inside.any()):
            continue
        used, local = torch.unique(faces[inside].long(), return_inverse=True)
        scale = max(hi[i] - lo[i] for i in range(3))
        tile = _fill_and_remesh(
            _mesh(vertices[used], local),
            lo,
            hi,
            _tile_resolution(resolution, lo, hi),
            scale,
        )
        v, f = _cleanup(tile, tile_faces, scale)
        if len(f) == 0:
            continue
        owner = torch.cdist(v[f.long()].mean(dim=1)[None], centres.to(v)[None])[0]
        own = f[owner.argmin(dim=1) == k]
        parts.append(trimesh.Trimesh(v.cpu().numpy(), own.cpu().numpy(), process=False))
    merged = trimesh.util.concatenate(parts)
    merged.remove_unreferenced_vertices()
    return merged
