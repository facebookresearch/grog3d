# Adapted from trellis2-cuda (https://github.com/suvadityamuk/trellis2-cuda,
# hub/trellis2-kernels/torch-ext/trellis2_kernels/__init__.py at f667a9a),
# Copyright 2026 Suvaditya Mukherjee, Apache License 2.0 (see third_party/trellis2_cuda/LICENSE).
# Modified by Meta Platforms, Inc. and affiliates: binds through a pybind11 module
# instead of the Kernel Hub op registry, exposes only mesh_udf, and adds uv_pack_groups
# (the port's src/uv_atlas.cpp).

"""GPU point-to-mesh query and grouped UV atlas from the TRELLIS.2 CUDA port
(https://github.com/suvadityamuk/trellis2-cuda, Apache-2.0; see ../LICENSE and ../NOTICE)."""

from typing import Tuple

import torch

from . import _C


def mesh_udf(
    vertices: torch.Tensor, faces: torch.Tensor, points: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unsigned distance from each point to a triangle mesh, via a GPU linear BVH built on the fly.

    Args:
        vertices: float32 [V, 3] CUDA tensor.
        faces: int32 or int64 [F, 3] CUDA tensor of vertex indices.
        points: float32 [M, 3] CUDA tensor of query points.

    Returns:
        (distance float32 [M], face_id int64 [M], barycentric float32 [M, 3]) of the closest point on the mesh.
        Ties between equally close faces resolve to the lowest face index.
    """
    d, f, b = _C.mesh_udf(vertices, faces, points)
    return d, f, b


def uv_pack_groups(
    chart_vertices: torch.Tensor,
    chart_faces: torch.Tensor,
    vertex_offsets: torch.Tensor,
    face_offsets: torch.Tensor,
    groups: int = 64,
    threads: int = 0,
    max_faces: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """UV-unwrap CuMesh charts with xatlas, many independent atlases in parallel.

    Charts above ``max_faces`` faces are cut by recursive centroid-median splits, the pieces
    are dealt by area into ``groups`` groups, each group gets its own xatlas Atlas on its own
    thread (with one shared texel scale), and the group atlases are shelf-packed into one.

    Args:
        chart_vertices: float32 [V, 3] CPU tensor, the chart vertices concatenated (CuMesh's
            ``vertices[chart_vmap]`` from ``read_atlas_charts``).
        chart_faces: int [F, 3] CPU tensor indexing ``chart_vertices`` rows.
        vertex_offsets, face_offsets: int [num_charts + 1] CPU tensors, each chart's range.
        groups: number of parallel atlases.
        threads: worker threads (0: the CPUs available, respecting a cgroup quota).
        max_faces: split charts above this many faces (0: never split).

    Returns:
        (vmap int32 [V'] into ``chart_vertices`` rows, faces int32 [F', 3], uvs float32
        [V', 2] in [0, 1], info int32 [5]: pieces, groups, atlas width, height, xatlas charts).
    """
    vmap, faces, uvs, info = _C.uv_pack_groups(
        chart_vertices, chart_faces, vertex_offsets, face_offsets, groups, threads, max_faces
    )
    return vmap, faces, uvs, info


__all__ = ["mesh_udf", "uv_pack_groups"]
