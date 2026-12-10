# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Flexible-dual-grid mesh extraction (inference path), in pure torch."""

import numpy as np
import torch

_NOT_FOUND = 0xFFFFFFFF

_EDGE_NEIGHBOR_VOXEL_OFFSET = [
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],  # x-axis
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],  # y-axis
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],  # z-axis
]
_QUAD_SPLIT_1 = [0, 1, 2, 0, 2, 3]
_QUAD_SPLIT_2 = [0, 1, 3, 3, 1, 2]


class Mesh:
    """Triangle mesh: float32 `vertices (V, 3)` and int32 `faces (F, 3)`."""

    def __init__(self, vertices: torch.Tensor, faces: torch.Tensor) -> None:
        self.vertices = vertices.float()
        self.faces = faces.int()


def _lookup_voxels(
    coords: torch.Tensor, query: torch.Tensor, grid_size: list[int]
) -> torch.Tensor:
    """Index of each `query` voxel in `coords`, or `0xFFFFFFFF` if absent.

    Exact replacement for o_voxel's CUDA hashmap insert + lookup: keys are int64 flat
    indices `(x * H + y) * D + z`, and queries outside `[0, grid_size)` are not found
    (as in `hashmap_lookup_3d_cuda`). `coords` must be unique, as the decoder makes them.
    """
    W, H, D = grid_size
    missing = torch.full(
        (query.shape[0],), _NOT_FOUND, dtype=torch.int64, device=query.device
    )
    if coords.shape[0] == 0 or query.shape[0] == 0:
        return missing
    c = coords.long()
    keys = (c[:, 0] * H + c[:, 1]) * D + c[:, 2]
    sorted_keys, order = torch.sort(keys)
    q = query.long()
    bounds = torch.tensor([W, H, D], dtype=torch.int64, device=q.device)
    inside = ((q >= 0) & (q < bounds)).all(dim=1)
    q_keys = (q[:, 0] * H + q[:, 1]) * D + q[:, 2]
    pos = torch.searchsorted(sorted_keys, q_keys).clamp_max(sorted_keys.shape[0] - 1)
    found = inside & (sorted_keys[pos] == q_keys)
    return torch.where(found, order[pos], missing)


def flexible_dual_grid_to_mesh(
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected_flag: torch.Tensor,
    split_weight: torch.Tensor,
    aabb: list[list[float]],
    grid_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract a triangle mesh from a flexible dual grid.

    Args:
        coords: `(N, 3)` int32 voxel coordinates.
        dual_vertices: `(N, 3)` dual-vertex positions within each voxel.
        intersected_flag: `(N, 3)` bool, whether each voxel's x/y/z edge is crossed.
        split_weight: `(N, 1)` per-voxel weight choosing each quad's diagonal.
        aabb: `[[xmin, ymin, zmin], [xmax, ymax, zmax]]`.
        grid_size: Grid resolution per axis.

    Returns:
        `(vertices (N, 3), faces (F, 3))`.
    """
    device = coords.device
    aabb = torch.tensor(np.array(aabb), dtype=torch.float32, device=device)
    grid_size = torch.tensor(
        np.array([grid_size, grid_size, grid_size]), dtype=torch.int32, device=device
    )
    voxel_size = (aabb[1] - aabb[0]) / grid_size

    N = dual_vertices.shape[0]

    # Find connected voxels
    edge_offset = torch.tensor(
        _EDGE_NEIGHBOR_VOXEL_OFFSET, dtype=torch.int, device=device
    ).unsqueeze(0)
    edge_neighbor_voxel = coords.reshape(N, 1, 1, 3) + edge_offset  # (N, 3, 4, 3)
    connected_voxel = edge_neighbor_voxel[intersected_flag]  # (M, 4, 3)
    M = connected_voxel.shape[0]
    connected_voxel_indices = (
        _lookup_voxels(coords, connected_voxel.reshape(-1, 3), grid_size.tolist())
        .reshape(M, 4)
        .int()
    )
    connected_voxel_valid = (connected_voxel_indices != _NOT_FOUND).all(dim=1)
    quad_indices = connected_voxel_indices[connected_voxel_valid].int()  # (L, 4)

    # Construct triangles
    mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(
        1, 3
    )
    quad_split_1 = torch.tensor(_QUAD_SPLIT_1, dtype=torch.long, device=device)
    quad_split_2 = torch.tensor(_QUAD_SPLIT_2, dtype=torch.long, device=device)
    split_weight_ws = split_weight[quad_indices]
    split_weight_ws_02 = split_weight_ws[:, 0] * split_weight_ws[:, 2]
    split_weight_ws_13 = split_weight_ws[:, 1] * split_weight_ws[:, 3]
    mesh_triangles = torch.where(
        split_weight_ws_02 > split_weight_ws_13,
        quad_indices[:, quad_split_1],
        quad_indices[:, quad_split_2],
    ).reshape(-1, 3)
    return mesh_vertices, mesh_triangles
