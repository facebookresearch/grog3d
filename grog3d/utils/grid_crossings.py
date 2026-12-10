# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions adapted from O-Voxel's convert/flexible_dual_grid.cpp (TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).

"""Grid-edge crossings of a mesh, and their reduction to occupancy + `intersected`.

The CUDA kernel (``csrc/grid_crossings.cu``, built as ``grog3d.utils._grid_crossings_C``) answers only the geometric question -
which grid edges the surface crosses, and where - because that is all occupancy and the
three ``intersected`` bits depend on. In ``mesh_to_flexible_dual_grid`` the same question
is answered by a CPU scan-line that is entangled with the QEF accumulation, and it costs
seconds. Everything downstream of the crossings is a segment reduction, done here in
torch.

The reduction is sort-based rather than atomic, so its output is a pure function of the
input. Combined with the kernel's count/prefix-sum/fill structure that makes the whole
path bit-reproducible - which matters because the alternative, float atomics, would make
the dual vertices differ between runs.
"""

from typing import Dict, Tuple, Union

import numpy as np
import torch
from grog3d.utils import _grid_crossings_C as _C

__all__ = [
    "mesh_to_grid_crossings",
    "crossings_to_occupancy",
]


def _as_grid(
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor, None],
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor, None],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(voxel_size, grid_size)``, matching ``mesh_to_flexible_dual_grid``'s handling."""
    if isinstance(aabb, (list, tuple)):
        aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray):
        aabb = torch.tensor(aabb, dtype=torch.float32, device=device)
    assert aabb.shape == (2, 3), f"aabb must be (2, 3), got {tuple(aabb.shape)}"

    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size] * 3
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            grid_size = [grid_size] * 3
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32, device=device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    return voxel_size.to(device), grid_size.to(device), aabb.to(device)


@torch.no_grad()
def mesh_to_grid_crossings(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    pose: Union[np.ndarray, torch.Tensor, None] = None,
    scale: float = 1.0,
    face_batch: Union[torch.Tensor, None] = None,
) -> Dict[str, torch.Tensor]:
    """Raw crossing records, four per crossing - one per cell sharing the edge.

    ``pose`` is an optional ``(3, 4)`` or ``(3, 3)`` transform applied **inside the
    kernel**, as ``p' = scale * (R p + t)``. Passing it here rather than transforming the
    mesh first is the point: a materialised posed copy of an 11M-triangle mesh cost 48%
    of the pipeline, against 9 FMAs per vertex in registers.

    The ``-aabb[0]`` grid shift is folded into the same transform, so the kernel always
    sees a grid starting at the origin - matching what ``mesh_to_flexible_dual_grid``
    arranges in Python before calling into C++.

    **Batching.** Pass concatenated ``vertices``/``faces`` (indices offset globally),
    ``face_batch`` giving each triangle's sample, and ``pose`` shaped ``(B, 3, 4)``.
    Meshes are ragged - chunk sizes vary a lot - so concatenation beats padding. The
    returned ``cells`` carry a leading batch column, which is both what
    ``crossings_to_occupancy`` folds into its sort key (one sort for the whole batch
    rather than B of them) and the ``[b, x, y, z]`` layout ``sp.SparseTensor`` takes.

    Returns ``cells``, ``flag_axis`` (the edge axis on the flagged corner, else -1),
    ``points``, ``tri_id`` and ``num_overflow`` - the count of triangles whose lattice
    span exceeded the kernel's bound and were truncated. A non-zero ``num_overflow`` means
    surface was lost and the caller is outside the intended regime.
    """
    device = vertices.device
    voxel_size, grid_size, aabb = _as_grid(voxel_size, grid_size, aabb, device)

    if pose is None:
        pose_t = torch.eye(3, dtype=torch.float32, device=device)[None]
    else:
        pose_t = torch.as_tensor(np.asarray(pose), dtype=torch.float32, device=device)
        if pose_t.dim() == 2:
            pose_t = pose_t[None]
    n_batch = int(pose_t.shape[0])

    xf = torch.zeros((n_batch, 3, 4), dtype=torch.float32, device=device)
    xf[:, :, :3] = pose_t[:, :, :3]
    if pose_t.shape[-1] == 4:
        xf[:, :, 3] = pose_t[:, :, 3]
    xf *= float(scale)
    # `-aabb[0]` after the pose and scale, so the kernel's grid starts at the origin.
    xf[:, :, 3] -= aabb[0].to(torch.float32)

    grid_range = torch.stack([torch.zeros_like(grid_size), grid_size], dim=0).int()

    cells, flag_axis, points, num_overflow = _C.mesh_to_grid_crossings_cuda(
        vertices.float().contiguous(),
        faces.to(torch.int64).contiguous(),
        (
            torch.empty(0, dtype=torch.int32, device=device)
            if face_batch is None
            else face_batch.to(torch.int32).contiguous()
        ),
        xf,
        voxel_size,
        grid_range,
    )
    return {
        "cells": cells,
        "flag_axis": flag_axis,
        "points": points,
        "num_overflow": int(num_overflow),
        "batch_size": n_batch,
        "grid_size": grid_size,
        "voxel_size": voxel_size,
        "aabb": aabb,
    }


@torch.no_grad()
def crossings_to_occupancy(
    crossings: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce crossing records to one row per occupied cell.

    Returns ``(coords, intersected, mean_point, count)``:

    ``coords``       ``(N, 4)`` int32 ``[batch, x, y, z]``, lattice-ordered per sample
    ``intersected``  ``(N, 3)`` bool, the OR over records flagged for that cell and axis
    ``mean_point``   ``(N, 3)`` float32, mean crossing position - ``intersect_qef``'s
                     ``means / cnt``, which the QEF uses as its regularisation target and
                     which is on its own a usable (surface-nets) dual vertex
    ``count``        ``(N,)`` int32, records per cell

    ``mean_point`` is in the shifted frame the kernel worked in, i.e. relative to
    ``aabb[0]``; add it back to get world positions.
    """
    cells = crossings["cells"]
    grid = crossings["grid_size"].to(torch.int64)

    # Slots the fill pass never wrote. Should be none - the kernel sizes the buffer from
    # its own count pass - so a non-zero count here means the two passes disagreed and
    # the previous `torch::empty` allocation was feeding garbage cells into the sort.
    written = cells[:, 0] >= 0
    n_unwritten = int((~written).sum())
    if n_unwritten:
        cells = cells[written]
    crossings["num_unwritten"] = n_unwritten
    if cells.shape[0] == 0:
        dev = cells.device
        return (
            torch.zeros((0, 4), dtype=torch.int32, device=dev),
            torch.zeros((0, 3), dtype=torch.bool, device=dev),
            torch.zeros((0, 3), dtype=torch.float32, device=dev),
            torch.zeros((0,), dtype=torch.int32, device=dev),
        )

    # Batch folded into the key, so one sort covers the whole batch. `torch.unique`
    # returns it sorted, which also leaves `coords` lattice-ordered within each sample.
    c = cells.to(torch.int64)
    cell_stride = grid[0] * grid[1] * grid[2]
    lin = c[:, 0] * cell_stride + ((c[:, 1] * grid[1] + c[:, 2]) * grid[2] + c[:, 3])
    uniq, inverse = torch.unique(lin, return_inverse=True)
    n = uniq.shape[0]

    within = uniq % cell_stride
    coords = torch.stack(
        [
            uniq // cell_stride,
            within // (grid[1] * grid[2]),
            (within // grid[2]) % grid[1],
            within % grid[2],
        ],
        dim=1,
    ).to(torch.int32)

    # `index_add_` on CUDA floats sums in atomic-completion order, so it is documented
    # non-deterministic and the last bits of `mean_point` wobble between runs - which
    # then flips the odd `local_u8` after rounding. Sorting the contributions by cell
    # first makes the summation order a pure function of the input. The kernel's own
    # count/prefix-sum/fill structure was already deterministic; this closes the gap.
    order = torch.argsort(inverse, stable=True)
    counts_i = torch.bincount(inverse, minlength=n)
    count = counts_i.to(torch.float32)

    pts = crossings["points"]
    if n_unwritten:
        pts = pts[written]
    # Per-segment sums, not a global running sum. `segment_reduce` adds each cell's
    # handful of contributions independently, so it stays deterministic without needing
    # float64 - a global `cumsum` would, because a float32 running total over millions
    # of terms loses the low bits, and that float64 version cost 7.6x.
    mean_point = (
        torch.segment_reduce(pts[order], "sum", lengths=counts_i, unsafe=True)
        / count[:, None]
    )

    intersected = torch.zeros((n, 3), dtype=torch.bool, device=cells.device)
    axis = crossings["flag_axis"].to(torch.int64)
    flagged = axis >= 0
    if flagged.any():
        intersected[inverse[flagged], axis[flagged]] = True

    return coords, intersected, mean_point, count.to(torch.int32)
