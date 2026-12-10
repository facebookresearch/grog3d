// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#pragma once
#include <torch/extension.h>

/**
 * Grid-edge crossings of a triangle mesh, on the GPU.
 *
 * The geometric core of `intersect_qef` without the QEF: it reports where the
 * surface crosses grid edges, which is all that occupancy and the `intersected`
 * flags depend on. Only valid for meshes whose triangles span a few voxels -
 * see `kMaxLatticeSpan` in grid_crossings.cu - which an extracted flexible dual
 * grid always satisfies.
 *
 * Records are emitted four per crossing, one for each cell sharing the edge, in
 * an order that is a pure function of the input order.
 *
 * The pose is applied inside the kernel rather than to a materialised copy of
 * the mesh: `p' = R p + t` in registers, 9 FMAs per vertex against a 68 MB
 * buffer write and read. Fold the `-aabb[0]` grid shift into `t`.
 *
 * @param vertices: (V, 3) float32 CUDA, untransformed.
 * @param faces: (F, 3) int64 CUDA, as `flexible_dual_grid_to_mesh` emits them.
 * For a batch, concatenate the meshes and offset these indices globally.
 * @param face_batch: (F,) int32 sample index per face, or empty for a single
 * mesh.
 * @param transform: (B, 3, 4) row-major [R | t], one independent pose per
 * sample.
 * @param voxel_size: (3,) voxel size per axis.
 * @param grid_range: (2, 3) min and max grid coordinate.
 *
 * @return a tuple (cells, flag_axis, points, tri_id, num_overflow):
 *   - cells: (M, 4) int32, [batch, x, y, z] - the layout SparseTensor takes
 *   - flag_axis: (M,) int8, the edge axis if this record is the flagged corner,
 * else -1
 *   - points: (M, 3) float32, the crossing position
 *   - num_overflow: triangles whose lattice span exceeded the bound, so were
 * truncated
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
mesh_to_grid_crossings_cuda(
    const torch::Tensor& vertices,
    const torch::Tensor& faces,
    const torch::Tensor& face_batch,
    const torch::Tensor& transform,
    const torch::Tensor& voxel_size,
    const torch::Tensor& grid_range);
