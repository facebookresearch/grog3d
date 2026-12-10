/*
 * Grid-edge crossings of a triangle mesh, on the GPU.
 *
 * Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
 * This source code is licensed under the license found in the LICENSE file in
 * the root directory of this source tree.
 *
 * Portions adapted from O-Voxel's convert/flexible_dual_grid.cpp (TRELLIS.2),
 * Copyright (c) Microsoft Corporation, MIT License (see
 * third_party/trellis2/LICENSE).
 *
 * This is the geometric core of `intersect_qef`
 * (convert/flexible_dual_grid.cpp:61-172) lifted out of its scan-line and off
 * the CPU. It answers only "which grid edges does the surface cross, and
 * where", which is all that occupancy and the `intersected` flags depend on -
 * the QEF accumulation those flags are entangled with in the CPU version is
 * left to the caller.
 *
 * Why a direct test replaces the scan-line
 * ----------------------------------------
 * For edge direction `a`, the grid edges run along `a` at integer lattice
 * positions in the other two axes `b`, `c`. The CPU walks scan-lines to
 * enumerate the (I_b, I_c) it crosses. But a crossing of the line {p[b] =
 * I_b*vs_b, p[c] = I_c*vs_c} is just a point-in-triangle test of (I_b*vs_b,
 * I_c*vs_c) against the triangle *projected onto the (b, c) plane*, with p[a]
 * recovered by barycentric interpolation. Evaluating that directly needs no
 * sorting, no clamping and no loop-carried state.
 *
 * It is only affordable because the candidate set is bounded. Every triangle of
 * an extracted flexible dual grid spans at most 2 voxels per axis: a quad's
 * corners are the cells c, c+e_b, c+e_c, c+e_b+e_c
 * (`flexible_dual_grid.py:173-177`) and each dual vertex is constrained inside
 * its own cell by the QEF's clamping. Under an arbitrary rotation that 2-voxel
 * cube has diameter 2*sqrt(3) = 3.46, so `MAX_LATTICE_SPAN` covers it. The
 * bound is *checked*, not assumed - a triangle exceeding it increments
 * `overflow`, so a caller feeding a general mesh finds out rather than silently
 * losing surface.
 *
 * Which cells a crossing marks, and where the flag goes
 * ----------------------------------------------------
 * Transcribed from `intersect_qef:134-160`, whose grid lines are at
 * `(x_idx+1)*vs`, so a crossing on the line at lattice (I_b, I_c) has `x_idx =
 * I_b - 1`:
 *
 *   - it marks the **four** cells sharing that edge: coord[b] in {I_b-1, I_b},
 *     coord[c] in {I_c-1, I_c}, coord[a] = floor(p[a] / vs_a);
 *   - it sets the flag on **one** of them, the (I_b-1, I_c-1) corner.
 *
 * So `intersected[cell][a]` means the surface crosses the unit edge along `a`
 * at the cell's *max* corner in the other two axes, not its min corner. The
 * mesher agrees: the `a` bit emits a quad over cells c, c+e_b, c+e_c,
 * c+e_b+e_c, which are exactly the four sharing that edge.
 *
 * Determinism
 * -----------
 * Two passes - count, prefix sum, fill - rather than one pass with an atomic
 * append. The output order is then a pure function of the input order, so the
 * caller's reduction is reproducible. An atomic append would have been shorter
 * and would have made the dual vertices differ in the last bits between runs.
 */

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "api.h"

namespace {

// Lattice positions per axis a triangle may span. 2 voxels of extent reach 3
// lattice lines; a rotation of that cube reaches 4. Exceeded spans are counted,
// never dropped silently.
constexpr int kMaxLatticeSpan = 5;

// Cells marked per crossing: the four sharing the edge.
constexpr int kCellsPerCrossing = 4;

constexpr int kThreads = 256;

struct Tri {
  float v[3][3];
};

/**
 * Load a triangle and apply the pose in registers: `p' = R p + t`.
 *
 * This is the fusion. Materialising the posed mesh first costs a 3-float write
 * and read per vertex plus a whole buffer; doing it here costs 9 FMAs per
 * vertex and no memory at all. Measured, the separate transform was 48% of the
 * pipeline and this kernel 2.9%.
 *
 * `faces` is int64 because that is what `flexible_dual_grid_to_mesh` emits;
 * converting 34M elements to int32 just to call this was most of that 48%.
 */
__device__ __forceinline__ Tri load_tri(
    const float* __restrict__ vertices,
    const int64_t* __restrict__ faces,
    unsigned int f,
    const float* __restrict__ xf) {
  Tri t;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int64_t vid = faces[static_cast<int64_t>(f) * 3 + k];
    const float x = vertices[vid * 3 + 0];
    const float y = vertices[vid * 3 + 1];
    const float z = vertices[vid * 3 + 2];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      t.v[k][d] = xf[d * 4 + 0] * x + xf[d * 4 + 1] * y + xf[d * 4 + 2] * z +
          xf[d * 4 + 3];
    }
  }
  return t;
}

/**
 * Crossing of the triangle with the line {p[b] = pb, p[c] = pc}, running along
 * axis `a`.
 *
 * A 2-D point-in-triangle test in the (b, c) plane, with p[a] recovered from
 * the same barycentric weights. Returns false for a
 * back-projecting-to-degenerate triangle, which is the analogue of the
 * scan-line producing an empty span.
 *
 * The inside test uses the sign of the full area so it is orientation-agnostic:
 * the meshes this runs on have had their winding reversed by an odd number of
 * reflections and must not be treated as back-facing.
 */
__device__ __forceinline__ bool line_crossing(
    const Tri& t,
    int a,
    int b,
    int c,
    float pb,
    float pc,
    float* out_a) {
  const float b0 = t.v[0][b], c0 = t.v[0][c];
  const float b1 = t.v[1][b], c1 = t.v[1][c];
  const float b2 = t.v[2][b], c2 = t.v[2][c];

  const float area = (b1 - b0) * (c2 - c0) - (b2 - b0) * (c1 - c0);
  if (area == 0.0f) {
    return false;
  }
  const float inv = 1.0f / area;

  const float w0 = ((b1 - pb) * (c2 - pc) - (b2 - pb) * (c1 - pc)) * inv;
  const float w1 = ((b2 - pb) * (c0 - pc) - (b0 - pb) * (c2 - pc)) * inv;
  const float w2 = 1.0f - w0 - w1;

  if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) {
    return false;
  }
  *out_a = w0 * t.v[0][a] + w1 * t.v[1][a] + w2 * t.v[2][a];
  return true;
}

/**
 * Lattice range along one axis that the triangle can cross, as [lo, hi).
 *
 * Grid lines sit at integer multiples of the voxel size, so the crossable
 * lattice indices are ceil(min/vs) .. floor(max/vs). Clamped into the grid, and
 * to `kMaxLatticeSpan` with the truncation reported.
 */
__device__ __forceinline__ void lattice_range(
    const Tri& t,
    int axis,
    float vs,
    int grid_lo,
    int grid_hi,
    int* lo,
    int* hi,
    bool* truncated) {
  float mn = t.v[0][axis], mx = t.v[0][axis];
#pragma unroll
  for (int k = 1; k < 3; ++k) {
    mn = fminf(mn, t.v[k][axis]);
    mx = fmaxf(mx, t.v[k][axis]);
  }
  int a = (int)ceilf(mn / vs);
  int b = (int)floorf(mx / vs);
  // The flagged cell is at I - 1, so a line at grid_lo can only mark cells
  // outside.
  a = max(a, grid_lo + 1);
  b = min(b, grid_hi);
  *truncated = (b - a + 1) > kMaxLatticeSpan;
  if (*truncated) {
    b = a + kMaxLatticeSpan - 1;
  }
  *lo = a;
  *hi = b + 1;
}

/**
 * One thread per triangle, handling all three edge directions.
 *
 * With `cells == nullptr` it only counts crossings into `counts`; otherwise it
 * writes `kCellsPerCrossing` records per crossing starting at `offsets[f]`.
 */
__global__ void crossings_kernel(
    const float* __restrict__ vertices,
    const int64_t* __restrict__ faces,
    const int* __restrict__ face_batch,
    const float* __restrict__ xf,
    int num_faces,
    float vs_x,
    float vs_y,
    float vs_z,
    int lo_x,
    int lo_y,
    int lo_z,
    int hi_x,
    int hi_y,
    int hi_z,
    const int64_t* __restrict__ offsets,
    int* __restrict__ counts,
    int* __restrict__ cells,
    int8_t* __restrict__ flag_axis,
    float* __restrict__ points,
    int* __restrict__ overflow) {
  // `blockIdx.x * blockDim.x + threadIdx.x` is uint32; narrowing it to `int`
  // halves the addressable face count, which a large enough mesh would silently
  // overrun.
  const auto f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= static_cast<unsigned int>(num_faces)) {
    return;
  }
  const float vs[3] = {vs_x, vs_y, vs_z};
  const int glo[3] = {lo_x, lo_y, lo_z};
  const int ghi[3] = {hi_x, hi_y, hi_z};

  // Loaded and posed once, then reused for all three edge directions. Counting
  // per triangle rather than per (triangle, axis) also thirds the prefix-sum
  // buffers. Ragged batch: one pose per sample, selected per triangle. Sizes
  // vary wildly between chunks, so concatenating and indexing beats padding to
  // the max.
  const int bi = (face_batch == nullptr) ? 0 : face_batch[f];
  const Tri t = load_tri(vertices, faces, f, xf + bi * 12);

  const bool counting = (cells == nullptr);
  int n = 0;
  const int64_t base = counting ? 0 : offsets[f] * kCellsPerCrossing;

  for (int a = 0; a < 3; ++a) {
    const int b = (a + 1) % 3;
    const int c = (a + 2) % 3;

    int b_lo, b_hi, c_lo, c_hi;
    bool trunc_b, trunc_c;
    lattice_range(t, b, vs[b], glo[b], ghi[b], &b_lo, &b_hi, &trunc_b);
    lattice_range(t, c, vs[c], glo[c], ghi[c], &c_lo, &c_hi, &trunc_c);
    if ((trunc_b || trunc_c) && a == 0) {
      atomicAdd(overflow, 1);
    }

    for (int ib = b_lo; ib < b_hi; ++ib) {
      for (int ic = c_lo; ic < c_hi; ++ic) {
        float pa;
        if (!line_crossing(t, a, b, c, ib * vs[b], ic * vs[c], &pa)) {
          continue;
        }
        const int ia = (int)floorf(pa / vs[a]);
        if (ia < glo[a] || ia >= ghi[a]) {
          continue;
        }
        if (counting) {
          ++n;
          continue;
        }
        // The four cells sharing this edge; the flag goes on the (ib-1, ic-1)
        // corner.
        for (int db = 0; db < 2; ++db) {
          for (int dc = 0; dc < 2; ++dc) {
            const int64_t slot = base + n * kCellsPerCrossing + db * 2 + dc;
            int coord[3];
            coord[a] = ia;
            coord[b] = ib - 1 + db;
            coord[c] = ic - 1 + dc;
            cells[slot * 4 + 0] = bi;
            cells[slot * 4 + 1] = coord[0];
            cells[slot * 4 + 2] = coord[1];
            cells[slot * 4 + 3] = coord[2];
            flag_axis[slot] = (db == 0 && dc == 0) ? (int8_t)a : (int8_t)-1;
            float p[3];
            p[a] = pa;
            p[b] = ib * vs[b];
            p[c] = ic * vs[c];
            points[slot * 3 + 0] = p[0];
            points[slot * 3 + 1] = p[1];
            points[slot * 3 + 2] = p[2];
          }
        }
        ++n;
      }
    }
  }

  if (counting) {
    counts[f] = n;
  }
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
mesh_to_grid_crossings_cuda(
    const torch::Tensor& vertices,
    const torch::Tensor& faces,
    const torch::Tensor& face_batch,
    const torch::Tensor& transform,
    const torch::Tensor& voxel_size,
    const torch::Tensor& grid_range) {
  TORCH_CHECK(vertices.is_cuda(), "vertices must be a CUDA tensor");
  TORCH_CHECK(faces.is_cuda(), "faces must be a CUDA tensor");
  TORCH_CHECK(
      vertices.scalar_type() == torch::kFloat32, "vertices must be float32");
  TORCH_CHECK(faces.scalar_type() == torch::kInt64, "faces must be int64");
  TORCH_CHECK(
      vertices.dim() == 2 && vertices.size(1) == 3, "vertices must be (V, 3)");
  TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3, "faces must be (F, 3)");
  TORCH_CHECK(
      transform.dim() == 3 && transform.size(1) == 3 && transform.size(2) == 4,
      "transform must be (B, 3, 4), row-major [R | t] applied as p' = R p + t");
  const bool batched = face_batch.numel() > 0;
  TORCH_CHECK(
      !batched || face_batch.size(0) == faces.size(0),
      "face_batch must have one entry per face");
  TORCH_CHECK(
      !batched || face_batch.scalar_type() == torch::kInt32,
      "face_batch must be int32");

  const auto vs = voxel_size.to(torch::kCPU).to(torch::kFloat32);
  const auto gr = grid_range.to(torch::kCPU).to(torch::kInt32);
  const float* vsp = vs.data_ptr<float>();
  const int* grp = gr.data_ptr<int>();

  const auto xf =
      transform.to(vertices.device()).to(torch::kFloat32).contiguous();
  const int num_faces = static_cast<int>(faces.size(0));
  const auto i32 =
      torch::TensorOptions().dtype(torch::kInt32).device(vertices.device());
  const auto i8 =
      torch::TensorOptions().dtype(torch::kInt8).device(vertices.device());
  const auto f32 =
      torch::TensorOptions().dtype(torch::kFloat32).device(vertices.device());

  auto overflow = torch::zeros({1}, i32);
  const auto fb = batched ? face_batch.to(vertices.device()).contiguous()
                          : torch::empty({0}, i32);
  const int* fbp = batched ? fb.data_ptr<int>() : nullptr;

  if (num_faces == 0) {
    return {
        torch::zeros({0, 4}, i32),
        torch::zeros({0}, i8),
        torch::zeros({0, 3}, f32),
        0,
    };
  }

  const int blocks = (num_faces + kThreads - 1) / kThreads;
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto v = vertices.contiguous();
  const auto fc = faces.contiguous();

  // Pass 1: count. Per triangle, not per (triangle, axis), which thirds these
  // buffers - at 11M faces the int64 scan alone was the largest allocation in
  // the pipeline.
  auto counts = torch::zeros({num_faces}, i32);
  crossings_kernel<<<blocks, kThreads, 0, stream>>>(
      v.data_ptr<float>(),
      fc.data_ptr<int64_t>(),
      fbp,
      xf.data_ptr<float>(),
      num_faces,
      vsp[0],
      vsp[1],
      vsp[2],
      grp[0],
      grp[1],
      grp[2],
      grp[3],
      grp[4],
      grp[5],
      nullptr,
      counts.data_ptr<int>(),
      nullptr,
      nullptr,
      nullptr,
      overflow.data_ptr<int>());

  // Exclusive prefix sum in int64: at 11M triangles the running total exceeds
  // int32.
  auto counts64 = counts.to(torch::kInt64);
  auto offsets = torch::cumsum(counts64, 0) - counts64;
  const int64_t total = counts64.sum().item<int64_t>();
  const int64_t slots = total * kCellsPerCrossing;

  // Sentinel, not `empty`. The fill pass is supposed to write exactly
  // `counts[f]` records per thread, so every slot should be covered - but that
  // is an assumption about two passes agreeing, and if it is ever false `empty`
  // leaves whatever was in the allocation, which reads as spurious cells that
  // change between runs. A negative batch index cannot be produced by the fill,
  // so the caller can detect survivors.
  auto cells = torch::full({slots, 4}, -1, i32);
  auto flag_axis = torch::full({slots}, -1, i8);
  auto points = torch::zeros({slots, 3}, f32);

  if (slots > 0) {
    // Pass 2: fill. Same launch geometry, so thread `f` writes at `offsets[f]`.
    crossings_kernel<<<blocks, kThreads, 0, stream>>>(
        v.data_ptr<float>(),
        fc.data_ptr<int64_t>(),
        fbp,
        xf.data_ptr<float>(),
        num_faces,
        vsp[0],
        vsp[1],
        vsp[2],
        grp[0],
        grp[1],
        grp[2],
        grp[3],
        grp[4],
        grp[5],
        offsets.data_ptr<int64_t>(),
        nullptr,
        cells.data_ptr<int>(),
        flag_axis.data_ptr<int8_t>(),
        points.data_ptr<float>(),
        overflow.data_ptr<int>());
  }

  // Halved: the bound is tested once per pass, so every triangle counts itself
  // twice.
  const int64_t n_overflow = overflow.item<int>() / 2;
  return {cells, flag_axis, points, n_overflow};
}
