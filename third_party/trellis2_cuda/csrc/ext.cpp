// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

// Python bindings for the vendored trellis2-cuda kernels: `mesh_udf` (csrc/lbvh.cu) and
// `uv_pack_groups` (csrc/uv_atlas.cpp).
// Written for grog3d; replaces the upstream Kernel Hub registration (torch-ext/), which
// needs the `kernels` build tooling.

#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> mesh_udf(
    torch::Tensor const& vertices,
    torch::Tensor const& faces,
    torch::Tensor const& points);

// csrc/uv_atlas.cpp
void uv_pack_groups(
    const std::vector<float>& cv,
    const std::vector<int>& cf,
    const std::vector<int>& vo,
    const std::vector<int>& fo,
    int ngroups,
    int nthreads,
    int max_faces,
    std::vector<int>& vmap,
    std::vector<int>& faces,
    std::vector<float>& uvs,
    int info[5]);

namespace {

template <class T>
std::vector<T> to_vector(const torch::Tensor& t, at::ScalarType type) {
  TORCH_CHECK(!t.is_cuda(), "uv_pack_groups: inputs must be CPU tensors");
  auto c = t.to(type).contiguous();
  return std::vector<T>(c.data_ptr<T>(), c.data_ptr<T>() + c.numel());
}

// Grouped parallel xatlas over CuMesh charts (read_atlas_charts' layout). Returns
// (vmap [V'] into chart_vertices rows, faces [F', 3], uvs [V', 2] in [0, 1], info [5]).
std::vector<torch::Tensor> uv_pack_groups_py(
    const torch::Tensor& chart_vertices,
    const torch::Tensor& chart_faces,
    const torch::Tensor& vertex_offsets,
    const torch::Tensor& face_offsets,
    int64_t groups,
    int64_t threads,
    int64_t max_faces) {
  auto cv = to_vector<float>(chart_vertices, at::kFloat);
  auto cf = to_vector<int>(chart_faces, at::kInt);
  auto vo = to_vector<int>(vertex_offsets, at::kInt);
  auto fo = to_vector<int>(face_offsets, at::kInt);
  std::vector<int> vmap, faces;
  std::vector<float> uvs;
  int info[5] = {0, 0, 0, 0, 0};
  {
    pybind11::gil_scoped_release release;
    uv_pack_groups(cv, cf, vo, fo, (int)groups, (int)threads, (int)max_faces, vmap, faces, uvs, info);
  }
  auto i32 = torch::TensorOptions().dtype(torch::kInt32);
  auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
  auto nv = (int64_t)vmap.size();
  return {
      torch::from_blob(vmap.data(), {nv}, i32).clone(),
      torch::from_blob(faces.data(), {(int64_t)faces.size() / 3, 3}, i32).clone(),
      torch::from_blob(uvs.data(), {nv, 2}, f32).clone(),
      torch::from_blob(info, {5}, i32).clone()};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "uv_pack_groups",
      &uv_pack_groups_py,
      "UV-unwrap CuMesh charts with xatlas in parallel groups and tile the group atlases",
      pybind11::arg("chart_vertices"),
      pybind11::arg("chart_faces"),
      pybind11::arg("vertex_offsets"),
      pybind11::arg("face_offsets"),
      pybind11::arg("groups"),
      pybind11::arg("threads"),
      pybind11::arg("max_faces"));
  m.def(
      "mesh_udf",
      &mesh_udf,
      "Unsigned distance, nearest face and barycentrics from points to a triangle mesh "
      "(GPU linear BVH)",
      pybind11::arg("vertices"),
      pybind11::arg("faces"),
      pybind11::arg("points"));
}
