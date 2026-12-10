// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

// Farthest point sampling, vendored from PyTorch3D (BSD, see LICENSE.pytorch3d)
// so the release does not need a full PyTorch3D build. Built as
// `grog3d.utils._fps_C`.

#include <torch/extension.h>

#include "sample_farthest_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sample_farthest_points", &FarthestPointSampling);
}
