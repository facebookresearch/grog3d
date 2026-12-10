# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Builds `trellis2_cuda`: the `mesh_udf` kernel and the grouped UV atlas of the TRELLIS.2 CUDA
port, used by grog3d's `--bake-kernels trellis2-cuda`.

    pip install --no-build-isolation third_party/trellis2_cuda
"""

import os
import re

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = os.path.dirname(os.path.abspath(__file__))
XATLAS_DIR = os.path.join(ROOT, "..", "CuMesh", "third_party", "xatlas")


def xatlas_source() -> str:
    """The vendored CuMesh xatlas with its thread count routed through `xa_hw()` (csrc/xa_hw.h),
    as the TRELLIS.2 CUDA port's tools/build.sh patches it: `uv_pack_groups` runs one Atlas per
    thread and gives each a single worker. Written to build/; the vendored file is untouched."""
    src = os.path.join(XATLAS_DIR, "xatlas.cpp")
    if not os.path.isfile(src):
        raise FileNotFoundError(f"{src} not found: build from the grog3d source tree")
    text = open(src).read()
    text = text.replace("std::thread::hardware_concurrency()", "xa_hw()")
    text, n = re.subn(r"^#include <thread>$", '#include <thread>\n#include "xa_hw.h"', text, count=1, flags=re.M)
    assert n == 1, "xatlas.cpp no longer includes <thread>"
    out = os.path.join(ROOT, "build", "xatlas_xa_hw.cpp")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.path.isfile(out) or open(out).read() != text:
        open(out, "w").write(text)
    return os.path.relpath(out, ROOT)


setup(
    name="trellis2_cuda",
    version="1.0.0",
    license="Apache-2.0",
    packages=["trellis2_cuda"],
    ext_modules=[
        CUDAExtension(
            name="trellis2_cuda._C",
            sources=["csrc/ext.cpp", "csrc/lbvh.cu", "csrc/uv_atlas.cpp", xatlas_source()],
            include_dirs=[os.path.join(ROOT, "csrc"), XATLAS_DIR],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": ["-O3", "-std=c++17"]},
            # Keep this copy of xatlas bound to itself, apart from CuMesh's in the same process.
            extra_link_args=["-Wl,-Bsymbolic"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
