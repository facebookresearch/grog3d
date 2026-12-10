# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Builds and installs ``grog3d`` with its two CUDA extensions:

- ``grog3d.utils._grid_crossings_C`` (``csrc/``): the mesh -> O-Voxel grid-crossing kernel.
- ``grog3d.utils._fps_C`` (``csrc/fps/``): PyTorch3D's farthest point sampling kernel.

    pip install --no-build-isolation -e .
"""

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="grog3d",
    version="0.1.0",
    description="Multi-view TRELLIS.2 scene reconstruction (inference)",
    python_requires=">=3.10",
    # grog3d, plus the pruned TRELLIS.2 code it builds on (third_party/trellis2, MIT).
    packages=find_packages(include=["grog3d", "grog3d.*"])
    + find_packages(
        "third_party/trellis2", include=["trellis2_lite", "trellis2_lite.*"]
    ),
    package_dir={"trellis2_lite": "third_party/trellis2/trellis2_lite"},
    ext_modules=[
        CUDAExtension(
            name="grog3d.utils._grid_crossings_C",
            sources=["csrc/ext.cpp", "csrc/grid_crossings.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20", "-DWITH_CUDA"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "--expt-relaxed-constexpr",
                    "-DWITH_CUDA",
                ],
            },
        ),
        CUDAExtension(
            name="grog3d.utils._fps_C",
            sources=[
                "csrc/fps/ext.cpp",
                "csrc/fps/sample_farthest_points.cu",
                "csrc/fps/sample_farthest_points_cpu.cpp",
            ],
            include_dirs=["csrc/fps"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17", "-DWITH_CUDA"],
                "nvcc": ["-O3", "-std=c++17", "-DWITH_CUDA"],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    entry_points={"console_scripts": ["grog3d = grog3d.inference.run:main"]},
    # The Gradio demo (app.py). gradio 5 (6 needs numpy>=2); opencv decodes the videos.
    extras_require={"demo": ["gradio>=5,<6", "opencv-python-headless"]},
)
