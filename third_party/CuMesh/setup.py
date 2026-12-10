# Adapted from CuMesh (https://github.com/JeffreyXiang/CuMesh),
# Copyright (c) 2025 Jianfeng Xiang, MIT License (see third_party/CuMesh/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Builds the `cumesh` package: CuMesh's Python API with its `_C`, `_xatlas` and `_cubvh`
extensions. Needs a CUDA toolkit matching torch's, and Eigen 3.4 headers (found in
$EIGEN_INCLUDE_DIR, $CONDA_PREFIX/include/eigen3 or /usr/include/eigen3).

    pip install --no-build-isolation third_party/CuMesh
"""

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

PACKAGE = "cumesh"
ROOT = os.path.dirname(os.path.abspath(__file__))


def eigen_include() -> str:
    candidates = [
        os.environ.get("EIGEN_INCLUDE_DIR", ""),
        os.path.join(os.environ.get("CONDA_PREFIX", ""), "include", "eigen3"),
        "/usr/include/eigen3",
    ]
    for path in candidates:
        if path and os.path.isfile(os.path.join(path, "Eigen", "Dense")):
            return path
    raise RuntimeError("Eigen headers not found: set EIGEN_INCLUDE_DIR or conda install eigen")


CXX = ["-O3", "-std=c++20"]
NVCC = ["-O3", "-std=c++20", "--expt-relaxed-constexpr"]
CUBVH = os.path.join(ROOT, "third_party", "cubvh")

setup(
    name=PACKAGE,
    version="0.0.1",
    packages=[PACKAGE],
    ext_modules=[
        CUDAExtension(
            name=f"{PACKAGE}._C",
            sources=[
                f"src/{name}"
                for name in (
                    "atlas.cu", "clean_up.cu", "connectivity.cu", "cumesh.cu", "ext.cpp",
                    "geometry.cu", "hash/hash.cu", "io.cu", "remesh/simple_dual_contour.cu",
                    "remesh/svox2vert.cu", "shared.cu", "simplify.cu",
                )
            ],
            extra_compile_args={"cxx": CXX + ["-DWITH_CUDA"], "nvcc": NVCC + ["-DWITH_CUDA"]},
        ),
        CUDAExtension(
            name=f"{PACKAGE}._cubvh",
            sources=[
                "third_party/cubvh/src/api_gpu.cu",
                "third_party/cubvh/src/bindings.cpp",
                "third_party/cubvh/src/bvh.cu",
            ],
            include_dirs=[os.path.join(CUBVH, "include"), eigen_include()],
            extra_compile_args={
                "cxx": ["-O3", "-DWITH_CUDA"],
                "nvcc": [
                    "-O3", "-DWITH_CUDA",
                    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__", "--expt-relaxed-constexpr",
                    "--extended-lambda",
                ],
            },
        ),
        CUDAExtension(
            name=f"{PACKAGE}._xatlas",
            sources=["third_party/xatlas/binding.cpp", "third_party/xatlas/xatlas.cpp"],
            extra_compile_args={"cxx": CXX, "nvcc": NVCC},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    install_requires=["torch", "tqdm"],
)
