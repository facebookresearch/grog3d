# Third-party code

Code copied into this repository from other projects. Each folder keeps its upstream
license, and the headers of modified files credit the original authors.
`install.sh` installs every folder except `trellis2/`, which the root `setup.py` installs
as part of grog3d.

| Folder | Installs as | Upstream | License | Copied from | Changes |
|--------|-------------|----------|---------|-------------|---------|
| `trellis2/` | `trellis2_lite` | [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | MIT (Microsoft) | `1762f49` | Pruned to inference; see [`trellis2/README.md`](trellis2/README.md) |
| `CuMesh/` | `cumesh` | [JeffreyXiang/CuMesh](https://github.com/JeffreyXiang/CuMesh) | MIT (Jianfeng Xiang; `LICENSE` included) | `ef40f3a` | Package-relative imports (the xatlas extension is `cumesh._xatlas` instead of `cumesh._cumesh_xatlas`) and a new `setup.py`; examples and tests removed. CUB scans pass the same buffer as input and output instead of the single-pointer in-place overload (newer CUB dropped it; same result). Host-callable `Vec3f` constructors and `__HIP_PLATFORM_AMD__`-guarded ROCm paths (no change to CUDA device code). Used for the mesh repair and the texture bake's UV unwrap. |
| `CuMesh/third_party/cubvh/` | built into `cumesh._cubvh` | [JeffreyXiang/cubvh](https://github.com/JeffreyXiang/cubvh) (`trellis.2` branch), a fork of [ashawkey/cubvh](https://github.com/ashawkey/cubvh) | MIT (Copyright (c) 2022 kiui; ashawkey/cubvh's `LICENSE` included) | `ce92267`, CuMesh's submodule at `ef40f3a` | Python wrapper removed; only the extension is built |
| `CuMesh/third_party/xatlas/` | built into `cumesh._xatlas` | [jpcy/xatlas](https://github.com/jpcy/xatlas) | MIT (`LICENSE` included) | via CuMesh | none |
| `FlexGEMM/` | `flex_gemm` | [JeffreyXiang/FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) | MIT (`LICENSE` included) | `784ad6f` | Package-relative autotune-cache keys and `kernels.cuda` import; `setup.py` no longer requires `autotune_cache.json`; the autotuner drops an invalid `autotune` kwarg; grid-sample autotune keyed on `log2(M)` instead of `M`; a lock around autotuned launches (and snapshot copies when saving the cache) so threads driving two GPUs can share a kernel; ROCm build paths; tests removed |
| `trellis2_cuda/` | `trellis2_cuda` | [suvadityamuk/trellis2-cuda](https://github.com/suvadityamuk/trellis2-cuda) | Apache-2.0 (`LICENSE` and `NOTICE` included) | `f667a9a` | The `mesh_udf` kernel (`lbvh.cu`) and the grouped UV atlas (`uv_atlas.cpp`, `xa_hw.h`), unmodified, with a new pybind11 binding and `setup.py` (which builds CuMesh's xatlas with upstream's thread-count patch); used by `--bake-kernels trellis2-cuda`. See [`trellis2_cuda/README.md`](trellis2_cuda/README.md) |
| `nvdiffrast/` | `nvdiffrast` | [NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast) | NVIDIA Source Code License (non-commercial; `LICENSE.txt` included) | `v0.3.3` (`729261d`) | `setup.py` builds the torch plugin as the extension `nvdiffrast.plugin`, and `torch/ops.py` imports it before falling back to compiling on first use (so no compiler is needed at run time); docs, samples and Docker files removed |
| `vggt-omega/` | `vggt_omega` | VGGT-Omega (Meta / Oxford VGG) | FAIR Noncommercial Research License (`LICENSE` included) | Meta internal copy | Demo scripts removed |
| `../csrc/fps/` | `grog3d.utils._fps_C` | [facebookresearch/pytorch3d](https://github.com/facebookresearch/pytorch3d) `csrc/sample_farthest_points` | BSD (`LICENSE.pytorch3d`) | Meta internal copy | New pybind `ext.cpp`; Python wrapper in `grog3d/fps.py` |

## Not vendored (installed as dependencies)

| Package | License | Why it is not copied |
|---------|---------|----------------------|
| flash-attn | BSD-3-Clause | Compiled library, installed from PyPI |
| xformers, PyTorch, torchvision, triton | BSD-3-Clause / MIT | pip |
| transformers | Apache-2.0 | pip |
