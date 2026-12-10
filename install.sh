#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Builds the packages of the grog3d environment that compile against torch. Run inside the
# activated conda env created from environment.yml:
#
#   conda activate grog3d && bash install.sh
#
# Environment:
#   CUDA_HOME           CUDA toolkit to build with (default: the env's own, from
#                       environment.yml). Its major version must match torch.version.cuda.
#   TORCH_CUDA_ARCH_LIST GPU architectures to compile for (default: the visible GPUs').
#   MAX_JOBS            parallel compile jobs (default: number of CPUs).
#   FLASH_ATTN_SPEC     flash-attn requirement (default: flash-attn==2.8.2, the newest that
#                       xformers 0.0.32.post2 accepts).
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "activate the grog3d conda env first" >&2
    exit 1
fi

if [[ -z "${CUDA_HOME:-}" ]]; then
    CUDA_HOME="$CONDA_PREFIX"
fi
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
# Conda's CUDA packages keep headers and libraries under targets/; expose them to the host
# compiler and linker too (nvcc finds them on its own).
TARGET="$CUDA_HOME/targets/x86_64-linux"
if [[ -d "$TARGET/include" ]]; then
    export CPATH="$TARGET/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$TARGET/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"
if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
    TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
fi
export TORCH_CUDA_ARCH_LIST

python - <<'EOF'
import os, re, subprocess, torch
out = subprocess.run([os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc"), "--version"],
                     capture_output=True, text=True, check=True).stdout
nvcc = re.search(r"release (\d+\.\d+)", out).group(1)
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), nvcc {nvcc}, "
      f"arch {os.environ['TORCH_CUDA_ARCH_LIST']}")
if nvcc.split(".")[0] != torch.version.cuda.split(".")[0]:
    raise SystemExit(f"nvcc {nvcc} does not match torch's CUDA {torch.version.cuda}")
EOF

PIP=(python -m pip install --no-build-isolation)

# flash-attn: its setup.py first tries a prebuilt wheel from GitHub, then compiles.
"${PIP[@]}" "${FLASH_ATTN_SPEC:-flash-attn==2.8.2}"
# Vendored third-party code (see third_party/README.md).
"${PIP[@]}" ./third_party/vggt-omega ./third_party/FlexGEMM ./third_party/CuMesh ./third_party/trellis2_cuda \
    ./third_party/nvdiffrast
# grog3d itself, with its two CUDA extensions.
"${PIP[@]}" -e .

# Keep the env's CUDA headers visible after `conda activate grog3d`, for any later rebuild.
if [[ -d "$TARGET/include" ]]; then
    mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
    cat > "$CONDA_PREFIX/etc/conda/activate.d/grog3d-cuda.sh" <<'HOOK'
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
HOOK
fi

# nvdiffrast's CUDA plugin is built at install time (third_party/nvdiffrast/setup.py).
python -c "import torch, nvdiffrast.plugin, nvdiffrast.torch as dr; dr.RasterizeCudaContext(); print('nvdiffrast plugin OK')"

# torch first: the extensions link against its libc10. The pipeline and bake imports also
# catch version conflicts between packages (e.g. xformers rejecting the flash-attn version).
python -c "import torch, grog3d.utils._grid_crossings_C, grog3d.utils._fps_C, cumesh, flex_gemm, flash_attn, xformers.ops, nvdiffrast.torch, vggt_omega, trellis2_lite, trellis2_cuda; import grog3d.inference.pipeline, grog3d.inference.bake; print('grog3d environment OK')"
