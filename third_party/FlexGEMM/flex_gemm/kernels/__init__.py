# Adapted from FlexGEMM (https://github.com/JeffreyXiang/FlexGEMM),
# Copyright (c) 2025 Jianfeng Xiang, MIT License (see third_party/FlexGEMM/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

from . import triton
from . import cuda  # built by setup.py as the extension module flex_gemm.kernels.cuda
