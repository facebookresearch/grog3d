# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Precision helpers shared by the dense and sparse building blocks."""

import torch
import torch.nn as nn
from trellis2_lite.modules.sparse.conv import SparseConv3d
from trellis2_lite.modules.sparse.linear import SparseLinear

MIX_PRECISION_MODULES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
    nn.Linear,
    nn.MultiheadAttention,
    SparseConv3d,
    SparseLinear,
)


def convert_module_to_f16(module: nn.Module) -> None:
    """Convert the parameters of a primitive module to float16 in place."""
    if isinstance(module, MIX_PRECISION_MODULES):
        for p in module.parameters():
            p.data = p.data.half()


def convert_module_to(module: nn.Module, dtype: torch.dtype) -> None:
    """Convert the parameters of a primitive module to `dtype` in place."""
    if isinstance(module, MIX_PRECISION_MODULES):
        for p in module.parameters():
            p.data = p.data.to(dtype)


def zero_module(module: nn.Module) -> nn.Module:
    """Zero out the parameters of a module and return it."""
    for p in module.parameters():
        p.detach().zero_()
    return module


def manual_cast(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast `tensor` to `dtype` unless autocast is enabled."""
    if not torch.is_autocast_enabled():
        return tensor.type(dtype)
    return tensor


def str_to_dtype(dtype_str: str) -> torch.dtype:
    """Map a dtype name such as `"bf16"` or `"float32"` to a `torch.dtype`."""
    return {
        "f16": torch.float16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "f32": torch.float32,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[dtype_str]
