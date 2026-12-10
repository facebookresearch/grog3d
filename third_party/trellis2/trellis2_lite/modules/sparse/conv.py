# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Submanifold sparse 3D convolution on FlexGEMM."""

import math

import torch
import torch.nn as nn
import flex_gemm
from flex_gemm.ops.spconv import (
    sparse_submanifold_conv3d,
)
from trellis2_lite.modules.sparse.tensor import SparseTensor

FLEX_GEMM_ALGO = "masked_implicit_gemm_splitk"
FLEX_GEMM_HASHMAP_RATIO = 2.0


class SparseConv3d(nn.Module):
    """Submanifold sparse conv (stride 1); weight layout `(Co, Kd, Kh, Kw, Ci)`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        dilation: int | tuple[int, int, int] = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            tuple(kernel_size)
            if isinstance(kernel_size, (list, tuple))
            else (kernel_size,) * 3
        )
        self.stride = (1, 1, 1)
        self.dilation = (
            tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation,) * 3
        )

        self.weight = nn.Parameter(
            torch.empty((out_channels, in_channels, *self.kernel_size))
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

        # Same init (and RNG consumption) as the research layer.
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
            if fan_in != 0:
                bound = 1 / math.sqrt(fan_in)
                torch.nn.init.uniform_(self.bias, -bound, bound)

        # (Co, Ci, Kd, Kh, Kw) -> (Co, Kd, Kh, Kw, Ci)
        self.weight = nn.Parameter(self.weight.permute(0, 2, 3, 4, 1).contiguous())

    def forward(self, x: SparseTensor) -> SparseTensor:
        flex_gemm.ops.spconv.set_algorithm(FLEX_GEMM_ALGO)
        flex_gemm.ops.spconv.set_hashmap_ratio(FLEX_GEMM_HASHMAP_RATIO)

        Co, Kd, Kh, Kw, Ci = self.weight.shape
        neighbor_cache_key = (
            f"SubMConv3d_neighbor_cache_{Kw}x{Kh}x{Kd}_dilation{self.dilation}"
        )
        neighbor_cache = x.get_spatial_cache(neighbor_cache_key)

        out, neighbor_cache_ = sparse_submanifold_conv3d(
            x.feats,
            x.coords,
            torch.Size([*x.shape, *x.spatial_shape]),
            self.weight,
            self.bias,
            neighbor_cache,
            self.dilation,
        )

        if neighbor_cache is None:
            x.register_spatial_cache(neighbor_cache_key, neighbor_cache_)

        return x.replace(out)
