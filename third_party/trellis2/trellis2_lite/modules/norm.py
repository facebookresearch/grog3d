# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Normalization layers that compute in float32."""

import torch
import torch.nn as nn
from trellis2_lite.modules.utils import manual_cast


class LayerNorm32(nn.LayerNorm):
    """LayerNorm that runs in float32 and casts back to the input dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x = manual_cast(x, torch.float32)
        o = super().forward(x)
        return manual_cast(o, x_dtype)


class ChannelLayerNorm32(LayerNorm32):
    """LayerNorm32 over the channel axis of an `(N, C, *spatial)` tensor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        DIM = x.dim()
        x = x.permute(0, *range(2, DIM), 1).contiguous()
        x = super().forward(x)
        x = x.permute(0, DIM - 1, *range(1, DIM - 1)).contiguous()
        return x
