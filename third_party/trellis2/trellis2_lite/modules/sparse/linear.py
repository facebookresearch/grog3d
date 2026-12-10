# Adapted from TRELLIS.2 (https://github.com/microsoft/TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Per-row linear layer and activation for varlen/sparse tensors."""

import torch.nn as nn
from trellis2_lite.modules.sparse.tensor import VarLenTensor


class SparseLinear(nn.Linear):
    """`nn.Linear` applied to the features of a VarLenTensor/SparseTensor."""

    def forward(self, input: VarLenTensor) -> VarLenTensor:
        return input.replace(super().forward(input.feats))


class SparseGELU(nn.GELU):
    """`nn.GELU` applied to the features of a VarLenTensor/SparseTensor."""

    def forward(self, input: VarLenTensor) -> VarLenTensor:
        return input.replace(super().forward(input.feats))
