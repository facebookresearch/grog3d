# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build a VAE encoder or decoder from its `{name, args}` JSON and safetensors checkpoint."""

import json

import torch
import torch.nn as nn
from safetensors.torch import load_file
from trellis2_lite.models.sc_vae import (
    FlexiDualGridVaeDecoder,
    FlexiDualGridVaeEncoder,
    SparseUnetVaeDecoder,
)
from trellis2_lite.models.ss_decoder import SparseStructureDecoder

_MODELS: dict[str, type[nn.Module]] = {
    "SparseStructureDecoder": SparseStructureDecoder,
    "FlexiDualGridVaeDecoder": FlexiDualGridVaeDecoder,
    "FlexiDualGridVaeEncoder": FlexiDualGridVaeEncoder,
    "SparseUnetVaeDecoder": SparseUnetVaeDecoder,
}


def load_vae(
    json_path: str, safetensors_path: str, device: torch.device | str
) -> nn.Module:
    """Construct the model named in `json_path`, load weights strictly, eval on `device`.

    `use_fp16` in the JSON args converts the torso to float16 at construction, as in
    the research `from_pretrained`.
    """
    with open(json_path) as f:
        config = json.load(f)
    model = _MODELS[config["name"]](**config["args"])
    model.load_state_dict(load_file(safetensors_path), strict=True)
    return model.to(device).eval()
