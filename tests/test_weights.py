# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Downloading the released weights from a Hugging Face model repo (the demo Space)."""

import fnmatch
import os

import huggingface_hub
import pytest
from grog3d.config import WEIGHTS
from grog3d.inference import weights

# The weights folder as uploaded (README "Weights"), plus files the download must skip.
REPO_FILES = [
    "config.json",  # fetched so the Hub counts the download
    "geo_flow.pt",
    "ss_flow.pt",
    "tex_flow.pt",
    "vggt_omega_1b_512.pt",
    "ss_dec_conv3d_16l8_fp16.json",
    "ss_dec_conv3d_16l8_fp16.safetensors",
    "shape_dec_next_dc_f16c32_fp16.json",
    "shape_dec_next_dc_f16c32_fp16.safetensors",
    "shape_enc_next_dc_f16c32_fp16.json",
    "shape_enc_next_dc_f16c32_fp16.safetensors",
    "tex_dec_next_dc_f16c32_fp16.json",
    "tex_dec_next_dc_f16c32_fp16.safetensors",
    "dinov3-vitl16-pretrain-lvd1689m/config.json",
    "dinov3-vitl16-pretrain-lvd1689m/model.safetensors",
    "dinov3-vitl16-pretrain-lvd1689m/preprocessor_config.json",
    "README.md",
    "old/geo_flow_step20000.pt",
]


@pytest.fixture
def fake_hub(monkeypatch):
    calls = []

    def snapshot_download(repo_id, local_dir, allow_patterns, token=None, **kwargs):
        calls.append({"repo_id": repo_id, "token": token, **kwargs})
        for name in REPO_FILES:
            if any(fnmatch.fnmatch(name, p) for p in allow_patterns):
                path = os.path.join(local_dir, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").close()
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return calls


def test_download_fetches_every_weight_and_nothing_else(
    tmp_path, monkeypatch, fake_hub
):
    monkeypatch.setenv(weights.ENV, str(tmp_path))
    assert weights.download("org/grog3d-weights", token="t") == str(tmp_path)
    assert fake_hub == [{"repo_id": "org/grog3d-weights", "token": "t"}]
    for key, path in WEIGHTS.items():  # what the loaders will ask for
        if key.endswith("decoder") or key.endswith("encoder"):
            weights.local_file(path + ".json")
            weights.local_file(path + ".safetensors")
        elif key == "dinov3":
            weights.local_dir(path)
        else:
            weights.local_file(path)
    got = sorted(
        os.path.relpath(os.path.join(d, f), tmp_path)
        for d, _, files in os.walk(tmp_path)
        for f in files
    )
    assert got == sorted(REPO_FILES[:-2])


def test_download_goes_to_the_weights_dir(tmp_path, monkeypatch, fake_hub):
    monkeypatch.setenv(weights.ENV, str(tmp_path / "w"))
    assert weights.download("org/grog3d-weights") == str(tmp_path / "w")
    assert os.path.isfile(tmp_path / "w" / "geo_flow.pt")
