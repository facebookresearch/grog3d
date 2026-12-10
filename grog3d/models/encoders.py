# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The two frozen image encoders: VGGT-Omega (geometry + camera tokens) and DINOv3."""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import torch
import torch.nn.functional as F
from grog3d.config import IMAGE_HEIGHT, PATCH_SIZE
from PIL import Image
from transformers import DINOv3ViTModel
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resized_width(width: int, height: int) -> int:
    """The width of a view resized to `IMAGE_HEIGHT` tall, on the 16-px patch grid."""
    return max(
        PATCH_SIZE, round(IMAGE_HEIGHT * width / height / PATCH_SIZE) * PATCH_SIZE
    )


def load_views(paths: list[str]) -> list[Image.Image]:
    """RGB images, in input order (the first is the reference view)."""
    images = [Image.open(os.path.expanduser(p)).convert("RGB") for p in paths]
    if len({image.size for image in images}) != 1:
        raise ValueError("all views must have the same size")
    return images


def vggt_pixels(images: list[Image.Image]) -> torch.Tensor:
    """``(1, V, 3, 512, W)`` VGGT-Omega input in [0, 1] (bilinear, antialiased)."""
    pixels = np.stack([np.asarray(image, dtype=np.float32) / 255.0 for image in images])
    pixels = torch.from_numpy(pixels).permute(0, 3, 1, 2)
    width, height = images[0].size
    return F.interpolate(
        pixels,
        size=(IMAGE_HEIGHT, resized_width(width, height)),
        mode="bilinear",
        antialias=True,
        align_corners=False,
    )[None]


@dataclasses.dataclass
class Geometry:
    """VGGT-Omega's per-view prediction on its ``(H, W)`` grid; world = camera 0."""

    depth: torch.Tensor  # (V, H, W)
    confidence: torch.Tensor  # (V, H, W) raw, 1 + exp(x)
    extrinsics: torch.Tensor  # (V, 3, 4) world -> camera, OpenCV
    intrinsics: torch.Tensor  # (V, 3, 3) pixels
    camera_tokens: torch.Tensor  # (V, 2048) final-layer camera token of each view


class VGGT:
    """VGGT-Omega with its camera and depth heads, in fp32 weights (bf16 autocast inside)."""

    def __init__(self, checkpoint: str, device: torch.device) -> None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = VGGTOmega(enable_camera=True, enable_depth=True)
        missing, _unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"{checkpoint} is missing {len(missing)} tensors")
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def __call__(self, pixels: torch.Tensor) -> Geometry:
        """``(1, V, 3, H, W)`` pixels -> their geometry and camera tokens."""
        images = pixels.to(device=self.device, dtype=torch.float32)
        predictions = self.model(images)
        extrinsics, intrinsics = encoding_to_camera(
            predictions["pose_enc"], images.shape[-2:]
        )
        return Geometry(
            depth=predictions["depth"][0, ..., 0].float(),
            confidence=predictions["depth_conf"][0].float(),
            extrinsics=extrinsics[0].float(),
            intrinsics=intrinsics[0].float(),
            camera_tokens=predictions["camera_and_register_tokens"][0, :, 0].float(),
        )

    def reference_tokens(self, pixels: torch.Tensor) -> torch.Tensor:
        """``(V, V, C)``: row ``r`` holds every view's camera token from VGGT run with view
        ``r`` first (training's ``[reference, others in order]``), indexed by view."""
        count = pixels.shape[1]
        rows = []
        for reference in range(count):
            order = torch.tensor(
                [reference, *(v for v in range(count) if v != reference)]
            )
            tokens = self(pixels[:, order]).camera_tokens
            rows.append(tokens[torch.argsort(order).to(tokens.device)])
        return torch.stack(rows)


class DINOv3:
    """DINOv3 ViT-L/16 patch features (final layer norm), as TRELLIS.2 conditions on them."""

    def __init__(self, model_dir: str, device: torch.device) -> None:
        self.model = DINOv3ViTModel.from_pretrained(model_dir).eval().to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, images: list[Image.Image], square: bool = False) -> torch.Tensor:
        """``V`` views (resized to 512 tall, LANCZOS; to 512 x 512 if ``square``, as the
        texture DiT was trained) -> ``(V, N, 1024)`` tokens."""
        width, height = images[0].size
        size = (resized_width(width, height), IMAGE_HEIGHT)
        if square:
            size = (IMAGE_HEIGHT, IMAGE_HEIGHT)
        arrays = [
            np.array(image.resize(size, Image.LANCZOS)).astype(np.float32) / 255
            for image in images
        ]
        x = torch.stack([torch.from_numpy(a).permute(2, 0, 1) for a in arrays])
        x = x.to(self.device)
        mean = torch.tensor(IMAGENET_MEAN, device=self.device)[:, None, None]
        std = torch.tensor(IMAGENET_STD, device=self.device)[:, None, None]
        x = ((x - mean) / std).to(self.model.embeddings.patch_embeddings.weight.dtype)
        hidden = self.model.embeddings(x, bool_masked_pos=None)
        position = self.model.rope_embeddings(x)
        for layer in self.model.layer:
            hidden = layer(hidden, position_embeddings=position)
        return F.layer_norm(hidden, hidden.shape[-1:])
