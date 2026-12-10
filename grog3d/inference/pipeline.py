# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Single-cube inference: views -> VGGT-Omega -> SS flow -> Geo flow -> mesh.

All coordinates are in camera 0's frame and VGGT-Omega's units (the frame of the first
view; scale is VGGT's), rotated into the gravity frame while the model runs when one is
used. The cube is the padded bound of the confident VGGT points.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from grog3d import config
from grog3d.inference import sampler
from grog3d.inference.gravity import estimate_gravity_frame
from grog3d.inference.weights import local_dir, local_file
from grog3d.models.encoders import DINOv3, Geometry, load_views, VGGT, vggt_pixels
from grog3d.models.flow import SLatFlowModel, SSFlowModel
from grog3d.models.vae import load_vae
from grog3d.utils.filters import filter_points
from grog3d.utils.points import Cube, fit_cube, observations, pack
from PIL import Image
from trellis2_lite.modules.sparse.tensor import SparseTensor


@dataclasses.dataclass
class Mesh:
    """A triangle mesh in camera 0's frame (VGGT units)."""

    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)


@dataclasses.dataclass
class Result:
    """A decoded mesh in the normalised ``[-0.5, 0.5]^3`` frame of ``cube``."""

    vertices: torch.Tensor  # (N, 3) float32
    faces: torch.Tensor  # (M, 3)
    cube: "Cube"
    frame: torch.Tensor | None  # gravity frame the cube is axis-aligned in
    geometry_resolution: int
    record: dict[str, Any]
    # per-tile cubes ``(lo, hi)`` in the normalised frame, for the per-tile mesh repair
    tile_boxes: list[tuple[list[float], list[float]]] | None = None

    def mesh(self) -> Mesh:
        """The mesh in camera 0's frame."""
        vertices = self.vertices.float().cpu().numpy()
        return Mesh(to_scene(vertices, self.cube, self.frame), self.faces.cpu().numpy())


class Models:
    """Every network the release runs, resident on one GPU."""

    def __init__(self, device: torch.device) -> None:
        weights = config.WEIGHTS
        self.device = device
        self.vggt = VGGT(local_file(weights["vggt_omega"]), device)
        self.dino = DINOv3(local_dir(weights["dinov3"]), device)
        self.ss = load_flow(SSFlowModel, config.SS_MODEL, weights["ss"], device)
        self.geo = load_flow(SLatFlowModel, config.GEO_MODEL, weights["geo"], device)
        self.ss_decoder = load_weights_vae(weights["ss_decoder"], device)
        self.shape_decoder = load_weights_vae(weights["shape_decoder"], device)


def load_flow(
    cls: type[torch.nn.Module], args: dict[str, object], path: str, device: torch.device
) -> torch.nn.Module:
    """A flow DiT built from ``args`` with the checkpoint at ``path`` (strict)."""
    model = cls(**args)
    state = torch.load(
        local_file(path), map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def load_weights_vae(prefix: str, device: torch.device) -> torch.nn.Module:
    """The VAE at ``prefix`` (``.json`` architecture + ``.safetensors`` weights)."""
    return load_vae(
        local_file(f"{prefix}.json"), local_file(f"{prefix}.safetensors"), device
    )


def autocast() -> contextlib.AbstractContextManager[Any]:
    """The bf16 autocast both DiTs were trained under."""
    return torch.autocast(
        device_type="cuda", dtype=getattr(torch, config.AUTOCAST_DTYPE)
    )


@dataclasses.dataclass
class Scene:
    """Everything the samplers need about the input views, computed once."""

    images: list[Image.Image]
    pixels: torch.Tensor  # (1, V, 3, H, W) VGGT input, on CPU
    geometry: Geometry
    frame: torch.Tensor | None  # (3, 3) gravity frame (rows = scene axes) or None
    view_points: torch.Tensor  # (V, H, W, 3) confident points, scene frame (float64)
    confidence: torch.Tensor  # (V, H, W) raw VGGT confidence
    rgb: torch.Tensor  # (V, H, W, 3) pixel colours in [0, 1]
    cube: Cube
    cube_points: torch.Tensor  # (N, 3) the confident points, float32
    cond: torch.Tensor  # (1, V, N_tokens, 1024) DINOv3 tokens
    point_filters: dict[str, object]  # what `filter_points` dropped ({}: off)

    @property
    def num_views(self) -> int:
        return len(self.images)


def prepare_scene(
    models: Models,
    paths: list[str],
    gravity: bool,
    cull_radius: float | None = None,
    floater_frac: float | None = None,
) -> Scene:
    """VGGT-Omega, the optional point filters and gravity frame, the cube and the DINOv3
    tokens of ``paths`` (the first view is the reference: its camera defines the output
    frame)."""
    images = load_views(paths)
    pixels = vggt_pixels(images)
    with torch.no_grad():
        geometry, point_filters = filter_points(
            models.vggt(pixels), cull_radius, floater_frac
        )
        frame = estimate_gravity_frame(geometry)[0] if gravity else None
        view_points, confidence = observations(geometry, frame=frame)
        cube, cube_points = fit_cube(view_points)
        cond = models.dino(images)[None].float()
    rgb = pixels[0].to(models.device).permute(0, 2, 3, 1)
    return Scene(
        images, pixels, geometry, frame, view_points, confidence, rgb, cube,
        cube_points, cond, point_filters,
    )  # fmt: skip


def conditioning(
    scene: Scene,
    views: torch.Tensor | None = None,
    camera_tokens: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """The image side of both DiTs: ``views``' DINOv3 tokens (all, by default), the CFG
    null condition, and VGGT camera tokens (VGGT run in input order, by default)."""
    views = torch.arange(scene.num_views) if views is None else views
    tokens = scene.geometry.camera_tokens if camera_tokens is None else camera_tokens
    idx = views.to(scene.cond.device)
    cond = scene.cond[:, idx]
    return {
        "cond": cond,
        "neg_cond": torch.zeros_like(cond),
        "view_counts": torch.tensor([len(views)], device=idx.device),
        "camera_tokens": tokens[None, idx].to(cond),
    }


def point_inputs(
    scene: Scene,
    cube: Cube,
    resolution: int,
    views: torch.Tensor | None = None,
    extra: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """The packed points of ``views`` (all, by default) in ``cube``, plus ``extra``
    ``(points, confidence, rgb)``, for a DiT with a ``resolution^3`` lattice."""
    views = torch.arange(scene.num_views) if views is None else views
    points = scene.view_points[views].reshape(-1, 3)
    confidence = scene.confidence[views].reshape(-1)
    rgb = scene.rgb[views.to(scene.rgb.device)].reshape(-1, 3)
    if extra is not None:
        points = torch.cat([points, extra[0].to(points)])
        confidence = torch.cat([confidence, extra[1].to(confidence)])
        rgb = torch.cat([rgb, extra[2].to(rgb)])
    features, lengths = pack(points, confidence, rgb, cube, resolution)
    return {"voxel_point_features": features, "voxel_point_lengths": lengths}


def decode_structure(models: Models, latent: torch.Tensor) -> torch.Tensor:
    """SS latent ``(1, 8, 16, 16, 16)`` -> occupancy logits ``(64, 64, 64)``."""
    return models.ss_decoder(latent)[0, 0].float()


def geo_tokens(occupancy: torch.Tensor) -> torch.Tensor:
    """``(N, 3)`` Geo lattice coords: the occupancy max-pooled 2x."""
    tokens = F.max_pool3d(occupancy[None, None].float(), 2)[0, 0] > 0.5
    return torch.argwhere(tokens)


def decode_mesh(
    models: Models, coords: torch.Tensor, feats: torch.Tensor, resolution: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sampled (standardised) Geo SLat on lattice ``coords`` -> ``(vertices in
    [-0.5, 0.5]^3, faces)``."""
    std = torch.tensor(config.SLAT_STD, device=feats.device)[None]
    mean = torch.tensor(config.SLAT_MEAN, device=feats.device)[None]
    batch = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).int()
    models.shape_decoder.set_resolution(resolution)
    slat = SparseTensor(feats=feats * std + mean, coords=batch)
    mesh = models.shape_decoder(slat)[0]
    return mesh.vertices, mesh.faces


def to_scene(
    vertices: np.ndarray, cube: Cube, frame: torch.Tensor | None
) -> np.ndarray:
    """Cube-normalised vertices -> camera 0's frame (undoing the gravity rotation), in the
    vertices' own precision."""
    lo = cube.lo.cpu().numpy().astype(vertices.dtype)
    world = (vertices + 0.5) * float(cube.side) + lo
    if frame is None:
        return world
    return world @ frame.double().cpu().numpy().astype(world.dtype)


@torch.no_grad()
def reconstruct_single(models: Models, scene: Scene, seed: int) -> Result:
    """One cube over the whole scene: SS on its ``16^3`` latent, Geo on the occupied cells
    of its ``32^3`` lattice, decoded at `GEOMETRY_RESOLUTION`."""
    torch.manual_seed(seed)
    shared = conditioning(scene)
    ss_points = point_inputs(scene, scene.cube, config.SS_MODEL["resolution"])
    noise = torch.randn(1, models.ss.latent_channels, *[models.ss.resolution] * 3)
    with autocast():
        latent = sampler.sample(
            models.ss, noise.to(models.device), config.SS_SAMPLER, **shared, **ss_points
        )
        coords = geo_tokens(decode_structure(models, latent) > 0)
    geo_points = point_inputs(scene, scene.cube, config.GEO_MODEL["resolution"])
    # CPU noise keeps the reference's RNG stream; drawing on the GPU breaks parity.
    noise = torch.randn(coords.shape[0], models.geo.latent_channels).to(models.device)
    batch = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).int()
    with autocast():
        slat = sampler.sample(
            models.geo, SparseTensor(feats=noise, coords=batch), config.GEO_SAMPLER,
            **shared, **geo_points,
        )  # fmt: skip
    resolution = config.GEOMETRY_RESOLUTION
    vertices, faces = decode_mesh(models, coords, slat.feats, resolution)
    record = {"geo_tokens": int(len(coords)), "faces": int(len(faces))}
    return Result(vertices, faces, scene.cube, scene.frame, resolution, record)
