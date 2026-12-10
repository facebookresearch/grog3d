# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Texture (opt-in): a repaired mesh -> the texture DiT's PBR SLat on it, baked by
`grog3d.inference.bake` in its own process.

The texture DiT's sampling stage, on the release's own inputs:

* the mesh's O-Voxel in its prep cube (single cube) or in a tile's cube (chunked, clipped
  to it), through the frozen shape encoder; the standardised shape latent is the DiT's
  ``concat_cond``;
* the views' DINOv3 tokens at 512 x 512 (the texture run's features were square) and the
  geometry run's VGGT-Omega camera tokens;
* the views' RGB points packed per voxel of that cube, as the Geo stage packs them.

The DiT was trained on single cubes; chunked texturing runs it per tile, and each tile
bakes the faces nearest its centre.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from typing import Any

import numpy as np
import torch
from grog3d import config
from grog3d.inference import sampler
from grog3d.inference.chunks import Grid, select_tile_views
from grog3d.inference.pipeline import (
    autocast,
    conditioning,
    load_flow,
    load_weights_vae,
    Models,
    point_inputs,
    Scene,
)
from grog3d.models.flow import SLatFlowModel
from grog3d.utils.points import Cube
from grog3d.utils.voxelize import mesh_to_ovoxel
from scipy.spatial import cKDTree
from trellis2_lite.modules.sparse.tensor import SparseTensor


class TextureModels:
    """The texture DiT and the frozen shape encoder, loaded only when texturing."""

    def __init__(self, device: torch.device) -> None:
        weights = config.WEIGHTS
        self.encoder = load_weights_vae(weights["shape_encoder"], device)
        self.flow = load_flow(SLatFlowModel, config.TEX_MODEL, weights["tex"], device)


@dataclasses.dataclass
class Piece:
    """One textured cube: its latents, and the faces it bakes, in the scene frame."""

    shape: SparseTensor  # standardised shape SLat on the 32^3 lattice
    pbr: SparseTensor  # standardised PBR SLat, same coords
    cube: Cube
    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    record: dict[str, Any]

    def arrays(self, frame: torch.Tensor | None) -> dict[str, Any]:
        """The `grog3d.inference.bake` input; ``frame`` rotates the scene frame to camera 0's."""
        return {
            "coords": self.shape.coords[:, 1:].cpu().numpy(),
            "shape": self.shape.feats.float().cpu().numpy(),
            "pbr": self.pbr.feats.float().cpu().numpy(),
            "origin": self.cube.lo.float().cpu().numpy(),
            "side": float(self.cube.side),
            "vertices": self.vertices,
            "faces": self.faces,
            "frame": np.eye(3) if frame is None else frame.double().cpu().numpy(),
        }

    def save(self, path: str, frame: torch.Tensor | None) -> None:
        """`arrays` as an ``.npz`` file, for the bake subprocess."""
        np.savez(path, **self.arrays(frame))


def shape_latent(
    encoder: torch.nn.Module,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    cube: Cube | None = None,
) -> tuple[SparseTensor, Cube]:
    """The mesh's standardised shape SLat and the cube it is in (the prep cube, or ``cube``
    clipped to)."""
    ovoxel = mesh_to_ovoxel(
        vertices, faces, None if cube is None else (cube.lo, cube.side)
    )
    coords, local, intersected = ovoxel.encoder_inputs()
    batch = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1)
    dual = SparseTensor(local, batch)
    z = encoder(dual, dual.replace(intersected))
    mean = torch.tensor(config.SLAT_MEAN, device=z.feats.device)
    std = torch.tensor(config.SLAT_STD, device=z.feats.device)
    return z.replace((z.feats.float() - mean) / std), Cube(
        lo=ovoxel.origin, side=ovoxel.side
    )


def square_scene(models: Models, scene: Scene) -> Scene:
    """``scene`` with its DINOv3 tokens taken at 512 x 512."""
    return dataclasses.replace(
        scene, cond=models.dino(scene.images, square=True)[None].float()
    )


@torch.no_grad()
def sample_piece(
    tex: TextureModels,
    scene: Scene,
    mesh: tuple[torch.Tensor, torch.Tensor],
    seed: int,
    cube: Cube | None = None,
    views: torch.Tensor | None = None,
    camera_tokens: torch.Tensor | None = None,
) -> tuple[SparseTensor, SparseTensor, Cube]:
    """``(shape SLat, sampled PBR SLat, cube)`` of ``mesh`` with ``scene``'s (square)
    conditioning of ``views`` (all, by default)."""
    shape, cube = shape_latent(tex.encoder, *mesh, cube)
    kwargs = {
        **conditioning(scene, views, camera_tokens),
        **point_inputs(scene, cube, int(config.TEX_MODEL["resolution"]), views),
    }
    device = shape.feats.device
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(
        (shape.feats.shape[0], tex.flow.latent_channels),
        generator=generator,
        device=device,
    )
    with autocast():
        pbr = sampler.sample(
            tex.flow,
            shape.replace(noise),
            config.TEX_SAMPLER,
            concat_cond=shape,
            **kwargs,
        )
    return shape, pbr, cube


def texture_single(
    models: Models, tex: TextureModels, scene: Scene, vertices: np.ndarray,
    faces: np.ndarray, seed: int,
) -> list[Piece]:  # fmt: skip
    """The whole mesh (scene frame) textured in its own prep cube."""
    mesh = _tensors(vertices, faces, models.device)
    shape, pbr, cube = sample_piece(tex, square_scene(models, scene), mesh, seed)
    record = {"tokens": int(shape.feats.shape[0]), "cube_lo": cube.lo.tolist(),
              "cube_side": float(cube.side)}  # fmt: skip
    return [Piece(shape, pbr, cube, vertices, faces, record)]


def texture_chunked(
    models: Models, tex: TextureModels, scene: Scene, vertices: np.ndarray,
    faces: np.ndarray, count: int, tiles: list[tuple[int, ...]], seed: int,
) -> list[Piece]:  # fmt: skip
    """The mesh textured per tile of the ``count x 1 x count`` grid: each tile samples on the
    mesh clipped to its cube, with its views (camera tokens of VGGT run with the tile's
    reference first), and bakes the faces whose centroid is nearest its centre."""
    grid = Grid.fit(scene.cube_points, count)
    square = square_scene(models, scene)
    reference_tokens = models.vggt.reference_tokens(scene.pixels)
    cubes = [grid.tile(ijk) for ijk in tiles]
    owner = _nearest_tile(vertices[faces].mean(axis=1), cubes)
    mesh = _tensors(vertices, faces, models.device)
    pieces = []
    for k, cube in enumerate(cubes):
        own = faces[owner == k]
        if not len(own):
            continue
        views, _masks, record = select_tile_views(scene, cube)
        tokens = reference_tokens[int(views[0])]
        shape, pbr, cube = sample_piece(tex, square, mesh, seed, cube, views, tokens)
        record = {"ijk": list(tiles[k]), "tokens": int(shape.feats.shape[0]), **record}
        pieces.append(Piece(shape, pbr, cube, *_submesh(vertices, own), record))
    return pieces


def bake(
    pieces: list[Piece],
    frame: torch.Tensor | None,
    workdir: str,
    path: str,
    kernels: str = "cumesh",
) -> None:
    """Writes the pieces to ``workdir`` and bakes them into the GLB ``path`` (camera 0's
    frame) with `grog3d.inference.bake` in a child process (``kernels``: see
    `grog3d.inference.bake.nearest_surface`)."""
    os.makedirs(workdir, exist_ok=True)
    for k, piece in enumerate(pieces):
        piece.save(os.path.join(workdir, f"piece_{k:03d}.npz"), frame)
    subprocess.run(
        [sys.executable, "-m", "grog3d.inference.bake", workdir, path, kernels],
        check=True,
    )


class Baker:
    """`bake` in this process, with the shape and PBR decoders loaded once (the demo);
    same signature as `bake`, ``workdir`` unused."""

    def __init__(self) -> None:
        from grog3d.inference import bake as bake_module

        self._bake = bake_module
        self.shape_decoder = bake_module._vae(config.WEIGHTS["shape_decoder"])
        self.pbr_decoder = bake_module._vae(config.WEIGHTS["pbr_decoder"])

    def __call__(
        self,
        pieces: list[Piece],
        frame: torch.Tensor | None,
        workdir: str,
        path: str,
        kernels: str = "trellis2-cuda",
    ) -> None:
        arrays = [piece.arrays(frame) for piece in pieces]
        scene = self._bake.bake_pieces(
            self.shape_decoder, self.pbr_decoder, arrays, kernels
        )
        scene.export(path)
        torch.cuda.empty_cache()


def _tensors(
    vertices: np.ndarray, faces: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(vertices, dtype=torch.float32, device=device),
        torch.as_tensor(faces, dtype=torch.int64, device=device),
    )


def _nearest_tile(points: np.ndarray, cubes: list[Cube]) -> np.ndarray:
    """Index of the cube whose centre is nearest each point."""
    centres = np.stack([np.asarray(c.lo.tolist()) + float(c.side) / 2 for c in cubes])
    return cKDTree(centres).query(points, k=1)[1]


def _submesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, local = np.unique(faces, return_inverse=True)
    return vertices[used], local.reshape(faces.shape)
