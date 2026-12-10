# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""``grog3d``: unposed multi-view images -> a scene mesh in camera 0's frame.

    grog3d IMAGES... --out DIR [--chunks N] [--gravity] [--texture] [--seed S]
        [--cull-radius R] [--drop-floaters MIN_FRAC] [--weights DIR]

The first image is the reference: its camera is the output frame (OpenCV axes, VGGT-Omega
units). Always writes the single-cube reconstruction; ``--chunks N`` adds the ``N x 1 x N``
tiled reconstruction guided by it. Each mesh is written raw and repaired; with
``--texture`` each repaired mesh is also textured (``*_textured.glb``). The texture DiT was
trained on single cubes, so the single-cube texture is the reliable one; chunked meshes are
textured per tile. ``--cull-radius`` and ``--drop-floaters`` filter VGGT's points for
outdoor and unbounded scenes; both are off by default (see the README).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Callable

import numpy as np
import torch
import trimesh
from grog3d import config
from grog3d.inference.chunks import reconstruct_chunked
from grog3d.inference.pipeline import (
    Models,
    prepare_scene,
    reconstruct_single,
    Result,
    Scene,
    to_scene,
)
from grog3d.inference.postprocess import repair, repair_tiles
from grog3d.inference.texture import (
    bake,
    Piece,
    texture_chunked,
    texture_single,
    TextureModels,
)
from grog3d.inference.weights import ENV as WEIGHTS_ENV
from grog3d.utils.points import Cube

logger: logging.Logger = logging.getLogger(__name__)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def image_paths(inputs: list[str]) -> list[str]:
    """``inputs`` in order, a directory expanding to its images sorted by name."""
    paths = []
    for item in inputs:
        if os.path.isdir(item):
            names = sorted(
                n for n in os.listdir(item) if n.lower().endswith(IMAGE_SUFFIXES)
            )
            paths += [os.path.join(item, n) for n in names]
        else:
            paths.append(item)
    if not paths:
        raise ValueError("no input images")
    return paths


def write(
    result: Result, out: str, name: str
) -> tuple[dict[str, object], trimesh.Trimesh]:
    """Writes ``name.ply`` and the repaired ``name_repaired.ply``; returns their record and
    the repaired mesh in the scene frame."""
    mesh = result.mesh()
    trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(
        f"{out}/{name}.ply"
    )
    if result.tile_boxes is None:
        fixed = repair(
            result.vertices, result.faces, result.geometry_resolution,
            config.POSTPROCESS_FACES,
        )  # fmt: skip
    else:
        fixed = repair_tiles(
            result.vertices, result.faces, result.geometry_resolution,
            config.POSTPROCESS_FACES, result.tile_boxes,
        )  # fmt: skip
    scene = to_scene(np.asarray(fixed.vertices, np.float64), result.cube, None)
    vertices = to_scene(
        np.asarray(fixed.vertices, np.float64), result.cube, result.frame
    )
    trimesh.Trimesh(vertices, fixed.faces, process=False).export(
        f"{out}/{name}_repaired.ply"
    )
    logger.info(
        "%s: %d faces, %d after repair", name, len(mesh.faces), len(fixed.faces)
    )
    record = {**result.record, "repaired_faces": len(fixed.faces), **_cube(result.cube)}
    return record, trimesh.Trimesh(scene, fixed.faces, process=False)


def _cube(cube: Cube) -> dict[str, object]:
    return {"cube_lo": cube.lo.tolist(), "cube_side": float(cube.side)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, validated."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "images", nargs="+", help="image files or directories; first = reference"
    )
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument(
        "--chunks",
        type=int,
        metavar="N",
        help="also reconstruct on an N x 1 x N grid of tiles (N along x and z, one vertically)",
    )
    parser.add_argument(
        "--gravity", action="store_true", help="run in a gravity-aligned frame"
    )
    parser.add_argument(
        "--texture", action="store_true", help="also texture the repaired meshes"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--bake-kernels",
        choices=("cumesh", "trellis2-cuda"),
        default="cumesh",
        help="--texture: kernels of the texture bake's UV unwrap and texel lookup. cumesh "
        "(default) is the reference path; trellis2-cuda uses the TRELLIS.2 CUDA port's "
        "parallel UV atlas and GPU BVH (faster, different atlas layout)",
    )
    parser.add_argument(
        "--weights",
        metavar="DIR",
        help="weights directory (default: $GROG3D_WEIGHTS, else ~/.cache/grog3d)",
    )
    parser.add_argument(
        "--cull-radius",
        type=float,
        metavar="R",
        help="outdoor/unbounded scenes: drop VGGT points R or more median distances "
        "from the median point (ETH3D recipe: 3); off by default, not for indoor scenes",
    )
    parser.add_argument(
        "--drop-floaters",
        type=float,
        metavar="MIN_FRAC",
        help="outdoor/unbounded scenes: drop disconnected pieces holding < MIN_FRAC of "
        "the confident VGGT points (ETH3D recipe: 0.01); off by default",
    )
    args = parser.parse_args(argv)
    if args.chunks is not None and args.chunks < 2:
        parser.error("--chunks needs N >= 2 (N = 1 is the single cube)")
    if args.cull_radius is not None and args.cull_radius <= 0:
        parser.error("--cull-radius needs R > 0")
    if args.drop_floaters is not None and not 0 < args.drop_floaters < 1:
        parser.error("--drop-floaters needs 0 < MIN_FRAC < 1")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # Our progress at INFO; other libraries (e.g. VGGT-Omega's per-layer RoPE settings) only
    # warn and error.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("grog3d").setLevel(logging.INFO)
    os.makedirs(args.out, exist_ok=True)
    if args.weights is not None:
        # An environment variable, so the bake subprocess resolves the same directory.
        os.environ[WEIGHTS_ENV] = os.path.abspath(os.path.expanduser(args.weights))
    models = Models(torch.device("cuda"))
    run(args, models, lambda: TextureModels(models.device), bake)


def run(
    args: argparse.Namespace,
    models: Models,
    texture_models: Callable[[], TextureModels],
    bake_fn: Callable[[list[Piece], torch.Tensor | None, str, str, str], None],
    stage: Callable[[str], None] | None = None,
    on_scene: Callable[[Scene], None] | None = None,
) -> dict[str, object]:
    """One reconstruction with loaded ``models``: writes the meshes (and, with
    ``--texture``, the GLBs baked by ``bake_fn``, which has `texture.bake`'s signature) and
    ``run.json`` to ``args.out``; returns the record. ``texture_models`` is called only
    with ``--texture``. ``stage`` is told what starts next (the demo's progress text);
    ``on_scene`` gets the prepared scene (the demo's point view)."""
    stage = stage or (lambda _: None)
    paths = image_paths(args.images)
    stage("Running VGGT-Ω and DINOv3 on the views…")
    scene = prepare_scene(
        models, paths, args.gravity, args.cull_radius, args.drop_floaters
    )
    if scene.point_filters:
        logger.info("point filters: %s", json.dumps(scene.point_filters))
    logger.info("%d views, cube side %.3f", scene.num_views, float(scene.cube.side))
    if on_scene is not None:
        on_scene(scene)
    stage("Running Grog3D: sparse structure, then geometry…")
    single = reconstruct_single(models, scene, args.seed)
    record: dict[str, object] = {
        "images": paths,
        "seed": args.seed,
        "gravity_frame": None if scene.frame is None else scene.frame.tolist(),
        "point_filters": scene.point_filters,
    }
    stage("Repairing the mesh…")
    record["single"], meshes = write(single, args.out, "single")
    to_texture = {"single": (meshes, None)}
    if args.chunks is not None:
        name = f"chunks{args.chunks}"
        stage(f"Running Grog3D on {args.chunks}x1x{args.chunks} chunks…")
        chunked = reconstruct_chunked(
            models, scene, single.mesh(), args.chunks, args.seed
        )
        record[name], repaired = write(chunked, args.out, name)
        tiles = [tuple(t["ijk"]) for t in chunked.record["tiles"]]
        to_texture[name] = (repaired, tiles)
    if args.texture:
        tex = texture_models()
        for name, (mesh, tiles) in to_texture.items():
            stage(f"Texturing the {name} mesh (Grog3D texture model)…")
            pieces = _texture(models, tex, scene, mesh, args, tiles)
            stage(f"Baking the {name} texture…")
            bake_fn(pieces, scene.frame, f"{args.out}/{name}_texture",
                    f"{args.out}/{name}_textured.glb", args.bake_kernels)  # fmt: skip
            record[name]["texture"] = [piece.record for piece in pieces]
    with open(f"{args.out}/run.json", "w") as f:
        json.dump(record, f, indent=2)
    return record


def _texture(
    models: Models, tex: TextureModels, scene: Scene, mesh: trimesh.Trimesh,
    args: argparse.Namespace, tiles: list[tuple[int, ...]] | None,
) -> list[Piece]:  # fmt: skip
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if tiles is None:
        return texture_single(models, tex, scene, vertices, faces, args.seed)
    return texture_chunked(
        models, tex, scene, vertices, faces, args.chunks, tiles, args.seed
    )


if __name__ == "__main__":
    main()
