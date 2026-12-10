# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The Gradio demo's logic (`app.py` holds only the UI): input checks, video frame sampling,
the demo settings mapped onto the ``grog3d`` command line, and `Demo`, which keeps the models
loaded across requests."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import os
from typing import Callable

import numpy as np
import torch
import trimesh
from grog3d.demo.viewer import viewer_html  # noqa: F401  (re-exported for app.py)
from grog3d.inference.pipeline import Models
from grog3d.inference.run import parse_args, run
from grog3d.inference.texture import Baker, TextureModels
from PIL import Image

MAX_IMAGES = 16
MAX_VIDEO_SECONDS = 120
FRAME_CHOICES = (1, 4, 8, 16)
CHUNK_CHOICES = (1, 2, 3, 4)
CUSTOM = "Custom"
# OpenCV camera axes (x right, y down, z forward) -> glTF (y up, z towards the viewer).
DISPLAY_TRANSFORM: np.ndarray = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclasses.dataclass(frozen=True)
class Settings:
    """One request's options; 0 turns a point filter off."""

    texture: bool = False
    chunks: int = 1
    cull_radius: float = 0.0
    drop_floaters: float = 0.0
    gravity: bool = False
    seed: int = 0


PRESETS: dict[str, Settings] = {
    "Indoor (default)": Settings(),
    "Outdoor (ETH3D)": Settings(cull_radius=3.0, drop_floaters=0.01),
}


def sample_indices(num_frames: int, n: int) -> list[int]:
    """``n`` frame indices spread uniformly over ``num_frames``, first and last included;
    all frames when there are fewer than ``n``."""
    if num_frames < 1:
        raise ValueError("the video has no frames")
    if num_frames <= n:
        return list(range(num_frames))
    return [int(i) for i in np.round(np.linspace(0, num_frames - 1, n))]


def extract_frames(video: str, n: int, out_dir: str) -> list[str]:
    """Saves ``n`` uniformly spaced frames of ``video`` (`sample_indices`) as PNGs in
    ``out_dir``, in time order; decodes one frame at a time. The last frame is never used
    (unless it is the only one): recordings often end on an incomplete frame. Truncated
    videos can also decode fewer frames than were counted: the frames are then re-picked
    from the decodable part."""
    import cv2

    capture = cv2.VideoCapture(video)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        limit = fps * MAX_VIDEO_SECONDS if fps > 0 else float("inf")
        num_frames = 0  # counted: CAP_PROP_FRAME_COUNT is unreliable for many codecs
        while num_frames <= limit and capture.grab():
            num_frames += 1
    finally:
        capture.release()
    if num_frames == 0:
        raise ValueError("could not read any frame of the video")
    if num_frames > limit:
        raise ValueError(f"the video is too long; use at most {MAX_VIDEO_SECONDS} s")
    if num_frames > 1:
        num_frames -= 1  # the last frame is often incomplete in (browser) recordings
    os.makedirs(out_dir, exist_ok=True)
    while num_frames > 0:
        wanted = sample_indices(num_frames, n)
        paths, decoded = _save_frames(video, wanted, out_dir)
        if len(paths) == len(wanted):
            return paths
        num_frames = decoded  # the reading pass ended early: re-pick from what decodes
    raise ValueError("could not read the frames of the video")


def _save_frames(video: str, wanted: list[int], out_dir: str) -> tuple[list[str], int]:
    """Saves frames ``wanted`` (sorted) of ``video`` as ``frame_000.png``, ...; returns the
    paths and the number of frames decoded before the first failure (or the end)."""
    import cv2

    paths = []
    capture = cv2.VideoCapture(video)
    capture.set(
        cv2.CAP_PROP_ORIENTATION_AUTO, 1
    )  # upright frames for rotated (phone) videos
    try:
        for index in range(wanted[-1] + 1):
            if not capture.grab():
                return paths, index
            if index in wanted:
                ok, frame = capture.retrieve()
                if not ok:
                    return paths, index
                path = os.path.join(out_dir, f"frame_{len(paths):03d}.png")
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(path)
                paths.append(path)
    finally:
        capture.release()
    return paths, wanted[-1] + 1


def upright_images(paths: list[str], out_dir: str) -> list[str]:
    """``paths`` with each EXIF-rotated image (e.g. a portrait phone photo, stored
    landscape plus an orientation tag) saved upright as a PNG in ``out_dir``; images
    without a rotation, or unreadable ones (left to `check_images`), keep their path."""
    from PIL import ImageOps

    result = []
    for i, path in enumerate(paths):
        try:
            with Image.open(path) as image:
                rotated = image.getexif().get(0x0112, 1) not in (0, 1)
                if rotated:
                    os.makedirs(out_dir, exist_ok=True)
                    path = os.path.join(out_dir, f"upright_{i:03d}.png")
                    ImageOps.exif_transpose(image).convert("RGB").save(path)
        except OSError:
            pass
        result.append(path)
    return result


def check_images(paths: list[str]) -> None:
    """Raises `ValueError` unless there are 1 to `MAX_IMAGES` images of one size."""
    if not paths:
        raise ValueError("upload at least one image")
    if len(paths) > MAX_IMAGES:
        raise ValueError(f"upload at most {MAX_IMAGES} images (got {len(paths)})")
    sizes = []
    for path in paths:
        try:
            with Image.open(path) as image:
                size = image.size
        except OSError:
            name = os.path.basename(path)
            raise ValueError(
                f"cannot read {name} as an image (use PNG or JPEG)"
            ) from None
        if size not in sizes:
            sizes.append(size)
    if len(sizes) > 1:
        listed = ", ".join(f"{w}x{h}" for w, h in sizes)
        raise ValueError(f"all images must have the same size (got {listed})")


EXAMPLE_GROUPS = ("Indoor", "Outdoor")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


@dataclasses.dataclass(frozen=True)
class Example:
    """One clickable example: its caption, gallery group, images and preset name."""

    name: str
    group: str
    images: tuple[str, ...]
    preset: str


def load_examples(folder: str) -> list[Example]:
    """The examples listed in ``folder/examples.json`` (a list of ``{"dir", "name", "group",
    "preset"?}``), in that order; each uses the sorted images in ``folder/dir``. No manifest
    gives no examples. Raises `ValueError` for an unknown group or preset, or images that
    `check_images` rejects."""
    manifest = os.path.join(folder, "examples.json")
    if not os.path.isfile(manifest):
        return []
    with open(manifest) as f:
        entries = json.load(f)
    examples = []
    for entry in entries:
        name, group = entry["name"], entry["group"]
        preset = entry.get("preset", next(iter(PRESETS)))
        if group not in EXAMPLE_GROUPS:
            raise ValueError(f"example {name!r}: group must be one of {EXAMPLE_GROUPS}")
        if preset not in PRESETS:
            raise ValueError(f"example {name!r}: unknown preset {preset!r}")
        sub = os.path.join(folder, entry["dir"])
        images = sorted(
            os.path.join(sub, f)
            for f in os.listdir(sub)
            if f.lower().endswith(IMAGE_SUFFIXES)
        )
        check_images(images)
        examples.append(Example(name, group, tuple(images), preset))
    return examples


def settings_to_argv(images: list[str], out: str, s: Settings) -> list[str]:
    """The ``grog3d`` command line for ``s``; texture always uses the fast bake."""
    argv = [*images, "--out", out, "--seed", str(s.seed)]
    if s.texture:
        argv += ["--texture", "--bake-kernels", "trellis2-cuda"]
    if s.chunks >= 2:
        argv += ["--chunks", str(s.chunks)]
    if s.gravity:
        argv.append("--gravity")
    if s.cull_radius > 0:
        argv += ["--cull-radius", str(float(s.cull_radius))]
    if s.drop_floaters > 0:
        argv += ["--drop-floaters", str(float(s.drop_floaters))]
    return argv


def parse(argv: list[str]) -> argparse.Namespace:
    """`grog3d.inference.run.parse_args`, raising `ValueError` instead of exiting."""
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            return parse_args(argv)
    except SystemExit:
        raise ValueError(stderr.getvalue().strip().splitlines()[-1]) from None


def user_message(error: BaseException) -> str:
    """What the page shows for a failed request."""
    if isinstance(error, ValueError):
        return str(error)
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return "The GPU ran out of GPU memory: try fewer views, fewer chunks, or no texture."
    return f"{type(error).__name__}: {error}"


def prune_old(root: str, max_age_s: float) -> None:
    """Deletes the entries of ``root`` last modified more than ``max_age_s`` ago."""
    import shutil
    import time

    if not os.path.isdir(root):
        return
    cutoff = time.time() - max_age_s
    for name in os.listdir(root):
        path = os.path.join(root, name)
        try:
            if os.path.getmtime(path) < cutoff:
                shutil.rmtree(path, ignore_errors=True) if os.path.isdir(
                    path
                ) else os.remove(path)
        except OSError:
            pass


def gpu_duration(s: Settings) -> int:
    """Seconds of GPU to request (ZeroGPU): a rough per-request budget, growing with the
    number of tiles; placeholder costs to recalibrate from measured timings."""
    base, per_tile = (120, 90) if s.texture else (60, 30)
    return base + (s.chunks**2 - 1) * per_tile


def load_note() -> str:
    """The page's note once the models are loaded."""
    return "Models are loaded. Inference times exclude model loading."


def run_note(seconds: float, views: int) -> str:
    """The caption under a finished request (the banner says it excludes model loading)."""
    noun = "view" if views == 1 else "views"
    return f"Done in {seconds:.1f} s from {views} {noun}."


def display_glb(src: str, dst: str) -> str:
    """``src`` (a mesh ``.ply`` or a textured ``.glb``, OpenCV axes) as a GLB at ``dst``
    rotated to glTF's Y-up, for the viewer only; returns ``dst``."""
    geometry = trimesh.load(src, process=False)
    geometry.apply_transform(DISPLAY_TRANSFORM)
    geometry.export(dst)
    return dst


VIEW_MODES = ("Textured", "Clay", "Normals", "VGGT points")
# The project page's and viz3d's clay (three.js MeshStandardMaterial 0xb4b8bd, roughness 0.9,
# metalness 0, double-sided) and normal (MeshNormalMaterial, double-sided) views.
CLAY_RGBA = (180, 184, 189, 255)
CLAY_ROUGHNESS = 0.9
UNLIT = "KHR_materials_unlit"
MAX_VIEW_POINTS = 500_000


def _display_mesh(src: str) -> trimesh.Trimesh:
    mesh = trimesh.load(src, force="mesh", process=False)
    mesh.apply_transform(DISPLAY_TRANSFORM)
    return mesh


def _set_material(path: str, material: dict[str, object]) -> None:
    """Rewrites the GLB at ``path`` so every primitive uses ``material`` (trimesh cannot
    write double-sided or unlit materials)."""
    import json
    import struct

    with open(path, "rb") as f:
        data = f.read()
    json_length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + json_length])
    rest = data[20 + json_length :]  # the BIN chunk, unchanged
    gltf["materials"] = [material]
    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            primitive["material"] = 0
    if UNLIT in material.get("extensions", {}):
        gltf["extensionsUsed"] = sorted({*gltf.get("extensionsUsed", []), UNLIT})
    chunk = json.dumps(gltf, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    header = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(chunk) + len(rest))
    with open(path, "wb") as f:
        f.write(header + struct.pack("<I4s", len(chunk), b"JSON") + chunk + rest)


def clay_glb(src: str, dst: str) -> str:
    """``src``'s mesh as the reference viewers' clay: matte, double-sided, smooth normals,
    Y-up GLB at ``dst``."""
    mesh = _display_mesh(src)
    mesh.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=CLAY_RGBA,
            metallicFactor=0.0,
            roughnessFactor=CLAY_ROUGHNESS,
        )
    )
    mesh.export(dst, include_normals=True)
    _set_material(dst, {
        "pbrMetallicRoughness": {"baseColorFactor": [c / 255 for c in CLAY_RGBA],
                                 "metallicFactor": 0.0, "roughnessFactor": CLAY_ROUGHNESS},
        "doubleSided": True,
    })  # fmt: skip
    return dst


def scene_points(
    view_points: torch.Tensor, rgb: torch.Tensor, frame: torch.Tensor | None
) -> tuple[np.ndarray, np.ndarray]:
    """The confident VGGT points (finite entries of ``view_points``, scene frame) and their
    colours, in camera 0's frame (undoing the gravity rotation, as `to_scene` does)."""
    points = view_points.reshape(-1, 3).double().cpu().numpy()
    colours = rgb.reshape(-1, 3).float().cpu().numpy()
    keep = np.isfinite(points).all(1)
    points, colours = points[keep], colours[keep]
    if frame is not None:
        points = points @ frame.double().cpu().numpy()
    return points, colours


def points_glb(
    points: np.ndarray, colours: np.ndarray, dst: str, max_points: int = MAX_VIEW_POINTS
) -> str:
    """A coloured point cloud GLB (Y-up) at ``dst``, evenly subsampled to ``max_points``."""
    if len(points) > max_points:
        index = np.round(np.linspace(0, len(points) - 1, max_points)).astype(int)
        points, colours = points[index], colours[index]
    homogeneous = np.c_[points, np.ones(len(points))] @ DISPLAY_TRANSFORM.T
    rgba = np.c_[np.clip(colours * 255, 0, 255), np.full(len(points), 255)].astype(
        np.uint8
    )
    trimesh.Scene(trimesh.PointCloud(homogeneous[:, :3], colors=rgba)).export(dst)
    _set_material(dst, {"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
                        "extensions": {UNLIT: {}}})  # fmt: skip
    return dst


def default_view(s: Settings) -> str:
    return "Textured" if s.texture else "Clay"


def result_files(out: str, s: Settings) -> tuple[str, list[str]]:
    """The output to show (the chunked mesh when chunking, textured when texturing) and
    every output file that exists, in a fixed order."""
    names = ["single"] + ([f"chunks{s.chunks}"] if s.chunks >= 2 else [])
    shown = f"{names[-1]}_textured.glb" if s.texture else f"{names[-1]}_repaired.ply"
    files = [f"{n}{suffix}" for n in names
             for suffix in (".ply", "_repaired.ply", "_textured.glb")] + ["run.json"]  # fmt: skip
    downloads = [
        os.path.join(out, f) for f in files if os.path.exists(os.path.join(out, f))
    ]
    return os.path.join(out, shown), downloads


class Demo:
    """The models, loaded once; the texture models and bake decoders at start-up with
    ``preload_texture``, else on first use."""

    def __init__(
        self,
        device: str = "cuda",
        preload_texture: bool = False,
        warm_nvdiffrast: bool = True,
    ) -> None:
        self.models = Models(torch.device(device))
        self._texture_models: TextureModels | None = None
        self._baker: Baker | None = None
        if preload_texture:  # the first textured request then skips ~80 s of loading
            self.texture_models()
            self._baker = Baker()
        if preload_texture and warm_nvdiffrast:
            import nvdiffrast.torch as dr

            dr.RasterizeCudaContext()  # builds/loads nvdiffrast's JIT plugin now, not mid-request

    def texture_models(self) -> TextureModels:
        if self._texture_models is None:
            self._texture_models = TextureModels(self.models.device)
        return self._texture_models

    def bake(self, *args: object) -> None:
        if self._baker is None:
            self._baker = Baker()
        self._baker(*args)

    def reconstruct(
        self,
        images: list[str],
        s: Settings,
        out: str,
        stage: Callable[[str], None] | None = None,
    ) -> tuple[dict[str, str], list[str]]:
        """Runs one request into ``out``; returns the viewer's GLBs (`viewer_html`'s
        ``files``) and the download files. ``stage`` gets the progress text."""
        stage = stage or (lambda _: None)
        points: list[tuple[np.ndarray, np.ndarray]] = []
        try:
            check_images(images)
            args = parse(settings_to_argv(images, out, s))
            os.makedirs(out, exist_ok=True)
            run(args, self.models, self.texture_models, self.bake, stage,
                lambda scene: points.append(
                    scene_points(scene.view_points, scene.rgb, scene.frame)))  # fmt: skip
            stage("Preparing the viewer…")
            shown, downloads = result_files(out, s)
            repaired = shown.replace("_textured.glb", "_repaired.ply")
            views = {
                "mesh": clay_glb(repaired, os.path.join(out, "view_mesh.glb")),
                "points": points_glb(*points[0], os.path.join(out, "view_points.glb")),
            }
            if s.texture:
                views["textured"] = display_glb(
                    shown, os.path.join(out, "view_textured.glb")
                )
            return views, downloads
        except BaseException:
            torch.cuda.empty_cache()
            raise
