# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Grog3D Gradio demo: images or a video -> a scene mesh, optionally textured.

    pip install --no-build-isolation -e ".[demo]"
    python app.py            # http://localhost:7860

The models load once at start-up and stay on the GPU. On a Hugging Face ZeroGPU Space
(SPACES_ZERO_GPU set) the GPU is requested per call through `spaces`; elsewhere it is ours.
"""

from __future__ import annotations

import base64
import os
import tempfile
import threading
import time
import traceback

import gradio as gr
from grog3d.demo import (
    check_images,
    CHUNK_CHOICES,
    CUSTOM,
    default_view,
    Demo,
    extract_frames,
    FRAME_CHOICES,
    gpu_duration,
    load_examples,
    load_note,
    MAX_VIDEO_SECONDS,
    parse,
    PRESETS,
    prune_old,
    run_note,
    Settings,
    settings_to_argv,
    upright_images,
    user_message,
    viewer_html,
)
from grog3d.inference import weights
from grog3d.inference.run import run as run_pipeline
from PIL import Image

# `spaces` is installed on every Gradio Space; only ZeroGPU sets SPACES_ZERO_GPU (the check
# spaces/config.py makes). Elsewhere (a dedicated GPU, local runs) the GPU is ours: no wrapper.
if os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true"):
    import spaces
else:
    spaces = None

DEFAULT_PRESET = "Indoor (default)"
HERE = os.path.dirname(os.path.abspath(__file__))
# Example scenes (examples.json + one folder of images each); the Space ships them in examples/
EXAMPLES_DIR = os.environ.get("GROG3D_EXAMPLES", os.path.join(HERE, "examples"))
EXAMPLES = load_examples(EXAMPLES_DIR)
OLIVE = "#6b8e23"  # the project page's Grog3D colour
MASCOT = os.path.join(
    HERE, "assets", "mascot.svg"
)  # original drawing; the Space ships it too


def _mascot_img(size: int = 44) -> str:
    """The mascot as an inline <img> (a data URI: no file route needed), or "" without it."""
    if not os.path.isfile(MASCOT):
        return ""
    with open(MASCOT, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return (f'<img src="data:image/svg+xml;base64,{data}" alt="" width="{size}" height="{size}" '
            'style="display:inline;vertical-align:middle;margin:0 6px 6px 0">')  # fmt: skip


REQUESTS_DIR = os.path.join(tempfile.gettempdir(), "grog3d_demo")
KEEP_REQUESTS_S = 3600  # request folders older than this are deleted
MAX_SEED = 2**31 - 1
INPUT_HEIGHT = 180  # px: the image and video drop zones
# Webcam: the rear camera on phones, unmirrored (a mirrored view would flip the geometry), no microphone.
WEBCAM = gr.WebcamOptions(mirror=False, constraints={
    "video": {"facingMode": {"ideal": "environment"}, "width": {"ideal": 1920}, "height": {"ideal": 1440}},
    "audio": False,
})  # fmt: skip
# Opening a webcam source goes straight to the live camera: click Gradio's "Click to Access Webcam".
HEAD = """<script>
new MutationObserver(() => {
  for (const b of document.querySelectorAll('.input-video button, .webcam-image button')) {
    if (!b.dataset.autoAccess && /access webcam/i.test(b.textContent)) { b.dataset.autoAccess = '1'; b.click(); }
  }
}).observe(document.documentElement, {childList: true, subtree: true});
</script>"""
LOADING_TEXT = "⏳ Loading models… (about 3 minutes after a start; you can upload inputs meanwhile)"
# The first calls of flex_gemm's sparse convolutions autotune its Triton kernels (benchmark
# every config, then compile the winner): ~110 s on an H100, ~220 s on the A100 Space, once per
# process. A dedicated-GPU Space pays it at start-up on the bundled examples instead of on a
# visitor's first request. ZeroGPU has no GPU at start-up, so it is off there.
WARM_UP = (
    os.environ.get(
        "GROG3D_WARMUP",
        "1" if os.environ.get("GROG3D_WEIGHTS_REPO") and spaces is None else "0",
    )
    == "1"
)
_LOADED = threading.Event()
_STATE: dict[str, object] = {
    "demo": None,
    "seconds": None,
    "error": None,
    "stage": None,
}


def _load_models() -> None:
    start = time.time()
    try:
        repo = os.environ.get("GROG3D_WEIGHTS_REPO")  # set on the Hugging Face Space
        if repo:
            _STATE["stage"] = "downloading weights"
            dest = weights.download(repo, os.environ.get("HF_TOKEN"))
            print(
                f"weights from {repo} in {dest} ({time.time() - start:.0f} s)",
                flush=True,
            )
            start = time.time()  # the load note reports model loading only
        _STATE["stage"] = "loading models"
        # ZeroGPU's main process has no GPU: nvdiffrast warms up in the first GPU call instead
        _STATE["demo"] = Demo(preload_texture=True, warm_nvdiffrast=spaces is None)
        _STATE["seconds"] = time.time() - start
        print(f"models loaded in {_STATE['seconds']:.0f} s", flush=True)
        if WARM_UP:
            _STATE["stage"] = "warming up"
            _warm_up(_STATE["demo"])
    except BaseException as e:
        _STATE["error"] = repr(e)
        raise
    finally:
        _LOADED.set()


def _warm_up(demo) -> None:
    """One geometry run on the smallest and on a multi-view example, then one texture run (no
    bake: its CUDA kernels need no tuning), so the tuned kernels cover common token counts.
    A failure here is logged, not fatal: the first request would just be slow."""
    by_views = sorted(EXAMPLES, key=lambda e: len(e.images))
    multi = [e for e in by_views if len(e.images) > 1]
    runs = (
        [(by_views[0], False), *[(e, False) for e in multi[:1]], (by_views[0], True)]
        if by_views
        else []
    )
    for example, texture in runs:
        start = time.time()
        try:
            with tempfile.TemporaryDirectory() as out:
                argv = settings_to_argv(
                    list(example.images), out, Settings(texture=texture)
                )
                run_pipeline(
                    parse(argv), demo.models, demo.texture_models, lambda *_: None
                )
            print(f"warm-up {example.name}{' +texture' if texture else ''}: "
                  f"{time.time() - start:.0f} s", flush=True)  # fmt: skip
        except Exception:
            traceback.print_exc()


if spaces is not None:  # ZeroGPU wants every model placed on CUDA at import time
    _load_models()
else:  # serve the page now and load in the background, so visitors see the status
    threading.Thread(target=_load_models, daemon=True).start()


def status_text() -> str:
    if not _LOADED.is_set():
        if _STATE["stage"] == "downloading weights":
            return (
                "⏳ Downloading the weights (about 25 GB, a few minutes after a start)…"
            )
        if _STATE["stage"] == "warming up":
            return "⏳ Warming up the GPU kernels (a few minutes after a start, once)…"
        return LOADING_TEXT
    if _STATE["error"]:
        return f"Model loading failed: {_STATE['error']}"
    return "✅ " + load_note()


def _settings(texture, chunks, cull, floaters, gravity, seed) -> Settings:
    return Settings(
        texture=bool(texture),
        chunks=int(chunks),
        cull_radius=float(cull or 0),
        drop_floaters=float(floaters or 0),
        gravity=bool(gravity),
        seed=int(seed or 0),
    )


def _duration(images, s, out, progress=None):
    if KERNEL_EXPORT and not os.path.exists(_EXPORTED):
        return EXPORT_DURATION
    if not os.path.exists(_autotune_path()):  # no shipped kernels: this call tunes them
        return UNTUNED_DURATION + gpu_duration(s)
    return gpu_duration(s)


def _gpu_reconstruct(images, s, out, progress):
    """The GPU part of a request (`spaces.GPU` on ZeroGPU): the models, nothing else."""
    start = time.time()
    _no_fa3_off_hopper()
    if spaces is not None and not _STATE.get("nvdiffrast"):
        import nvdiffrast.torch as dr

        dr.RasterizeCudaContext()  # the warm-up skipped at import on ZeroGPU
        _STATE["nvdiffrast"] = True
    if not _LOADED.is_set():
        progress(None, desc="Loading models… (first start, about 3 minutes)")
        _LOADED.wait()
    if _STATE["error"]:
        raise ValueError(f"model loading failed: {_STATE['error']}")
    if spaces is not None:
        _zerogpu_kernels(progress)
    result = _STATE["demo"].reconstruct(
        images, s, out, lambda m: progress(None, desc=m)
    )
    print(f"gpu call: {time.time() - start:.1f} s ({len(images)} views, texture={s.texture}, "
          f"chunks={s.chunks})", flush=True)  # fmt: skip
    return result


def _no_fa3_off_hopper() -> None:
    """xformers enables FlashAttention-3 on any GPU of compute capability >= 9.0, but its FA3
    kernels are Hopper-only (sm_90a): on Blackwell (ZeroGPU's sm_120) the sparse attention
    then fails with "invalid argument". Elsewhere it falls back to FlashAttention-2/CUTLASS."""
    import torch
    from xformers.ops.fmha import dispatch

    if torch.cuda.get_device_capability()[0] != 9:
        dispatch._set_use_fa3(False)


# ZeroGPU has no GPU at start-up, so the kernel tuning `WARM_UP` does there would land on a
# visitor's call. Instead the Space ships the tuned kernels (kernel_cache/, installed by
# space_app.py: flex_gemm's autotune JSON and Triton's compile cache, both from this GPU), and
# every call reloads the JSON, which calls in other worker processes may have extended.
# GROG3D_KERNEL_EXPORT=1 makes the first call tune on the bundled examples and print both
# caches to the Space log, from which the maintainers rebuild kernel_cache/.
KERNEL_EXPORT = os.environ.get("GROG3D_KERNEL_EXPORT") == "1"
_EXPORTED = os.path.join(tempfile.gettempdir(), "grog3d_kernels_exported")
UNTUNED_DURATION = 300  # s: a call that may tune every kernel itself
EXPORT_DURATION = 600  # s: the export call (tuning on the examples, then the request)


def _autotune_path() -> str:
    return os.environ.get("FLEX_GEMM_AUTOTUNE_CACHE_PATH",
                          os.path.expanduser("~/.flex_gemm/autotune_cache.json"))  # fmt: skip


def _zerogpu_kernels(progress) -> None:
    from flex_gemm.utils import load_autotune_cache

    load_autotune_cache()
    if KERNEL_EXPORT and not os.path.exists(_EXPORTED):
        progress(None, desc="Tuning the GPU kernels (kernel export, once)…")
        _warm_up(_STATE["demo"])
        _print_kernels()
        open(_EXPORTED, "w").close()


def _print_kernels(chunk: int = 4000) -> None:
    """Both kernel caches as base64 lines ``KERNELS <file> <i>/<n> <data>`` in the log."""
    import base64
    import hashlib
    import io
    import tarfile

    triton_dir = os.environ.get(
        "TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache")
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        tar.add(triton_dir, arcname="triton")
    with open(_autotune_path(), "rb") as f:
        files = {"autotune_cache.json": f.read(), "triton.tar.xz": buf.getvalue()}
    for name, data in files.items():
        text = base64.b64encode(data).decode()
        parts = [text[i : i + chunk] for i in range(0, len(text), chunk)]
        print(f"KERNELS {name} sha256={hashlib.sha256(data).hexdigest()} parts={len(parts)}",
              flush=True)  # fmt: skip
        for i, part in enumerate(parts):
            print(f"KERNELS {name} {i}/{len(parts)} {part}", flush=True)
    print("KERNELS done", flush=True)


if spaces is not None:
    _gpu_reconstruct = spaces.GPU(duration=_duration)(_gpu_reconstruct)


def reconstruct(tab, files, video, frames, video_frames, texture, chunks, cull, floaters, gravity, seed,
                progress=gr.Progress()):  # fmt: skip
    prune_old(REQUESTS_DIR, KEEP_REQUESTS_S)
    os.makedirs(REQUESTS_DIR, exist_ok=True)
    out = tempfile.mkdtemp(dir=REQUESTS_DIR)
    s = _settings(texture, chunks, cull, floaters, gravity, seed)
    try:  # inputs are checked before any GPU time is requested
        if tab == "Video":
            if not video:
                raise ValueError("upload a video")
            if video_frames and all(os.path.exists(p) for p in video_frames):
                images = list(video_frames)  # the previewed frames, in the chosen order
            else:  # no preview yet (or cleaned up): sample them now
                progress(None, desc="Extracting frames from the video…")
                images = extract_frames(video, int(frames), os.path.join(out, "frames"))
        else:
            images = upright_images(list(files or []), os.path.join(out, "upright"))
        check_images(images)
        parse(settings_to_argv(images, out, s))
        if s.cull_radius > 0 and len(images) == 1:
            gr.Warning("The cull radius is meant for outdoor multi-view captures; "
                       "with a single image it can remove real geometry.")  # fmt: skip
        start = time.time()
        views, downloads = _gpu_reconstruct(
            images, s, os.path.join(out, "result"), progress
        )
    except Exception as e:  # every failure reaches the visitor as a readable message
        if not isinstance(e, ValueError):
            traceback.print_exc()
        raise gr.Error(user_message(e)) from None
    note = run_note(time.time() - start, len(images))
    return viewer_html(views, default_view(s), caption=note), downloads


THUMB_WIDTH = 360  # px: the frame rows show thumbnails; the model gets the full frames


def frame_items(paths: list[str]) -> list[tuple[str, str]]:
    """Gallery items for the sampled frames: a JPEG thumbnail of each (made once), captioned
    ``reference`` for the first and ``frame k`` for the others."""
    items = []
    for i, path in enumerate(paths):
        thumb = os.path.splitext(path)[0] + "_thumb.jpg"
        if not os.path.exists(thumb):
            with Image.open(path) as image:
                image.thumbnail((THUMB_WIDTH, THUMB_WIDTH))
                image.convert("RGB").save(thumb, quality=85)
        items.append((thumb, "reference" if i == 0 else f"frame {i}"))
    return items


def preview_frames(video, frames):
    """The frames a request on ``video`` would use: the row under the video and the frame
    paths, in order (the first is the reference; hidden without a video)."""
    if not video:
        return gr.Gallery(value=[], visible=False), []
    prune_old(REQUESTS_DIR, KEEP_REQUESTS_S)
    os.makedirs(REQUESTS_DIR, exist_ok=True)
    try:
        paths = extract_frames(video, int(frames), tempfile.mkdtemp(dir=REQUESTS_DIR))
    except ValueError as e:
        gr.Warning(user_message(e))
        return gr.Gallery(value=[], visible=False), []
    return gr.Gallery(value=frame_items(paths), visible=True), paths


def make_frame_reference(paths, evt: gr.SelectData):
    """The sampled frames with the clicked one swapped with the first (the reference view)."""
    paths, i = list(paths or []), evt.index
    if not 0 < i < len(paths):
        return gr.update(), gr.update()
    paths[0], paths[i] = paths[i], paths[0]
    return paths, frame_items(paths)


def add_capture(image, files):
    """A webcam capture appended to the images (the webcam is then cleared for the next)."""
    if not image:
        return gr.update(), gr.update()
    return [*(files or []), image], None


def view_items(files):
    """The image order for the gallery under the images (hidden without images)."""
    items = [
        (p, "reference" if i == 0 else f"view {i}") for i, p in enumerate(files or [])
    ]
    return gr.Gallery(value=items, visible=bool(items))


def make_reference(files, evt: gr.SelectData):
    """``files`` with the clicked image swapped with the first one (the reference view)."""
    files, i = list(files or []), evt.index
    if not 0 < i < len(files):
        return gr.update()
    files[0], files[i] = files[i], files[0]
    return files


def _apply_preset(name):
    if name not in PRESETS:
        return [gr.update()] * 5
    p = PRESETS[name]
    return [p.chunks, p.cull_radius, p.drop_floaters, p.gravity, p.seed]


def _load_example(group):
    """Click handler of one examples gallery: its images, the Images tab and its preset."""

    def load(evt: gr.SelectData):
        example = [e for e in EXAMPLES if e.group == group][evt.index]
        return [list(example.images), "Images", gr.Tabs(selected="images"), example.preset,
                *_apply_preset(example.preset)]  # fmt: skip

    return load


OLIVE_HUE = gr.themes.Color(
    c50="#f5f8ec", c100="#e8efd3", c200="#d2e0a8", c300="#b7cc78", c400="#9ab653",
    c500="#7fa035", c600=OLIVE, c700="#557019", c800="#435716", c900="#374715",
    c950="#1d2808", name="olive",
)  # fmt: skip
THEME = gr.themes.Soft(
    primary_hue=OLIVE_HUE, neutral_hue="slate"
).set(
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
    button_primary_background_fill_dark="*primary_600",
    button_primary_background_fill_hover_dark="*primary_500",
    button_primary_text_color="white",
    button_primary_text_color_dark="white",
    checkbox_border_color="#000000",  # Soft's slate default is too faint to see the boxes
    checkbox_border_color_hover="#000000",
    checkbox_border_color_focus="*primary_600",
    checkbox_border_width="1.5px",
)
# Authors line, hidden for now (2026-11-30); to restore, put it back under the title in HEADER:
# [Chinmay Talegaonkar](https://chinmay0301.github.io), [Roman Shapovalov](https://shapovalov.ro/), [Andrea Vedaldi](https://www.robots.ox.ac.uk/~vedaldi/), [Tom Monnier](https://tmonnier.com/) · ***Meta Reality Labs***
HEADER_LINKS = (
    "[**Project Page**](https://chinmay0301.github.io/grog3d/) · [**GitHub**](https://github.com/facebookresearch/grog3d)"
    " · [**Weights**](https://huggingface.co/facebook/grog3d)"
)
HEADER = f"""
# <span class="header-title">{_mascot_img()}*Grog3D*: Complete 3D Scenes from Sparse Views</span> <span class="header-links">{HEADER_LINKS}</span>

One or a few unposed photos (or a video) → a complete scene mesh, optionally textured.<br>
**How to:** upload images or a video, or click an example → **Reconstruct** → explore and download (the first image is the reference view; click a thumbnail to change it).<br>
**Outdoor scenes:** tune the input points with **Cull radius** (drops far points w.r.t. the scene centre, e.g. sky) and **Drop floaters** (drops small stray clusters).
"""
LEGEND = (
    "<div style='background:#2d3748;padding:6px 12px;border-radius:6px;font-size:0.85em;"
    "color:#e2e8f0'>🖱️ <b style='color:#fff'>Drag</b> rotate · <b style='color:#fff'>Scroll</b>"
    " zoom · <b style='color:#fff'>Right-drag</b> pan &nbsp;|&nbsp; 📱 <b style='color:#fff'>1 finger"
    "</b> rotate · <b style='color:#fff'>2 fingers</b> zoom / pan</div>"
)
FOOTER = """
---
⏱️ **Performance:** geometry-only requests with one chunk are the fastest; texture and more chunks take
longer. For batch runs or full resolution, run [locally from GitHub](https://github.com/facebookresearch/grog3d).
"""

CSS = """
#status, #status * {overflow: visible !important}  /* the timer-updated line: never a scroll bar */
#header h1 {margin: 0 0 6px !important; display: flex; flex-wrap: wrap; align-items: center; column-gap: 16px}
#header h1 .header-links {margin-left: auto; font-size: 0.5em; font-weight: 400; white-space: nowrap}  /* links: same row, right */
#header p {margin: 2px 0 !important; line-height: 1.45}
#header a {color: inherit !important}
#header h1 em, #header strong em, #header em strong {color: #6b8e23; font-style: normal}  /* Grog3D, Meta RL: olive */
#status {margin-top: -10px !important}
#status p {margin: 0 !important; font-size: 0.9em}
.examples {padding: 4px !important; margin: 0 !important}
/* Image and video drop zones: [upload icon | webcam icon] centred, "Upload | Capture" under them. */
.input-images-wrap, .input-video .video-container:has(button[aria-label="Upload file"].selected) .upload-container {position: relative}
.input-images button.center .wrap, .input-video .video-container:has(button[aria-label="Upload file"].selected) .upload-container .wrap {
    display: flex !important; flex-direction: column !important; align-items: center; gap: 4px;
    font-size: 0 !important; transform: translate(-44px, -3px); color: var(--color-accent) !important}
.input-images button.center .wrap .icon-wrap, .input-video .video-container:has(button[aria-label="Upload file"].selected) .upload-container .wrap .icon-wrap {
    width: 24px !important; height: 24px !important; margin: 0 !important}
.input-images button.center .wrap .or, .input-video .video-container:has(button[aria-label="Upload file"].selected) .upload-container .wrap .or {display: none}
.input-images button.center .wrap::after, .input-video .video-container:has(button[aria-label="Upload file"].selected) .upload-container .wrap::after {
    content: "Upload"; font-size: 13px}
.input-images-wrap:not(:has(.file-preview-holder))::after, .input-video .video-container:has(button[aria-label="Upload file"].selected) .upload-container::after {
    content: ""; position: absolute; left: 50%; top: 50%; height: 40px; transform: translate(-50%, -50%);
    border-left: 1px solid var(--border-color-primary); pointer-events: none; z-index: 2}
.input-video .video-container:has(button[aria-label="Upload file"].selected) .upload-container {height: 180px !important}
/* video: Gradio's webcam source button, as the right-hand item */
.input-video .video-container:has(button[aria-label="Upload file"].selected) .source-selection {
    position: absolute !important; top: 50%; left: 50%; transform: translate(calc(44px - 50%), calc(3px - 50%));
    border: none !important; background: transparent !important; z-index: 3}
.input-video .source-selection button[aria-label="Upload file"].selected {display: none}  /* the drop zone does it */
.input-video .video-container:has(button[aria-label="Upload file"].selected) .source-selection button[aria-label="Capture from camera"] {
    width: auto !important; height: auto !important; display: flex; flex-direction: column; align-items: center;
    gap: 4px; padding: 0 !important; font-size: 13px; color: var(--color-accent) !important}
.input-video .video-container:has(button[aria-label="Upload file"].selected) .source-selection button[aria-label="Capture from camera"] svg {
    width: 24px !important; height: 24px !important; flex: none}
.input-video .video-container:has(button[aria-label="Upload file"].selected) .source-selection button[aria-label="Capture from camera"]::after {
    content: "Capture"}
.input-video video {max-height: 240px !important; object-fit: contain}
/* the image order: one scrollable row of small thumbnails; the first is the reference */
.views-strip .grid-wrap {height: auto !important; min-height: 0 !important; max-height: none !important;
                         overflow-x: auto !important; overflow-y: hidden !important; padding: 4px !important}
.views-strip .grid-container {grid-auto-flow: column !important; grid-template-columns: none !important;
                              grid-template-rows: none !important; grid-auto-columns: calc((100% - 3 * 8px) / 4) !important;
                              grid-auto-rows: auto !important; gap: 8px !important}
.views-strip .thumbnail-item {aspect-ratio: 4 / 3}
.views-strip label[data-testid="block-label"] {position: static !important; margin: 0 0 4px !important}
.views-strip .gallery-item:first-child .thumbnail-item {outline: 3px solid var(--color-accent) !important;
                                                       outline-offset: -3px}  /* the reference view */
.views-strip .gallery-item:first-child .caption-label {background: var(--color-accent) !important; color: #fff !important;
                                                      font-weight: 600 !important; opacity: 1 !important}
.views-strip .thumbnail-item * {font-size: 11px !important}
/* images: our Capture button (opens the webcam panel), as the right-hand item */
.capture-open {position: absolute !important; top: 50%; left: 50%; transform: translate(calc(44px - 50%), calc(3px - 50%));
               display: flex !important; flex-direction: column; align-items: center; gap: 4px;
               width: auto !important; min-width: 0 !important; z-index: 3; padding: 0 !important;
               background: transparent !important; border: none !important; box-shadow: none !important;
               color: var(--color-accent) !important; font-size: 13px !important; font-weight: 400 !important}
.capture-open::before {  /* Gradio's own webcam icon (as on the video tab), in the text colour */
    content: ""; width: 24px; height: 24px; background: currentColor;
    -webkit-mask: no-repeat center / contain url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M12 2c-4.963 0-9 4.038-9 9c0 3.328 1.82 6.232 4.513 7.79l-2.067 1.378A1 1 0 0 0 6 22h12a1 1 0 0 0 .555-1.832l-2.067-1.378C19.18 17.232 21 14.328 21 11c0-4.962-4.037-9-9-9zm0 16c-3.859 0-7-3.141-7-7c0-3.86 3.141-7 7-7s7 3.14 7 7c0 3.859-3.141 7-7 7z'/><path d='M12 6c-2.757 0-5 2.243-5 5s2.243 5 5 5s5-2.243 5-5s-2.243-5-5-5zm0 8c-1.654 0-3-1.346-3-3s1.346-3 3-3s3 1.346 3 3s-1.346 3-3 3z'/></svg>");
    mask: no-repeat center / contain url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M12 2c-4.963 0-9 4.038-9 9c0 3.328 1.82 6.232 4.513 7.79l-2.067 1.378A1 1 0 0 0 6 22h12a1 1 0 0 0 .555-1.832l-2.067-1.378C19.18 17.232 21 14.328 21 11c0-4.962-4.037-9-9-9zm0 16c-3.859 0-7-3.141-7-7c0-3.86 3.141-7 7-7s7 3.14 7 7c0 3.859-3.141 7-7 7z'/><path d='M12 6c-2.757 0-5 2.243-5 5s2.243 5 5 5s5-2.243 5-5s-2.243-5-5-5zm0 8c-1.654 0-3-1.346-3-3s1.346-3 3-3s3 1.346 3 3s-1.346 3-3 3z'/></svg>")}
.input-images-wrap:has(.file-preview-holder) .capture-open {position: static !important; transform: none;
    flex-direction: row; margin: 4px auto !important}
.examples .grid-container {grid-template-columns: repeat(4, minmax(0, 1fr)) !important}  /* smaller thumbnails */
.examples .thumbnail-item * {font-size: 11px !important}  /* captions fit the smaller thumbnails */
.examples .grid-wrap {padding: 2px !important; min-height: 0 !important; overflow: hidden !important}
"""

with gr.Blocks(title="Grog3D", theme=THEME, css=CSS, head=HEAD,
               delete_cache=(KEEP_REQUESTS_S, KEEP_REQUESTS_S)) as demo:  # fmt: skip
    gr.Markdown(HEADER, elem_id="header")
    status = gr.Markdown(status_text(), elem_id="status")
    tab = gr.State("Images")
    with gr.Row():
        with gr.Column(scale=2):
            gr.Markdown("### Input")
            with gr.Tabs() as tabs:
                with gr.Tab("Images", id="images") as images_tab:
                    with gr.Group(elem_classes="input-images-wrap"):
                        files = gr.File(
                            label="Images (same size; first = reference)",
                            file_count="multiple",
                            file_types=["image"],
                            type="filepath",
                            height=INPUT_HEIGHT,
                            elem_classes="input-images",
                        )
                        capture_open = gr.Button("Capture", elem_classes="capture-open")
                    webcam = gr.Image(
                        label="Webcam: each capture is added to the images", sources=["webcam"],
                        type="filepath", visible=False, height=260, webcam_options=WEBCAM,
                        elem_classes="webcam-image",
                    )  # fmt: skip
                    capture_done = gr.Button("Done capturing", visible=False, size="sm")
                    views = gr.Gallery(
                        label="Click an image to make it the reference view", columns=4, height="auto",
                        allow_preview=False, object_fit="cover", visible=False, elem_classes="views-strip",
                    )  # fmt: skip
                with gr.Tab("Video", id="video") as video_tab:
                    # no max_length: its ffprobe check fails on N/A durations; extract_frames checks
                    video = gr.Video(
                        label=f"Video (at most {MAX_VIDEO_SECONDS // 60} min; a 10–30 s pan is enough)",
                        webcam_options=WEBCAM,
                        elem_classes="input-video",
                    )
                    frames = gr.Radio(
                        list(FRAME_CHOICES), value=4, label="Frames, uniformly sampled"
                    )
                    sampled = gr.Gallery(
                        label="Sampled frames: click one to make it the reference view", columns=4,
                        height="auto", allow_preview=False, object_fit="cover", visible=False,
                        elem_classes="views-strip",
                    )  # fmt: skip
                    video_frames = gr.State(
                        []
                    )  # the sampled frame paths, reference first
            gr.Markdown("### Inference Settings")
            with gr.Row(equal_height=True):
                preset = gr.Dropdown(
                    [*PRESETS, CUSTOM],
                    value=DEFAULT_PRESET,
                    label="Preset",
                    scale=3,
                    min_width=160,
                )
                texture = gr.Checkbox(
                    label="Texture (fast bake)", value=False, scale=2, min_width=120
                )
            with gr.Row(equal_height=True):
                chunks = gr.Dropdown(
                    list(CHUNK_CHOICES),
                    value=1,
                    label="Chunks",
                    info="N×N chunks",
                    min_width=90,
                )
                cull = gr.Number(
                    value=0,
                    minimum=0,
                    label="Cull radius",
                    info="outdoor: 3",
                    min_width=90,
                )
                floaters = gr.Number(
                    value=0,
                    minimum=0,
                    maximum=0.99,
                    label="Drop floaters",
                    info="outdoor: 0.01",
                    min_width=90,
                )
            with gr.Accordion("More settings", open=False), gr.Row(equal_height=True):
                seed = gr.Number(
                    value=0,
                    precision=0,
                    minimum=0,
                    maximum=MAX_SEED,
                    label="Seed",
                    min_width=90,
                )
                gravity = gr.Checkbox(
                    label="Gravity-aligned frame", value=False, min_width=120
                )
            run_button = gr.Button("🏗️ Reconstruct", variant="primary", size="lg")
            galleries = {}
            if EXAMPLES:
                gr.Markdown(
                    "### 📁 Examples\n*Click an example to load its images and settings; "
                    "the number is the count of input views.*"
                )
                for group in ("Indoor", "Outdoor"):
                    items = [e for e in EXAMPLES if e.group == group]
                    if items:
                        galleries[group] = gr.Gallery(
                            [(e.images[0], e.name) for e in items],
                            label=group,
                            columns=4,
                            height="auto",
                            allow_preview=False,
                            object_fit="cover",
                            elem_classes="examples",
                        )
        with gr.Column(scale=3):
            gr.Markdown("### Output")
            viewer = gr.HTML(
                "<div style='height:560px;display:flex;align-items:center;justify-content:center;"
                "background:#f4f5f7;border-radius:8px;color:#5b6270'>The scene appears here.</div>"
            )
            gr.HTML(LEGEND)
            downloads = gr.File(label="Downloads", file_count="multiple")
    gr.Markdown(FOOTER)

    images_tab.select(lambda: "Images", None, tab)
    capture_open.click(lambda: (gr.Image(visible=True), gr.Button(visible=True), gr.Button(visible=False)),
                       None, [webcam, capture_done, capture_open])  # fmt: skip
    capture_done.click(lambda: (gr.Image(value=None, visible=False), gr.Button(visible=False),
                                gr.Button(visible=True)), None, [webcam, capture_done, capture_open])  # fmt: skip
    webcam.change(add_capture, [webcam, files], [files, webcam])
    files.change(view_items, files, views, show_progress="hidden")
    views.select(make_reference, files, files)
    sampled.select(make_frame_reference, video_frames, [video_frames, sampled])
    video_tab.select(lambda: "Video", None, tab)
    for trigger in (
        video.change,
        frames.change,
    ):  # CPU only: not queued behind reconstructions
        trigger(
            preview_frames,
            [video, frames],
            [sampled, video_frames],
            concurrency_limit=4,
        )
    advanced = [chunks, cull, floaters, gravity, seed]
    preset.input(_apply_preset, preset, advanced)
    for field in advanced:
        field.input(lambda: CUSTOM, None, preset)
    for group, examples_gallery in galleries.items():
        examples_gallery.select(
            _load_example(group), None, [files, tab, tabs, preset, *advanced]
        )
    run_button.click(
        reconstruct,
        [
            tab,
            files,
            video,
            frames,
            video_frames,
            texture,
            chunks,
            cull,
            floaters,
            gravity,
            seed,
        ],
        [viewer, downloads],
    )
    timer = gr.Timer(3)
    timer.tick(status_text, None, status, show_progress="hidden")
    demo.load(status_text, None, status, show_progress="hidden")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        ssr_mode=False,  # Spaces default to SSR, whose sanitizer strips the header's inline HTML
        max_file_size="500mb",
        allowed_paths=[REQUESTS_DIR, EXAMPLES_DIR],
    )
