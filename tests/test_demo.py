# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import json

import numpy as np
import pytest
from grog3d.demo import (
    check_images,
    DISPLAY_TRANSFORM,
    Example,
    gpu_duration,
    load_examples,
    parse,
    PRESETS,
    sample_indices,
    Settings,
    settings_to_argv,
)
from PIL import Image


def _png(path, size):
    Image.new("RGB", size).save(path)
    return str(path)


def test_sample_indices():
    assert sample_indices(100, 4) == [0, 33, 66, 99]
    assert sample_indices(100, 1) == [0]
    assert sample_indices(3, 8) == [0, 1, 2]
    assert sample_indices(16, 16) == list(range(16))


def test_sample_indices_rejects_empty():
    with pytest.raises(ValueError):
        sample_indices(0, 4)


def test_default_preset_matches_plain_cli():
    argv = settings_to_argv(["a.png", "b.png"], "/o", PRESETS["Indoor (default)"])
    assert argv == ["a.png", "b.png", "--out", "/o", "--seed", "0"]


def test_outdoor_preset_and_options():
    s = dataclasses.replace(
        PRESETS["Outdoor (ETH3D)"], texture=True, chunks=2, gravity=True, seed=3
    )
    assert settings_to_argv(["a.png"], "/o", s) == [
        "a.png", "--out", "/o", "--seed", "3",
        "--texture", "--bake-kernels", "trellis2-cuda",
        "--chunks", "2", "--gravity",
        "--cull-radius", "3.0", "--drop-floaters", "0.01",
    ]  # fmt: skip


def test_chunks_one_passes_no_flag():
    assert "--chunks" not in settings_to_argv(["a.png"], "/o", Settings(chunks=1))


def test_parse_accepts_default_settings():
    args = parse(settings_to_argv(["a.png"], "/o", Settings(texture=True)))
    assert args.texture and args.bake_kernels == "trellis2-cuda"
    assert args.chunks is None


def test_parse_rejects_bad_settings_with_valueerror():
    with pytest.raises(ValueError, match="drop-floaters"):
        parse(settings_to_argv(["a.png"], "/o", Settings(drop_floaters=1.0)))


def test_check_images_size_mismatch(tmp_path):
    p1 = _png(tmp_path / "a.png", (64, 48))
    p2 = _png(tmp_path / "b.png", (48, 64))
    with pytest.raises(ValueError, match="64x48.*48x64|48x64.*64x48"):
        check_images([p1, p2])


def test_check_images_limits(tmp_path):
    p1 = _png(tmp_path / "a.png", (64, 48))
    check_images([p1, p1])
    with pytest.raises(ValueError):
        check_images([])
    with pytest.raises(ValueError, match="16"):
        check_images([p1] * 17)


def test_gpu_duration():
    assert gpu_duration(Settings()) == 60
    assert gpu_duration(Settings(texture=True)) == 120
    assert gpu_duration(Settings(chunks=2)) == 150
    assert gpu_duration(Settings(chunks=2, texture=True)) == 390


def test_display_transform():
    p = np.array([1.0, 2.0, 3.0, 1.0])  # OpenCV: right, down, forward
    assert np.allclose(DISPLAY_TRANSFORM @ p, [1.0, -2.0, -3.0, 1.0])


def _video(path, frames=10, fps=10):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 24))
    for k in range(frames):
        writer.write(np.full((24, 32, 3), k * 25, np.uint8))
    writer.release()
    return str(path)


def test_extract_frames_uniform(tmp_path):
    from grog3d.demo import extract_frames

    paths = extract_frames(_video(tmp_path / "v.avi"), 4, str(tmp_path / "f"))
    gray = [int(np.asarray(Image.open(p))[..., 0].mean()) for p in paths]
    # the last of the 10 frames is skipped (often broken in recordings): 4 of frames 0..8
    assert [abs(g - k * 25) <= 4 for g, k in zip(gray, [0, 3, 5, 8])] == [True] * 4
    assert len(paths) == 4


def test_extract_frames_applies_rotation_metadata(tmp_path):
    """Phone videos are stored landscape with a rotation flag; frames must come out upright."""
    import shutil
    import subprocess

    import cv2
    from grog3d.demo import extract_frames

    if shutil.which("ffmpeg") is None:
        pytest.skip("needs the ffmpeg binary to add rotation metadata")
    raw = tmp_path / "raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 32))
    for _ in range(5):
        writer.write(np.zeros((32, 64, 3), np.uint8))
    writer.release()
    rotated = tmp_path / "rotated.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(raw),
                    "-c", "copy", str(rotated)], check=True)  # fmt: skip

    paths = extract_frames(str(rotated), 1, str(tmp_path / "f"))
    assert Image.open(paths[0]).size == (32, 64)


def test_extract_frames_fewer_than_n(tmp_path):
    """All frames but the last when the video is shorter than ``n``."""
    from grog3d.demo import extract_frames

    assert len(extract_frames(_video(tmp_path / "v.avi"), 16, str(tmp_path / "f"))) == 9


def test_extract_frames_unreadable(tmp_path):
    from grog3d.demo import extract_frames

    (tmp_path / "x.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError, match="read"):
        extract_frames(str(tmp_path / "x.mp4"), 4, str(tmp_path / "f"))


def test_extract_frames_too_long(tmp_path):
    from grog3d.demo import extract_frames

    video = _video(tmp_path / "v.avi", frames=10, fps=0.05)  # 200 s
    with pytest.raises(ValueError, match="120"):
        extract_frames(video, 4, str(tmp_path / "f"))


def test_piece_arrays_match_saved_npz(tmp_path):
    import types

    import torch
    from grog3d.inference.texture import Piece
    from grog3d.utils.points import Cube

    coords = torch.tensor([[0, 1, 2, 3]])
    shape = types.SimpleNamespace(coords=coords, feats=torch.ones(1, 32))
    pbr = types.SimpleNamespace(coords=coords, feats=torch.zeros(1, 32))
    cube = Cube(lo=torch.zeros(3), side=torch.tensor(2.0))
    piece = Piece(shape, pbr, cube, np.zeros((3, 3)), np.array([[0, 1, 2]]), {})
    piece.save(str(tmp_path / "p.npz"), None)
    arrays = piece.arrays(None)
    with np.load(tmp_path / "p.npz") as saved:
        assert set(saved.files) == set(arrays)
        assert all(np.array_equal(saved[k], arrays[k]) for k in saved.files)


def _touch(directory, names):
    for name in names:
        (directory / name).write_bytes(b"")


def test_result_files_single_untextured(tmp_path):
    from grog3d.demo import result_files

    _touch(tmp_path, ["single.ply", "single_repaired.ply", "run.json"])
    shown, downloads = result_files(str(tmp_path), Settings())
    assert shown == str(tmp_path / "single_repaired.ply")
    assert downloads == [
        str(tmp_path / n) for n in ("single.ply", "single_repaired.ply", "run.json")
    ]


def test_result_files_chunked_textured(tmp_path):
    from grog3d.demo import result_files

    names = ["single.ply", "single_repaired.ply", "single_textured.glb", "chunks2.ply",
             "chunks2_repaired.ply", "chunks2_textured.glb", "run.json"]  # fmt: skip
    _touch(tmp_path, names)
    shown, downloads = result_files(str(tmp_path), Settings(chunks=2, texture=True))
    assert shown == str(tmp_path / "chunks2_textured.glb")
    assert downloads == [str(tmp_path / n) for n in names]


def test_display_glb_flips_to_y_up(tmp_path):
    import trimesh
    from grog3d.demo import display_glb

    src = tmp_path / "m.ply"
    trimesh.Trimesh(
        [[1.0, 2.0, 3.0], [0, 0, 0], [1, 0, 0]], [[0, 1, 2]], process=False
    ).export(src)
    dst = display_glb(str(src), str(tmp_path / "view.glb"))
    mesh = trimesh.load(dst, force="mesh", process=False)
    assert any(np.allclose(v, [1.0, -2.0, -3.0]) for v in mesh.vertices)


def test_load_note():
    from grog3d.demo import load_note

    assert load_note() == "Models are loaded. Inference times exclude model loading."


def test_run_note():
    from grog3d.demo import run_note

    assert run_note(16.06, 4) == "Done in 16.1 s from 4 views."
    assert run_note(52.0, 1) == "Done in 52.0 s from 1 view."


def _triangle_ply(path):
    import trimesh

    trimesh.Trimesh(
        [[1.0, 2.0, 3.0], [0, 0, 3], [1, 0, 3]], [[0, 1, 2]], process=False
    ).export(path)
    return str(path)


def test_clay_glb_is_uniform_grey_y_up(tmp_path):
    import trimesh
    from grog3d.demo import clay_glb

    dst = clay_glb(_triangle_ply(tmp_path / "m.ply"), str(tmp_path / "clay.glb"))
    mesh = trimesh.load(dst, force="mesh", process=False)
    assert any(np.allclose(v, [1.0, -2.0, -3.0]) for v in mesh.vertices)
    material = mesh.visual.material
    assert material.metallicFactor == 0.0 and material.roughnessFactor == pytest.approx(
        0.9
    )
    assert getattr(material, "baseColorTexture", None) is None
    assert np.allclose(
        np.asarray(material.baseColorFactor)[:3], [180, 184, 189], atol=1
    )  # 0xb4b8bd


def test_scene_points_drop_nan_and_undo_gravity():
    import torch
    from grog3d.demo import scene_points

    view_points = torch.full((1, 2, 2, 3), float("nan"), dtype=torch.float64)
    view_points[0, 0, 0] = torch.tensor([1.0, 2.0, 3.0])
    rgb = torch.ones(1, 2, 2, 3)
    frame = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    points, colours = scene_points(view_points, rgb, frame)
    assert points.shape == (1, 3) and colours.shape == (1, 3)
    assert np.allclose(points[0], np.array([1.0, 2.0, 3.0]) @ frame.numpy())
    points, _ = scene_points(view_points, rgb, None)
    assert np.allclose(points[0], [1.0, 2.0, 3.0])


def test_points_glb_subsamples_and_flips(tmp_path):
    import trimesh
    from grog3d.demo import points_glb

    points = np.random.default_rng(0).normal(size=(1000, 3))
    points[0] = [1.0, 2.0, 3.0]
    colours = np.full((1000, 3), 0.5)
    dst = points_glb(points, colours, str(tmp_path / "p.glb"), max_points=100)
    cloud = list(trimesh.load(dst).geometry.values())[0]
    assert len(cloud.vertices) == 100
    assert any(
        np.allclose(v, [1.0, -2.0, -3.0]) for v in cloud.vertices
    )  # keeps point 0


def test_view_modes_and_default():
    from grog3d.demo import default_view, VIEW_MODES

    assert VIEW_MODES == ("Textured", "Clay", "Normals", "VGGT points")
    assert default_view(Settings(texture=True)) == "Textured"
    assert default_view(Settings()) == "Clay"


def test_check_images_unreadable_file_is_valueerror(tmp_path):
    bad = tmp_path / "photo.heic"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="photo.heic"):
        check_images([str(bad)])


def test_user_message():
    import torch
    from grog3d.demo import user_message

    assert user_message(ValueError("upload a video")) == "upload a video"
    oom = user_message(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    assert "out of GPU memory" in oom and "fewer" in oom
    assert user_message(RuntimeError("boom")) == "RuntimeError: boom"


def test_extract_frames_stops_counting_long_videos(tmp_path, monkeypatch):
    import cv2
    from grog3d import demo

    video = _video(tmp_path / "v.avi", frames=40, fps=10)  # 4 s
    monkeypatch.setattr(demo, "MAX_VIDEO_SECONDS", 1)
    grabs = []
    real = cv2.VideoCapture

    class Counting:
        def __init__(self, path):
            self._c = real(path)

        def grab(self):
            grabs.append(1)
            return self._c.grab()

        def __getattr__(self, name):
            return getattr(self._c, name)

    monkeypatch.setattr(cv2, "VideoCapture", Counting)
    with pytest.raises(ValueError, match="at most 1 s"):
        demo.extract_frames(video, 4, str(tmp_path / "f"))
    assert len(grabs) <= 12  # stopped just past 1 s x 10 fps, not all 40 frames


def test_prune_old_dirs(tmp_path):
    import os
    import time

    from grog3d.demo import prune_old

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    (old / "f").write_bytes(b"x")
    past = time.time() - 7200
    os.utime(old, (past, past))
    prune_old(str(tmp_path), max_age_s=3600)
    assert not old.exists() and new.exists()


def _gltf_colours(path):
    """COLOR_0 of the first primitive (uint8 RGBA), read straight from the GLB."""
    import struct

    g = _gltf_json(path)
    with open(path, "rb") as f:
        data = f.read()
    json_length = struct.unpack_from("<I", data, 12)[0]
    binary = data[20 + json_length + 8 :]
    accessor = g["accessors"][g["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
    view = g["bufferViews"][accessor["bufferView"]]
    assert accessor["componentType"] == 5121 and accessor["type"] == "VEC4"
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.frombuffer(binary, np.uint8, accessor["count"] * 4, start).reshape(-1, 4)


def _gltf_json(path):
    import json
    import struct

    with open(path, "rb") as f:
        f.read(12)
        length, _ = struct.unpack("<II", f.read(8))
        return json.loads(f.read(length))


def test_clay_glb_double_sided_with_normals(tmp_path):
    from grog3d.demo import clay_glb

    g = _gltf_json(
        clay_glb(_triangle_ply(tmp_path / "m.ply"), str(tmp_path / "clay.glb"))
    )
    (material,) = g["materials"]
    assert material["doubleSided"] is True
    assert "KHR_materials_unlit" not in material.get("extensions", {})
    assert all("NORMAL" in p["attributes"] and p["material"] == 0
               for m in g["meshes"] for p in m["primitives"])  # fmt: skip


def test_points_glb_unlit(tmp_path):
    from grog3d.demo import points_glb

    dst = points_glb(np.zeros((5, 3)), np.ones((5, 3)), str(tmp_path / "p.glb"))
    (material,) = _gltf_json(dst)["materials"]
    assert "KHR_materials_unlit" in material["extensions"]


def test_viewer_html_embeds_files_and_modes():
    import html as html_lib

    from grog3d.demo import viewer_html

    page = viewer_html(
        {"mesh": "/tmp/r/view_mesh.glb", "points": "/tmp/r/view_points.glb"}, "Clay"
    )
    assert page.startswith("<iframe") and "srcdoc=" in page
    inner = html_lib.unescape(page.split('srcdoc="', 1)[1].split('"', 1)[0])
    assert "/gradio_api/file=/tmp/r/view_mesh.glb" in inner
    assert (
        '"modes": ["Clay", "Normals", "VGGT points"]' in inner
        and '"mode": "Clay"' in inner
    )
    assert (
        "0xb4b8bd" in inner
        and "MeshNormalMaterial" in inner
        and "HemisphereLight" in inner
    )
    assert "Flat" not in inner and "flatShading" not in inner


def test_viewer_html_textured_mode():
    import html as html_lib

    from grog3d.demo import viewer_html

    files = {"mesh": "/m.glb", "points": "/p.glb", "textured": "/t.glb"}
    inner = html_lib.unescape(
        viewer_html(files, "Textured").split('srcdoc="', 1)[1].split('"', 1)[0]
    )
    assert '"modes": ["Textured", "Clay", "Normals", "VGGT points"]' in inner


def test_viewer_html_caption():
    from grog3d.demo import viewer_html

    page = viewer_html(
        {"mesh": "/m.glb", "points": "/p.glb"},
        "Clay",
        caption="Done in 16.1 s from 4 views.",
    )
    assert page.rstrip().endswith("Done in 16.1 s from 4 views.</div>")
    assert "overflow" not in page.split("</iframe>", 1)[1]


def _example(root, name, sizes):
    folder = root / name
    folder.mkdir()
    return [_png(folder / f"view_{i}.png", size) for i, size in enumerate(sizes)]


def test_load_examples_missing_folder_is_empty(tmp_path):
    assert load_examples(str(tmp_path / "none")) == []
    assert load_examples(str(tmp_path)) == []  # no examples.json


def test_load_examples_manifest_order_and_sorted_images(tmp_path):
    room = _example(tmp_path, "room", [(64, 48)] * 3)
    barn = _example(tmp_path, "barn", [(32, 32)])
    manifest = [
        {"dir": "room", "name": "Room · 3 views", "group": "Indoor"},
        {"dir": "barn", "name": "Barn · 1 view", "group": "Outdoor",
         "preset": "Outdoor (ETH3D)"},
    ]  # fmt: skip
    (tmp_path / "examples.json").write_text(json.dumps(manifest))
    room_ex, barn_ex = load_examples(str(tmp_path))
    assert room_ex == Example(
        "Room · 3 views", "Indoor", tuple(room), "Indoor (default)"
    )
    assert barn_ex == Example(
        "Barn · 1 view", "Outdoor", tuple(barn), "Outdoor (ETH3D)"
    )


@pytest.mark.parametrize(
    "entry, match",
    [
        ({"dir": "room", "name": "r", "group": "Indoor", "preset": "Nope"}, "preset"),
        ({"dir": "room", "name": "r", "group": "Sky"}, "group"),
        ({"dir": "empty", "name": "e", "group": "Indoor"}, "at least one image"),
        ({"dir": "mixed", "name": "m", "group": "Indoor"}, "same size"),
    ],
)
def test_load_examples_rejects_bad_entries(tmp_path, entry, match):
    _example(tmp_path, "room", [(64, 48)])
    _example(tmp_path, "empty", [])
    _example(tmp_path, "mixed", [(64, 48), (48, 64)])
    (tmp_path / "examples.json").write_text(json.dumps([entry]))
    with pytest.raises(ValueError, match=match):
        load_examples(str(tmp_path))


def test_extract_frames_resamples_when_the_second_read_ends_early(
    tmp_path, monkeypatch
):
    """Truncated (e.g. browser-recorded) videos can decode fewer frames on the reading pass
    than the counting pass saw; the frames are then re-picked from the decodable part."""
    import cv2
    from grog3d import demo

    video = _video(tmp_path / "v.avi", frames=10)  # frame k has gray level 25 k
    real = cv2.VideoCapture
    opened = []

    class Truncated:  # the counting pass sees 10 frames (9 used), later passes only the first 6
        def __init__(self, path):
            self._c, self._grabs = real(path), 0
            opened.append(self)

        def grab(self):
            self._grabs += 1
            return (len(opened) == 1 or self._grabs <= 6) and self._c.grab()

        def __getattr__(self, name):
            return getattr(self._c, name)

    monkeypatch.setattr(cv2, "VideoCapture", Truncated)
    paths = demo.extract_frames(video, 4, str(tmp_path / "f"))
    gray = [int(np.asarray(Image.open(p))[..., 0].mean()) for p in paths]
    assert len(paths) == 4
    assert all(abs(g - k * 25) <= 4 for g, k in zip(gray, demo.sample_indices(6, 4)))


def test_extract_frames_single_frame_video_keeps_it(tmp_path):
    from grog3d.demo import extract_frames

    assert (
        len(
            extract_frames(_video(tmp_path / "v.avi", frames=1), 4, str(tmp_path / "f"))
        )
        == 1
    )


def test_upright_images_applies_exif_orientation(tmp_path):
    """Phone photos are stored landscape with an EXIF rotation; the demo uprights them."""
    from grog3d.demo import upright_images

    raw = tmp_path / "portrait.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise to display
    Image.new("RGB", (64, 32), (200, 10, 10)).save(raw, exif=exif)
    plain = tmp_path / "plain.png"
    Image.new("RGB", (32, 64)).save(plain)

    out = upright_images([str(raw), str(plain)], str(tmp_path / "up"))
    assert [Image.open(p).size for p in out] == [(32, 64), (32, 64)]
    assert out[1] == str(plain)  # images without a rotation are used as they are
