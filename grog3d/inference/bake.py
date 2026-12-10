# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions adapted from O-Voxel's postprocess.py to_glb (TRELLIS.2),
# Copyright (c) Microsoft Corporation, MIT License (see third_party/trellis2/LICENSE).

"""Decode, UV-unwrap and bake `grog3d.inference.texture`'s pieces into one textured GLB.

    python -m grog3d.inference.bake PIECES_DIR OUT.glb [cumesh|trellis2-cuda]

Per piece: the shape decoder's subdivisions guide the PBR decoder on
the texture DiT's lattice (the PBR decoder cannot predict its own); the piece's mesh is
simplified, cleaned and UV-unwrapped in its cube exactly as the TRELLIS.2 O-Voxel fork's
`to_glb` does before its bake; each texel's surface point samples the decoded voxels. The
GLB is in camera 0's frame (OpenCV axes).

Runs in its own process, so the decoders and the bake's buffers are freed with it. The UV
unwrap uses the same (public) CuMesh as the mesh repair.
"""

from __future__ import annotations

import glob
import logging
import os
import sys
from typing import Any

import cumesh
import numpy as np
import nvdiffrast.torch as dr
import torch
import trimesh
from flex_gemm.ops.grid_sample import grid_sample_3d
from grog3d import config
from grog3d.inference.weights import local_file
from grog3d.models.vae import load_vae
from PIL import Image
from scipy.ndimage import distance_transform_edt
from trellis2_lite.modules.sparse.tensor import SparseTensor

logger: logging.Logger = logging.getLogger(__name__)

# `trellis2_texturing.py`'s PBR channel layout.
PBR_CHANNELS: dict[str, slice] = {
    "base_color": slice(0, 3),
    "metallic": slice(3, 4),
    "roughness": slice(4, 5),
    "alpha": slice(5, 6),
}
# The PBR decoder's upsampling: the 32^3 latent decodes to 512^3 voxels.
VOXELS_PER_LATENT_CELL = 16
# The O-Voxel fork's `to_glb` defaults for the chart clustering of its UV unwrap.
UV_CHARTS: dict[str, float] = {
    "threshold_cone_half_angle_rad": np.pi / 2,
    "refine_iterations": 0,
    "global_iterations": 1,
    "smooth_strength": 1,
}
# `to_glb`'s hole-filling and small-component thresholds (unit-cube units).
MAX_HOLE_PERIMETER = 3e-2
MIN_COMPONENT_AREA = 1e-5


def _vae(prefix: str) -> torch.nn.Module:
    return load_vae(
        local_file(f"{prefix}.json"), local_file(f"{prefix}.safetensors"), "cuda"
    )


@torch.no_grad()
def decode(
    shape_decoder: torch.nn.Module,
    pbr_decoder: torch.nn.Module,
    piece: dict[str, np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The piece's latents -> ``(voxel coords, PBR in [0, 1], resolution)``."""
    coords = torch.as_tensor(piece["coords"], dtype=torch.int32, device="cuda")
    batch = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1)

    def slat(key: str, mean: tuple[float, ...], std: tuple[float, ...]) -> SparseTensor:
        feats = torch.as_tensor(piece[key], device="cuda")
        stats = (torch.tensor(s, device="cuda") for s in (std, mean))
        return SparseTensor(feats * next(stats) + next(stats), batch)

    h, subs = shape_decoder.decode(slat("shape", config.SLAT_MEAN, config.SLAT_STD))
    out = pbr_decoder(slat("pbr", config.PBR_MEAN, config.PBR_STD), guide_subs=subs)
    if not torch.equal(h.coords, out.coords):
        raise RuntimeError("the shape and PBR decoders disagree on the voxels")
    pbr = (out.feats.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    resolution = int(config.TEX_MODEL["resolution"]) * VOXELS_PER_LATENT_CELL
    return h.coords[:, 1:], pbr, resolution


def _cleanup(mesh: cumesh.CuMesh) -> None:
    mesh.remove_duplicate_faces()
    mesh.repair_non_manifold_edges()
    mesh.remove_small_connected_components(MIN_COMPONENT_AREA)
    mesh.fill_holes(max_hole_perimeter=MAX_HOLE_PERIMETER)


BAKE_KERNELS = ("cumesh", "trellis2-cuda")


def _trellis2_cuda():
    try:
        import trellis2_cuda
    except ImportError as e:
        raise ImportError(
            "--bake-kernels trellis2-cuda needs the trellis2_cuda package: "
            "pip install --no-build-isolation third_party/trellis2_cuda"
        ) from e
    return trellis2_cuda


def _uv_unwrap_grouped(
    mesh: cumesh.CuMesh,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``mesh.uv_unwrap(compute_charts_kwargs=UV_CHARTS, return_vmaps=True)`` with its
    serial xatlas pass replaced by the TRELLIS.2 CUDA port's grouped parallel atlas: the
    same CuMesh charts, split above 1024 faces and packed as 64 independent xatlas atlases.
    Same outputs (vertices, faces, uvs, vmaps); a different atlas layout."""
    mesh.remove_degenerate_faces()
    mesh.compute_charts(**UV_CHARTS)
    new_vertices, _ = mesh.read()
    _, _, chart_vmap, chart_faces, vertex_offsets, face_offsets = (
        mesh.read_atlas_charts()
    )
    chart_vmap = chart_vmap.cpu().long()
    vmap, faces, uvs, _ = _trellis2_cuda().uv_pack_groups(
        new_vertices.cpu()[chart_vmap].float(),
        chart_faces.cpu(),
        vertex_offsets.cpu(),
        face_offsets.cpu(),
    )
    vmaps = chart_vmap[vmap.long()]
    return new_vertices.cpu()[vmaps], faces, uvs, vmaps


def unwrap(
    vertices: np.ndarray, faces: np.ndarray, kernels: str = "cumesh"
) -> tuple[np.ndarray, ...]:
    """The O-Voxel fork's `to_glb` up to its bake (``remesh=False``): fill holes, simplify
    to 3x then 1x ``BAKE_FACES`` with a topology cleanup after each, unify orientations,
    UV-unwrap. Returns ``(vertices, faces, uvs, normals)`` in the unit-cube frame.

    ``kernels`` picks the UV unwrap: ``"cumesh"`` (CuMesh's, one xatlas atlas packed
    serially; the reference path) or ``"trellis2-cuda"`` (the same charts packed as many
    xatlas atlases in parallel; much faster, a different atlas layout)."""
    if kernels not in BAKE_KERNELS:
        raise ValueError(
            f"unknown bake kernels {kernels!r}; expected one of {BAKE_KERNELS}"
        )
    mesh = cumesh.CuMesh()
    mesh.init(
        torch.as_tensor(vertices, dtype=torch.float32, device="cuda"),
        torch.as_tensor(faces, dtype=torch.int32, device="cuda"),
    )
    mesh.fill_holes(max_hole_perimeter=MAX_HOLE_PERIMETER)
    for target in (3 * config.BAKE_FACES, config.BAKE_FACES):
        mesh.simplify(target, verbose=False)
        _cleanup(mesh)
    mesh.unify_face_orientations()
    if kernels == "trellis2-cuda":
        v, f, uv, vmaps = _uv_unwrap_grouped(mesh)
    else:
        v, f, uv, vmaps = mesh.uv_unwrap(
            compute_charts_kwargs=UV_CHARTS, return_vmaps=True, verbose=False
        )
    mesh.compute_vertex_normals()
    normals = mesh.read_vertex_normals()
    n = normals[vmaps.to(normals.device)]
    return (
        v.float().cpu().numpy(),
        f.int().cpu().numpy(),
        uv.float().cpu().numpy(),
        n.float().cpu().numpy(),
    )


def nearest_surface(
    points: torch.Tensor, vertices: torch.Tensor, faces: torch.Tensor, kernels: str
) -> torch.Tensor:
    """The closest point on the mesh ``(vertices, faces)`` to each of ``points`` (CUDA).

    ``kernels`` picks the point-to-mesh query: ``"cumesh"`` (CuMesh's cuBVH, whose BVH is
    built on the CPU; the reference path) or ``"trellis2-cuda"`` (the TRELLIS.2 CUDA port's
    GPU linear BVH, much faster to build). Both find the exact nearest triangle; they differ
    only in which of several equally close triangles they report.
    """
    if kernels == "cumesh":
        _, face_id, uvw = cumesh.cuBVH(vertices, faces).unsigned_distance(
            points, return_uvw=True
        )
    elif kernels == "trellis2-cuda":
        _, face_id, uvw = _trellis2_cuda().mesh_udf(vertices, faces, points)
    else:
        raise ValueError(
            f"unknown bake kernels {kernels!r}; expected one of {BAKE_KERNELS}"
        )
    return (vertices[faces[face_id.long()].long()] * uvw.unsqueeze(-1)).sum(dim=1)


def texels(
    uv_mesh: tuple[np.ndarray, ...], source: trimesh.Trimesh, size: int, kernels: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mask (size, size), surface point of each covered texel on ``source``)``."""
    vertices, faces, uvs = (torch.as_tensor(a, device="cuda") for a in uv_mesh[:3])
    clip = torch.cat(
        [uvs * 2 - 1, torch.zeros_like(uvs[:, :1]), torch.ones_like(uvs[:, :1])], -1
    ).unsqueeze(0)
    ctx = dr.RasterizeCudaContext()
    rast = torch.zeros(1, size, size, 4, device="cuda")
    for i in range(0, faces.shape[0], 100_000):
        chunk, _ = dr.rasterize(
            ctx, clip, faces[i : i + 100_000], resolution=[size, size]
        )
        hit = chunk[..., 3:4] > 0
        chunk[..., 3:4] += i
        rast = torch.where(hit, chunk, rast)
    mask = rast[0, ..., 3] > 0
    positions = dr.interpolate(vertices.unsqueeze(0), rast, faces)[0][0][mask]
    src_v = torch.as_tensor(
        np.asarray(source.vertices), dtype=torch.float32, device="cuda"
    )
    src_f = torch.as_tensor(np.asarray(source.faces), dtype=torch.int32, device="cuda")
    return mask, nearest_surface(positions, src_v, src_f, kernels)


def material(
    attrs: torch.Tensor, mask: torch.Tensor
) -> trimesh.visual.material.PBRMaterial:
    """The baked atlas as a glTF PBR material, empty texels padded from the nearest
    covered one (keeps chart seams from bleeding black)."""
    _, (rows, cols) = distance_transform_edt(~mask.cpu().numpy(), return_indices=True)
    channel = {
        name: np.clip(attrs[..., index].cpu().numpy() * 255, 0, 255).astype(np.uint8)[
            rows, cols
        ]
        for name, index in PBR_CHANNELS.items()
    }
    zeros = np.zeros_like(channel["metallic"])
    return trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([channel["base_color"], channel["alpha"]], -1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(
            np.concatenate([zeros, channel["roughness"], channel["metallic"]], -1)
        ),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode="OPAQUE",
        doubleSided=True,
    )  # fmt: skip


def bake_piece(
    shape_decoder: torch.nn.Module,
    pbr_decoder: torch.nn.Module,
    piece: dict[str, np.ndarray],
    kernels: str = "cumesh",
) -> trimesh.Trimesh:
    """One piece -> its textured mesh in camera 0's frame."""
    coords, pbr, resolution = decode(shape_decoder, pbr_decoder, piece)
    origin, side = piece["origin"].astype(np.float64), float(piece["side"])
    unit = trimesh.Trimesh(
        (piece["vertices"] - origin) / side - 0.5, piece["faces"], process=False
    )
    uv_mesh = unwrap(np.asarray(unit.vertices), np.asarray(unit.faces), kernels)
    size = config.TEXTURE_SIZE
    mask, positions = texels(uv_mesh, unit, size, kernels)
    attrs = torch.zeros(size, size, pbr.shape[1], device="cuda")
    attrs[mask] = grid_sample_3d(
        pbr,
        torch.cat([torch.zeros_like(coords[:, :1]), coords.int()], dim=-1),
        shape=torch.Size([1, pbr.shape[1], resolution, resolution, resolution]),
        grid=((positions + 0.5) * resolution).reshape(1, -1, 3),
        mode="trilinear",
    )
    vertices, faces, uvs, _normals = uv_mesh
    scene = ((vertices.astype(np.float64) + 0.5) * side + origin) @ piece["frame"]
    gltf_uvs = np.stack([uvs[:, 0], 1 - uvs[:, 1]], axis=-1)
    return trimesh.Trimesh(
        vertices=scene, faces=faces, process=False,
        visual=trimesh.visual.TextureVisuals(uv=gltf_uvs, material=material(attrs, mask)),
    )  # fmt: skip


def bake_pieces(
    shape_decoder: torch.nn.Module,
    pbr_decoder: torch.nn.Module,
    pieces: list[dict[str, Any]],
    kernels: str = "cumesh",
) -> trimesh.Scene:
    """The pieces (`grog3d.inference.texture.Piece.arrays`) baked into one scene, one
    geometry per piece (``piece_000``, ...)."""
    scene = trimesh.Scene()
    for k, piece in enumerate(pieces):
        scene.add_geometry(bake_piece(shape_decoder, pbr_decoder, piece, kernels),
                           geom_name=f"piece_{k:03d}")  # fmt: skip
        logger.info("baked piece %d", k)
    return scene


def main() -> None:
    pieces_dir, path = sys.argv[1:3]
    kernels = sys.argv[3] if len(sys.argv) > 3 else "cumesh"
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("grog3d").setLevel(
        logging.INFO
    )  # our progress; other libraries warn only
    shape_decoder = _vae(config.WEIGHTS["shape_decoder"])
    pbr_decoder = _vae(config.WEIGHTS["pbr_decoder"])
    pieces = []
    for name in sorted(glob.glob(os.path.join(pieces_dir, "piece_*.npz"))):
        with np.load(name) as data:
            pieces.append({key: data[key] for key in data.files})
    bake_pieces(shape_decoder, pbr_decoder, pieces, kernels).export(path)


if __name__ == "__main__":
    main()
