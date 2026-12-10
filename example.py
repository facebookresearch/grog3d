# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Minimal Grog3D example: four views of the LLFF room scene -> a textured scene mesh.

    python example.py

On first use it downloads the weights from https://huggingface.co/facebook/grog3d (about
25 GB, into $GROG3D_WEIGHTS or ~/.cache/grog3d). It writes to out/room/:

    single.ply            the generated scene mesh, in the first image's camera frame
    single_repaired.ply   a cleaned copy (holes filled, remeshed, at most 1M faces)
    single_textured.glb   the repaired mesh with baked PBR textures

For tiling, the outdoor point filters or the gravity-aligned frame, use run.py.
"""

import glob
import os

import numpy as np
import torch
from grog3d.inference import weights
from grog3d.inference.pipeline import Models, prepare_scene, reconstruct_single
from grog3d.inference.run import write
from grog3d.inference.texture import bake, texture_single, TextureModels

IMAGES = sorted(
    glob.glob("assets/example/room/*.jpg")
)  # the first one is the reference view
OUT = "out/room"
SEED = 0

# 1. Weights (downloaded once) and models
try:
    weights.local_file("ss_flow.pt")
except FileNotFoundError:
    weights.download("facebook/grog3d")
models = Models(torch.device("cuda"))

# 2. VGGT-Omega points and DINOv3 features of the views
scene = prepare_scene(models, IMAGES, gravity=False)

# 3. Grog3D geometry: sparse structure, then the mesh; write it raw and repaired
os.makedirs(OUT, exist_ok=True)
result = reconstruct_single(models, scene, SEED)
_, mesh = write(result, OUT, "single")

# 4. Grog3D texture on the repaired mesh, baked into a GLB
pieces = texture_single(
    models, TextureModels(models.device), scene,
    np.asarray(mesh.vertices), np.asarray(mesh.faces), SEED,
)  # fmt: skip
bake(
    pieces,
    scene.frame,
    f"{OUT}/single_texture",
    f"{OUT}/single_textured.glb",
    "trellis2-cuda",
)
print(f"wrote {OUT}/single.ply, single_repaired.ply and single_textured.glb")
