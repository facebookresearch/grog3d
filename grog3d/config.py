# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The released model: weights, architecture and the sampling recipe it was validated with.

Every value here is frozen from the training configs of the released checkpoints (the
chunk-trained "conf + aug" sparse-structure and geometry flows, and the RGB-point texture
DiT, which was trained on single cubes; all at step 30000) and from the evaluation recipe
they were scored with. Changing one changes the model's
behaviour, not just a default.
"""

from __future__ import annotations

# Paths relative to the weights directory (`grog3d.inference.weights`; README "Weights").
# The three flow DiTs are the step-30000 checkpoints of the training runs named above.
WEIGHTS: dict[str, str] = {
    "ss": "ss_flow.pt",
    "geo": "geo_flow.pt",
    "ss_decoder": "ss_dec_conv3d_16l8_fp16",
    "shape_decoder": "shape_dec_next_dc_f16c32_fp16",
    "tex": "tex_flow.pt",
    "shape_encoder": "shape_enc_next_dc_f16c32_fp16",
    "pbr_decoder": "tex_dec_next_dc_f16c32_fp16",
    "dinov3": "dinov3-vitl16-pretrain-lvd1689m",
    "vggt_omega": "vggt_omega_1b_512.pt",
}

# Shared by both flow DiTs.
_TRUNK: dict[str, object] = {
    "model_channels": 1536,
    "num_blocks": 30,
    "num_heads": 12,
    "mlp_ratio": 5.3334,
    "image_cond_channels": 1024,
    "num_prefix_tokens": 5,
    "camera_token_channels": 2048,
    "camera_hidden_channels": 1024,
    "point_channels": 1024,
    "point_heads": 16,
    "point_perceiver_blocks": 4,
    "point_query_frequencies": 16,
    "point_residual_blocks": 1,
    "point_conditioning_width": 1024,
    "point_adapter_rank": 1024,
}
SS_MODEL: dict[str, object] = {**_TRUNK, "resolution": 16, "latent_channels": 8}
GEO_MODEL: dict[str, object] = {**_TRUNK, "resolution": 32, "latent_channels": 32}
# The texture DiT reads the noisy PBR SLat concatenated with the shape latent.
TEX_MODEL: dict[str, object] = {**GEO_MODEL, "in_channels": 64}

# The trainers ran both DiTs under bf16 autocast; inference reproduces that contract.
AUTOCAST_DTYPE = "bfloat16"

# FlowEulerGuidanceIntervalSampler parameters of each stage (the configs' validation sampler).
SIGMA_MIN = 1e-5
SS_SAMPLER: dict[str, object] = {
    "steps": 12,
    "guidance_strength": 7.5,
    "guidance_rescale": 0.7,
    "guidance_interval": (0.6, 1.0),
    "rescale_t": 5.0,
}
GEO_SAMPLER: dict[str, object] = {
    "steps": 12,
    "guidance_strength": 7.5,
    "guidance_rescale": 0.5,
    "guidance_interval": (0.6, 1.0),
    "rescale_t": 3.0,
}

# Texture: the texture DiT's sampler (CFG 3.0, trained with p_uncond 0.1), noise from a CUDA
# generator seeded with the run's seed.
TEX_SAMPLER: dict[str, object] = {
    "steps": 12,
    "guidance_strength": 3.0,
    "guidance_rescale": 0.0,
    "guidance_interval": (0.6, 0.9),
    "rescale_t": 3.0,
}

# The Geo DiT samples a standardised SLat; the shape decoder reads `slat * std + mean`
# (per channel, the Geo config's dataset normalization). The texture DiT's shape
# condition is this SLat standardised the same way (its `shape_normalization`).
SLAT_MEAN: tuple[float, ...] = (
    0.781296,
    0.018091,
    -0.495192,
    -0.558457,
    1.06053,
    0.093252,
    1.518149,
    -0.933218,
    -0.732996,
    2.604095,
    -0.118341,
    -2.143904,
    0.495076,
    -2.179512,
    -2.130751,
    -0.996944,
    0.261421,
    -2.217463,
    1.260067,
    -0.150213,
    3.790713,
    1.481266,
    -1.046058,
    -1.523667,
    -0.059621,
    2.22078,
    1.621212,
    0.87723,
    0.567247,
    -3.175944,
    -3.186688,
    1.578665,
)
SLAT_STD: tuple[float, ...] = (
    5.972266,
    4.706852,
    5.44501,
    5.209927,
    5.32022,
    4.547237,
    5.020802,
    5.444004,
    5.226681,
    5.683095,
    4.831436,
    5.286469,
    5.652043,
    5.367606,
    5.525084,
    4.730578,
    4.805265,
    5.124013,
    5.530808,
    5.619001,
    5.10393,
    5.41767,
    5.269677,
    5.547194,
    5.634698,
    5.235274,
    6.110351,
    5.511298,
    6.237273,
    4.879207,
    5.347008,
    5.405691,
)

# The texture DiT's PBR SLat statistics (its config's dataset `normalization`).
PBR_MEAN: tuple[float, ...] = (
    3.501659,
    2.212398,
    2.226094,
    0.251093,
    -0.026248,
    -0.687364,
    0.439898,
    -0.928075,
    0.029398,
    -0.339596,
    -0.869527,
    1.038479,
    -0.972385,
    0.126042,
    -1.129303,
    0.455149,
    -1.209521,
    2.069067,
    0.544735,
    2.569128,
    -0.323407,
    2.293,
    -1.925608,
    -1.217717,
    1.213905,
    0.971588,
    -0.023631,
    0.10675,
    2.021786,
    0.250524,
    -0.662387,
    -0.768862,
)
PBR_STD: tuple[float, ...] = (
    2.665652,
    2.743913,
    2.765121,
    2.595319,
    3.037293,
    2.291316,
    2.144656,
    2.911822,
    2.969419,
    2.501689,
    2.154811,
    3.163343,
    2.621215,
    2.381943,
    3.186697,
    3.021588,
    2.295916,
    3.234985,
    3.233086,
    2.26014,
    2.874801,
    2.810596,
    3.29272,
    2.674999,
    2.680878,
    2.372054,
    2.451546,
    2.353556,
    2.995195,
    2.379849,
    2.786195,
    2.77519,
)

# Inputs. DINOv3 and VGGT-Omega both see each view at height 512 (aspect kept).
IMAGE_HEIGHT = 512
PATCH_SIZE = 16

# Points. Only VGGT pixels with raw confidence above this condition the model; the cube is
# bounded by the same cut, padded by PAD_FRAC per side (the training cube rule).
CONF_THRESHOLD = 2.0
PAD_FRAC = 0.02
# Opt-in point filters (`grog3d.utils.filters`, `--cull-radius` / `--drop-floaters`), off by
# default. The radius cull's centre and scale come from the pixels at or above this
# confidence quantile (over at most CULL_STATS_MAX_PIXELS of them); floater pieces are
# 26-connected components of a FLOATER_GRID^3 occupancy over the confident points.
CULL_STATS_CONF_QUANTILE = 0.10
CULL_STATS_MAX_PIXELS = 5_000_000
FLOATER_GRID = 128
# Per SS / Geo voxel: farthest-point sample up to FPS_POINTS, then keep the most confident.
FPS_POINTS = 1024
MAX_POINTS_PER_VOXEL = 1024
FPS_MAX_GROUP = 16384

# Geometry: the Geo lattice is the SS lattice x2, and the mesh decodes at 16x the Geo lattice.
SS_WINDOW = 16
GEO_PER_SS_CELL = 2
GEOMETRY_RESOLUTION = 512

# N x 1 x N chunking (`grog3d.inference.chunks`).
CHUNK_OVERLAP_CELLS = 3
CHUNK_MIN_POINTS = 64
CHUNK_MIN_MESH_SAMPLES = 64
CHUNK_MIN_VIEW_PATCHES = 1
CHUNK_MIN_VIEW_POINTS = 200
CHUNK_MESH_SAMPLES = 2_000_000
# A view's frustum ends at this quantile of its own point depths, and starts at NEAR_M.
FAR_QUANTILE = 0.98
NEAR_M = 0.05

# Mesh repair: faces kept after the GenRecon-style cleanup (per tile when chunked).
POSTPROCESS_FACES = 1_000_000

# Texture bake: UV-unwrapped mesh faces and texture atlas size (the texture DiT's training-time defaults).
BAKE_FACES = 400_000
TEXTURE_SIZE = 2048
