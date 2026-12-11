# Using grog3d

```
python run.py IMAGES... --out DIR [--weights DIR] [--seed S]
       [--chunks N] [--gravity]
       [--cull-radius R] [--drop-floaters MIN_FRAC]
       [--texture] [--bake-kernels {cumesh,trellis2-cuda}]
```

`run.py` is at the repository root. The same command is installed as `grog3d` by
`install.sh`, and also runs as `python -m grog3d.inference.run`.

- [Arguments](#arguments)
- [Outputs](#outputs)
- [Single cube and chunks](#single-cube-and-chunks)
- [Gravity frame](#gravity-frame)
- [Point filters for outdoor scenes](#point-filters-for-outdoor-scenes)
- [Texture](#texture)
- [Gradio demo](#gradio-demo)
- [Determinism](#determinism)
- [Installation options](#installation-options)

## Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `IMAGES...` | required | Image files, or directories whose images are read in name order. All images must have the same size. The first image is the **reference view**: its camera is the output frame. One image works too. |
| `--out DIR` | required | Output directory (created if missing). See [Outputs](#outputs). |
| `--weights DIR` | `$GROG3D_WEIGHTS` if set, otherwise `~/.cache/grog3d` | The directory holding all the weights; see the [README](../README.md#weights) for its layout. |
| `--seed S` | `0` | Seed of the flow models' noise. The same seed gives the same raw meshes ([Determinism](#determinism)). |
| `--chunks N` | off | Also reconstruct the scene on an N×1×N grid of overlapping tiles, `N ≥ 2` ([Single cube and chunks](#single-cube-and-chunks)). Writes `chunks<N>.ply` in addition to the single cube. |
| `--gravity` | off | Run the model in a gravity-aligned Manhattan frame; outputs are rotated back to the reference frame ([Gravity frame](#gravity-frame)). |
| `--cull-radius R` | off | Outdoor and unbounded scenes: drop VGGT points `R` or more median distances from the median point, `R > 0`. Typical value: 3 ([Point filters](#point-filters-for-outdoor-scenes)). |
| `--drop-floaters MIN_FRAC` | off | Outdoor and unbounded scenes: drop disconnected pieces holding fewer than `MIN_FRAC` of the confident VGGT points, `0 < MIN_FRAC < 1`. Typical value: 0.01. |
| `--texture` | off | Also generate PBR materials on every repaired mesh and bake them into `<mesh>_textured.glb` ([Texture](#texture)). Needs `tex_flow.pt` and the TRELLIS.2 shape encoder and PBR decoder. |
| `--bake-kernels` | `cumesh` | With `--texture`: the kernels of the bake's UV unwrap and texel lookup. `cumesh` is the reference path; `trellis2-cuda` uses the TRELLIS.2 CUDA port's parallel UV atlas and GPU BVH: faster, same surface colours, different atlas layout ([Bake kernels](#bake-kernels)). |

The model's architecture and sampling recipe (sampling steps, guidance, the cube padding and
confidence threshold, face budgets, texture size) are not arguments: they are fixed properties
of the released checkpoints and live in `grog3d/config.py`.

**Hardware.** One GPU with at least 80 GB of memory (tested on H100 and A100 80GB).

## Outputs

| File | Contents |
|------|----------|
| `single.ply` | The scene from one cube over the whole scene (Geo lattice 32³, mesh decoded at 512³) |
| `single_repaired.ply` | `single.ply` after hole filling, narrow-band remesh and cleanup (≤1M faces) |
| `chunks<N>.ply` | With `--chunks N`: the N×1×N tiled reconstruction |
| `chunks<N>_repaired.ply` | `chunks<N>.ply` repaired per tile (≤1M faces per tile) |
| `<mesh>_textured.glb` | With `--texture`: the repaired mesh with a baked 2048² PBR atlas (base colour, metallic, roughness) |
| `<mesh>_texture/` | With `--texture`: the intermediate pieces the bake reads |
| `run.json` | Inputs, seed, gravity frame, point filters, scene cube, token and face counts, per-tile views |

**Coordinate frame.** Every mesh is in the **reference camera's frame**: OpenCV axes (`+x`
right, `+y` down, `+z` forward). Units are VGGT-Ω's, so the scale is only as metric as
VGGT-Ω's estimate.

## Single cube and chunks

**Single cube (always runs).** The cube is the bounding box of every VGGT point with raw
confidence > 2 (after the optional point filters), padded 2% per side. The SS model runs on its
16³ latent, and the Geo model on the occupied cells of its 32³ lattice.

**`--chunks N`.** Covers the scene with an N×1×N grid of overlapping cubic tiles: N along `x`
and `z`, one along `y`, the camera's vertical (`+y` down, in the reference frame or the
`--gravity` frame). This is the tiling used for the outdoor evaluations (ETH3D and Tanks and
Temples).

- **Grid.** Fitted to the bound of the confident points, padded 2% per side. Horizontal
  neighbours always share exactly 3 of their 16 SS cells (19%). The tile side is the smallest
  whose N tiles cover the longer horizontal span, `span·16/(16 + (N-1)·13)`, so tiles shrink as
  N grows (N=2: 0.55 of the span, N=4: 0.29).
- **Vertical floor.** The single vertical tile must hold the whole height, so the side never
  drops below the padded vertical span. When that floor is hit (a scene tall for its width, or a
  large N), the tiles stay at that size, keep their 3-cell overlap, and overhang the points
  evenly.
- **Difference from the evaluation recipe.** The evaluation runs used a different stride rule,
  where a horizontal axis takes the smallest stride that just covers its span, so the shorter
  horizontal axis and tall scenes overlap more (up to 88% on single indoor views). The two agree
  when the longer horizontal span sets the side and both horizontal spans are equal.
- **Tile gating.** A tile runs only if it holds at least 64 points, counting the VGGT points and
  the single-cube mesh samples together, and at least 64 of those mesh samples.
- **Per-tile conditioning.** Each tile is conditioned the way the chunk-trained models saw
  training cubes:
  - Its reference view is the one that has the tile centre in its image and the largest frustum
    share.
  - It sees only the views and DINOv3 patches that see the tile.
  - Its camera tokens come from VGGT-Ω re-run with that reference view first.
  - It gets the VGGT points inside the tile.
  - For SS only, it also gets 2M surface samples of the single-cube mesh as extra points.
- **Merging SS.** Every tile denoises its own window of one shared noise tensor. The decoded
  occupancy logits merge by max.
- **Merging Geo.** Geo runs as MultiDiffusion over the merged token lattice: at every step, each
  token's velocity is the mean over the tiles covering it. The mesh is decoded once, in a cube
  `max(cells)` SS cells a side at `16·2·max(cells)`.

## Gravity frame

`--gravity` runs the model in a Manhattan frame of the VGGT points, following GenRecon's
"mean-up" estimator: the two dominant normal clusters give the Manhattan axes, and the axis closest to the mean "up" direction of the input
cameras is vertical. The cube is axis-aligned in that frame. Outputs are rotated back to the
reference frame, and the frame itself is recorded in `run.json` (`gravity_frame`).

## Point filters for outdoor scenes

Two opt-in filters drop VGGT pixels before anything else reads them: the gravity frame, the
cube, and the points every model sees. Both are **off by default**, which is how the indoor
results were produced.

| Flag | Drops | Typical value |
|------|-------|---------------|
| `--cull-radius R` | Pixels R or more median distances from the median point. The centre and the median distance come from the pixels at or above the 10th confidence percentile, so the radius is scale-free. | 3 |
| `--drop-floaters MIN_FRAC` | Pixels in 26-connected pieces of a 128³ occupancy over the confident (≥ 2) points that hold fewer than MIN_FRAC of those points, plus low-confidence pixels outside the confident bound. | 0.01 |

The radius cull runs first, so the floater drop only sees what the cull kept. `run.json`'s
`point_filters` records each filter's settings and how many pixels it dropped (`{}` when both
are off).

**When to use them.** Outdoor and unbounded captures, where VGGT-Ω predicts sky, distant
background and flying pixels far from the subject. Those points stretch the cube, which spends
the 16³ / 32³ lattice on empty space, and come back as blobs in the mesh.

- ETH3D (courtyard, meadow, playground) and MipNeRF-360 bicycle, 4 views:
  `--cull-radius 3 --drop-floaters 0.01`.
- MipNeRF-360 garden: `--drop-floaters 0.01` only.
- Tanks and Temples, 16 views: the evaluation culled the input at radius 3, without the floater
  drop.

**When not to use them.**

- **Indoor scenes.** The SCRREAM and ScanNet++ evaluations used neither filter. A room's walls
  and far corners are real geometry that a radius cull can cut, so leave both flags off to
  reproduce the indoor numbers.
- **Single images.** The radius is measured in median distances of the input cloud, and one
  view's cloud is much smaller than a multi-view one, so a radius chosen for several views cuts
  real geometry. The Tanks and Temples evaluation turns the cull off for single-view items.

The floater drop matches the TRELLIS.2 reference except at the far face of the confident bound:
the reference drops the points there (their cell index equals the grid size) and grog3d keeps
them.

## Texture

`--texture` textures every repaired mesh with the RGB-point-conditioned texture flow model:

1. The repaired mesh is voxelized and encoded by the frozen TRELLIS.2 shape encoder.
2. The texture flow model samples a PBR latent on that mesh, conditioned on the views' DINOv3
   tokens, the camera tokens and the views' coloured points.
3. In a separate process (`python -m grog3d.inference.bake`), the PBR latent is decoded, the
   mesh is simplified to 400k faces and UV-unwrapped, and every texel samples the decoded PBR
   voxels at its surface point. The atlas is 2048², written as a glTF PBR material.

The texture model was trained on single cubes, so `single_textured.glb` is the reliable output.
With `--chunks`, each tile is textured in its own cube and the tiles are merged; this works, but
it is outside the training distribution.

### Bake kernels

`--bake-kernels` chooses the implementation of the bake's two slow steps:

| Step | `cumesh` (default) | `trellis2-cuda` |
|------|--------------------|-----------------|
| UV unwrap | CuMesh computes charts on the GPU, then packs all of them into one xatlas atlas, serially on the CPU | The same CuMesh charts; charts above 1024 faces are split, and the pieces are packed as 64 independent xatlas atlases in parallel threads, then tiled into one atlas |
| Closest surface point of each texel | CuMesh's `cuBVH`, whose BVH is built on the CPU | `mesh_udf`, a GPU linear BVH |

On an H100, baking a 4-view indoor scene (a 970k-face repaired mesh, simplified to 400k faces)
takes 104 s with `cumesh`, almost all of it in xatlas, and 11 s with `trellis2-cuda` (UV unwrap
102 s → 10 s; texel lookup 0.41 s → 0.01 s). Its surface colours differ from the reference bake's
about as much as two reference bakes of the same input differ from each other (mean absolute
error 1.7 vs 1.5 on 0–255).

`cumesh` is the reference path. `trellis2-cuda` uses kernels from the
[TRELLIS.2 CUDA port](https://github.com/suvadityamuk/trellis2-cuda), vendored in
`third_party/trellis2_cuda`. Everything else in the pipeline is the same.

- **Same surface, different atlas.** Both unwraps cover exactly the same faces at the same
  positions; only the chart layout differs (split charts add some seams). The atlas layout is
  not reproducible run to run with either option ([Determinism](#determinism)), so compare
  textured outputs by surface colour, not texel by texel.
- **Same texel lookups.** Both point queries return the exact nearest triangle. They can differ
  only where several triangles are equally close (on an edge shared by two faces, the two
  reconstructions of the same point differ by float32 rounding), far below the 1/512 spacing of
  the PBR voxels the texels sample.


**Fast texture baking.** `--bake-kernels trellis2-cuda` packs the UV atlas in parallel and
finds each texel's surface point on the GPU, using kernels from the
[TRELLIS.2 CUDA port](https://github.com/suvadityamuk/trellis2-cuda). On an H100 it bakes a
scene in about 10 s instead of about 110 s, and a full `--texture` run takes 223 s instead
of 378 s, with the same surface and colours (only the atlas layout differs). Leave the flag
out for the reference bake (`--bake-kernels cumesh`, the default).

## Gradio demo

`python app.py` (after `pip install --no-build-isolation -e ".[demo]"`) serves the pipeline in the browser on port
7860. Each request maps onto the command line above: the default preset is `python run.py
IMAGES --out DIR --seed 0`; **Texture** adds `--texture --bake-kernels trellis2-cuda` (the demo has
no cumesh bake); **Outdoor (ETH3D)** sets `--cull-radius 3 --drop-floaters 0.01`; **Advanced**
sets `--chunks N` (N = 1 is the single cube only), the filters (0 = off), `--gravity` and
`--seed`. A video is reduced to 1, 4, 8 or 16 frames at uniformly spaced indices
(`round(linspace(0, T-1, N))`, all frames when the video has fewer); the first is the
reference. Inputs are limited to 16 images or a 2-minute video. With chunks, the viewer shows
the chunked mesh and the downloads include both reconstructions. The viewer rotates the mesh
to Y-up; the downloaded files keep the reference camera's OpenCV frame. **View** switches
between the textured mesh, a matte double-sided clay mesh (as on the project page), the mesh
coloured by its normals (unlit, double-sided), and VGGT-Ω's
confident points (at most 500k, in their pixel colours). The page loads the models in the
background at start-up and says when they are ready; the time shown under a result is
inference only. A progress line names the running stage (VGGT-Ω and DINOv3, Grog3D sparse
structure and geometry, mesh repair, chunks, texturing, baking). One request runs at a time.

## Determinism

With a fixed `--seed`, the raw meshes (`single.ply`, `chunks<N>.ply`) are reproducible bit for
bit on the same GPU and software stack. Two GPU stages are not:

- the mesh repair (CuMesh; face counts vary by ~0.1% run to run), and
- the texture bake's simplification and UV unwrap, so two runs get different atlas layouts with
  the same surface colour.

Different PyTorch, CUDA or attention-kernel versions can change the raw meshes slightly: the
flow models amplify float rounding differences, for example in how the CPU noise is generated.

## Installation options

`install.sh` reads these environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `CUDA_HOME` | the conda env | CUDA toolkit to build with. Its major version must match PyTorch's (12). |
| `TORCH_CUDA_ARCH_LIST` | the visible GPUs' | GPU architectures to compile for, e.g. `"8.0;9.0"`. |
| `MAX_JOBS` | number of CPUs | Parallel compile jobs. Lower it if the flash-attn build runs out of memory. |
| `FLASH_ATTN_SPEC` | `flash-attn==2.8.2` | flash-attn requirement (2.8.2 is the newest that xformers 0.0.32.post2 accepts). |

nvdiffrast's CUDA plugin is compiled at install time (`third_party/nvdiffrast`), so
`--texture` runs never need a compiler.

Run the tests with `pytest tests` (the GPU tests skip without CUDA).

## Weights

The [facebook/grog3d](https://huggingface.co/facebook/grog3d) repository holds:

```
config.json                                        # Model metadata; fetching it counts as a download on the Hub
ss_flow.pt                                         # Grog3D SS flow
geo_flow.pt                                        # Grog3D Geo flow
tex_flow.pt                                        # Grog3D texture flow, --texture only
ss_dec_conv3d_16l8_fp16.{json,safetensors}         # TRELLIS SS decoder
shape_dec_next_dc_f16c32_fp16.{json,safetensors}   # TRELLIS.2 shape decoder
shape_enc_next_dc_f16c32_fp16.{json,safetensors}   # TRELLIS.2 shape encoder, --texture only
tex_dec_next_dc_f16c32_fp16.{json,safetensors}     # TRELLIS.2 PBR decoder, --texture only
vggt_omega_1b_512.pt                               # VGGT-Ω
dinov3-vitl16-pretrain-lvd1689m/                   # DINOv3 ViT-L/16
```

Besides the Grog3D flow models, it redistributes the frozen components they use, each under
its own license (the repository's `licenses/` folder): the TRELLIS and TRELLIS.2 VAEs (MIT;
from [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) and
[microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B)), VGGT-Ω (FAIR
Noncommercial Research License; [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega))
and DINOv3 ViT-L/16 (DINOv3 License;
[facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)).

## Repository layout

| Path | Contents |
|------|----------|
| `example.py`, `assets/example/` | Minimal example and its four input views |
| `run.py`, `grog3d/inference/run.py` | Command line (also installed as `grog3d`) |
| `app.py`, `grog3d/demo/` | The Gradio demo: UI, and its input handling and resident models |
| `grog3d/inference/pipeline.py` | Model loading, scene preparation, single-cube inference |
| `grog3d/inference/chunks.py`, `tile_views.py` | The N×1×N tiling, the SS union and Geo MultiDiffusion, per-tile views |
| `grog3d/inference/gravity.py` | Manhattan gravity frame |
| `grog3d/inference/sampler.py` | Euler flow sampler with interval CFG |
| `grog3d/inference/postprocess.py` | Mesh repair |
| `grog3d/inference/texture.py`, `bake.py` | Texture sampling on the repaired mesh; PBR decode, UV unwrap and bake to GLB |
| `grog3d/config.py` | Checkpoint paths, architectures and the sampling recipe |
| `grog3d/models/encoders.py`, `grog3d/utils/points.py`, `filters.py` | VGGT-Ω and DINOv3, the scene cube and per-voxel points, the point filters |
| `grog3d/models/` | The flow models and their camera and point conditioning |
| `grog3d/utils/voxelize.py`, `grid_crossings.py`, `fps.py`, `csrc/` | Mesh voxelization and farthest point sampling, with their CUDA kernels |
| `third_party/` | Vendored dependencies and their licenses ([third_party/README.md](third_party/README.md)) |
| `tests/` | Unit tests (`pytest tests`) |
