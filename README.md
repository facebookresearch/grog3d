# Grog3D: 3D Grounded Generation of Complete Scenes from Sparse Views

[Chinmay Talegaonkar](https://chinmay0301.github.io)<sup>1,2*</sup> · [Roman Shapovalov](https://shapovalov.ro/)<sup>1</sup> · [Andrea Vedaldi](https://www.robots.ox.ac.uk/~vedaldi/)<sup>1</sup> · [Tom Monnier](https://tmonnier.com/)<sup>1</sup>

<sup>1</sup>Reality Labs, Meta · <sup>2</sup>UC San Diego<br>
<sup>*</sup>Work done during an internship at Meta

<p align="center">
  <a href="https://arxiv.org/abs/2612.16782"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://chinmay0301.github.io/grog3d/"><img src="https://img.shields.io/badge/Project-Page-6b8e23?logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/facebook/grog3d"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107" alt="Model weights on Hugging Face"></a>
  <a href="https://huggingface.co/spaces/facebook/grog3d"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-ff9d00" alt="Demo on Hugging Face Spaces"></a>
</p>

<p align="center">
  <img src="assets/teaser_fern.gif" width="640" alt="Fern: four input views, the Grog3D mesh next to VGGT-Ω's points">
  <br>
  <em>Four unposed views of the fern scene (left). VGGT-Ω's points (right) leave holes; Grog3D
  turns them into a complete scene mesh (shaded by normals).</em>
</p>

Grog3D grounds a 3D generator in the points of a feed-forward reconstructor, turning one or
more unposed images into a complete scene mesh. This repository contains the inference code
and the released model.

## Abstract

Reconstructing a complete 3D scene from images requires recovering what is visible and
inferring what is not. Feed-forward reconstructors recover visible parts but leave holes,
whereas image-to-3D generators can infer missing geometry but mostly target single objects in
single images. We bridge the two with Grog3D, which grounds a 3D generator in the points
predicted by a feed-forward reconstructor, turning one or more unposed images into a complete,
textured scene mesh. We build on voxel-based generation, introducing a point-to-voxel encoder
that aggregates fine geometric details from the points in a voxel, at a cost linear in the
number of voxels. We correct the generator's object-centric bias through reconstructor-aligned
data preparation while training, eliminating the need for inference-time heuristics, and also
improving generalizability. Trained only on synthetic data, Grog3D generalizes to real indoor
and outdoor captures, achieving the best F1 on SCRREAM, ScanNet++, and Tanks & Temples in
sparse multi-view reconstruction.

## Method

<p align="center">
  <img src="assets/method.jpg" width="900" alt="Grog3D pipeline">
</p>

VGGT-Ω turns the input images into points and cameras. The points condition a voxel-based 3D
generator (TRELLIS.2) through a **point-to-voxel encoder**: L<sub>E</sub> blocks of local
cross-attention (Local-XAttn) and FFN, whose output passes through an FFN and is added to the
generator's noisy voxel tokens. DINOv3 image features and camera embeddings enter through the
cross-attention of the L<sub>G</sub> DiT blocks. The frozen TRELLIS.2 decoder outputs the scene
mesh.

At inference, a sparse-structure (SS) flow model samples which voxels are occupied, a geometry
(Geo) flow model samples their surface latents, and the TRELLIS.2 decoder extracts the mesh,
which is then repaired. Optionally, a texture flow model samples PBR materials on the repaired
mesh, which are baked into a textured GLB.

## Installation

Requirements: Linux x86_64, an NVIDIA GPU with at least 48 GB memory (tested on H100,
A100, and A40 GPUs) for inference, and conda. The environment installs its own CUDA 12.8 toolkit, so no system CUDA is needed.

```bash
git clone https://github.com/facebookresearch/grog3d.git   # TODO: final repository URL
cd grog3d
conda env create -f environment.yml   # Python 3.11, PyTorch 2.8.0 (CUDA 12.8), xformers, nvcc 12.8
conda activate grog3d
bash install.sh                       # builds flash-attn, nvdiffrast, the vendored CUDA extensions, grog3d
```

`install.sh` compiles for the GPUs it can see (set `TORCH_CUDA_ARCH_LIST`, e.g. `"9.0"`, to
override) and ends by printing `grog3d environment OK`. Compiling flash-attn takes several
minutes (about 6 with 96 parallel jobs; set `MAX_JOBS` to limit memory use). See [docs/USAGE.md](docs/USAGE.md#installation-options) for its options.

### Weights

All the weights grog3d needs are in one Hugging Face repository,
[facebook/grog3d](https://huggingface.co/facebook/grog3d). Download it into the default
weights directory, `~/.cache/grog3d` (about 25 GB):

```bash
hf download facebook/grog3d --local-dir ~/.cache/grog3d
```

`example.py` (below) does this download for you on first use. To keep the weights
elsewhere, download them there and point grog3d at that directory, either with an
environment variable or per command (the flag takes precedence):

```bash
export GROG3D_WEIGHTS=/path/to/grog3d-weights          # read by run.py, example.py and app.py
python run.py images/ --out out/ --weights /path/to/grog3d-weights
```

[docs/USAGE.md](docs/USAGE.md#weights) lists the files.

## Comparison with [InfiniSplat v3](https://github.com/zju3dv/InfiniSplat)

[InfiniSplat v3](https://github.com/zju3dv/InfiniSplat) is recent concurrent work that produces
3D Gaussians from single- or multi-view inputs, for both indoor and outdoor scenes. We compare
with it on SCRREAM and Tanks & Temples (not on ScanNet++ since it is part of InfiniSplat train set), using the mesh extracted from its Gaussians with TSDF
fusion. Grog3D gets comparable F1 scores and higher recall (table below): it stays aligned with
the predicted points while reliably filling in missing details, as the qualitative comparison
below also shows.

<table align="center">
  <tr>
    <th rowspan="3">Method</th>
    <th colspan="6">SCRREAM</th>
    <th colspan="4">Tanks &amp; Temples</th>
  </tr>
  <tr>
    <th colspan="2">1-view</th><th colspan="2">8-view</th><th colspan="2">16-view</th>
    <th colspan="2">1-view</th><th colspan="2">16-view</th>
  </tr>
  <tr>
    <th>F1↑</th><th>Rec↑</th><th>F1↑</th><th>Rec↑</th><th>F1↑</th><th>Rec↑</th>
    <th>HA-F1↑</th><th>Rec↑</th><th>HA-F1↑</th><th>Rec↑</th>
  </tr>
  <tr>
    <td>InfiniSplat v3</td>
    <td><b>0.724</b></td><td>0.655</td><td><b>0.859</b></td><td>0.820</td><td><b>0.908</b></td><td>0.879</td>
    <td>0.364</td><td>0.252</td><td>0.796</td><td>0.718</td>
  </tr>
  <tr>
    <td><b>Grog3D (ours)</b></td>
    <td>0.697</td><td><b>0.706</b></td><td>0.857</td><td><b>0.884</b></td><td>0.896</td><td><b>0.942</b></td>
    <td><b>0.592</b></td><td><b>0.479</b></td><td><b>0.862</b></td><td><b>0.804</b></td>
  </tr>
</table>

<p align="center">
  <a href="assets/infinisplat_v3_comparison.jpg"><img src="assets/infinisplat_v3_comparison.jpg" width="560" alt="Input views, InfiniSplat v3 meshes, Grog3D meshes and ground truth for three SCRREAM scenes and one Tanks &amp; Temples scene"></a>
  <br>
  <em>Rows, top to bottom: input views, InfiniSplat v3, Grog3D, ground truth. Three SCRREAM scenes
  and one Tanks &amp; Temples scene, with meshes shaded by normals. Click to enlarge.</em>
</p>

## Quickstart

### Minimal example

[example.py](example.py) turns four views of the room scene from the
[LLFF dataset](https://bmild.github.io/llff/) (bundled in `assets/example/room/`) into a
textured scene mesh, downloading the weights on first use:

```bash
python example.py   # writes out/room/single.ply, single_repaired.ply and single_textured.glb
```

Its core is a few calls:

```python
models = Models(torch.device("cuda"))
scene = prepare_scene(models, IMAGES, gravity=False)      # VGGT-Ω points, DINOv3 features
result = reconstruct_single(models, scene, SEED)         # Grog3D SS and Geo flows
_, mesh = write(result, OUT, "single")                   # raw and repaired meshes
pieces = texture_single(models, TextureModels(models.device), scene,
                        np.asarray(mesh.vertices), np.asarray(mesh.faces), SEED)
bake(pieces, scene.frame, f"{OUT}/single_texture", f"{OUT}/single_textured.glb", "trellis2-cuda")
```

### Command line

[run.py](run.py) runs the full pipeline on your own images, with every option. Reconstruct
the geometry of a scene from a few images (or from one):

```bash
python run.py view0.png view1.png view2.png view3.png --out out/
```

- Pass image files, or a directory (its images are read in name order). All images must have
  the same size. The **first image is the reference view**: its camera defines the output frame.
- `out/single.ply` is the generated scene mesh and `out/single_repaired.ply` a cleaned copy
  (hole filling, remeshing, ≤1M faces). `out/run.json` records the inputs and settings.
- Meshes are in the reference camera's frame (OpenCV axes: `+x` right, `+y` down, `+z`
  forward), in VGGT-Ω's units.
- With a fixed `--seed` (default 0), `single.ply` is reproducible bit for bit.

`python run.py --help` lists every option. The same command is installed as `grog3d`.

## Geometry and texture

Add `--texture` to also generate PBR materials (base colour, metallic, roughness) on the
repaired mesh and bake them into a textured GLB. We recommend the fast texture bake,
`--bake-kernels trellis2-cuda`:

```bash
python run.py view0.png view1.png view2.png view3.png --out out/ --texture --bake-kernels trellis2-cuda
```

This writes `out/single_textured.glb` (2048² texture atlas) next to the meshes above.

The fast bake is about 10× faster than the default reference bake (`--bake-kernels cumesh`),
with the same surface and colours; only the atlas layout differs ([details](docs/USAGE.md#texture)).

## Other features

| Feature | Flag | Use it for |
|---------|------|------------|
| Tiled reconstruction | `--chunks N` | Large scenes: an N×1×N grid of overlapping tiles, merged into one mesh (`chunks<N>.ply`). Used for the outdoor evaluations. |
| Gravity-aligned frame | `--gravity` | Runs the model in a Manhattan frame whose vertical is closest to the cameras' mean up direction. |
| Outdoor point filters | `--cull-radius R`, `--drop-floaters F` | Outdoor and unbounded captures: drop sky, background and flying VGGT points before they stretch the scene cube. Off by default; not for indoor scenes or single images. |
| Fast texture bake | `--bake-kernels trellis2-cuda` | With `--texture`: about 10× faster baking, same surface and colours ([above](#geometry-and-texture)). |
| Weights directory | `--weights DIR` | Read the weights from `DIR` instead of `$GROG3D_WEIGHTS` or `~/.cache/grog3d`. |

For example, an outdoor scene from four views with the filters of the ETH3D evaluation, plus
a 2×1×2 tiled reconstruction:

```bash
python run.py scene/images/ --out out/ --cull-radius 3 --drop-floaters 0.01 --chunks 2
```

[docs/USAGE.md](docs/USAGE.md) explains every argument, the outputs, how the tiling and the
filters work, and what is deterministic.

## Demo

**Try it online:** [Grog3D on Hugging Face Spaces](https://huggingface.co/spaces/facebook/grog3d),
no install needed.

To run it locally, a Gradio app serves the same pipeline in the browser, with the models kept
loaded between requests:

```bash
pip install --no-build-isolation -e ".[demo]"   # gradio 5 and opencv
python app.py              # then open http://localhost:7860
```

Upload images, or a video from which 1, 4, 8 or 16 frames are taken uniformly; tick
**Texture** for a textured GLB (always the fast bake). The default preset suits indoor
scenes; **Outdoor (ETH3D)** turns on the point filters, and **Advanced** exposes the chunks
N, the filters, the gravity frame and the seed. Results can be viewed in the page and
downloaded (meshes in the reference camera's frame, as with the command line).

## License

The majority of Grog3D is licensed under the FAIR Noncommercial Research License, however
portions of the project are available under separate license terms: Trellis.2 is licensed under
the MIT license, as are CuMesh, cubvh, xatlas and FlexGEMM; the TRELLIS.2 CUDA port is licensed
under the Apache 2.0 license; nvdiffrast is licensed under the NVIDIA Source Code License;
VGGT-Ω is licensed under the FAIR Noncommercial Research License; and PyTorch3D's farthest
point sampling kernel is licensed under the BSD license. See [LICENSE](LICENSE) and
[third_party/README.md](third_party/README.md).

The Grog3D weights are licensed under the FAIR Noncommercial Research License. The
[weights repository](https://huggingface.co/facebook/grog3d) also redistributes the TRELLIS and
TRELLIS.2 VAE (MIT License), VGGT-Ω (FAIR Noncommercial Research License) and DINOv3 (DINOv3
License) weights, which you use under their own terms; their licenses are in its `licenses/`
folder.

## Citation

```bibtex
@article{talegaonkar2026grog3d,
  title = {{Grog3D}: {3D} Grounded Generation of Complete Scenes from Sparse Views},
  author = {Chinmay Talegaonkar and Roman Shapovalov and Andrea Vedaldi and Tom Monnier},
  journal = {arXiv},
  volume = {2612.16782},
  year = {2026}
}
```

## Acknowledgements

Grog3D builds on these open-source projects:
[TRELLIS.2](https://github.com/microsoft/TRELLIS.2),
[VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega),
[DINOv3](https://github.com/facebookresearch/dinov3),
[CuMesh](https://github.com/JeffreyXiang/CuMesh),
[FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM),
[nvdiffrast](https://github.com/NVlabs/nvdiffrast),
[cubvh](https://github.com/ashawkey/cubvh),
[xatlas](https://github.com/jpcy/xatlas),
[trellis2-cuda](https://github.com/suvadityamuk/trellis2-cuda) and
[BuildRome](https://github.com/Applied-Intuition-Open-Source/BuildRome).
