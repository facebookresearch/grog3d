# trellis2_lite: pruned TRELLIS.2 code

- **Upstream:** https://github.com/microsoft/TRELLIS.2 (MIT, Copyright (c) Microsoft
  Corporation; see `LICENSE` in this folder).
- **Upstream commit:** `1762f493fe` (2025-12-17). The code reached this repository through
  Meta's internal vendored copy, whose import is byte-identical to that commit (all 141 files,
  with `o-voxel/` renamed `o_voxel/`).
- **Package name:** `trellis2_lite`, installed by the root `setup.py`. It is renamed so it
  cannot shadow an installed upstream `trellis2`.

## What is here and where it came from

| File | Upstream source |
|------|-----------------|
| `modules/attention.py` | `trellis2/modules/attention/modules.py` |
| `modules/norm.py` | `trellis2/modules/norm.py` |
| `modules/spatial.py` | `trellis2/modules/spatial.py` |
| `modules/transformer.py` | `trellis2/modules/transformer/{blocks,modulated}.py` |
| `modules/utils.py` | `trellis2/modules/utils.py` |
| `modules/sparse/tensor.py` | `trellis2/modules/sparse/basic.py` |
| `modules/sparse/attention.py` | `trellis2/modules/sparse/attention/modules.py` |
| `modules/sparse/conv.py` | `trellis2/modules/sparse/conv/conv_flex_gemm.py` |
| `modules/sparse/linear.py` | `trellis2/modules/sparse/{linear,nonlinearity}.py` |
| `modules/sparse/spatial.py` | `trellis2/modules/sparse/spatial/{basic,spatial2channel}.py` |
| `modules/sparse/transformer.py` | `trellis2/modules/sparse/transformer/{blocks,modulated}.py` |
| `models/ss_decoder.py` | `trellis2/models/sparse_structure_vae.py` (decoder only) |
| `models/sc_vae.py` | `trellis2/models/sc_vaes/sparse_unet_vae.py` |
| `models/mesh_extraction.py` | `o_voxel/o_voxel/convert/flexible_dual_grid.py` |

## Changes from upstream

- **Pruned to inference.** Only the classes the released checkpoints use are kept, with no
  training code or alternative backends. Sparse convolution runs only on FlexGEMM.
- **Attention.** Attention runs on flash-attn (dense) and xformers (sparse/varlen), the
  backends the model was evaluated with. Added `PackedContext`, a packed variable-length
  cross-attention context used by grog3d's camera and point conditioning.
- **Imports and layout.** Modules are merged into fewer files, and imports are rewritten
  to `trellis2_lite.*`.
- **Style.** Type hints and docstrings were added and dead code removed.

grog3d files that are only partly adapted from TRELLIS.2 or O-Voxel stay under `grog3d/`.
Their headers say which upstream file they draw on: `grog3d/models/flow.py`,
`grog3d/grid_crossings.py`, `grog3d/inference/bake.py` and
`grog3d/inference/postprocess.py`.
