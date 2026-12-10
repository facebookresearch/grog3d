# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Release licensing: the root license, the README notice, and the Meta copyright line on
third-party files we modified (required by Open Source Legal)."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
META = "Copyright (c) Meta Platforms, Inc. and affiliates."

# Third-party files changed from upstream (third_party/README.md lists the changes).
MODIFIED_THIRD_PARTY = [
    "third_party/CuMesh/setup.py",
    "third_party/CuMesh/cumesh/xatlas.py",
    "third_party/CuMesh/src/clean_up.cu",
    "third_party/CuMesh/src/connectivity.cu",
    "third_party/CuMesh/src/dtypes.cuh",
    "third_party/CuMesh/src/io.cu",
    "third_party/CuMesh/src/remesh/svox2vert.cu",
    "third_party/CuMesh/src/shared.h",
    "third_party/CuMesh/src/simplify.cu",
    "third_party/CuMesh/third_party/cubvh/include/cpu/spmc.h",
    "third_party/FlexGEMM/setup.py",
    "third_party/FlexGEMM/flex_gemm/kernels/__init__.py",
    "third_party/FlexGEMM/flex_gemm/kernels/triton/grid_sample/indice_weighed_sum_fwd.py",
    "third_party/FlexGEMM/flex_gemm/kernels/triton/spconv/config.py",
    "third_party/FlexGEMM/flex_gemm/utils/autotuner.py",
    "third_party/nvdiffrast/setup.py",
    "third_party/nvdiffrast/nvdiffrast/torch/ops.py",
] + sorted(
    str(p.relative_to(ROOT))
    for p in (ROOT / "third_party/trellis2/trellis2_lite").rglob("*.py")
    if p.read_text().strip()
)


def _heading(path: str, lines: int = 12) -> str:
    return "\n".join((ROOT / path).read_text().splitlines()[:lines])


def test_root_license_is_fair_noncommercial():
    text = (ROOT / "LICENSE").read_text()
    assert text.lstrip().startswith(
        "FAIR Noncommercial Research License\nv1 Last Updated:"
    )
    assert "Sections 3, 4 and 7 shall survive" in " ".join(
        text.split()
    )  # the current template
    assert (
        "INSTRUCTIONS FOR USE" not in text
    )  # the template's internal header is not shipped


def test_readme_has_legal_notice():
    readme = (ROOT / "README.md").read_text()
    assert (
        "The majority of Grog3D is licensed under the FAIR Noncommercial Research License, however "
        "portions of the project are "
        "available under separate license terms: Trellis.2 is licensed under the MIT license"
    ) in " ".join(readme.split())


@pytest.mark.parametrize("path", MODIFIED_THIRD_PARTY)
def test_modified_third_party_file_has_meta_copyright(path):
    heading = _heading(path)
    assert META in heading
    assert "Modifications Copyright" not in heading


@pytest.mark.parametrize(
    "path", [p for p in MODIFIED_THIRD_PARTY if p.startswith("third_party/trellis2/")]
)
def test_trellis2_keeps_microsoft_notice(path):
    assert "Copyright (c) Microsoft Corporation, MIT License" in _heading(path)


def test_internal_legal_note_not_shipped():
    assert not (ROOT / "new.md").exists()
