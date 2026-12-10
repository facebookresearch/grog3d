# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import subprocess
import sys
import unittest

MODULES = (
    "grog3d.utils.filters",
    "grog3d.utils.grid_crossings",
    "grog3d.inference.chunks",
    "grog3d.inference.gravity",
    "grog3d.inference.pipeline",
    "grog3d.inference.postprocess",
    "grog3d.inference.run",
    "grog3d.inference.texture",
    "grog3d.models.flow",
    "trellis2_lite.models.sc_vae",
    "grog3d.utils.voxelize",
)


class ImportsTest(unittest.TestCase):
    def test_imports(self) -> None:
        for name in MODULES:
            with self.subTest(module=name):
                importlib.import_module(name)

    def test_bake_imports_in_its_own_process(self) -> None:
        # `texture` runs `bake` as a child process; check it imports standalone.
        result = subprocess.run(
            [sys.executable, "-c", "import grog3d.inference.bake"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
