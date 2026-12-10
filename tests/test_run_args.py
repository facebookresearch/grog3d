# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import io
import unittest

from grog3d.inference.run import parse_args


class PointFilterArgsTest(unittest.TestCase):
    def test_filters_are_off_by_default(self) -> None:
        args = parse_args(["a.png", "--out", "out"])
        self.assertIsNone(args.cull_radius)
        self.assertIsNone(args.drop_floaters)

    def test_eth3d_recipe(self) -> None:
        args = parse_args(
            ["a.png", "--out", "o", "--cull-radius", "3", "--drop-floaters", "0.01"]
        )
        self.assertEqual(args.cull_radius, 3.0)
        self.assertEqual(args.drop_floaters, 0.01)

    def test_rejects_out_of_range_values(self) -> None:
        for flag, value in (("--cull-radius", "0"), ("--drop-floaters", "1.5")):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(["a.png", "--out", "o", flag, value])


class BakeKernelsArgsTest(unittest.TestCase):
    def test_default_is_the_reference_cumesh_path(self) -> None:
        self.assertEqual(parse_args(["a.png", "--out", "o"]).bake_kernels, "cumesh")

    def test_trellis2_cuda_option(self) -> None:
        args = parse_args(["a.png", "--out", "o", "--bake-kernels", "trellis2-cuda"])
        self.assertEqual(args.bake_kernels, "trellis2-cuda")

    def test_rejects_unknown_kernels(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["a.png", "--out", "o", "--bake-kernels", "other"])
