# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch
from grog3d import config
from grog3d.inference.chunks import Grid
from grog3d.inference.gravity import manhattan_scene_frame
from grog3d.inference.postprocess import remesh_resolution
from grog3d.inference.sampler import schedule
from grog3d.utils.points import Cube, fit_cube, pack


class TestPoints(unittest.TestCase):
    def test_fit_cube_pads_longest_side(self) -> None:
        points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [math.nan] * 3])
        cube, flat = fit_cube(points)
        self.assertEqual(len(flat), 2)
        self.assertAlmostEqual(
            float(cube.side), 2.0 * (1 + 2 * config.PAD_FRAC), places=5
        )
        centre = cube.lo + cube.side / 2
        torch.testing.assert_close(centre, torch.tensor([0.5, 1.0, 0.25]))

    def test_pack_groups_by_voxel_and_caps_crowded_voxels(self) -> None:
        generator = torch.Generator().manual_seed(0)
        sparse = torch.rand(100, 3, generator=generator)
        crowded = torch.rand(3000, 3, generator=generator) * 0.2  # one voxel of 4^3
        points = torch.cat([sparse, crowded]).double()
        confidence = 1 + 10 * torch.rand(len(points), generator=generator)
        rgb = torch.rand(len(points), 3, generator=generator)
        cube = Cube(
            lo=torch.zeros(3, dtype=torch.float64), side=torch.tensor(1.0001).double()
        )
        features, lengths = pack(points, confidence, rgb, cube, resolution=4)
        self.assertEqual(features.shape[1], 31)
        self.assertEqual(int(lengths.sum()), len(features))
        self.assertEqual(int(lengths.max()), config.MAX_POINTS_PER_VOXEL)
        self.assertTrue(
            bool((features[:, 3] >= 0).all() and (features[:, 3] < 1).all())
        )


def scene_box(x: float, y: float, z: float) -> torch.Tensor:
    """Two corners whose bound, padded by `PAD_FRAC` per side, spans ``(x, y, z)``."""
    return torch.tensor([[0.0, 0.0, 0.0], [x, y, z]]) / (1 + 2 * config.PAD_FRAC)


class TestGrid(unittest.TestCase):
    def test_two_by_one_by_two_shares_three_cells(self) -> None:
        grid = Grid.fit(scene_box(29.0, 4.0, 29.0), count=2)
        self.assertEqual(grid.counts, (2, 1, 2))
        self.assertAlmostEqual(grid.tile_side, 16.0, places=4)
        self.assertEqual(grid.strides, (13, 0, 13))
        self.assertEqual(grid.cells, (29, 16, 29))
        self.assertEqual(grid.offset((1, 0, 1)), (13, 0, 13))

    def test_tiles_shrink_as_count_grows(self) -> None:
        points = scene_box(55.0, 4.0, 55.0)
        sides = [Grid.fit(points, count=n).tile_side for n in (2, 3, 4)]
        self.assertTrue(sides[0] > sides[1] > sides[2])
        self.assertAlmostEqual(sides[2], 16.0, places=4)
        self.assertEqual(Grid.fit(points, count=4).strides, (13, 0, 13))

    def test_tall_scene_sets_the_side_and_keeps_the_overlap(self) -> None:
        grid = Grid.fit(scene_box(29.0, 20.0, 29.0), count=2)
        self.assertAlmostEqual(grid.tile_side, 20.0, places=4)
        self.assertEqual(grid.strides, (13, 0, 13))

    def test_shorter_horizontal_axis_keeps_the_overlap(self) -> None:
        grid = Grid.fit(scene_box(55.0, 4.0, 30.0), count=4)
        self.assertAlmostEqual(grid.tile_side, 16.0, places=4)
        self.assertEqual(grid.strides, (13, 0, 13))

    def test_tiles_cover_the_padded_points(self) -> None:
        points = scene_box(40.0, 7.0, 23.0)
        grid = Grid.fit(points, count=3)
        lo = torch.stack([grid.tile(ijk).lo for ijk in grid.ijks()])
        pad = (points[1] - points[0]) * config.PAD_FRAC
        self.assertTrue(bool((lo.amin(0) <= points[0] - pad + 1e-4).all()))
        self.assertTrue(
            bool((lo.amax(0) + grid.tile_side >= points[1] + pad - 1e-4).all())
        )
        frame = grid.frame()
        self.assertAlmostEqual(float(frame.side), grid.cell * max(grid.cells), places=4)


class TestSchedule(unittest.TestCase):
    def test_runs_from_one_to_zero(self) -> None:
        steps = schedule(config.SS_SAMPLER)
        self.assertEqual(len(steps), config.SS_SAMPLER["steps"])
        self.assertAlmostEqual(steps[0][0], 1.0)
        self.assertAlmostEqual(steps[-1][1], 0.0)
        self.assertTrue(all(t > t_prev for t, t_prev in steps))


class TestRemeshResolution(unittest.TestCase):
    def test_halvable_to_32(self) -> None:
        self.assertEqual(remesh_resolution(512), 512)
        self.assertEqual(remesh_resolution(1000), 1024)
        self.assertEqual(remesh_resolution(30), 30)


class TestGravity(unittest.TestCase):
    def test_recovers_a_tilted_floor_and_wall(self) -> None:
        u, v = torch.meshgrid(
            torch.linspace(-1, 1, 64), torch.linspace(1, 3, 64), indexing="ij"
        )
        floor = torch.stack([u, torch.ones_like(u), v], -1)
        wall = torch.stack([torch.full_like(u, 2.0), u, v], -1)
        angle = math.radians(20)
        tilt = torch.tensor(
            [
                [1, 0, 0],
                [0, math.cos(angle), -math.sin(angle)],
                [0, math.sin(angle), math.cos(angle)],
            ]
        )
        points = torch.stack([floor, wall]) @ tilt.T
        frame, _ = manhattan_scene_frame(points, tilt @ torch.tensor([0.0, -1.0, 0.0]))
        torch.testing.assert_close(
            frame @ tilt.double(), torch.eye(3).double(), atol=1e-3, rtol=0
        )
