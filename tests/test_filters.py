# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from grog3d.models.encoders import Geometry
from grog3d.utils.filters import drop_floaters, filter_points, radius_cull

SIDE = 160  # > the 128^3 floater grid, so the plane stays 26-connected
FAR = 400.0


def plane(confidence: float = 5.0) -> Geometry:
    """One identity camera with unit intrinsics: pixel ``(y, x)`` at depth 1 is the point
    ``(x, y, 1)``, so the view is a dense plane of unit spacing."""
    return Geometry(
        depth=torch.ones(1, SIDE, SIDE),
        confidence=torch.full((1, SIDE, SIDE), confidence),
        extrinsics=torch.eye(3, 4)[None],
        intrinsics=torch.eye(3)[None],
        camera_tokens=torch.zeros(1, 2048),
    )


def kept(geometry: Geometry) -> torch.Tensor:
    return torch.isfinite(geometry.depth[0])


class RadiusCullTest(unittest.TestCase):
    def test_drops_a_far_pixel_and_keeps_the_plane(self) -> None:
        geometry = plane()
        geometry.depth[0, 0, 0] = FAR  # (0, 0, 400): ~6.6 median distances out
        culled, record = radius_cull(geometry, radius=3.0)
        self.assertFalse(bool(kept(culled)[0, 0]))
        self.assertEqual(int(kept(culled).sum()), SIDE * SIDE - 1)
        self.assertEqual(record["culled_pixels"], 1)
        self.assertEqual(record["kept_pixels"], SIDE * SIDE - 1)

    def test_radius_is_in_median_distances(self) -> None:
        # The plane's corners lie ~1.8 median distances from its centre.
        _, wide = radius_cull(plane(), radius=3.0)
        _, tight = radius_cull(plane(), radius=1.0)
        self.assertEqual(wide["culled_pixels"], 0)
        self.assertGreater(tight["culled_pixels"], 0)

    def test_leaves_the_input_untouched(self) -> None:
        geometry = plane()
        geometry.depth[0, 0, 0] = FAR
        radius_cull(geometry, radius=3.0)
        self.assertTrue(bool(kept(geometry).all()))


class DropFloatersTest(unittest.TestCase):
    def test_drops_a_small_disconnected_piece(self) -> None:
        geometry = plane()
        geometry.depth[0, 0, 0] = FAR  # one confident pixel far from the plane
        dropped, record = drop_floaters(geometry, min_frac=0.01)
        self.assertFalse(bool(kept(dropped)[0, 0]))
        self.assertEqual(int(kept(dropped).sum()), SIDE * SIDE - 1)
        self.assertEqual(record["dropped_pieces"], 1)
        self.assertEqual(record["dropped_confident_pixels"], 1)

    def test_keeps_a_piece_above_the_fraction(self) -> None:
        # The far pixel is also the confident bound's far face, which stays inside.
        geometry = plane()
        geometry.depth[0, 0, 0] = FAR
        dropped, record = drop_floaters(geometry, min_frac=1e-5)
        self.assertEqual(record["dropped_pixels"], 0)
        self.assertTrue(bool(kept(dropped).all()))

    def test_low_confidence_pixels(self) -> None:
        geometry = plane()
        geometry.confidence[0, 10, 10] = 1.5  # inside the confident plane: kept
        geometry.depth[0, 0, 0] = FAR  # outside the confident bound: dropped
        geometry.confidence[0, 0, 0] = 1.5
        dropped, record = drop_floaters(geometry, min_frac=0.01)
        self.assertTrue(bool(kept(dropped)[10, 10]))
        self.assertFalse(bool(kept(dropped)[0, 0]))
        self.assertEqual(record["dropped_confident_pixels"], 0)

    def test_needs_confident_points(self) -> None:
        with self.assertRaises(ValueError):
            drop_floaters(plane(confidence=1.5), min_frac=0.01)


class FilterPointsTest(unittest.TestCase):
    def test_off_by_default(self) -> None:
        geometry = plane()
        filtered, record = filter_points(geometry)
        self.assertIs(filtered, geometry)
        self.assertEqual(record, {})

    def test_cull_runs_before_the_floater_drop(self) -> None:
        geometry = plane()
        geometry.depth[0, 0, 0] = FAR
        filtered, record = filter_points(geometry, cull_radius=3.0, floater_frac=0.01)
        self.assertEqual(record["cull_radius"]["culled_pixels"], 1)
        # The far pixel is already gone, so the floater pass sees one piece.
        self.assertEqual(record["drop_floaters"]["dropped_pixels"], 0)
        self.assertEqual(int(kept(filtered).sum()), SIDE * SIDE - 1)
