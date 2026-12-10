# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The bake's two texel -> surface-point backends (`--bake-kernels`) agree."""

import unittest

import torch
import trimesh


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class NearestSurfaceTest(unittest.TestCase):
    def setUp(self) -> None:
        from grog3d.inference import bake

        self.bake = bake
        mesh = trimesh.creation.icosphere(subdivisions=5)  # 20480 faces
        mesh.vertices *= [1.0, 0.6, 0.3]  # anisotropic, so ties are rare
        self.vertices = torch.as_tensor(
            mesh.vertices, dtype=torch.float32, device="cuda"
        )
        self.faces = torch.as_tensor(mesh.faces, dtype=torch.int32, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(0)
        # Anywhere in the bounding box: inside, points near the medial axis have several
        # equally close surface points, so only the distance is unique there.
        self.points = torch.rand(200_000, 3, generator=g, device="cuda") * 2.4 - 1.2
        # Near the surface, as the bake's texel queries are: the nearest point is unique.
        samples, _ = trimesh.sample.sample_surface(mesh, 200_000, seed=0)
        jitter = torch.randn(200_000, 3, generator=g, device="cuda") * 1e-3
        self.near = (
            torch.as_tensor(samples, dtype=torch.float32, device="cuda") + jitter
        )

    def _both(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return tuple(
            self.bake.nearest_surface(points, self.vertices, self.faces, k)
            for k in ("cumesh", "trellis2-cuda")
        )

    def test_backends_agree_on_the_distance_everywhere(self) -> None:
        ref, fast = self._both(self.points)
        self.assertEqual(fast.shape, (self.points.shape[0], 3))
        torch.testing.assert_close(
            (fast - self.points).norm(dim=-1),
            (ref - self.points).norm(dim=-1),
            atol=1e-6,
            rtol=0,
        )

    def test_backends_return_the_same_points_near_the_surface(self) -> None:
        ref, fast = self._both(self.near)
        # Nearest points on an edge shared by two faces may come from either face, and
        # the two reconstructions differ by float32 rounding (~3e-5 here). The bake reads
        # the PBR voxels at 1/512 ~ 2e-3, so 1e-4 is far below anything it can see.
        torch.testing.assert_close(fast, ref, atol=1e-4, rtol=0)

    def test_points_lie_at_their_distance_from_the_mesh(self) -> None:
        import trellis2_cuda

        dist, _, _ = trellis2_cuda.mesh_udf(self.vertices, self.faces, self.points)
        fast = self.bake.nearest_surface(
            self.points, self.vertices, self.faces, "trellis2-cuda"
        )
        torch.testing.assert_close(
            (fast - self.points).norm(dim=-1), dist, atol=1e-5, rtol=0
        )

    def test_unknown_kernels_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.bake.nearest_surface(self.points, self.vertices, self.faces, "other")


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class UnwrapTest(unittest.TestCase):
    """`unwrap` with each `--bake-kernels` value: same surface, valid UVs."""

    @classmethod
    def setUpClass(cls) -> None:
        import numpy as np
        from grog3d.inference import bake

        cls.bake = bake
        # Large flat-ish regions so CuMesh makes charts above the 1024-face split size.
        mesh = trimesh.creation.icosphere(subdivisions=6)  # 81920 faces
        mesh.vertices *= [1.0, 0.6, 0.3]
        cls.vertices = np.asarray(mesh.vertices, dtype=np.float32) * 0.4
        cls.faces = np.asarray(mesh.faces, dtype=np.int32)
        cls.out = {
            k: bake.unwrap(cls.vertices, cls.faces, k) for k in bake.BAKE_KERNELS
        }

    def test_same_faces_as_the_reference_unwrap(self) -> None:
        ref_v, ref_f = self.out["cumesh"][:2]
        v, f = self.out["trellis2-cuda"][:2]
        self.assertEqual(len(f), len(ref_f))
        a = sorted(tuple(sorted(map(tuple, t.round(6).tolist()))) for t in ref_v[ref_f])
        b = sorted(tuple(sorted(map(tuple, t.round(6).tolist()))) for t in v[f])
        self.assertEqual(a, b)

    def test_uvs_are_a_valid_atlas(self) -> None:
        import numpy as np

        v, f, uv, n = self.out["trellis2-cuda"]
        self.assertEqual(uv.shape, (len(v), 2))
        self.assertEqual(n.shape, (len(v), 3))
        self.assertTrue(np.all(uv >= 0) and np.all(uv <= 1))
        t = uv[f].astype(np.float64)
        area = 0.5 * np.abs(
            (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
            - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])
        )
        self.assertLessEqual(
            area.sum(), 1.0
        )  # charts do not overlap past the unit square
        self.assertGreater(area.sum(), 0.3)  # and fill a reasonable share of it


if __name__ == "__main__":
    unittest.main()
