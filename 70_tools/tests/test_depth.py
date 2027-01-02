"""Occlusion and thin geometry regressions. No display server is required."""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
AVAILABLE = importlib.util.find_spec("numpy") is not None
if AVAILABLE:
    import numpy as np
    from visualization.depth import orthographic, raster


@unittest.skipUnless(AVAILABLE, "Optional NumPy")
class DepthTests(unittest.TestCase):
    @staticmethod
    def colors():
        return np.array([[1., 0., 0., 1.], [0., 0., 1., 1.]])

    def test_crossing_faces_have_no_single_painter_order(self):
        faces = np.array([[[0, 0, 0], [5, 0, 5], [0, 5, 0]],
                          [[0, 0, 2], [0, 5, 2], [5, 0, 2]]])
        colors = self.colors()
        image = raster(faces, colors, 5, 5, batch=3)
        np.testing.assert_array_equal(image[0, 0], [0, 0, 255, 255])
        np.testing.assert_array_equal(image[0, 3], [255, 0, 0, 255])
        self.assertFalse(image[-1, -1].any())
        # Windings, input order and sample batching cannot affect distinct depths.
        again = raster(faces[::-1, ::-1], colors[::-1], 5, 5)
        np.testing.assert_array_equal(again, image)

    def test_laminate_and_hole(self):
        # Two concentric square rings leave a real through hole. The separation
        # is much smaller than the pixel width. Preserve both the hole and depth.
        points = np.array([[0, 0], [8, 0], [8, 8], [0, 8],
                           [2, 2], [6, 2], [6, 6], [2, 6]])
        indices = []
        for a in range(4):
            b = (a + 1) % 4
            indices.extend([[a, b, b + 4], [a, b + 4, a + 4]])
        ring = np.column_stack((points, np.full(8, 1.)))[indices]
        faces = np.vstack([ring + [0, 0, 1e-9], ring])
        img = raster(faces, self.colors().repeat(8, axis=0), 8, 8, batch=7)
        expected = np.full((8, 8), 255)
        expected[2:6, 2:6] = 0
        np.testing.assert_array_equal(img[:, :, 0], expected)
        np.testing.assert_array_equal(img[:, :, 3], expected)
        self.assertFalse(img[:, :, 2].any())

    def test_seams_clipping_and_degenerate_faces(self):
        square = np.array([[[-2, -2, .3], [8, -2, .3], [8, 8, .3]],
                           [[-2, -2, .3], [8, 8, .3], [-2, 8, .3]]])
        result = raster(square, self.colors(), 8, 8, batch=1)
        self.assertTrue((result[:, :, 3] == 255).all())
        self.assertTrue((np.diag(result[:, :, 2]) == 255).all())
        zero = np.zeros_like(square)
        self.assertFalse(raster(zero, self.colors(), 8, 8).any())
        self.assertFalse(raster(square + 10, self.colors(), 3, 3).any())
        with self.assertRaises(ValueError):
            raster(square * math.nan, self.colors(), 8, 8)
        with self.assertRaises(ValueError):
            raster(square, self.colors()[:1], 8, 8)

    def test_random_against_ray_intersections(self):
        rng = np.random.default_rng(546)
        points = rng.uniform(-2, 10, (50, 3, 3))
        colors = np.column_stack((rng.random((50, 3)), np.ones(50)))
        expected = np.zeros((7, 9, 4), np.uint8)
        for y in range(7):
            for x in range(9):
                near = -math.inf
                for p, color in zip(points, colors):
                    matrix = np.vstack((p[:, :2].T, np.ones(3)))
                    weights = np.linalg.solve(matrix, [x + .5, y + .5, 1])
                    depth = weights @ p[:, 2]
                    if min(weights) >= 0 and depth > near:
                        near = depth
                        expected[y, x] = np.rint(255 * color)
        for batch in [11, 10000]:
            np.testing.assert_array_equal(raster(points, colors, 9, 7, batch=batch), expected)

    def test_projection_scale_and_translation(self):
        faces = np.array([[[0, 0, 0], [0, 4, 0], [0, 0, 2]]], dtype=float)
        original = faces.copy()
        img, center, span = orthographic(faces, self.colors()[:1], 0, 0, (20, 20))
        self.assertEqual(img.shape, (10, 20, 4))
        np.testing.assert_allclose(center, [2, 1])
        np.testing.assert_allclose(span, [4, 2])
        translated = orthographic(faces + [9, 5, 2], self.colors()[:1], 0, 0, (20, 20))
        np.testing.assert_allclose(translated[1], [7, 3])
        np.testing.assert_array_equal(translated[0], img)
        np.testing.assert_array_equal(faces, original)

    @unittest.skipUnless(os.environ.get("S29R_TEST_ROOT") and
                         importlib.util.find_spec("matplotlib"), "Optional S29-R delivery")
    def test_verified_pose_keeps_all_facets(self):
        import render_pose
        import replay
        import struct
        root = Path(os.environ["S29R_TEST_ROOT"]).resolve()
        cycle = replay.inspect(root)["cycles"][0]
        event = cycle["stages"][3]
        frame = event["frames"][event["row"]["identity_csv_line"]]
        actual = [len(faces) for _, _, faces, _ in render_pose.scene(root, frame)]
        counts = []
        manifest = json.loads(replay.reference().MANIFEST.read_bytes())
        for entry in manifest["files"]:
            if not entry["path"].endswith(".stl"):
                continue
            path = root / entry["path"]
            with path.open("rb") as stream:
                stream.seek(80)
                counts.append(struct.unpack("<I", stream.read(4))[0])
        self.assertEqual(len(actual), 20)
        self.assertCountEqual(actual, counts)


if __name__ == "__main__":
    unittest.main()
