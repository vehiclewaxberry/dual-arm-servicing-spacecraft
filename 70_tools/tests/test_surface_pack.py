"""Regression tests for optional link-local CAD display data, no GPU required."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
AVAILABLE = importlib.util.find_spec("numpy") is not None
if AVAILABLE:
    import numpy as np
    from visualization import surfaces
    from visualization.depth import orthographic


@unittest.skipUnless(AVAILABLE, "Optional NumPy")
class SurfaceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.v = np.array([[0., 0., 0.], [.3, 0., 0.], [0., .4, .2]], dtype="f4")
        self.n = np.tile([0., 0., 1.], (3, 1)).astype("f4")
        self.f = np.array([[0, 1, 2]], dtype="u4")

    def make(self, **overrides):
        file = self.root / "part.npz"
        values = dict(v=self.v, n=self.n, f=self.f)
        values.update(overrides)
        np.savez(file, **values)
        return dict(file=file.name, vertices=3, triangles=1, origin=[1., 2., 3.],
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest())

    def test_origin_precedes_rotation(self):
        pose = np.array([[0, -1, 0, 8], [1, 0, 0, 2], [0, 0, 1, 1], [0, 0, 0, 1]])
        n = np.tile([1., 0., 0.], (3, 1))
        row = self.make(n=n)
        points, normals, triangles = surfaces.block(self.root, row, pose, False)
        np.testing.assert_allclose(points[0], [6, 3, 4])
        np.testing.assert_allclose(points[1], [6, 3.3, 4])
        np.testing.assert_allclose(normals, np.tile([0, 1, 0], (3, 1)))
        np.testing.assert_array_equal(triangles, self.f)
        np.testing.assert_array_equal(surfaces.block(self.root, row, pose, True)[0], points)

    def test_depth_across_blocks_and_repeated_faces(self):
        # Project Y/Z with depth X. The rear sheet cannot overwrite the front.
        v = np.array([[0., 0., 0.], [0., 2., 0.], [0., 0., 2.]])
        view = surfaces.View(0, 0, (8, 8))
        view.include(v)
        view.allocate()
        view.draw(v, self.n, self.f, [1., 0., 0.])
        view.draw(v - [1e-10, 0, 0], self.n, self.f, [0., 0., 1.])
        self.assertEqual((view.image()[0][0, 0, :3] > 0).tolist(), [True, False, False])
        view.draw(v, self.n, np.tile(self.f, (2, 1)), [0., 1., 0.])
        rgba, center, span = view.image()
        self.assertGreater(rgba[0, 0, 1], 0)
        self.assertEqual(rgba[0, 0, 0], 0)
        ref = orthographic(v[self.f], np.ones((1, 4)), 0, 0, (8, 8))
        np.testing.assert_array_equal(rgba[..., 3], ref[0][..., 3])
        np.testing.assert_allclose(center, ref[1])
        np.testing.assert_allclose(span, ref[2])

    def test_per_corner_shading(self):
        v = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        view = surfaces.View(0, 0, (8, 8))
        view.include(v)
        view.allocate()
        view.draw(v, np.array([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.]]), self.f, [1., 1., 1.])
        rgba = view.image()[0]
        self.assertGreater(rgba[0, 0, 0], rgba[0, 6, 0])
        self.assertEqual(rgba[-1, -1, 3], 0)

    def test_unregistered_manifest_and_changed_chunk(self):
        (self.root / "manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            surfaces.manifest(self.root)
        row = self.make()
        (self.root / row["file"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed CAD block"):
            surfaces.block(self.root, row, np.eye(4), True)

    def test_reject_invalid_normals_and_indices(self):
        row = self.make(n=self.n * np.nan)
        with self.assertRaisesRegex(ValueError, "normals"):
            surfaces.block(self.root, row, np.eye(4), False)
        row = self.make(f=np.array([[0, 2, 3]], dtype="u4"))
        with self.assertRaisesRegex(ValueError, "triangles"):
            surfaces.block(self.root, row, np.eye(4), False)

    def test_body_frame_and_arm_selection(self):
        poses = {name: np.eye(4) for name in ("CUBE_R2", "arm_A__link6", "arm_B__link6")}
        poses["arm_B__link6"][1, 3] = .7
        row = self.make()
        parts = [dict(row, body=link, material="M") for link in ("CUBE_WORLD", "arm_A__link6", "arm_B__link6")]
        doc = dict(pose="O01", static_only=False, precision_flags=[], parts=3, triangles=3,
                   meshes=parts, palette={"M": [[.3, .4, .6], .1, .5]})
        raw = json.dumps(doc).encode()
        (self.root / "manifest.json").write_bytes(raw)
        with patch.dict(surfaces.PACKS, {hashlib.sha256(raw).hexdigest(): (3, 3)}):
            result = surfaces.render(self.root, poses, ((64, 64), (48, 48)))
        self.assertTrue(result["all"][0][..., 3].any())
        a, b = result["arm_A"], result["arm_B"]
        np.testing.assert_allclose(a[2], b[2])
        self.assertGreater(np.linalg.norm(a[1] - b[1]), .5)

    @unittest.skipUnless(os.environ.get("S29R_SURFACE_DIR"), "External S29-R O01 display pack")
    def test_external_pack(self):
        path = Path(os.environ["S29R_SURFACE_DIR"])
        doc = surfaces.manifest(path)
        faces = 0
        for row in doc["meshes"]:
            _, _, triangles = surfaces.block(path, row, np.eye(4), False)
            faces += len(triangles)
        self.assertEqual(faces, doc["triangles"])


if __name__ == "__main__":
    unittest.main()
