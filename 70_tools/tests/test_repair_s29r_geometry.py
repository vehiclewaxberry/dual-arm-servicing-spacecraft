"""Synthetic cavity tests plus optional regression tests on two original parts."""
import importlib.util
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
AVAILABLE = all(importlib.util.find_spec(d) for d in ("OCP", "numpy", "scipy"))
if AVAILABLE:
    AVAILABLE = importlib.util.find_spec("OCP.collections") is not None
if AVAILABLE:
    import numpy as np
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    import repair_s29r_geometry as geo


@unittest.skipUnless(AVAILABLE, "Optional cadquery-ocp 8, NumPy and SciPy")
class ContactTests(unittest.TestCase):
    @staticmethod
    def composed(outer, void):
        builder = BRepBuilderAPI_MakeSolid()
        shell, = geo.shells(outer)
        pocket, = geo.shells(void)
        builder.Add(shell)
        builder.Add(TopoDS.Shell(pocket.Reversed()))
        return builder.Solid()

    def test_touching_pocket_opens_without_changing_material_volume(self):
        part = BRepPrimAPI_MakeBox(4., 4., 4.).Solid()
        pocket = BRepPrimAPI_MakeBox(gp_Pnt(1., 1., 2.), 2., 2., 2.).Solid()
        source = self.composed(part, pocket)
        self.assertGreater(geo.interference_count(source), 0)
        fixed = geo.subtract_cavities(source)
        self.assertEqual(len(list(geo.shells(fixed))), 1)
        self.assertEqual(geo.interference_count(fixed), 0)
        self.assertAlmostEqual(geo.volume(fixed), 56.)
        self.assertAlmostEqual(geo.area(source) - geo.area(fixed), 8.)
        np.testing.assert_allclose(geo.envelope(source), geo.envelope(fixed), atol=2e-6)

    def test_cavity_outside_is_rejected(self):
        outer = BRepPrimAPI_MakeBox(4., 4., 4.).Solid()
        void = BRepPrimAPI_MakeBox(gp_Pnt(2., 2., 3.), 1., 1., 2.).Solid()
        with self.assertRaisesRegex(ValueError, "volume"):
            geo.subtract_cavities(self.composed(outer, void))

    def test_wrong_topology_and_missing_void_are_rejected(self):
        box = BRepPrimAPI_MakeBox(4., 4., 4.).Solid()
        with self.assertRaisesRegex(ValueError, "source contact"):
            geo.fix_contact(box)
        with self.assertRaisesRegex(ValueError, "enclosed voids"):
            geo.subtract_cavities(box)
        with self.assertRaisesRegex(ValueError, "edge incidence"):
            geo.fix_manifold(box)
        self.assertEqual(geo.irregular_edges(box), [])

    def test_no_partial_files_when_assembly_check_fails(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "out"
            source = Path(temp) / "input"
            source.write_bytes(b"stub")
            fake = BRepPrimAPI_MakeBox(4., 4., 4.).Solid()
            with (patch.object(geo, "read", return_value=fake),
                  patch.dict(geo.pin.SOURCES, {geo.digest(source): "O01"})):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    geo.repair(source, out)
            self.assertFalse(out.exists())
            self.assertEqual(source.read_bytes(), b"stub")

    def test_unknown_revision_does_not_start_a_repair(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "SVC00.bin"
            source.write_bytes(b"different assembly")
            out = Path(temp) / "out"
            with patch.object(geo, "read", side_effect=AssertionError("unverified input")):
                with self.assertRaisesRegex(ValueError, "Unrecognized"):
                    geo.repair(source, out)
            self.assertFalse(out.exists())

    def test_no_overwrite(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "out"
            out.mkdir()
            old = out / "CUBEADCS.step"
            old.write_bytes(b"preserve")
            with self.assertRaises(FileExistsError):
                geo.repair(old, out)
            self.assertEqual(old.read_bytes(), b"preserve")

    @unittest.skipUnless(os.environ.get("S29R_CONTACT_TEST_INPUT"), "Optional original contact")
    def test_original_contact_binary_and_step_roundtrips(self):
        source = Path(os.environ["S29R_CONTACT_TEST_INPUT"])
        self.assertEqual(geo.digest(source), geo.CONTACT_HASH)
        original = geo.read(str(source))
        with TemporaryDirectory() as temp:
            out = Path(temp) / "repaired"
            geo.repair(source, out)
            self.assertEqual(geo.digest(source), geo.CONTACT_HASH)
            self.assertEqual(sorted(x.name for x in out.iterdir()),
                             ["CUBEADCS.bin", "CUBEADCS.step"])
            reader = geo.pin.STEPControl_Reader()
            self.assertEqual(reader.ReadFile(str(out / "CUBEADCS.step")), geo.pin.IFSelect_RetDone)
            self.assertEqual(reader.TransferRoots(), 1)
            for root in (reader.OneShape(), geo.read(str(out / "CUBEADCS.bin"))):
                obj, = geo.children(root, geo.TopAbs_SOLID)
                geo.validate_contact(original, obj)
                self.assertEqual(geo.interference_count(obj), 0)
                self.assertAlmostEqual(geo.volume(obj), 878.27251157, places=5)

    @unittest.skipUnless(os.environ.get("S29R_MANIFOLD_TEST_INPUT"), "Optional original manifold")
    def test_cross_bore_volume_and_strict_roundtrip(self):
        source = Path(os.environ["S29R_MANIFOLD_TEST_INPUT"])
        self.assertEqual(geo.digest(source), geo.MANIFOLD_HASH)
        original = geo.read(str(source))
        self.assertEqual(geo.irregular_edges(original), [3, 3])
        r, depth = 1.29, 3.997625262440956
        expected = 872. - math.pi * r**2 * (10. + depth) + 8 * r**3 / 3
        with TemporaryDirectory() as temp:
            out = Path(temp) / "repaired"
            geo.repair(source, out)
            self.assertEqual(geo.digest(source), geo.MANIFOLD_HASH)
            self.assertEqual(sorted(x.name for x in out.iterdir()),
                             [geo.MANIFOLD + ext for ext in (".bin", ".step")])
            reader = geo.pin.STEPControl_Reader()
            self.assertEqual(reader.ReadFile(str(out / (geo.MANIFOLD + ".step"))),
                             geo.pin.IFSelect_RetDone)
            self.assertEqual(reader.TransferRoots(), 1)
            for root in (reader.OneShape(), geo.read(str(out / (geo.MANIFOLD + ".bin")))):
                fixed, = geo.children(root, geo.TopAbs_SOLID)
                geo.validate_manifold(original, fixed)
                self.assertEqual(geo.irregular_edges(fixed), [])
                self.assertAlmostEqual(geo.volume(fixed), expected, places=5)
                np.testing.assert_allclose(geo.envelope(original), geo.envelope(fixed),
                                           rtol=0, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
