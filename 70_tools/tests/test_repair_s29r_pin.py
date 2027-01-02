"""The STEP round trip is enabled by S29R_PIN_TEST_INPUT (isolated source pin)."""
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
AVAILABLE = all(importlib.util.find_spec(p) for p in ("numpy", "scipy", "OCP"))
if AVAILABLE:
    AVAILABLE = importlib.util.find_spec("OCP.collections") is not None
if AVAILABLE:
    import numpy as np
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    import repair_s29r_pin as pin


@unittest.skipUnless(AVAILABLE, "Optional cadquery-ocp 8, NumPy and SciPy")
class PinTests(unittest.TestCase):
    def test_unrecognized_data_not_parsed(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "O01.bin"
            path.write_bytes(b"other revision")
            out = Path(temp) / "result"
            with patch.object(pin, "read", side_effect=AssertionError("read untrusted input")):
                with self.assertRaisesRegex(ValueError, "Unrecognized"):
                    pin.repair(path, out)
            self.assertFalse(out.exists())
            self.assertEqual(path.read_bytes(), b"other revision")

    def test_refuses_existing_destination(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "result"
            out.mkdir()
            marker = out / (pin.PIN + ".step")
            marker.write_bytes(b"previous")
            with self.assertRaises(FileExistsError):
                pin.repair(Path(temp) / "missing.bin", out)
            self.assertEqual(marker.read_bytes(), b"previous")

    def test_unexpected_topology(self):
        box = BRepPrimAPI_MakeBox(2., 4., 6.).Solid()
        self.assertAlmostEqual(pin.volume(box), 48.)
        np.testing.assert_allclose(pin.envelope(box), [[0, 0, 0], [2, 4, 6]], atol=1e-7)
        with self.assertRaisesRegex(ValueError, "original pin"):
            pin.rebuild(box)
        with self.assertRaisesRegex(ValueError, "face count"):
            pin.validate(box, box)

    @staticmethod
    def endpoint_gap(shape):
        errors = []
        for e in pin.children(shape, pin.TopAbs_EDGE):
            if pin.BRep_Tool.Degenerated_s(e):
                continue
            curve = pin.BRepAdaptor_Curve(e)
            for vertex, t in [(pin.TopExp.FirstVertex_s(e), curve.FirstParameter()),
                              (pin.TopExp.LastVertex_s(e), curve.LastParameter())]:
                errors.append(curve.Value(t).Distance(pin.BRep_Tool.Pnt_s(vertex)))
        return max(errors)

    @unittest.skipUnless(os.environ.get("S29R_PIN_TEST_INPUT"), "Optional original pin")
    def test_failed_export_leaves_no_partial_output(self):
        source = Path(os.environ["S29R_PIN_TEST_INPUT"])
        before = pin.digest(source)
        self.assertEqual(pin.SOURCES[before], "PIN")
        with TemporaryDirectory() as temp:
            out = Path(temp) / "result"
            with patch.object(pin, "exchange", side_effect=ValueError("export failed")):
                with self.assertRaisesRegex(ValueError, "export failed"):
                    pin.repair(source, out)
            self.assertEqual(list(Path(temp).iterdir()), [])
            self.assertEqual(pin.digest(source), before)

    @unittest.skipUnless(os.environ.get("S29R_PIN_TEST_INPUT"), "Optional original pin")
    def test_native_and_step_have_consistent_endpoints(self):
        source = Path(os.environ["S29R_PIN_TEST_INPUT"])
        before = pin.digest(source)
        self.assertEqual(pin.SOURCES[before], "PIN")
        original = pin.read(str(source))
        self.assertAlmostEqual(self.endpoint_gap(original), .2268639, places=6)
        self.assertEqual(len(list(pin.children(original, pin.TopAbs_FACE))), 13)
        pin.STEPControl_Writer()  # initialize OCCT's exchange parameters
        setting = pin.Interface_Static.CVal_s("write.precision.mode")
        with TemporaryDirectory() as temp:
            out = Path(temp) / "out"
            pin.repair(source, out)
            self.assertEqual(pin.Interface_Static.CVal_s("write.precision.mode"), setting)
            self.assertEqual(pin.digest(source), before)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             [pin.PIN + ext for ext in (".bin", ".step")])
            reader = pin.STEPControl_Reader()
            status = reader.ReadFile(str(out / (pin.PIN + ".step")))
            self.assertEqual(status, pin.IFSelect_RetDone)
            self.assertEqual(reader.TransferRoots(), 1)
            for shape in (pin.read(str(out / (pin.PIN + ".bin"))), reader.OneShape()):
                solid, = pin.children(shape, pin.TopAbs_SOLID)
                self.assertTrue(pin.BRepCheck_Analyzer(solid, True, False, True).IsValid())
                self.assertLess(self.endpoint_gap(solid), 2e-6)
                np.testing.assert_allclose(pin.envelope(solid), pin.envelope(original),
                                           rtol=0, atol=2e-6)
                self.assertAlmostEqual(pin.volume(solid), 7.5568882, places=5)
                self.assertEqual(len(list(pin.children(solid, pin.TopAbs_FACE))), 11)


if __name__ == "__main__":
    unittest.main()
