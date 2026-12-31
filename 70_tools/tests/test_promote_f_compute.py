import importlib.util
from pathlib import Path
import unittest


def _load_module():
    mod_path = Path(__file__).resolve().parents[1] / "promote_f_compute_results.py"
    spec = importlib.util.spec_from_file_location("promote_f_compute_results", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestPromoteFComputeResults(unittest.TestCase):
    def test_builtin_suite(self) -> None:
        mod = _load_module()
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(mod._SelfTestSuite)
        result = unittest.TextTestRunner(verbosity=0).run(suite)
        self.assertTrue(result.wasSuccessful())


if __name__ == "__main__":
    unittest.main()
