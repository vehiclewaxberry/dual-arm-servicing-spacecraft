"""独立核验线性扭转双支、基座参与及壳阻尼投影。"""
import importlib.util
import unittest

import numpy as np

from setup_case import baseline


@unittest.skipUnless(importlib.util.find_spec('pychrono') and importlib.util.find_spec('scipy'),
                     'optional PyChrono and SciPy dependencies')
class TestTorsionModes(unittest.TestCase):
    def test_identify_torsion_pair(self):
        from torsion_modes import run
        with baseline():
            same, opposite = run([4], calibration=8)
        self.assertEqual((same['branch'], opposite['branch']), ('same', 'opposite'))
        np.testing.assert_allclose([same['frequency_hz'], opposite['frequency_hz']],
                                   [19.33612, 19.50117], atol=2e-4, rtol=0.)
        np.testing.assert_allclose([same['tip_ny_over_py'], opposite['tip_ny_over_py']],
                                   [1., -1.], atol=1e-4, rtol=0.)
        self.assertLess(abs(same['base_y_over_py']), 1e-5)
        self.assertGreater(abs(opposite['base_y_over_py']), .01)
        for row in (same, opposite):
            self.assertAlmostEqual(row['projected_beta_s']/row['beta_s'], 1., delta=1e-4)
            self.assertAlmostEqual(row['projected_zeta'], .005, delta=.00012)
            self.assertLess(row['force_rel'], 1e-5)


if __name__ == '__main__':
    unittest.main()
