"""可选长时回归。S29R_LONG_TESTS=1 python -B -m unittest test_twist -v"""
import importlib.util
import os
import unittest

import numpy as np

from compare import PRESETS, audit, compare
from setup_case import baseline
from simulation import Case, reference, simulate


@unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
@unittest.skipUnless(os.environ.get('S29R_LONG_TESTS') == '1', 'opt in to 1 s ANCF regression')
class TwistRegression(unittest.TestCase):
    def test_nominal_torsion_and_damping(self):
        # 仅对 PR #4 的 SVC00 数值结果做回归。区间不代表实物验收要求。
        cfg = Case(**PRESETS['calibrated_8x4'])
        with baseline():
            shell, meta = simulate(cfg)
            beam = reference(cfg)
            damped = reference(cfg, native=True)

        self.assertEqual(meta['nonconverged_steps'], 0)
        self.assertEqual(meta['shell_count'], 256)
        self.assertEqual(meta['samples'], 1001)
        for run in (shell, beam, damped):
            self.assertEqual(run['phi'].shape, (1001, 2))
            self.assertLess(audit(run)['energy_J'], 1.e-9)

        for run in (shell, beam):
            np.testing.assert_array_equal(run['dissipation'], 0.)
        self.assertTrue(np.all(np.diff(damped['dissipation']) >= -1.e-15))
        self.assertGreater(damped['dissipation'][-1], 0.)

        for first, second, expected in (
                (shell, beam, [.04492, .04510]),
                (shell, damped, [.16849, .16862]),
                (beam, damped, [.17698, .17698])):
            gap = compare(first, second)['twist_rad']
            np.testing.assert_allclose(gap['relative_l2'], expected, atol=.003, rtol=0.)

        # 末段去均值振动量与初段的比值可检测衰减，避免只核对峰值。
        for run, limits in ((shell, (.90, 1.10)), (beam, (.90, 1.10)), (damped, (.51, .73))):
            phi = run['phi']
            ratio = phi[-250:].std(axis=0) / phi[:250].std(axis=0)
            self.assertTrue(np.all((ratio >= limits[0]) & (ratio <= limits[1])), ratio)


if __name__ == '__main__':
    unittest.main()
