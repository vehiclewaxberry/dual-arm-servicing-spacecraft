"""撤载、阻尼及网格研究回归。长测试需 S29R_LONG_TESTS=1。"""
import importlib.util
import os
import unittest

import numpy as np

from decay import config_for, gap, measure, released, report, run_shell
from decay_drive import RELEASE, pulse, torsion_beta
from decay_reference import reference_decay
from setup_case import baseline
from simulation import Case, simulate


class TestRelease(unittest.TestCase):
    def test_pulse_and_guards(self):
        t = np.arange(1001)/1000
        tau = np.array([pulse(v, .05) for v in t])
        self.assertAlmostEqual(pulse(RELEASE/4, .05), .05)
        self.assertAlmostEqual(pulse(3*RELEASE/4, .05), -.05)
        self.assertAlmostEqual(tau.sum(), 0.)
        self.assertFalse(tau[50:].any())
        x = dict(t=t, tau=tau, work=np.zeros_like(t), phi=np.ones((len(t), 2)))
        self.assertEqual(released(x).start, 50)
        with self.assertRaises(AssertionError):
            gap(x, dict(x, t=t+.001))
        for key in ('tau', 'work'):
            bad = x[key].copy()
            bad[-1] += 1e-6
            with self.assertRaises(ValueError):
                released(dict(x, **{key: bad}))
            bad[-1] = np.nan
            with self.assertRaises(ValueError):
                released(dict(x, **{key: bad}))

    def test_original_beam(self):
        cfg = Case(duration=.4, stride=2)
        with baseline():
            self.assertAlmostEqual(torsion_beta(cfg), 8.32138253e-5, places=11)
            beam = reference_decay(cfg)
        info = measure(beam)
        self.assertLess(info['free_balance_range_J'], 1e-13)
        for fit in info['poles']:
            self.assertAlmostEqual(fit['frequency_hz'], 19.296, delta=.003)
            self.assertAlmostEqual(fit['zeta'], .00504, delta=2.e-5)
        self.assertTrue(np.all(np.diff(beam['dissipation']) >= 0))

    @unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
    def test_legacy_rigid_paths(self):
        for lock in (True, False):
            with self.subTest(lock=lock), baseline():
                data, meta = simulate(Case(rigid=True, lock=lock, duration=.002))
                self.assertEqual(data['nodes'].shape, (3, 2, 2, 17, 3))
                self.assertEqual(meta['shell_count'], 0)
                self.assertNotIn('beta_s', meta)
                np.testing.assert_array_equal(data['dissipation'], 0.)

    @unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
    def test_assembly_and_release(self):
        cfg = Case(ns=4, nc=2, duration=.06, calibrated=True, nu=0.)
        with baseline():
            beta = torsion_beta(cfg)
            with self.assertRaises(ValueError):
                simulate(cfg, decay_beta=-beta)
            x, meta = simulate(cfg, decay_beta=beta, yoke_nc=4)
        self.assertEqual(meta['shell_count'], 2*4*(4+3*2))
        self.assertEqual(meta['nonconverged_steps'], 0)
        self.assertNotIn('dissipation', x)
        self.assertEqual(released(x).start, 50)
        np.testing.assert_allclose(x['tau'], [pulse(v, cfg.torque) for v in x['t']],
                                   rtol=0., atol=1e-12)
        self.assertGreater(np.ptp(x['phi'][:, 0]), 1e-6)
        self.assertLess(abs(x['closure']).max(), 1e-9)

    @unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
    @unittest.skipUnless(os.getenv('S29R_LONG_TESTS') == '1', 'opt in to 1 s dual regression')
    def test_dual_decay(self):
        with baseline():
            cfg = config_for('grid8')
            native = reference_decay(cfg)
            control = reference_decay(cfg, native=False)
            undamped, _ = run_shell('zero')
            shell, meta = run_shell('grid8')
        summary = report(cfg, shell, native, control, meta)
        self.assertLess(max(summary['free_vs_reference']['relative_l2']), .07)
        self.assertGreater(min(gap(undamped, native)['relative_l2']), .33)
        for x in (control, undamped):
            obs = measure(x)
            self.assertLess(abs(obs['free_energy_change_rel']), .001)
            for p in obs['poles']:
                self.assertLess(abs(p['zeta']), 1e-5)
        for obs in (measure(native), measure(shell)):
            self.assertLess(obs['momentum_kg_m_s'], 1e-9)
            self.assertLess(obs['angular_kg_m2_s'], 1e-9)
            self.assertTrue(-.7 < obs['free_energy_change_rel'] < -.6)
            for p in obs['poles']:
                self.assertAlmostEqual(p['zeta'], .00504, delta=.00003)
                self.assertAlmostEqual(p['peak_sigma_s'], p['sigma_s'], delta=.003)
                self.assertLess(p['residual_rel'], .005)


if __name__ == '__main__':
    unittest.main()
