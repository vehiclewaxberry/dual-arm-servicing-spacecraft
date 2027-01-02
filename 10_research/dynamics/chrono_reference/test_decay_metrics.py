"""释放段主极点测量的合成信号回归。"""
import json
import unittest

import numpy as np

from decay_metrics import fit_decay


class DecayMetrics(unittest.TestCase):
    def test_pole_and_log_peaks(self):
        t = np.arange(951)*.001
        omega = 2*np.pi*19.296
        for zeta in (0., .005, -.0001):
            with self.subTest(zeta=zeta):
                sigma = zeta*omega
                wd = omega*np.sqrt(1.-zeta**2)
                phi = 2e-6*np.cos(wd*t+.3)*np.exp(-sigma*t) + 3e-6 - 5e-6*t
                fit = fit_decay(t + .05, phi)
                json.dumps(fit, allow_nan=False)
                self.assertAlmostEqual(fit['frequency_hz'], wd/(2*np.pi), places=8)
                self.assertAlmostEqual(fit['sigma_s'], sigma, places=8)
                self.assertAlmostEqual(fit['zeta'], zeta, places=9)
                self.assertAlmostEqual(fit['amplitude_rad'], 2.e-6, delta=1.e-14)
                self.assertLess(fit['residual_rel'], 1.e-9)
                self.assertAlmostEqual(fit['peak_sigma_s'], sigma, delta=1.e-5)
                self.assertGreaterEqual(fit['peak_count'], 34)

    def test_short_noisy_release(self):
        t = np.arange(321)*.001
        rng = np.random.default_rng(29)
        phi = 4e-6*np.sin(2*np.pi*19.3*t)*np.exp(-.61*t) + rng.normal(0., 1e-8, len(t))
        fit = fit_decay(t, phi)
        self.assertAlmostEqual(fit['frequency_hz'], 19.3, delta=.003)
        self.assertAlmostEqual(fit['sigma_s'], .61, delta=.01)
        self.assertAlmostEqual(fit['peak_sigma_s'], .61, delta=.025)
        self.assertLess(fit['residual_rel'], .005)

    def test_invalid(self):
        t = np.arange(501)*.001
        y = np.cos(2*np.pi*19*t)
        for x, p in ((t, y[:-1]), (t, y[:, None]), (t, np.full_like(y, np.nan)),
                     (t, 2.*t + .1), (t, y*0), (t[::-1], y), (t**2, y),
                     (t[:251], y[:251]), (t[::5], y[::5]),
                     (t, np.sin(2*np.pi*8*t)), (t, np.random.default_rng(3).normal(size=len(t)))):
            with self.assertRaises(ValueError):
                fit_decay(x, p)


if __name__ == '__main__':
    unittest.main()
