"""撤载后辨识、逐步耗散和完整性回归。仅二进制测试需要修补版 Chrono。"""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from hinge_damping import calibration, coefficients
from ringdown import Study, run_case
from setup_case import baseline
from verify_ringdown import check_loss, load, verify


def patched():
    if not (importlib.util.find_spec('pychrono') and importlib.util.find_spec('s29loads')):
        return False
    import pychrono.fea as fea
    return hasattr(fea.ChElementShellANCF_3423, 'SetConsistentEAS')


class PassiveTests(unittest.TestCase):
    def test_shell_calibration(self):
        with baseline():
            fit = calibration(Study().case(), shell_modes=True)
        zones, c = coefficients(fit, 'modal')
        self.assertTrue(zones[0] > zones[1] > 0.)
        np.testing.assert_allclose(zones[1:], zones[1])
        self.assertGreater(np.linalg.eigvalsh(c).min(), 0.)
        np.testing.assert_allclose(fit['zone_zeta']+fit['coupled_zeta'], .005, atol=1.e-12)
        with self.assertRaises(ValueError):
            coefficients(fit, 'coupled')
        with self.assertRaises(ValueError):
            coefficients(fit, 'zoned')

    def test_increment_checks(self):
        # 单位矩阵下的匀速铰，逐区间均达到耗散下界。
        angles = np.broadcast_to(.001*np.arange(4)[:, None, None], (4, 2, 4))
        loss = np.r_[np.zeros((1, 3)), np.full((3, 3), .004)]
        v = .5*np.sum(angles**2, axis=(1, 2))
        totals = loss.cumsum(axis=0)
        a = dict(loss_increment=loss, shell_loss=totals[:, 0], hinge_loss=totals[:, 1:].sum(axis=1),
                 dissipation=totals.sum(axis=1), V_hinge=v, V_shell=np.zeros(4), V=v, hinge=angles)
        check_loss(a, np.eye(4), np.ones(4), .1)
        with self.assertRaises(ValueError):
            check_loss(a, 1.1*np.eye(4), np.ones(4), .1)
        with self.assertRaises(ValueError):
            check_loss(a, np.eye(4), np.ones(4), 0.)
        with self.assertRaises(ValueError):
            check_loss(a, np.zeros((4, 4)), np.ones(4), .1)
        with self.assertRaises(AssertionError):
            check_loss(dict(a, shell_loss=a['shell_loss']*1.1), np.eye(4), np.ones(4), .1)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy')
    def test_free_poles(self):
        from ringdown_id import identify
        t = np.arange(20001)/1000.
        y = np.zeros((len(t), 4))
        # 留出与正式工况有差别的频率、相位和阻尼，检验判支未偷用标定目标。
        examples = [('B1', 1., .77, .004), ('B1', -1., 1.17, .009),
                    ('B2', 1., 4.78, .006), ('B2', -1., 4.95, .003),
                    ('T1', -1., 19.7, .007)]
        for i, (mode, side, hz, zeta) in enumerate(examples):
            p = 2*np.pi*hz*(-zeta+1j*np.sqrt(1.-zeta*zeta))
            j = 0 if mode[0] == 'B' else 2
            y[:, j:j+2] += np.real(np.exp(p*t+.1j*i))[:, None]*np.array([1., side*.95])
        # 增加频带外分量，主估计和短记录的数值秩均足够。
        for hz in (12., 15., 23., 29.):
            y[:, 0] += .01*np.sin(2*np.pi*hz*t)
        signals = dict(t=t, w=y[:, :2], phi=y[:, 2:])
        rows = identify(signals, .05)
        for mode, side, hz, zeta in examples:
            branch = 'same' if side > 0 else 'opposite'
            r = next(row for row in rows if row['mode'] == mode and row['branch'] == branch)
            for prefix in ('', 'alt_'):
                self.assertAlmostEqual(r[prefix+'hz'], hz, places=5)
                self.assertAlmostEqual(r[prefix+'zeta'], zeta, places=5)
        with self.assertRaises(ValueError):
            identify(dict(signals, t=t+.0001), .05)
        with self.assertRaises(ArithmeticError):
            identify(dict(signals, w=y[:, :2]*0., phi=y[:, 2:]*0.), .05)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy')
    def test_linear_step_prediction(self):
        """用实数二阶系统直接走一步，独立检查两种复极点换算。"""
        from ringdown_suite import discrete
        hz, zeta, rate = 81., .006, 4000
        omega = 2.*np.pi*hz
        a = np.array([[0., 1.], [-omega**2, -2.*zeta*omega]])/rate
        initial = np.eye(2)
        k1 = a@initial
        k2 = a@(initial+k1/2.)
        k3 = a@(initial+k2/2.)
        k4 = a@(initial+k3)
        cases = {'HHT0': np.linalg.solve(initial-a/2., initial+a/2.),
                 'RK4': initial+(k1+2.*k2+2.*k3+k4)/6.}
        for method, advance in cases.items():
            pole = rate*np.log(np.linalg.eigvals(advance)[0])
            actual = discrete(hz, zeta, rate, method)
            expected = (hz*np.sqrt(1-zeta**2), abs(pole.imag)/(2*np.pi), -pole.real/abs(pole))
            np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-14)
        with self.assertRaises(ValueError):
            discrete(hz, zeta, rate, 'unknown')
        with self.assertRaises(ValueError):
            discrete(rate, zeta, rate, 'HHT0')

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy')
    def test_band_decay(self):
        from ringdown_id import bending_pair
        t = np.arange(10001)/1000.
        for hz, sigma in [(14.98, .48), (25.46, .77)]:
            x = np.exp(-sigma*t)*np.sin(2*np.pi*hz*t+.4)
            y = np.column_stack((x, -2*x))
            for window in (1.8, 2.2):
                row = bending_pair(dict(t=t, w=y), .05, hz, window)
                self.assertAlmostEqual(row['sigma_s'], sigma, places=5)
                self.assertLess(row['rms_log'], 1.e-5)
        with self.assertRaises(ArithmeticError):
            bending_pair(dict(t=t, w=np.zeros_like(y)), .05, hz, 1.8)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy')
    def test_responses_and_reference(self):
        from ringdown_suite import CASES, grid_steps, same_reference
        beam = dict(t=np.arange(3), w=np.ones((3, 2)))
        cache = {}
        same_reference(cache, CASES['shell16'], beam)
        same_reference(cache, CASES['modal20'], beam)
        altered = dict(beam, w=beam['w'].copy())
        altered['w'][0, 1] += .001
        with self.assertRaises(ValueError):
            same_reference(cache, CASES['local16'], altered)
        same_reference(cache, CASES['mslow'], altered)
        same_reference(cache, CASES['base12'], beam)
        with self.assertRaises(ValueError):
            same_reference(cache, CASES['modal2k'], altered)
        coarse = dict(w=np.ones((3, 2)), phi=np.zeros((3, 2)))
        fine = dict(w=2*coarse['w'], phi=coarse['phi'])
        rows = list(grid_steps(dict(modal16=coarse, modal20=fine)))
        self.assertEqual([r['relative_l2'] for r in rows], [.5, .5, None, None])


@unittest.skipUnless(patched(), 'requires consistent EAS and the hinge extension')
class PatchedTests(unittest.TestCase):
    def test_full_rejection(self):
        case = Study(n=4, hz=2000, seconds=.075)
        with TemporaryDirectory() as temp, baseline() as inputs:
            path = Path(temp)/'run'
            summary = run_case(case, path, inputs)
            actual, shell, beam, it, data = load(path, inputs)
            self.assertEqual(case, actual)
            self.assertEqual(summary['archive_sha256'], data['archive_sha256'])
            meta = data['run']

            def reject(x=shell, b=beam, iterations=it, info=meta):
                with self.assertRaises((AssertionError, ValueError, ArithmeticError)):
                    verify(case, x, b, iterations, info)

            bad = deepcopy(meta)
            bad['hinge_Nms_rad'][0][1] *= -1.
            reject(info=bad)
            reject(info=dict(meta, nonconverged_steps=1))
            reject(info=dict(meta, iterations=meta['iterations']+1))
            reject(info=dict(meta, hht_alpha=-.1))
            reject(iterations=it[:-1])
            reject(iterations=np.full_like(it, 31))
            reject(x=dict(shell, w=shell['w'][:, :1]))
            shifted = shell['y'].copy()
            shifted[0, 24] += .001
            other = beam['y'].copy()
            other[0, 24] += .001
            reject(x=dict(shell, y=shifted), b=dict(beam, y=other))
            reject(x=dict(shell, phi=np.zeros_like(shell['phi'])),
                   b=dict(beam, phi=np.zeros_like(beam['phi'])))
            reject(b=dict(beam, phi=-beam['phi']))
            reject(x=dict(shell, tip_line=shell['tip_line'][:, :, ::-1]))
            reject(x=dict(shell, loss_increment=-shell['loss_increment']))
            reject(x=dict(shell, hinge_rate=-shell['hinge_rate']))
            reject(b=dict(beam, tau=beam['tau']+1.e-6))
            reject(x=dict(shell, work=shell['work']+1.e-12*shell['t']))
            reject(x=dict(shell, V_shell=shell['V_shell']*np.nan))
            reject(b=dict(beam, dissipation=np.zeros_like(beam['t'])))
            path.joinpath('summary.json').write_text(json.dumps(dict(summary, provenance={'module_sha256': True})))
            with self.assertRaisesRegex(ValueError, '模块摘要'):
                load(path, inputs)
            path.joinpath('summary.json').write_text(json.dumps(dict(summary, metrics={})))
            with self.assertRaises(ValueError):
                load(path, inputs)
            with (path/'comparison.npz').open('ab') as stream:
                stream.write(b'bad')
            with self.assertRaisesRegex(ValueError, '摘要'):
                load(path, inputs)
