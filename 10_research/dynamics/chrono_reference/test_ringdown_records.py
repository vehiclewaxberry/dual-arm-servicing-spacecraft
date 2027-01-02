"""用轻量测试复核提交的标定记录和牛顿开关试验。无需编译 Chrono。"""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

DATA = Path(__file__).parent/'validation'


def table(name):
    with (DATA/(name+'.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


class Records(unittest.TestCase):
    def test_frozen_coefficients(self):
        from hinge_damping import calibration
        from setup_case import baseline
        from simulation import Case
        with baseline():
            data = json.loads((DATA/'hinge_fit.json').read_text(encoding='utf8'))
            self.assertEqual(set(data), {'coupled', 'zoned', 'modal'})
            for name, values in data.items():
                fit = calibration(Case(), zoned=name == 'zoned', shell_modes=name == 'modal')
                self.assertEqual(set(fit), set(values))
                for key in values:
                    np.testing.assert_allclose(values[key], fit[key], atol=1.e-10, rtol=1.e-8)

    def test_reproduced_failures(self):
        expected = {(8, 4000): 6, (12, 4000): 5, (12, 2000): 15, (16, 2000): 15}
        keys = {(n, hz, torque, switch) for n, hz in expected for torque in (.05, 0.) for switch in (0, 1)}
        for row in table('newton'):
            n, hz, eas = (int(row[k]) for k in ('n', 'hz', 'eas'))
            keys.remove((n, hz, float(row['torque_Nm']), eas))
            self.assertEqual(float(row['beta_s']) == 0, hz == 4000)
            self.assertEqual(int(row['requested_steps']), 50)
            self.assertEqual(int(row['failed_at']), 0 if eas else expected[n, hz])
            self.assertEqual(int(row['completed']), 50 if eas else expected[n, hz]-1)
            self.assertEqual(int(row['failed_step_iters']), 0 if eas else 60)
            self.assertTrue(1 <= int(row['max_iter_accepted']) <= 30)
            if eas:
                self.assertLess(float(row['closure_m']), 1.e-8)
        self.assertFalse(keys)

    def test_initial_and_moving_tangents(self):
        keys = {(n, dt, eps, switch) for n, dt in [(8, .00025), (12, .00025), (12, .0005), (16, .0005)]
                for eps in (1.e-8, 1.e-10) for switch in (0, 1)}
        for row in table('eas_cell'):
            n, dt, eps, switch = int(row['n']), float(row['dt_s']), float(row['epsilon_m']), int(row['eas'])
            keys.remove((n, dt, eps, switch))
            self.assertEqual(float(row['beta_s']) == 0, dt == .00025)
            self.assertLess(float(row['energy_relative']), 1.e-5)
            if switch:
                self.assertLess(float(row['fd_relative']), 1.e-5)
                self.assertLess(float(row['R_vs_betaK']), 1.e-9)
                self.assertLess(float(row['effective_sym_radius']), 1.e-3)
                self.assertLess(float(row['HE_after_max']), 1.e-12)
                if eps == 1.e-10:
                    self.assertTrue(0 < float(row['HE_before_max']) < 1.e-5)
                if float(row['beta_s']):
                    self.assertLess(float(row['moving_R_rel']), 1.e-8)
                    self.assertLess(float(row['moving_power_rel']), 1.e-7)
            elif eps == 1.e-10:
                self.assertGreater(float(row['fd_relative']), .05)
        self.assertFalse(keys)

    def test_modal_branches(self):
        cases = {'modal': (12, 16, 20), 'zoned': (12, 16, 20), 'coupled': (16,),
                 'shell': (12, 16), 'local': (16,)}
        keys = {(model, n, band, branch) for model, ns in cases.items() for n in ns
                for band in ('B1', 'B2', 'B3', 'B4', 'T1', 'T2') for branch in ('opposite', 'same')}
        anchors = {}
        for row in table('damped_modes'):
            model, n, band, branch = row['damping'], int(row['n']), row['mode'], row['branch']
            keys.remove((model, n, band, branch))
            v = {k: float(value) for k, value in row.items() if k not in ('damping', 'mode', 'branch')}
            self.assertTrue(np.isfinite(list(v.values())).all())
            self.assertTrue(.95 < v['MAC'] <= 1.+1.e-10)
            self.assertLess(v['force_rel'], 1.e-5)
            self.assertLess(v['constraint_max'], 1.e-6)
            self.assertLess(max(v['R_hinge_rel'], v['R_shell_rel']), 1.e-9)
            self.assertGreater(min(v[k] for k in v if 'zeta' in k and k != 'zeta_rel'), 0.)
            ref = (v['beam_Hz'], v['beam_zeta'])
            np.testing.assert_allclose(ref, anchors.setdefault((band, branch), ref), rtol=1.e-10)
            self.assertAlmostEqual(v['zeta_rel'], v['chrono_zeta']/v['beam_zeta']-1., places=12)
            if model == 'modal':
                self.assertLess(abs(v['zeta_rel']), .01 if band.startswith('T') else .001)
            if band == 'T2' and model == 'coupled':
                self.assertGreater(v['zeta_rel'], 3.)
        self.assertFalse(keys)
