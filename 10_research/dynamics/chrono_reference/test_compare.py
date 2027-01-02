"""短时端到端回归，数值门限仅用于发现实现回退。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import unittest

import numpy as np

from compare import audit, compare, rotation_gap, save
from setup_case import baseline
from simulation import Case, reference, simulate


class PairedRuns(unittest.TestCase):
    def test_rotation_gap_sign_and_precision(self):
        q = np.array([1., 0., 0., 0.])
        r = np.array([1., 5.e-11, 0., 0.])
        self.assertAlmostEqual(float(rotation_gap(q, -r)), 1.e-10, delta=1.e-21)

    def test_time_grid(self):
        for changes in [dict(duration=.0005), dict(stride=0), dict(ns=0),
                        dict(nu=.5), dict(torque=np.nan), dict(steps=0)]:
            with self.assertRaises(ValueError):
                Case(**changes).times()

    @unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
    def test_free_response(self):
        with baseline() as hashes, TemporaryDirectory() as parent:
            cfg = Case(duration=.02)
            a, meta = simulate(cfg)
            b = reference(cfg)
            result = Path(parent)/'sample'
            save(result, a, b, meta, hashes, reference(cfg, native=True))
            record = json.loads((result/'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['shell_count'], 64)
            self.assertEqual(meta['nonconverged_steps'], 0)
            self.assertGreater(abs(a['w']).max(), 1e-7)
            self.assertGreater(abs(a['y'][:, 15]-a['y'][0, 15]).max(), 1e-8)
            self.assertLess(max(record['chrono_vs_reference']['tcp_AB_m']), 1e-6)
            self.assertLess(audit(a)['closure_m'], 1e-9)
            for item in record['balance'].values():
                for key in ('com_m', 'linear_kg_m_s', 'angular_kg_m2_s', 'energy_J'):
                    self.assertLess(item[key], 1e-9)
            with np.load(result/'comparison.npz', allow_pickle=False) as data:
                np.testing.assert_array_equal(data['time'], cfg.times()[::cfg.stride])
                np.testing.assert_array_equal(data['nodes_chrono'], a['nodes'])
                self.assertGreater(data['dissipation_native'][-1], 0.)
            b['w'][2, 1] = np.nan
            with self.assertRaises(ValueError):
                compare(a, b)

    @unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
    def test_no_drive(self):
        with baseline():
            a, _ = simulate(Case(duration=.01, torque=0., stride=1))
            # α=0 无高频数值阻尼，静止时区分位形漂移与微小交替速度。
            self.assertLess(abs(a['y'][:, :23]-a['y'][0, :23]).max(), 1.e-9)
            self.assertLess(abs(a['y'][:, 23:]).max(), 1.e-6)
            self.assertLess(a['T'].max(), 1.e-12)
            self.assertLess(abs(a['w']).max(), 1.e-11)


if __name__ == '__main__':
    unittest.main()
