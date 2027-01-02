"""衰减数据完整性、阻尼对照和局部加密撤载测试。"""
from dataclasses import replace
import csv
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from decay import PLANS, config_for
from decay_drive import torsion_beta
from setup_case import baseline
from simulation import simulate
from verify_decay import modal_index, validate_signals


class StudyChecks(unittest.TestCase):
    def test_required_modes(self):
        path = Path(__file__).with_name('validation')/'torsion_modes.csv'
        with path.open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(modal_index([path])), 18)
        corrupt = [dict(r) for r in rows]
        next(r for r in corrupt if r['series'] == 'root' and r['ns'] == '24'
             and r['branch'] == 'opposite')['frequency_hz'] = 'nan'
        with TemporaryDirectory() as tmp:
            for bad in (rows[1:], rows[2:], rows+rows[:1], corrupt):
                broken = Path(tmp)/'m.csv'
                with broken.open('w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(bad)
                with self.assertRaises(ArithmeticError):
                    modal_index([broken])

    def test_refined_series(self):
        path = Path(__file__).with_name('validation')/'decay.csv'
        with path.open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(r['name'], r['wing']) for r in rows],
                         [(name, wing) for name in PLANS for wing in ('NY', 'PY')])
        self.assertEqual(PLANS['root20'], (20, 4000, True, True))
        for row in rows:
            if row['name'] == 'root20':
                self.assertEqual(row['previous'], 'root16')
                self.assertEqual(int(row['shells']), 2800)
                self.assertEqual(int(row['nonconverged']), 0)
                self.assertLess(float(row['vs_reference_l2']), .05)
                self.assertLess(float(row['previous_vs_this_l2']), .05)

    def test_paired_controls(self):
        x = dict(phi=np.zeros((1001, 2)), w=np.zeros((1001, 2)))
        beam = dict(x, dissipation=np.linspace(0., 1e-10, 1001))
        control = dict(x, dissipation=np.zeros(1001))
        cache = {}
        validate_signals('initial', x, beam, control, cache, 4000)
        for bad in (dict(x, phi=x['phi'][:, :1]), dict(x, w=np.full_like(x['w'], np.nan))):
            with self.assertRaises(ArithmeticError):
                validate_signals('bad', bad, beam, control, cache, 4000)
        with self.assertRaises(ArithmeticError):
            validate_signals('bad', x, beam, beam, cache, 4000)
        with self.assertRaises(AssertionError):
            validate_signals('bad', x, dict(beam, phi=x['phi']+1.e-8), control, cache, 4000)

    @unittest.skipUnless(os.getenv('S29R_LONG_TESTS') == '1' and importlib.util.find_spec('pychrono'),
                         'optional PyChrono root16 release')
    def test_root16_through_release(self):
        cfg = replace(config_for('root16'), duration=.052)
        with baseline():
            data, meta = simulate(cfg, decay_beta=torsion_beta(cfg),
                                  calibration_mesh=(32, 16), yoke_nc=32)
        self.assertEqual(meta['shell_count'], 1792)
        self.assertEqual(meta['jacobian'], 'automatic')
        self.assertEqual(meta['nonconverged_steps'], 0)
        self.assertEqual(data['phi'].shape, (53, 2))
        self.assertLess(np.max(np.abs(data['tau'][50:])), 1e-12)
        self.assertGreater(np.min(np.ptp(data['phi'], axis=0)), 1e-6)
