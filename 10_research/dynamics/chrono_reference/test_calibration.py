"""反标后的单段扭转、完整双翼独立网格静力验证。"""
import importlib.util
import unittest

import numpy as np

from setup_case import baseline


@unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
class CalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = baseline()
        cls.context.__enter__()
        cls.addClassCleanup(cls.context.__exit__, None, None, None)

    def test_framed_segment_compliance(self):
        from calibration import calibrate, compliance
        from solar_wing import wing_data

        for case in ('LOW', 'NOMINAL', 'HIGH'):
            spec, _ = wing_data(case)
            gxy = calibrate(spec)
            with self.subTest(case=case):
                rows = zip(spec['lengths'], spec['chords'], spec['thicks'],
                           spec['masses'], spec['EI'])
                response = [compliance(*row, i < 3, 8, 4, gxy[i])
                            for i, row in enumerate(rows)]
                np.testing.assert_allclose(response, spec['lengths']/spec['GJ'],
                                           rtol=1.e-6, atol=0.)

    def test_both_wings_on_different_mesh(self):
        import pychrono as ch
        from solar_wing import wing_data
        from calibration import calibrate
        from wings import Wings

        spec, roots = wing_data()
        system = ch.ChSystemSMC()
        system.SetGravitationalAcceleration(ch.ChVector3d())
        system.SetNumThreads(1)
        system.SetSolver(ch.ChSolverSparseLU())
        base = ch.ChBody()
        base.SetFixed(True)
        system.Add(base)
        wing = Wings(system, base, spec, roots, 4, 2, nu=0., gxy=calibrate(spec))
        # 两翼沿各自外展方向施加同值纯力矩，4×2 网格与标定网格不同。
        moment = .01
        for p, side in zip((wing.panels[3], wing.panels[7]), (-1, 1)):
            for j, sign in zip(p['rows'][-1, [0, -1]], (-1, 1)):
                p['nodes'][j].SetForce(ch.ChVector3d(sign*side*moment/wing.chord, 0., 0.))
        system.Setup()
        self.assertTrue(system.DoStaticLinear())
        obs = wing.observe(np.array([0., 0., 0., 1., 0., 0., 0.]))
        target = moment*np.sum(spec['lengths']/spec['GJ'])
        np.testing.assert_allclose(obs['phi'], target, rtol=.02, atol=0.)
        np.testing.assert_allclose(obs['phi'][0], obs['phi'][1], rtol=1.e-6, atol=0.)


if __name__ == '__main__':
    unittest.main()
