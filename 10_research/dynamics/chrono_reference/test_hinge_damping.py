"""多铰耗散、符号和原生载荷回归。"""
import importlib.util
import unittest

import numpy as np

from hinge_damping import calibration, check_matrix, coefficients, identify
from ringdown import Study
from setup_case import baseline


class CalibrationTests(unittest.TestCase):
    def test_controls_and_passivity(self):
        with baseline():
            standard = calibration(Study().case())
            zoned = calibration(Study().case(), zoned=True)
        h = np.array(standard['hinge_shapes'])
        w = np.array(standard['omega_rad_s'])
        k = np.array(standard['stiffness_Nm_rad'])
        beta, c = coefficients(standard, 'coupled')
        ks = np.diag(w*w)-h.T@np.diag(k)@h
        np.testing.assert_allclose(beta*ks+h.T@c@h, np.diag(.01*w), rtol=1.e-11, atol=1.e-13)
        self.assertGreater(np.linalg.eigvalsh(c).min(), 0.)
        self.assertEqual(sum(x < 0. for x in standard['unconstrained_diagonal']), 2)
        local = np.array(standard['local_Nms_rad'])
        self.assertGreater(local[0], 0.)
        np.testing.assert_array_equal(local[1:], 0.)
        # NNLS 的一阶最优条件，目标按阻尼比相对误差等权。
        a = (h.T**2)/(.01*w[:, None])
        grad = a.T@(np.array(standard['local_zeta'])/.005-1)
        self.assertGreaterEqual(min(grad), -1.e-10)
        np.testing.assert_allclose(local*grad, 0., atol=1.e-10)
        self.assertLess(standard['shell_zeta'][0], .00005)
        self.assertLess(standard['local_zeta'][0], .002)
        for mode in ('zero', 'shell'):
            value, matrix = coefficients(standard, mode)
            self.assertEqual(value, 0. if mode == 'zero' else beta)
            self.assertFalse(matrix.any())
        zones, matrix = coefficients(zoned, 'zoned')
        self.assertTrue(zones[0] > zones[1] > 0.)
        np.testing.assert_allclose(zones[1:], zones[1])
        self.assertGreater(np.linalg.eigvalsh(matrix).min(), 0.)
        np.testing.assert_allclose(zoned['torsion_zeta']+zoned['coupled_zeta'], .005, atol=1.e-12)
        self.assertGreater(abs(zoned['torsion_R_s_inv'][0][1]), 1.)
        self.assertGreater(zoned['torsion_energy_share'][0][0], .7)

    def test_limits(self):
        for c in (np.zeros((2, 2)), np.full((4, 4), np.nan), np.diag([1, 1, 0, -.001]),
                  np.triu(np.ones((4, 4)))):
            with self.assertRaises(ValueError):
                check_matrix(c)
        for h in (np.ones((4, 4)), 20.*np.eye(4)):
            with self.assertRaises(ValueError):
                identify(np.arange(1., 5.), .005, h, np.ones(4), 1.e-5)
        with self.assertRaises(ValueError):
            identify(np.arange(1., 5.), .005, np.eye(4), np.ones(4), 1.)
        for change in (dict(hz=1000), dict(n=7), dict(seconds=1.0002), dict(release=.0123),
                       dict(damping='bad'), dict(amplitude=np.nan), dict(eas=1)):
            with self.assertRaises(ValueError):
                Study(**change).case()


@unittest.skipUnless(importlib.util.find_spec('pychrono') and importlib.util.find_spec('s29loads'),
                     'requires PyChrono and the hinge extension')
class NativeLoadTests(unittest.TestCase):
    def test_internal_torques(self):
        """单位惯量的四对自由体。相对速度应满足 Δω̇ = −2 C Δω。"""
        import pychrono as ch
        import s29loads
        with baseline():
            c = np.array(calibration(Study().case(), zoned=True)['coupled_Nms_rad'])
        s = ch.ChSystemSMC()
        s.SetGravitationalAcceleration(ch.ChVector3d())
        s.SetSolver(ch.ChSolverSparseLU())
        v = np.array([-.1, .7, .2, -.5, .4, .0, .9, -.3])
        b = np.kron(np.eye(4), [-1., 1.])
        r = b.T@c@b
        frames = ch.vector_ChLoadable()
        bodies = [ch.ChBody() for _ in range(8)]
        for body, vel, acc in zip(bodies, v, -r@v, strict=True):
            body.SetMass(1.)
            body.SetInertiaXX(ch.ChVector3d(1., 1., 1.))
            body.SetAngVelLocal(ch.ChVector3d(0., 0., vel))
            body.SetAngAccLocal(ch.ChVector3d(0., 0., acc))
            frames.append(body)
            s.Add(body)
        loads = ch.ChLoadContainer()
        s.Add(loads)
        invalid = np.zeros((4, 4))
        invalid[0, 1] = invalid[1, 0] = 1.
        with self.assertRaises(RuntimeError):
            s29loads.add_hinge_load(loads, frames, invalid.ravel().tolist())
        s29loads.add_hinge_load(loads, frames, c.ravel().tolist())
        h = ch.ChTimestepperHHT(s)
        h.SetAlpha(0.)
        h.SetMaxIters(30)
        h.SetStepControl(False)
        h.SetAbsTolerances(1.e-9)
        h.AcceptTerminatedStep(False)
        s.SetTimestepper(h)
        s.Setup()
        s.Update()
        for _ in range(100):
            s.DoStepDynamics(.001)
        u = np.array([body.GetAngVelLocal().z for body in bodies])
        lam, q = np.linalg.eigh(r)
        exact = q@(np.exp(-.1*lam)*(q.T@v))
        np.testing.assert_allclose(u, exact, rtol=0., atol=1.e-9)
        np.testing.assert_allclose((u-v).reshape(4, 2).sum(axis=1), 0., atol=1.e-10)
        self.assertLess(u@u, v@v)
        self.assertEqual(h.GetNumTerminated(), 0)
