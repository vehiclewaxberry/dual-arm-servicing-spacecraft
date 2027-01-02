"""独立锁翼回归。运行 python -B test_assembly.py -v，不生成原版 data/。"""
import importlib.util
import unittest
import numpy as np

from setup_case import baseline


@unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
class RigidTreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 同一进程仅使用一次临时参数。依赖均延迟到运行测试时导入。
        cls.context = baseline()
        cls.context.__enter__()
        cls.addClassCleanup(cls.context.__exit__, None, None, None)

    def test_mass_and_joint_count(self):
        import pychrono as ch
        import assembly
        from parameters import load_mass, service

        for tier in ('BASIC', 'PREDICTED'):
            m, c, I = load_mass(tier)
            for lock, fixed_arms, dof in ((True, False, 18), (False, False, 22),
                                          (True, True, 6)):
                system = ch.ChSystemSMC()
                rig = assembly.build(system, m, c, I, lock=lock, fixed_arms=fixed_arms)
                self.assertEqual(len(rig.bodies), 21)
                self.assertEqual(6*21 - sum(link.GetNumConstraints() for link in rig.links), dof)
                for i, b in enumerate(rig.bodies):
                    self.assertFalse(b.IsFixed())
                    self.assertEqual(b.GetMass(), m[i])
                    np.testing.assert_allclose(b.GetInertia().GetMatr(), I[i], atol=1e-14, rtol=0)
                y0 = np.r_[np.zeros(3), 1., 0., 0., 0., service, np.zeros(22)]
                np.testing.assert_allclose(rig.state(), y0, atol=1e-13, rtol=0)

    def test_bad_input(self):
        import pychrono as ch
        import assembly
        from parameters import load_mass, effort

        m, c, I = load_mass()
        for tau in (np.nan, effort[0]+1.):
            with self.assertRaises(ValueError):
                assembly.build(ch.ChSystemSMC(), m, c, I, torque=tau)
        I[2, 0, 2] += 0.1
        with self.assertRaises(ValueError):
            assembly.build(ch.ChSystemSMC(), m, c, I)

    def test_free_floating_response(self):
        import pychrono as ch
        import assembly
        import demo
        from parameters import load_mass

        # 1 s A1 恒力矩。原版 RK4 步长 5 ms，Chrono 每 10 步比较一次。
        for lock in (True, False):
            with self.subTest(lock=lock):
                history, _ = demo.run(dt=.005, save=False, lock=lock)
                system = ch.ChSystemSMC()
                system.SetGravitationalAcceleration(ch.ChVector3d())
                system.SetNumThreads(1)
                system.SetSolver(ch.ChSolverSparseLU())
                rig = assembly.build(system, *load_mass(), lock=lock)
                stepper = ch.ChTimestepperHHT(system)
                stepper.SetAlpha(-.1)
                stepper.SetStepControl(False)
                stepper.AcceptTerminatedStep(False)
                stepper.SetAbsTolerances(1e-8)
                stepper.SetMaxIters(30)
                system.SetTimestepper(stepper)
                system.Setup()
                # HHT 首步须提供初始加速度。恢复 DoAssembly 估算时产生的微小速度。
                self.assertNotEqual(system.DoAssembly(ch.ACCELERATION), ch.ExitFlag_NOT_CONVERGED)
                for b in rig.bodies:
                    b.SetPosDt(ch.ChVector3d())
                    b.SetAngVelParent(ch.ChVector3d())
                system.Update()
                states, tcp = [rig.state()], [rig.tcp().ravel()]
                for i in range(1, 2001):
                    system.DoStepDynamics(.0005)
                    self.assertEqual(stepper.GetNumTerminated(), 0)
                    if i % 10 == 0:
                        self.assertAlmostEqual(system.GetChTime(), history[i//10, 0], places=11)
                        states.append(rig.state())
                        tcp.append(rig.tcp().ravel())
                # 数值回归界限只适用于锁翼刚体基准，不用作实物验收指标。
                y = np.asarray(states)
                np.testing.assert_allclose(y[:, :23], history[:, 1:24], rtol=0, atol=2e-8)
                np.testing.assert_allclose(y[:, 23:], history[:, 24:46], rtol=0, atol=2e-7)
                np.testing.assert_allclose(tcp, history[:, -6:], rtol=0, atol=5e-9)


if __name__ == '__main__':
    unittest.main()
