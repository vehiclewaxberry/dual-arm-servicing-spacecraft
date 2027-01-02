"""动量和壳弹性能独立回归。运行 python -B test_ledger.py -v。"""
import importlib.util
import unittest

import numpy as np

from ledger import Ledger
from setup_case import baseline


@unittest.skipUnless(importlib.util.find_spec('pychrono'), 'optional PyChrono dependency')
class LedgerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = baseline()
        cls.context.__enter__()
        cls.addClassCleanup(cls.context.__exit__, None, None, None)

    def test_rigid_motion_recovers_spacecraft(self):
        """离散翼、辅助边框与平台重新合成的质心、惯量和动能。"""
        import pychrono as ch
        import assembly
        from dynamics import composite
        from parameters import load_mass, service
        from solar_wing import wing_data
        from wing_dynamics import prepare
        from wings import Wings, split_interfaces

        V = ch.ChVector3d
        vel, w = np.array([.04, -.03, .02]), np.array([.12, -.09, .17])
        for tier in ('BASIC', 'PREDICTED'):
            with self.subTest(tier=tier):
                original = load_mass(tier)
                M = original[0].sum()
                c, I = composite(np.zeros(3), np.array([1., 0., 0., 0.]), service, *original)
                spec, roots = wing_data('NOMINAL', tier)
                split = split_interfaces(prepare(tier=tier)[:3], spec, roots, 1e-7)
                system = ch.ChSystemSMC()
                rig = assembly.build(system, *split)
                wing = Wings(system, rig.bodies[0], spec, roots, frame_mass=1e-7)
                bodies = list(rig.bodies) + wing.edges
                for b in bodies:
                    b.SetPosDt(V(*(vel+np.cross(w, assembly.xyz(b.GetPos())))))
                    b.SetAngVelParent(V(*w))
                for p in wing.panels:
                    for node in p['nodes']:
                        node.SetPosDt(V(*(vel+np.cross(w, assembly.xyz(node.GetPos())))))
                        node.SetSlope1Dt(V(*np.cross(w, assembly.xyz(node.GetSlope1()))))
                result = Ledger(bodies, wing.panels).measure()
                vc = vel + np.cross(w, c)
                exact = np.r_[M, c, M*vc, I@w + np.cross(c, M*vc), (M*(vc@vc) + w@I@w)/2]
                np.testing.assert_allclose(np.r_[result['mass'], result['com'], result['P'],
                                                 result['H'], result['T']], exact, rtol=0, atol=1e-12)
                self.assertLess(result['V_shell'], 1e-19)

    def test_energy_gradient_matches_element_forces(self):
        """随机有限变形，用 24 个方向的势能差分独立核对单元内力。"""
        for nu, gxy in ((.3, None), (0., 1.32e9), (.3, 1.32e9)):
            with self.subTest(nu=nu, gxy=gxy):
                self.check_gradient(nu, gxy)

    def check_gradient(self, nu, gxy):
        import pychrono as ch
        from assembly import xyz
        from wings import make_panel

        system = ch.ChSystemSMC()
        p = make_panel(system, [.1, -.14, .2], 1, .3, .2, .008, .8, 550., 1, 1, nu, gxy)
        system.Setup()
        ledger = Ledger([], [p])
        nodes = [p['nodes'][j] for j in p['quads'][0]]
        q = np.array([(xyz(n.GetPos()), xyz(n.GetSlope1())) for n in nodes])
        q += np.random.default_rng(53).normal(size=q.shape)*.0005

        def energy(coords):
            for node, (r, d) in zip(nodes, coords):
                node.SetPos(ch.ChVector3d(*r))
                node.SetSlope1(ch.ChVector3d(*d))
            return ledger.measure()['V_shell']

        energy(q)
        force = ch.ChVectorDynamicd(24)
        p['mesh'].GetElement(0).ComputeInternalForces(force)
        F = np.asarray(force.GetVect()).ravel()
        h = 1.e-6
        grad = np.array([(energy(q+h*d)-energy(q-h*d))/(2*h)
                         for d in np.eye(24).reshape(-1, 4, 2, 3)])
        self.assertLess(np.linalg.norm(F+grad)/np.linalg.norm(F), 1e-7)

    def test_linear_static_work(self):
        """固定平台单翼 0.01 N，线性应变能与半载荷功扣除铰链能相符。"""
        import pychrono as ch
        from assembly import xyz
        from solar_wing import wing_data
        from wings import Wings

        system = ch.ChSystemSMC()
        system.SetGravitationalAcceleration(ch.ChVector3d())
        system.SetNumThreads(1)
        system.SetSolver(ch.ChSolverSparseLU())
        base = ch.ChBody()
        base.SetFixed(True)
        system.Add(base)
        wing = Wings(system, base, *wing_data(), ns=4, nc=2)
        p = wing.panels[-1]
        force = .01
        for weight, j in zip(wing.weights, p['rows'][-1]):
            p['nodes'][j].SetForce(ch.ChVector3d(force*weight, 0, 0))
        system.Setup()
        cells = Ledger([], wing.panels).cells

        def state():
            return np.array([(xyz(n.GetPos()), xyz(n.GetSlope1()))
                             for n in cells.nodes])[cells.q].transpose(2, 0, 1, 3)

        initial = state()
        self.assertTrue(system.DoStaticLinear())
        delta = state() - initial
        result = wing.observe(np.array([0., 0., 0., 1., 0., 0., 0.]))
        work = force*result['w'][1]/2 - result['V_hinge']
        self.assertGreater(work, 0)

        # Green 应变随位移幅度 s 呈二次。只取四次势能多项式的 s² 项，
        # 因为 DoStaticLinear 使用参考构型切线，未解几何非线性平衡。
        def even(s):
            return (cells.strain_energy(*(initial+s*delta))
                    + cells.strain_energy(*(initial-s*delta)))/2
        linear_energy = (16*even(.5)-even(1)-15*even(0))/3
        self.assertAlmostEqual(linear_energy/work, 1., delta=1.e-5)


if __name__ == '__main__':
    unittest.main()
