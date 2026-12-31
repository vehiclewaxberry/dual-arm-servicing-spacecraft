"""飞轮阵（3 正交 + 1 斜装）：包络、逐轮限位与降额、分配。

符号约定：电机力矩 τ_i 为正时转子绕 +a_i 加速，星体受到 −τ_i a_i；轮组动量（机体系）H_w = A h，h_i = J_w Ω_i。
"""
import itertools
import unittest

import mujoco
import numpy as np
from scipy.optimize import linprog

from s29core import params, s29_model, wheels

TAU = params.WHEEL_TORQUE_MAX_NM
H = params.WHEEL_MOMENTUM_MAX_NMS


def array(**kw):
    axes = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T
    return wheels.WheelArray(axes, **kw)


def max_scale_by_lp(a, direction, lo, hi):
    """独立判据：沿 direction 方向星体力矩 s·direction 可实现的最大 s（线性规划）。变量 [τ1..τ4, s]。"""
    c = np.zeros(5)
    c[4] = -1.0
    a_eq = np.hstack([-a, -direction.reshape(3, 1)])
    res = linprog(c, A_eq=a_eq, b_eq=np.zeros(3), bounds=[(l, h) for l, h in zip(lo, hi)] + [(0, None)])
    assert res.success
    return res.x[4]


class Envelope(unittest.TestCase):
    def test_torque_envelope_matches_ledger(self):
        w = array()
        self.assertAlmostEqual(w.pinv_radius(TAU) * 1e3, 9.2376, delta=1e-3)       # 账本 9.24
        self.assertAlmostEqual(w.inradius(TAU) * 1e3, 11.3137, delta=1e-3)         # 账本 11.31
        self.assertAlmostEqual(w.support([1, 0, 0], TAU) * 1e3, 12.6188, delta=1e-3)  # 账本 12.62
        self.assertAlmostEqual(w.farthest(TAU) * 1e3, 21.8564, delta=1e-3)         # 账本 21.9

    def test_momentum_envelope_matches_ledger(self):
        w = array()
        self.assertAlmostEqual(w.pinv_radius(H) * 1e3, 57.735, delta=1e-2)         # 账本 57.7
        self.assertAlmostEqual(w.inradius(H) * 1e3, 70.711, delta=1e-2)            # 账本 70.7
        self.assertAlmostEqual(w.support([0, 0, 1], H) * 1e3, 78.868, delta=1e-2)  # 账本 78.9

    def test_inradius_is_the_minimum_of_the_support_function(self):
        w = array()
        rng = np.random.default_rng(3)
        u = rng.standard_normal((20000, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        sampled = min(w.support(x, 1.0) for x in u)
        self.assertGreaterEqual(sampled, w.inradius(1.0) - 1e-12)
        # 支撑函数在极小点是尖的，两万个随机方向离极小点约 0.014 rad，差值在 1e-2 量级
        self.assertLess(sampled - w.inradius(1.0), 2e-2)

    def test_null_vector_is_three_ones_and_minus_root_three(self):
        w = array()
        self.assertLess(np.max(np.abs(w.A @ w.null)), 1e-15)
        want = np.array([1.0, 1.0, 1.0, -np.sqrt(3.0)]) / np.sqrt(6.0)
        self.assertLess(min(np.max(np.abs(w.null - want)), np.max(np.abs(w.null + want))), 1e-12)


class Limits(unittest.TestCase):
    def test_momentum_limit_follows_speed_limit_and_rotor_inertia(self):
        self.assertAlmostEqual(array(J_w=9.55e-5).h_max, 0.0500, delta=1e-5)
        self.assertAlmostEqual(array(J_w=7.84e-5).h_max, 0.04105, delta=1e-5)

    def test_no_derating_gives_symmetric_box_below_speed_limit(self):
        lo, hi = array(k_fullspeed=1.0).torque_limits(np.array([0.0, 100.0, -300.0, 500.0]))
        self.assertTrue(np.allclose(lo, -TAU) and np.allclose(hi, TAU))

    def test_linear_derating_reaches_half_torque_at_full_speed(self):
        w = array(k_fullspeed=0.5)
        half = 0.5 * w.omega_max
        lo, hi = w.torque_limits(np.array([0.0, half, -half, 0.999999 * w.omega_max]))
        self.assertTrue(np.allclose(hi[:3], [TAU, 0.75 * TAU, 0.75 * TAU]))
        self.assertTrue(np.allclose(lo[:3], [-TAU, -0.75 * TAU, -0.75 * TAU]))
        self.assertAlmostEqual(-lo[3], 0.5 * TAU, delta=1e-8)

    def test_at_speed_limit_only_braking_torque_is_allowed(self):
        w = array(k_fullspeed=0.5)
        lo, hi = w.torque_limits(np.array([w.omega_max, -w.omega_max, 1.01 * w.omega_max, 0.0]))
        self.assertEqual((hi[0], lo[1], hi[2]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(lo[0], -0.5 * TAU, delta=1e-12)
        self.assertAlmostEqual(hi[1], 0.5 * TAU, delta=1e-12)

    def test_braking_can_be_left_underated(self):
        w = array(k_fullspeed=0.5, derate_braking=False)
        half = 0.5 * w.omega_max
        lo, hi = w.torque_limits(np.array([half, -half, 0.0, 0.0]))
        self.assertAlmostEqual(hi[0], 0.75 * TAU, delta=1e-12)     # 继续加速：降额
        self.assertAlmostEqual(lo[0], -TAU, delta=1e-12)           # 制动：不降额
        self.assertAlmostEqual(lo[1], -0.75 * TAU, delta=1e-12)
        self.assertAlmostEqual(hi[1], TAU, delta=1e-12)


class Allocation(unittest.TestCase):
    def setUp(self):
        self.w = array()
        self.lo = -TAU * np.ones(4)
        self.hi = TAU * np.ones(4)

    def test_feasible_command_is_reproduced_inside_the_box(self):
        rng = np.random.default_rng(11)
        for _ in range(200):
            u = rng.standard_normal(3)
            t_cmd = u / np.linalg.norm(u) * rng.uniform(0.0, 0.999) * self.w.inradius(TAU)
            tau, scale = self.w.allocate(t_cmd, self.lo, self.hi)
            self.assertEqual(scale, 1.0)
            self.assertLess(np.max(np.abs(-self.w.A @ tau - t_cmd)), 1e-15)
            self.assertLessEqual(np.max(np.abs(tau)), TAU + 1e-15)

    def test_uses_null_space_where_pseudo_inverse_alone_saturates(self):
        # 伪逆分配最吃亏的方向：某一行范数最大的那只轮
        rows = np.linalg.pinv(self.w.A)
        worst = int(np.argmax(np.linalg.norm(rows, axis=1)))
        u = rows[worst] / np.linalg.norm(rows[worst])
        t_cmd = u * 0.5 * (self.w.pinv_radius(TAU) + self.w.inradius(TAU))
        self.assertGreater(np.max(np.abs(rows @ t_cmd)), TAU)
        tau, scale = self.w.allocate(t_cmd, self.lo, self.hi)
        self.assertEqual(scale, 1.0)
        self.assertLess(np.max(np.abs(-self.w.A @ tau - t_cmd)), 1e-15)
        self.assertLessEqual(np.max(np.abs(tau)), TAU + 1e-15)

    def test_small_command_gets_the_minimum_norm_solution(self):
        t_cmd = np.array([1e-3, -2e-3, 0.5e-3])
        tau, _ = self.w.allocate(t_cmd, self.lo, self.hi)
        self.assertLess(np.max(np.abs(tau + np.linalg.pinv(self.w.A) @ t_cmd)), 1e-15)

    def test_infeasible_command_keeps_direction_and_reaches_the_boundary(self):
        rng = np.random.default_rng(5)
        for _ in range(60):
            u = rng.standard_normal(3)
            u /= np.linalg.norm(u)
            omega = rng.uniform(-1.0, 1.0, 4) * self.w.omega_max
            lo, hi = array(k_fullspeed=0.5).torque_limits(omega)
            t_cmd = 0.05 * u
            tau, scale = self.w.allocate(t_cmd, lo, hi)
            best = max_scale_by_lp(self.w.A, t_cmd, lo, hi)
            self.assertLess(scale, 1.0)
            self.assertAlmostEqual(scale, best, delta=1e-9)
            self.assertLess(np.max(np.abs(-self.w.A @ tau - scale * t_cmd)), 1e-12)
            self.assertTrue(np.all(tau >= lo - 1e-12) and np.all(tau <= hi + 1e-12))

    def test_farthest_point_is_a_vertex_of_the_torque_set(self):
        best = max(np.linalg.norm(self.w.A @ (TAU * np.array(s))) for s in itertools.product((-1.0, 1.0), repeat=4))
        self.assertAlmostEqual(self.w.farthest(TAU), best, delta=1e-15)


class RatePolytope(unittest.TestCase):
    """逐轮上下界 lo ≤ τ ≤ hi 在三维里的像 {A τ}：12 个半空间，精确，不是内切球。"""

    def setUp(self):
        self.w = array()
        rng = np.random.default_rng(8)
        self.lo = -TAU * rng.uniform(0.2, 1.0, 4)
        self.hi = TAU * rng.uniform(0.2, 1.0, 4)
        self.normals, self.lower, self.upper = self.w.rate_polytope(self.lo, self.hi)

    def test_every_box_point_maps_inside(self):
        rng = np.random.default_rng(9)
        tau = self.lo + rng.uniform(0, 1, (5000, 4)) * (self.hi - self.lo)
        proj = (tau @ self.w.A.T) @ self.normals.T
        self.assertTrue(np.all(proj <= self.upper + 1e-15) and np.all(proj >= self.lower - 1e-15))

    def test_boundary_along_any_ray_matches_linear_programming(self):
        rng = np.random.default_rng(10)
        for _ in range(60):
            u = rng.standard_normal(3)
            u /= np.linalg.norm(u)
            along = self.normals @ u
            reach = np.min(np.where(along > 0, self.upper / np.where(along > 0, along, 1.0),
                                    np.where(along < 0, self.lower / np.where(along < 0, along, 1.0), np.inf)))
            self.assertAlmostEqual(reach, max_scale_by_lp(self.w.A, -u, self.lo, self.hi), delta=1e-10)

    def test_six_face_directions_for_four_wheels(self):
        self.assertEqual(self.normals.shape, (6, 3))


class OnThePlant(unittest.TestCase):
    def test_motor_torques_act_on_the_bus_as_minus_A_tau(self):
        # 同一组关节加速度：一边给四只电机力矩 τ，一边不开电机、直接在星体上加外力矩 −Aτ。
        plant = s29_model.build(s29_model.BuildOptions(rotors=True, ft_sensors=False, held_parts=False))
        m = plant.model
        w = wheels.WheelArray(plant.wheel_axes_body, J_w=plant.J_w)
        tau = np.array([0.006, -0.003, 0.008, -0.005])
        d1 = plant.new_data("SERVICE_START")
        d1.ctrl[plant.wheel_act] = tau
        mujoco.mj_forward(m, d1)
        d2 = plant.new_data("SERVICE_START")
        d2.xfrc_applied[plant.root_body, 3:] = -w.A @ tau          # 星体姿态为单位阵，机体系 = 世界系
        mujoco.mj_forward(m, d2)
        others = np.setdiff1d(np.arange(m.nv), plant.wheel_dof)
        self.assertGreater(np.max(np.abs(d1.qacc[3:6])), 1e-4)
        self.assertLess(np.max(np.abs(d1.qacc[others] - d2.qacc[others])), 1e-12)

    def test_wheel_momentum_vector_from_plant_state(self):
        plant = s29_model.build(s29_model.BuildOptions(rotors=True, ft_sensors=False, held_parts=False))
        w = wheels.WheelArray(plant.wheel_axes_body, J_w=plant.J_w)
        d = plant.new_data("SERVICE_START")
        d.qvel[plant.wheel_dof] = [100.0, -200.0, 50.0, 300.0]
        h = w.momentum(d.qvel[plant.wheel_dof])
        self.assertTrue(np.allclose(h, plant.J_w * np.array([100.0, -200.0, 50.0, 300.0])))
        self.assertLess(np.max(np.abs(plant.angular_momentum(d) - w.A @ h)), 1e-12)


if __name__ == "__main__":
    unittest.main()
