"""安全层骨架：四组约束（飞轮动量、飞轮力矩、关节线束域、接触前相对速度）加动量耦合等式。

决策量：两臂关节加速度 q̈（12）、四只飞轮电机力矩 τ（4）。
耦合：星体姿态保持时整星角动量守恒，A τ + H(q) q̈ = −Ḣ q̇ − T_att。
"""
import unittest

import numpy as np

from s29core import frozen, params, safety_qp, wheels

DEG = np.pi / 180.0
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T


def layer(**cfg):
    ranges = frozen.load_joint_ranges()
    return safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(AXES), safety_qp.Config(**cfg))


def inputs(sl, **kw):
    """关节在线束范围正中、静止、飞轮不转；H 取一个固定的满秩矩阵（量级同实机：0.02–0.5 kg·m²）。"""
    rng = np.random.default_rng(0)
    base = dict(
        q=0.5 * (sl.q_min + sl.q_max),
        qd=np.zeros(12),
        wheel_speed=np.zeros(4),
        H=rng.uniform(-0.3, 0.3, (3, 12)),
        bias=np.zeros(3),
        qdd_des=np.zeros(12),
    )
    base.update(kw)
    return safety_qp.Inputs(**base)


class JointRanges(unittest.TestCase):
    def test_wire_checked_ranges_come_from_the_frozen_table(self):
        r = frozen.load_joint_ranges()
        self.assertEqual(r["wire_min"].shape, (12,))
        self.assertAlmostEqual(r["wire_min"][0] / DEG, 24.3, delta=1e-12)       # A J1
        self.assertAlmostEqual(r["wire_max"][2] / DEG, -8.5, delta=1e-12)       # A J3
        self.assertAlmostEqual(r["wire_min"][10] / DEG, 64.2, delta=1e-12)      # B J5
        self.assertAlmostEqual(r["hard_max"][6] / DEG, 160.4, delta=1e-12)      # B J1
        self.assertTrue(np.all(r["wire_min"] > r["hard_min"]) and np.all(r["wire_max"] < r["hard_max"]))

    def test_station_poses_lie_inside_the_wire_checked_ranges(self):
        r = frozen.load_joint_ranges()
        poses = frozen.load_poses()
        for name in (frozen.POSE_S00, frozen.POSE_ST16):
            q = np.concatenate(poses[name]) * DEG
            self.assertTrue(np.all(q > r["wire_min"]) and np.all(q < r["wire_max"]), name)


class Nominal(unittest.TestCase):
    def test_free_case_returns_the_desired_acceleration_and_balances_momentum(self):
        sl = layer()
        want = 1e-3 * np.linspace(-1.0, 1.0, 12)
        inp = inputs(sl, qdd_des=want, bias=np.array([1e-4, -2e-4, 5e-5]))
        sol = sl.solve(inp)
        self.assertTrue(sol.feasible)
        self.assertLess(np.max(np.abs(sol.qdd - want)), 1e-7)
        self.assertLess(np.max(np.abs(AXES @ sol.tau + inp.H @ sol.qdd + inp.bias)), 1e-9)
        self.assertLess(max(sol.slack.values()), 1e-9)
        # 飞轮力矩取满足耦合的最小范数解
        self.assertLess(np.max(np.abs(sol.tau + np.linalg.pinv(AXES) @ (inp.H @ want + inp.bias))), 1e-7)

    def test_attitude_feedback_torque_enters_the_coupling(self):
        sl = layer()
        t_att = np.array([2e-3, 0.0, -1e-3])
        inp = inputs(sl, attitude_torque=t_att)
        sol = sl.solve(inp)
        self.assertLess(np.max(np.abs(AXES @ sol.tau + t_att)), 1e-9)


class WheelConstraints(unittest.TestCase):
    def test_wheel_at_the_momentum_barrier_gets_no_more_torque_that_way(self):
        sl = layer()
        w = sl.wheels
        speed = np.array([sl.cfg.momentum_fraction * w.omega_max, 0.0, 0.0, 0.0])
        need = np.array([-3e-3, 0.0, 0.0])                     # 让耦合要求 A τ = (−3,0,0) mN·m，最小范数解 τ1 > 0
        inp = inputs(sl, wheel_speed=speed, bias=-need)
        self.assertGreater((np.linalg.pinv(AXES) @ need)[0], 1e-3)
        sol = sl.solve(inp)
        self.assertTrue(sol.feasible)
        self.assertLessEqual(sol.tau[0], 1e-9)
        self.assertLess(np.max(np.abs(AXES @ sol.tau - need)), 1e-9)       # 靠零空间换到别的轮上
        self.assertLess(np.max(np.abs(sol.qdd)), 1e-6)

    def test_barrier_sits_at_the_project_eighty_percent_rule(self):
        self.assertEqual(layer().cfg.momentum_fraction, 0.8)

    def test_torque_box_is_never_exceeded_and_the_arm_gives_way_instead(self):
        sl = layer()
        want = np.zeros(12)
        want[0] = 1.0                                           # 这样的加速度要几百 mN·m 的飞轮力矩
        inp = inputs(sl, qdd_des=want)
        sol = sl.solve(inp)
        lo, hi = sl.wheels.torque_limits(inp.wheel_speed)
        self.assertTrue(np.all(sol.tau <= hi + 1e-9) and np.all(sol.tau >= lo - 1e-9))
        self.assertLess(np.max(np.abs(AXES @ sol.tau + inp.H @ sol.qdd)), 1e-7)   # 姿态保持不让步
        self.assertGreater(np.max(np.abs(sol.qdd - want)), 0.1)
        self.assertTrue(sol.feasible)                           # 让步的是跟踪，不是安全约束
        self.assertIn("wheel_torque", sol.active)

    def test_derated_torque_at_speed_tightens_the_box(self):
        sl_full, sl_half = layer(), None
        ranges = frozen.load_joint_ranges()
        sl_half = safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"],
                                        wheels.WheelArray(AXES, k_fullspeed=0.5), safety_qp.Config())
        want = np.zeros(12)
        want[0] = 1.0
        speed = 0.7 * sl_full.wheels.omega_max * np.array([1.0, -1.0, 1.0, -1.0])
        full = sl_full.solve(inputs(sl_full, qdd_des=want, wheel_speed=speed))
        half = sl_half.solve(inputs(sl_half, qdd_des=want, wheel_speed=speed))
        self.assertLess(np.max(np.abs(half.tau)), 0.65 * params.WHEEL_TORQUE_MAX_NM + 1e-9)
        self.assertGreater(np.linalg.norm(half.qdd - want), np.linalg.norm(full.qdd - want))   # 可用力矩少，让得更多


class JointDomain(unittest.TestCase):
    def test_joint_at_its_wire_limit_cannot_accelerate_outward(self):
        sl = layer()
        q = 0.5 * (sl.q_min + sl.q_max)
        q[7] = sl.q_max[7]
        want = np.zeros(12)
        want[7] = 0.05
        sol = sl.solve(inputs(sl, q=q, qdd_des=want))
        self.assertTrue(sol.feasible)
        self.assertLessEqual(sol.qdd[7], 1e-9)
        self.assertIn("joint_domain", sol.active)

    def test_joint_moving_toward_its_limit_is_slowed_in_time(self):
        sl = layer()
        k1, k2 = sl.cfg.joint_gains
        q = 0.5 * (sl.q_min + sl.q_max)
        gap, speed = 1.0 * DEG, 5.0 * DEG
        q[3] = sl.q_min[3] + gap
        qd = np.zeros(12)
        qd[3] = -speed
        sol = sl.solve(inputs(sl, q=q, qd=qd))
        self.assertAlmostEqual(sol.qdd[3], (k1 + k2) * speed - k1 * k2 * gap, delta=1e-7)   # 屏障给的最小减速度
        self.assertGreater(sol.qdd[3], 0.0)

    def test_margin_pad_moves_the_barrier_inward(self):
        pad = 0.5 * DEG
        sl = layer(joint_margin=pad)
        q = 0.5 * (sl.q_min + sl.q_max)
        q[7] = sl.q_max[7] - pad
        want = np.zeros(12)
        want[7] = 0.05
        self.assertLessEqual(sl.solve(inputs(sl, q=q, qdd_des=want)).qdd[7], 1e-9)


class ContactSpeed(unittest.TestCase):
    def test_rows_limit_the_approach_speed(self):
        jac = np.zeros((3, 12))
        jac[1, 6] = 0.5                                         # B1 转 1 rad/s ↔ 轴向 0.5 m/s
        v_max = np.array([0.045, 0.072, 0.045])
        g, h = safety_qp.contact_speed_rows(jac, qd=np.zeros(12), eta=np.zeros(3), v_max=v_max, alpha=20.0)
        self.assertEqual(g.shape, (6, 12))
        sl = layer()
        want = np.zeros(12)
        want[6] = 10.0
        sol = sl.solve(inputs(sl, qdd_des=want, contact_G=g, contact_h=h, H=np.zeros((3, 12))))
        self.assertAlmostEqual(0.5 * sol.qdd[6], 20.0 * 0.072, delta=1e-7)   # J q̈ ≤ α (v_max − J q̇)
        self.assertIn("contact_speed", sol.active)

    def test_speed_bound_follows_from_force_limit_stiffness_and_effective_mass(self):
        # 无阻尼撞上刚度 k 的接触，峰值力 = v·sqrt(k·m)；限力 F 就是限速 F / sqrt(k·m)
        v = safety_qp.approach_speed_limit(force_max=6.0, stiffness=2.0e5, effective_mass=0.18)
        self.assertAlmostEqual(v, 6.0 / np.sqrt(2.0e5 * 0.18), delta=1e-15)
        self.assertAlmostEqual(v * 1e3, 31.6, delta=0.1)


class Feasibility(unittest.TestCase):
    def test_reports_all_blocks_satisfiable_in_the_nominal_case(self):
        sl = layer()
        report = sl.feasibility(inputs(sl))
        self.assertTrue(report.feasible)
        self.assertEqual(set(report.slack), {"wheel_momentum", "joint_domain", "contact_speed", "coupling"})
        self.assertLess(max(report.slack.values()), 1e-12)

    def test_joint_barrier_that_needs_more_wheel_torque_than_exists_is_reported(self):
        # 负控：关节已在线束限位外、还在高速往外走，屏障要的减速度需要的飞轮力矩远超 8 mN·m
        # H 只留这一个关节的列：别的关节帮不上忙（否则双臂可以靠反向运动自己把动量抵掉）
        sl = layer()
        q = 0.5 * (sl.q_min + sl.q_max)
        q[0] = sl.q_max[0] + 2.0 * DEG
        qd = np.zeros(12)
        qd[0] = 30.0 * DEG
        lone = np.zeros((3, 12))
        lone[:, 0] = [0.3, 0.0, 0.0]
        report = sl.feasibility(inputs(sl, q=q, qd=qd, H=lone))
        self.assertFalse(report.feasible)
        self.assertGreater(report.slack["joint_domain"] + report.slack["coupling"], 1e-3)
        sol = sl.solve(inputs(sl, q=q, qd=qd, H=lone))
        self.assertFalse(sol.feasible)
        lo, hi = sl.wheels.torque_limits(np.zeros(4))
        self.assertTrue(np.all(sol.tau <= hi + 1e-9) and np.all(sol.tau >= lo - 1e-9))   # 力矩盒始终是硬的

    def test_other_joints_can_absorb_the_momentum_of_a_hard_stop(self):
        # 同一个状态、真实量级的满秩 H：屏障要的急减速可以由其余关节反向运动抵掉，约束组仍可同时满足
        sl = layer()
        q = 0.5 * (sl.q_min + sl.q_max)
        q[0] = sl.q_max[0] + 2.0 * DEG
        qd = np.zeros(12)
        qd[0] = 30.0 * DEG
        inp = inputs(sl, q=q, qd=qd)
        self.assertTrue(sl.feasibility(inp).feasible)
        sol = sl.solve(inp)
        self.assertTrue(sol.feasible)
        self.assertGreater(np.max(np.abs(sol.qdd[1:])), 0.1)

    def test_solution_never_does_worse_than_the_feasibility_report(self):
        sl = layer()
        rng = np.random.default_rng(4)
        for _ in range(20):
            q = sl.q_min + rng.uniform(0.02, 0.98, 12) * (sl.q_max - sl.q_min)
            inp = inputs(sl, q=q, qd=rng.normal(0, 0.02, 12), qdd_des=rng.normal(0, 0.05, 12),
                         wheel_speed=rng.uniform(-0.7, 0.7, 4) * sl.wheels.omega_max, bias=rng.normal(0, 1e-4, 3))
            report, sol = sl.feasibility(inp), sl.solve(inp)
            self.assertEqual(sol.feasible, report.feasible)
            if report.feasible:
                self.assertLess(np.max(np.abs(AXES @ sol.tau + inp.H @ sol.qdd + inp.bias)), 1e-7)


if __name__ == "__main__":
    unittest.main()
