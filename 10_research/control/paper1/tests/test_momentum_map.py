"""动量映射：整星对系统质心的角动量 L = M(q) q̇，以及 dM/dt·q̇。

回归数字出自 2026-12-30 的审查复算（冻结模型，工件在存放座）：S00 各关节列范数、B 臂单动的飞轮代价、
冻结轨迹在理想姿态保持下的动量与力矩需求。
"""
import unittest

import mujoco
import numpy as np

from s29core import frozen, kinematics, momentum_map, s29_model, wheels


def build(**kw):
    base = dict(rotors=False, ft_sensors=False, held_parts=False)
    base.update(kw)
    return s29_model.build(s29_model.BuildOptions(**base))


class MatrixIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = s29_model.build()
        cls.map = momentum_map.MomentumMap(cls.plant)

    def random_state(self, seed):
        m = self.plant.model
        d = self.plant.new_data("SERVICE_START")
        rng = np.random.default_rng(seed)
        d.qvel[:] = 0.05 * rng.standard_normal(m.nv)
        d.qvel[self.plant.wheel_dof] = rng.uniform(-300.0, 300.0, 4)
        mujoco.mj_forward(m, d)
        return d

    def test_matrix_times_velocity_is_the_angular_momentum(self):
        for seed in (1, 2, 3):
            d = self.random_state(seed)
            got = self.map.matrix(d) @ d.qvel
            self.assertLess(np.max(np.abs(got - self.plant.angular_momentum(d))), 1e-12)

    def test_translation_columns_vanish_and_wheel_columns_are_rotor_inertia_times_axis(self):
        d = self.plant.new_data("SERVICE_START")
        mat = self.map.matrix(d)
        self.assertLess(np.max(np.abs(mat[:, :3])), 1e-12)
        want = self.plant.J_w * self.plant.wheel_axes_body      # 星体姿态为单位阵
        self.assertLess(np.max(np.abs(mat[:, self.plant.wheel_dof] - want)), 1e-12)

    def test_free_motion_keeps_momentum_rate_zero(self):
        # 无外力矩、无约束激活：M q̈ + (dM/dt) q̇ = 0，q̈ 取 MuJoCo 正动力学的结果
        for seed in (4, 5):
            d = self.random_state(seed)
            self.assertEqual(d.nefc, 0)
            rate = self.map.matrix(d) @ d.qacc + self.map.bias(d)
            self.assertLess(np.max(np.abs(rate)), 1e-8)
            self.assertGreater(np.linalg.norm(self.map.bias(d)), 1e-5)

    def test_arm_block_is_expressed_in_body_axes(self):
        d = self.plant.new_data("SERVICE_START")
        quat = np.array([np.cos(0.3), 0.0, np.sin(0.3) * 0.6, np.sin(0.3) * 0.8])
        d.qpos[3:7] = quat
        mujoco.mj_forward(self.plant.model, d)
        rot = d.xmat[self.plant.root_body].reshape(3, 3)
        cols = np.r_[self.plant.arm_dof["A"], self.plant.arm_dof["B"]]
        self.assertLess(np.max(np.abs(rot @ self.map.arm_block_body(d) - self.map.matrix(d)[:, cols])), 1e-12)
        d0 = self.plant.new_data("SERVICE_START")
        self.assertLess(np.max(np.abs(self.map.arm_block_body(d) - self.map.arm_block_body(d0))), 1e-12)


class AuditRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = build()
        cls.map = momentum_map.MomentumMap(cls.plant)
        cls.poses = frozen.load_poses()

    def at(self, pose):
        d = self.plant.new_data("SERVICE_START")
        self.plant.set_arms_deg(d, *self.poses[pose])
        mujoco.mj_forward(self.plant.model, d)
        return d

    def test_column_norms_at_s00(self):
        norms = np.linalg.norm(self.map.arm_block_body(self.at(frozen.POSE_S00)), axis=0)
        want = [0.554, 0.238, 0.362, 0.084, 0.030, 0.0024, 0.522, 0.257, 0.390, 0.096, 0.023, 0.0016]
        tol = [6e-4] * 5 + [6e-5] + [6e-4] * 5 + [6e-5]
        for k, (got, w, t) in enumerate(zip(norms, want, tol)):
            self.assertAlmostEqual(got, w, delta=t, msg="column %d" % k)

    def test_b_arm_alone_costs_2p11_mNms_per_mm_per_s(self):
        d = self.at(frozen.POSE_S00)
        jac = kinematics.site_jacobian(self.plant.model, d, "T2_PART_B_F03")[:, self.plant.arm_dof["B"]]
        rate = np.linalg.solve(jac, np.array([0.0, -1e-3, 0.0, 0.0, 0.0, 0.0]))       # 沿机体 −Y 平移 1 mm/s
        cost = np.linalg.norm(self.map.arm_block_body(d)[:, 6:] @ rate)
        self.assertAlmostEqual(cost * 1e3, 2.11, delta=0.01)

    @unittest.skipUnless(frozen.available("TRAJ_CYCLE1.csv"), "名义轨迹不在资产目录里（在发布包里）")
    def test_frozen_cycle_demand_under_ideal_attitude_hold(self):
        traj = frozen.load_trajectory(1)
        self.assertEqual(len(traj["t"]), 5890)
        mom = self.map.arm_momentum_series(traj["q_deg"], traj["qd_deg_s"])
        norm = np.linalg.norm(mom, axis=1)
        self.assertAlmostEqual(norm.max() * 1e3, 32.60, delta=0.1)
        arr = wheels.WheelArray(np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0], [-3 ** -0.5] * 3]).T)
        per_wheel = np.abs(mom @ arr.A_pinv.T)                     # 伪逆分配下各轮动量
        self.assertLess(per_wheel.max(), arr.h_max)
        # 审查时用的是中心差分（np.gradient）。占比这个数对差分格式敏感：力矩尖峰只有几个采样点宽，
        # 前向差分得 0.56 %，中心差分得 0.44 %。回归按当时的算法取。
        torque = np.linalg.norm(np.gradient(mom, traj["t"], axis=0), axis=1)
        self.assertAlmostEqual(np.percentile(torque, 99) * 1e3, 8.16, delta=0.1)
        self.assertAlmostEqual(np.mean(torque > arr.pinv_radius(arr.tau_max)) * 100.0, 0.44, delta=0.05)
        forward = np.linalg.norm(np.diff(mom, axis=0) / np.diff(traj["t"])[:, None], axis=1)
        self.assertAlmostEqual(np.mean(forward > arr.pinv_radius(arr.tau_max)) * 100.0, 0.56, delta=0.05)


class HeldPartsRaiseTheCoupling(unittest.TestCase):
    def test_b_arm_insertion_cost_grows_when_the_part_is_in_hand(self):
        poses = frozen.load_poses()
        cost = {}
        for held in (False, True):
            plant = build(held_parts=held)
            d = plant.new_data("SERVICE_START")
            plant.set_arms_deg(d, *poses[frozen.POSE_S00])
            mujoco.mj_forward(plant.model, d)
            jac = kinematics.site_jacobian(plant.model, d, "T2_PART_B_F03")[:, plant.arm_dof["B"]]
            rate = np.linalg.solve(jac, np.array([0.0, -1e-3, 0.0, 0.0, 0.0, 0.0]))
            cost[held] = np.linalg.norm(momentum_map.MomentumMap(plant).arm_block_body(d)[:, 6:] @ rate)
        self.assertGreater(cost[True], cost[False])
        self.assertLess(cost[True], 1.5 * cost[False])



class NoSideEffects(unittest.TestCase):
    def test_never_triggers_the_passive_force_callback(self):
        # 销孔接触挂在 MuJoCo 的被动力回调上；控制器每个周期都要算动量映射，不能每算一列就白算一次接触
        plant = s29_model.build()
        mm = momentum_map.MomentumMap(plant)
        d = plant.new_data("SERVICE_START")
        d.qvel[plant.arm_dof["B"]] = 0.01
        mujoco.mj_forward(plant.model, d)
        calls = []
        mujoco.set_mjcb_passive(lambda m, dd: calls.append(1))
        try:
            mm.arm_block_body(d)
            mm.bias(d)
        finally:
            mujoco.set_mjcb_passive(None)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
