"""名义插装参考（S00 → ST16，B 臂把孔件沿孔轴直线送上销）和安全层在它上面的运动学滚动。

滚动的假设：关节加速度被理想跟踪、星体姿态被理想保持、飞轮没有摩擦。只回答一个问题：
四组约束在这条参考上能不能同时满足、哪一组先顶上。接触力和传感器不在这里面。
"""
import unittest

import mujoco
import numpy as np

from s29core import frozen, insertion_scan, params, peg_hole, s29_model, safety_qp, wheels

DEG = np.pi / 180.0
G = peg_hole.Geometry.s29()
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = s29_model.build()
        cls.ranges = frozen.load_joint_ranges()
        cls.poses = frozen.load_poses()
        cls.ref40 = insertion_scan.straight_insertion(cls.plant, G, duration=40.0, dt=0.05)

    def layer(self, **wheel_kw):
        return safety_qp.SafetyLayer(self.ranges["wire_min"], self.ranges["wire_max"], wheels.WheelArray(AXES, **wheel_kw))


class Reference(Base):
    def test_runs_from_s00_to_st16(self):
        ref = self.ref40
        self.assertEqual(len(ref.t), 801)
        self.assertLess(np.max(np.abs(ref.q[0] - np.concatenate(self.poses[frozen.POSE_S00]) * DEG)), 1e-12)
        self.assertLess(np.max(np.abs(ref.q[-1] - np.concatenate(self.poses[frozen.POSE_ST16]) * DEG)), 1e-4)
        self.assertLess(np.max(np.abs(ref.q[:, :6] - ref.q[0, :6])), 1e-15)            # A 臂不动

    def test_hole_moves_straight_along_its_axis_with_rest_at_both_ends(self):
        ref = self.ref40
        self.assertLess(np.max(np.abs(ref.rel_pos[:, [0, 2]] - ref.rel_pos[0, [0, 2]])), 1e-10)   # 横向不动
        self.assertAlmostEqual(ref.rel_pos[0, 1], -0.040, delta=1e-7)
        self.assertAlmostEqual(ref.rel_pos[-1, 1], 0.0, delta=1e-10)
        self.assertTrue(np.all(np.diff(ref.rel_pos[:, 1]) >= 0.0))
        self.assertEqual(np.max(np.abs(ref.qd[[0, -1]])), 0.0)
        speed = np.gradient(ref.rel_pos[:, 1], ref.t)
        self.assertAlmostEqual(speed.max() * 1e3, 1.875, delta=0.01)                    # 五次曲线：峰值 = 1.875 × 平均

    def test_partial_travel_with_lateral_offset_overtravel_and_hold(self):
        ref = insertion_scan.straight_insertion(self.plant, G, duration=1.0, dt=0.01, start=-2.0e-3, stop=0.2e-3,
                                                lateral=(0.3e-3, 0.0), hold=0.5)
        base = self.ref40.rel_pos[0]
        self.assertEqual(len(ref.t), 151)
        self.assertLess(np.max(np.abs(ref.rel_pos[0] - np.array([base[0] + 0.3e-3, -2.0e-3, base[2]]))), 1e-9)
        self.assertLess(np.max(np.abs(ref.rel_pos[-1] - np.array([base[0] + 0.3e-3, 0.2e-3, base[2]]))), 1e-9)
        self.assertLess(np.max(np.abs(ref.q[100:] - ref.q[100])), 1e-15)             # 停住的那一段
        self.assertEqual(np.max(np.abs(ref.qd[100:])), 0.0)
        self.assertEqual(np.max(np.abs(ref.qdd[101:])), 0.0)
        self.assertLess(np.max(np.abs(ref.q[:, :6] - self.ref40.q[0, :6])), 1e-15)    # A 臂仍停在 S00

    def test_tilt_and_offset_are_carried_along_the_whole_line(self):
        tilt = (0.5 * DEG, -0.3 * DEG)                                    # 销相对孔的转动，绕孔坐标系 x、z 的分量
        shift = np.array([0.2e-3, 0.0, -0.1e-3])
        kw = dict(duration=0.2, dt=0.01, start=-14e-3, stop=-13e-3)
        base = insertion_scan.straight_insertion(self.plant, G, **kw)
        ref = insertion_scan.straight_insertion(self.plant, G, lateral=(shift[0], shift[2]), tilt=tilt, **kw)
        vec = np.array([tilt[0], 0.0, tilt[1]])
        angle = np.linalg.norm(vec)
        k = vec / angle
        cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        turn = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross     # 罗德里格斯公式，手写
        qadr = np.r_[self.plant.arm_qpos["A"], self.plant.arm_qpos["B"]]
        d = self.plant.new_data("SERVICE_START")
        for i in (0, 7, 20):
            poses = []
            for r in (base, ref):
                d.qpos[qadr] = r.q[i]
                mujoco.mj_forward(self.plant.model, d)
                poses.append(peg_hole.relative_pose(self.plant, G, d))
            (rot_nominal, pos_nominal), (rot, pos) = poses
            np.testing.assert_allclose(rot, turn @ rot_nominal, atol=1e-9)
            np.testing.assert_allclose(pos, pos_nominal + shift, atol=1e-10)
        self.assertLess(np.max(np.abs(ref.rel_pos - (base.rel_pos + shift))), 1e-10)
        self.assertLess(np.max(np.abs(ref.q[:, :6] - ref.q[0, :6])), 1e-15)                    # A 臂不动

    def test_stays_inside_the_wire_checked_ranges(self):
        ref = self.ref40
        self.assertTrue(np.all(ref.q > self.ranges["wire_min"]) and np.all(ref.q < self.ranges["wire_max"]))


class Rollout(Base):
    def test_slow_insertion_is_feasible_with_nothing_active(self):
        out = insertion_scan.rollout(self.plant, self.layer(), G, self.ref40)
        s = out.summary()
        self.assertEqual(s["feasible_fraction"], 1.0)
        self.assertEqual(s["active_fraction"], {})
        self.assertLess(s["qp_deviation_max"], 1e-9)                  # 安全层一点没改名义加速度
        self.assertLess(s["tracking_error_max_rad"], 1e-5)            # 剩下的是 50 ms 周期的离散误差
        self.assertLess(s["final_rel_pos_error_m"], 1e-6)
        self.assertLess(s["lateral_deviation_max_m"], 1e-7)           # 销没有离开孔轴线
        # 审查时的数：B 臂单动每 1 mm/s 约 2.11 mN·m·s（工件在座上）。持件后 2.13，乘峰值速度 1.875 mm/s
        self.assertAlmostEqual(s["arm_momentum_peak_Nms"] * 1e3, 3.99, delta=0.03)
        # 四只轮分担，单只轮的峰值比三轴合成的小
        self.assertAlmostEqual(s["wheel_momentum_peak_Nms"] * 1e3, 3.38, delta=0.03)
        self.assertLess(s["wheel_torque_peak_Nm"], 0.1 * params.WHEEL_TORQUE_MAX_NM)

    def test_summary_reports_the_smallest_distance_to_the_wire_checked_range(self):
        out = insertion_scan.rollout(self.plant, self.layer(), G, self.ref40)
        ref = self.ref40
        expected = np.min(np.minimum(ref.q - self.ranges["wire_min"], self.ranges["wire_max"] - ref.q))
        self.assertGreater(expected, 0.0)
        self.assertAlmostEqual(out.summary()["joint_margin_min_rad"], expected, delta=1e-6)

    def test_wheel_momentum_follows_the_arm_momentum(self):
        # 耦合：A h + H q̇ 守恒
        out = insertion_scan.rollout(self.plant, self.layer(), G, self.ref40)
        total = out.wheel_momentum @ AXES.T + out.arm_momentum
        self.assertLess(np.max(np.abs(total - total[0])), 2e-5)        # 欧拉积分的误差量级

    def test_fast_insertion_makes_the_wheels_bind_and_the_arm_give_way(self):
        ref = insertion_scan.straight_insertion(self.plant, G, duration=2.0, dt=0.01)
        out = insertion_scan.rollout(self.plant, self.layer(), G, ref)
        s = out.summary()
        self.assertGreater(s["active_fraction"].get("wheel_torque", 0.0), 0.2)
        self.assertGreater(s["qp_deviation_max"], 1e-3)
        self.assertGreater(s["tracking_error_max_rad"], 1e-4)
        # 安全层按“离名义加速度最近”让步，不保路径：销会横向离开孔轴线
        self.assertGreater(s["lateral_deviation_max_m"], 1e-5)
        self.assertLessEqual(s["wheel_torque_peak_Nm"], params.WHEEL_TORQUE_MAX_NM * (1 + 1e-9))
        self.assertLessEqual(s["wheel_speed_peak_fraction"], 0.8 + 1e-6)
        self.assertEqual(s["feasible_fraction"], 1.0)                  # 约束始终守住，让掉的是跟踪

    def test_preloaded_wheel_is_held_at_the_barrier(self):
        w = wheels.WheelArray(AXES)
        start = np.zeros(4)
        ref = insertion_scan.straight_insertion(self.plant, G, duration=4.0, dt=0.02)
        free = insertion_scan.rollout(self.plant, self.layer(), G, ref)
        worst = int(np.argmax(np.max(np.abs(free.wheel_momentum), axis=0)))
        sign = np.sign(free.wheel_momentum[np.argmax(np.abs(free.wheel_momentum[:, worst])), worst])
        start[worst] = sign * 0.79 * w.omega_max                        # 最吃力的那只轮预先顶到屏障边上
        out = insertion_scan.rollout(self.plant, self.layer(), G, ref, wheel_speed0=start)
        s = out.summary()
        self.assertLessEqual(s["wheel_speed_peak_fraction"], 0.8 + 1e-6)
        self.assertGreater(s["active_fraction"].get("wheel_momentum", 0.0), 0.0)
        self.assertEqual(s["feasible_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
