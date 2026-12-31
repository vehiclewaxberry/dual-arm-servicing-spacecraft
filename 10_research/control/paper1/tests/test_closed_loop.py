"""动态闭环：销孔接触、观测层、安全层在同一个 MuJoCo 仿真里。

闭环里的“基线跟踪律”只做一件事：把安全层给出的关节加速度按模型算成关节力矩（不含接触力前馈）。
它不是论文的残差变阻抗控制器。它的柔顺度是算得出来的：静止时末端刚度 = kp × 末端等效质量。
"""
import unittest

import mujoco
import numpy as np

from s29core import closed_loop, frozen, insertion_scan, obs_layer, params, peg_hole, s29_model, safety_qp, wheels

DT = 2.5e-4
G = peg_hole.Geometry.s29()
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T
KP, KD = 25.0, 10.0


def make_plant():
    return s29_model.build(s29_model.BuildOptions(lock_fingers=True, timestep=DT))


def make_layer():
    ranges = frozen.load_joint_ranges()
    return safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(AXES))


def directional_mass(plant, data, point_world, direction_world):
    """销件相对孔件在某点沿某方向运动的等效质量（独立于生产代码的手算）。"""
    m = plant.model
    ja, jb = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jac(m, data, ja, None, point_world, plant.part_body["A"])
    mujoco.mj_jac(m, data, jb, None, point_world, plant.part_body["B"])
    row = np.ascontiguousarray((direction_world @ (ja - jb))[None, :])
    solved = np.zeros_like(row)
    mujoco.mj_solveM(m, data, solved, row)
    return 1.0 / float(row[0] @ solved[0])


class InverseDynamics(unittest.TestCase):
    def test_torques_reproduce_the_requested_joint_accelerations(self):
        plant = make_plant()
        m = plant.model
        rng = np.random.default_rng(5)
        d = plant.new_data("SERVICE_START")
        plant.set_arms_deg(d, *frozen.load_poses()[frozen.POSE_S00])
        arm_dof = np.r_[plant.arm_dof["A"], plant.arm_dof["B"]]
        d.qvel[arm_dof] = rng.normal(0.0, 0.02, 12)
        d.qvel[3:6] = rng.normal(0.0, 1e-3, 3)
        d.qvel[plant.wheel_dof] = rng.normal(0.0, 50.0, 4)
        mujoco.mj_forward(m, d)
        qdd = rng.normal(0.0, 0.05, 12)
        tau_w = rng.normal(0.0, 2e-3, 4)
        tau = closed_loop.joint_torques(plant, d, qdd, tau_w)
        d.ctrl[np.r_[plant.arm_act["A"], plant.arm_act["B"]]] = tau
        d.ctrl[plant.wheel_act] = tau_w
        mujoco.mj_forward(m, d)
        self.assertEqual(d.nefc, 0)
        self.assertLess(np.max(np.abs(d.qacc[arm_dof] - qdd)), 1e-10)
        self.assertGreater(np.max(np.abs(d.qacc[:6])), 1e-6)            # 星体是真在漂，不是被钉住

    def test_refuses_a_model_with_unactuated_fingers(self):
        plant = s29_model.build()
        d = plant.new_data("SERVICE_START")
        with self.assertRaises(ValueError):
            closed_loop.joint_torques(plant, d, np.zeros(12), np.zeros(4))


class FreeMotion(unittest.TestCase):
    """离孔 38–40 mm，不碰；3 s 走 2 mm。理想传感器。"""

    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        cls.ref = insertion_scan.straight_insertion(cls.plant, G, duration=3.0, dt=1e-3, stop=-0.038)
        cls.out = closed_loop.run(cls.plant, G, cls.ref, make_layer(), spec=obs_layer.SensorSpec.ideal())
        cls.s = cls.out.summary()

    def test_runs_the_whole_reference_at_the_control_rate(self):
        self.assertEqual(len(self.out.t), 3001)
        self.assertAlmostEqual(self.out.t[-1], 3.0, delta=1e-9)

    def test_nothing_touches(self):
        self.assertEqual(self.s["axial_max_N"], 0.0)
        self.assertEqual(self.s["radial_max_N"], 0.0)
        self.assertIsNone(self.s["first_contact_s"])

    def test_tracks_the_reference(self):
        self.assertLess(self.s["tracking_error_max_rad"], 2e-5)
        self.assertLess(np.linalg.norm(self.out.rel_pos[-1] - self.ref.rel_pos[-1]), 5e-6)
        self.assertEqual(self.s["feasible_fraction"], 1.0)
        self.assertEqual(self.s["active_fraction"], {})

    def test_wheels_take_up_the_arm_momentum_and_the_body_stays_put(self):
        self.assertGreater(np.max(np.abs(self.out.wheel_speed)) * params.ROTOR_INERTIA_KGM2["nominal"], 1e-4)
        self.assertLess(self.s["base_angle_max_rad"], 2e-5)

    def test_simulator_raised_no_warning(self):
        # MuJoCo 发散时会告警并把状态重置；记下告警数，免得重置后的数被当成结果
        self.assertEqual(self.out.summary()["mujoco_warnings"], 0)

    def test_a_simulator_warning_is_counted(self):
        d = self.plant.new_data("SERVICE_START")
        self.assertEqual(closed_loop.warning_count(d), 0)
        d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 2
        d.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number = 1
        self.assertEqual(closed_loop.warning_count(d), 3)

    def test_total_angular_momentum_is_conserved(self):
        self.assertLess(self.s["momentum_drift_Nms"], 1e-10)

    def test_joint_torques_stay_far_inside_the_actuator_limits(self):
        self.assertLess(self.s["arm_torque_peak_Nm"], 0.5)


class Seating(unittest.TestCase):
    """从销肩离端面 0.5 mm 走到“压过头 0.2 mm”，再停 2 s。理想传感器，名义对中，走得慢（安全层不动名义加速度）。

    基线跟踪律各方向柔顺度不同：轴向一压销就略偏转，最后靠销肩外缘一点压在端面上（2026-12-31 实测
    倾斜约 0.039°）。所以稳态力要按实际接触点处的等效质量算，不能按孔口中心算。"""

    OVER = 0.2e-3

    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        cls.ref = insertion_scan.straight_insertion(cls.plant, G, duration=1.5, dt=1e-3, start=-0.5e-3, stop=cls.OVER, hold=2.0)
        cls.out = closed_loop.run(cls.plant, G, cls.ref, make_layer(), spec=obs_layer.SensorSpec.ideal())
        cls.s = cls.out.summary()

    def test_safety_layer_leaves_this_slow_move_alone(self):
        self.assertEqual(self.s["active_fraction"], {})
        self.assertEqual(self.s["qp_deviation_max"], 0.0)

    def test_only_the_shoulder_touches_and_the_pin_stays_centred(self):
        self.assertEqual(self.s["features"], ["shoulder"])
        self.assertLess(self.s["lateral_max_inside_m"], 5e-6)
        self.assertLess(self.s["tilt_max_inside_deg"], 0.25)             # 项目的对中参考值（audit 脚本的 TILT_REF_DEG）

    def test_steady_seating_force_is_gain_times_effective_mass_times_overtravel(self):
        d = self.plant.new_data("SERVICE_START")
        d.qpos[np.r_[self.plant.arm_qpos["A"], self.plant.arm_qpos["B"]]] = self.out.q[-1]
        mujoco.mj_forward(self.plant.model, d)
        b = self.plant.part_body["B"]
        rb = d.xmat[b].reshape(3, 3)
        point = d.xpos[b] + rb @ (np.array(G.datum_b) + self.out.contact_point[-1])
        expected = KP * directional_mass(self.plant, d, point, rb[:, 1]) * self.OVER
        self.assertGreater(expected, 3e-3)                               # 约 5 mN
        self.assertAlmostEqual(self.s["axial_end_N"], expected, delta=0.02 * expected)

    def test_radial_force_is_a_small_fraction_of_the_axial_one(self):
        self.assertLess(self.s["radial_end_N"], 0.05 * self.s["axial_end_N"])

    def test_touchdown_peak_follows_approach_speed_times_root_stiffness_mass(self):
        # 无阻尼撞上去的峰值力 v·sqrt(k·m)；有阻尼、有后续推进，取同量级（0.3–3 倍）
        k = int(np.flatnonzero(self.out.axial_peak > 0.0)[0])
        speed = (self.out.rel_pos[k, 1] - self.out.rel_pos[k - 1, 1]) / self.out.period
        d = self.plant.new_data("SERVICE_START")
        d.qpos[np.r_[self.plant.arm_qpos["A"], self.plant.arm_qpos["B"]]] = self.out.q[k]
        mujoco.mj_forward(self.plant.model, d)
        b = self.plant.part_body["B"]
        rb = d.xmat[b].reshape(3, 3)
        mass = directional_mass(self.plant, d, d.xpos[b] + rb @ np.array(G.datum_b), rb[:, 1])
        estimate = speed * np.sqrt(peg_hole.Law().stiffness * mass)
        self.assertGreater(self.s["axial_max_N"], 0.3 * estimate)
        self.assertLess(self.s["axial_max_N"], 3.0 * estimate)

    def test_forces_are_inside_the_project_limits(self):
        self.assertLess(self.s["axial_max_N"], params.CONTACT_FORCE_LIMIT_AXIAL_N)
        self.assertLess(self.s["radial_max_N"], params.CONTACT_FORCE_LIMIT_RADIAL_N)
        self.assertGreaterEqual(self.s["axial_max_N"], self.s["axial_end_N"])

    def test_wrist_sensors_read_the_contact_force_when_everything_is_at_rest(self):
        contact = np.linalg.norm(self.out.contact_force[-1])
        for arm in "AB":
            self.assertAlmostEqual(np.linalg.norm(self.out.ft_true[arm][-1, :3]), contact, delta=0.02 * contact)

    def test_total_angular_momentum_is_conserved_through_contact(self):
        self.assertLess(self.s["momentum_drift_Nms"], 1e-9)


class WallContact(unittest.TestCase):
    """反例：参考线横向偏 0.35 mm（间隙 0.2 mm），销经孔口倒角进孔后贴在孔壁上。径向力必须出现。
    这一段故意走得快（省仿真时间），飞轮力矩会顶上；这里只看停稳以后的状态。"""

    OFFSET = 0.35e-3

    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        cls.ref = insertion_scan.straight_insertion(cls.plant, G, duration=0.6, dt=1e-3, start=-11.3e-3, stop=-10.3e-3,
                                                    lateral=(cls.OFFSET, 0.0), hold=0.8)
        cls.out = closed_loop.run(cls.plant, G, cls.ref, make_layer(), spec=obs_layer.SensorSpec.ideal())
        cls.s = cls.out.summary()

    def test_starts_clear_and_ends_on_the_wall(self):
        self.assertEqual(np.max(np.abs(self.out.contact_force[0])), 0.0)
        self.assertGreater(self.s["radial_end_N"], 1e-4)
        self.assertNotIn("shoulder", self.s["features"])

    def test_pin_is_pushed_back_to_the_clearance(self):
        x = self.out.rel_pos[-1, 0]
        self.assertAlmostEqual(x, G.hole_radius - G.pin_radius, delta=5e-6)      # 命令 0.35 mm，实际停在 0.2 mm

    def test_steady_radial_force_matches_the_baseline_stiffness(self):
        d = self.plant.new_data("SERVICE_START")
        d.qpos[np.r_[self.plant.arm_qpos["A"], self.plant.arm_qpos["B"]]] = self.out.q[-1]
        mujoco.mj_forward(self.plant.model, d)
        b = self.plant.part_body["B"]
        rb = d.xmat[b].reshape(3, 3)
        point = d.xpos[b] + rb @ (np.array(G.datum_b) + self.out.contact_point[-1])
        normal = self.out.contact_force[-1] / np.linalg.norm(self.out.contact_force[-1])
        expected = KP * directional_mass(self.plant, d, point, rb @ normal) * (self.OFFSET - (G.hole_radius - G.pin_radius))
        self.assertAlmostEqual(np.linalg.norm(self.out.contact_force[-1]), expected, delta=0.15 * expected)

    def test_normal_forces_are_recorded_next_to_the_resultant(self):
        out, s = self.out, self.s
        self.assertEqual(len(out.normal_sum), len(out.t))
        self.assertEqual(len(out.normal_sum_peak), len(out.axial_peak))
        self.assertEqual(out.normal_sum[0], 0.0)
        # 停稳后贴在一侧孔壁上、不滑动：法向力之和就是接触力的大小
        self.assertAlmostEqual(out.normal_sum[-1], np.linalg.norm(out.contact_force[-1]), delta=0.02 * out.normal_sum[-1])
        self.assertAlmostEqual(s["normal_sum_end_N"], float(np.mean(out.normal_sum[-100:])), places=12)
        self.assertGreater(s["normal_single_max_N"], 0.0)
        self.assertGreaterEqual(s["normal_sum_max_N"], s["normal_single_max_N"])
        # 项目 S29 用的保守界：|合力| ≤ sqrt(1 + µ²) × 法向力之和
        self.assertLessEqual(s["radial_max_N"], np.sqrt(1.0 + peg_hole.Law().mu ** 2) * s["normal_sum_max_N"] + 1e-12)


class PlaceholderSensors(unittest.TestCase):
    """默认（占位）传感器指标：编码器量化、力传感器延迟与噪声、陀螺零偏。1 s 自由运动。"""

    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        cls.ref = insertion_scan.straight_insertion(cls.plant, G, duration=1.0, dt=1e-3, stop=-0.0395)
        cls.config = closed_loop.TrackerConfig(observer_bandwidth=20.0)
        cls.out = closed_loop.run(cls.plant, G, cls.ref, make_layer(), spec=obs_layer.SensorSpec(), seed=1, config=cls.config)
        cls.s = cls.out.summary()

    def test_stays_finite_and_inside_every_limit(self):
        self.assertTrue(np.all(np.isfinite(self.out.q)))
        self.assertLessEqual(self.s["wheel_torque_peak_Nm"], params.WHEEL_TORQUE_MAX_NM * (1 + 1e-9))
        self.assertEqual(self.s["feasible_fraction"], 1.0)

    def test_tracking_error_is_a_few_encoder_counts(self):
        self.assertLess(self.s["tracking_error_max_rad"], 5 * obs_layer.SensorSpec().encoder_resolution)

    def test_momentum_is_still_conserved(self):
        self.assertLess(self.s["momentum_drift_Nms"], 1e-10)


class TruthIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        cls.ref = insertion_scan.straight_insertion(cls.plant, G, duration=1.0, dt=1e-3, stop=-0.0395)
        cls.tracker = closed_loop.Tracker(cls.plant, G, cls.ref, make_layer())
        cls.data = cls.plant.new_data("SERVICE_START")
        cls.data.qpos[np.r_[cls.plant.arm_qpos["A"], cls.plant.arm_qpos["B"]]] = cls.ref.q[0]
        mujoco.mj_forward(cls.plant.model, cls.data)
        cls.observer = obs_layer.Observer(cls.plant, G, obs_layer.SensorSpec.ideal())
        cls.obs = cls.observer.reset(cls.data)

    def replayed(self, obs):
        self.tracker.restore(self.snap)
        c = self.tracker.step(obs)
        return np.r_[c.arm_torque, c.wheel_torque]

    def test_tracker_output_depends_only_on_the_observation(self):
        self.tracker.reset()
        self.tracker.step(self.obs)
        self.snap = self.tracker.snapshot()
        self.assertFalse(obs_layer.reads_truth(self.replayed, self.obs, self.plant, self.data))

    def test_tracker_never_triggers_the_passive_force_callback(self):
        # 接触挂在被动力回调上；跟踪律在自己的数据上算模型量，不能把接触力算到那上面去
        self.tracker.reset()
        calls = []
        mujoco.set_mjcb_passive(lambda m, d: calls.append(1))
        try:
            self.tracker.step(self.obs)
        finally:
            mujoco.set_mjcb_passive(None)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
