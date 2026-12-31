"""用腕部力传感器的基线：把接触力算进基线的模型里。仍是基线，不是论文的残差变阻抗控制器。

closed_loop.TrackerConfig.contact_ft 有三档
  "off"     不用力传感器（原来的基线）。销被顶住时，它按下发的关节加速度给飞轮力矩，而关节并没有动。
  "wheels"  关节力矩照旧（柔顺不变），只把飞轮力矩按“关节实际会有的加速度”算。
  "full"    关节力矩也把接触力抵掉：关节照下发的加速度走，不管有没有接触。

接触力的估计（closed_loop.ContactEstimator）
  传感器读的是远端（夹爪座、两指、持件）作用在它上面的力，里面有远端自己的惯性力。
  把远端的质量拿掉得到“臂侧模型”，臂侧模型在传感器读数这个外力下的动力学是精确的：由它解出取读数那一刻的加速度，
  再用整机模型反算接触力（广义力）。只用观测量、上个周期下发的力矩和模型常数。
"""
import unittest

import mujoco
import numpy as np

from s29core import closed_loop, frozen, insertion_scan, obs_layer, params, peg_hole, s29_model, safety_qp, wheels

DT = 2.5e-4
G = peg_hole.Geometry.s29()
CL = G.hole_radius - G.pin_radius
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T


def make_plant():
    return s29_model.build(s29_model.BuildOptions(lock_fingers=True, timestep=DT, visual_meshes=False))


def make_layer():
    ranges = frozen.load_joint_ranges()
    return safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(AXES))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        cls.m = cls.plant.model
        cls.contact = peg_hole.PegHoleContact(cls.plant, G)
        cls.estimator = closed_loop.ContactEstimator(cls.plant)
        cls.qadr = np.r_[cls.plant.arm_qpos["A"], cls.plant.arm_qpos["B"]]
        cls.vadr = np.r_[cls.plant.arm_dof["A"], cls.plant.arm_dof["B"]]
        cls.act = np.r_[cls.plant.arm_act["A"], cls.plant.arm_act["B"]]

    def truth(self, seed, pose=frozen.POSE_ST16, over=None, move_base=False):
        """真实状态：有速度、有力矩；over 不是 None 时销在孔内 8 mm 处横向压进孔壁 over。返回算好的 MjData。"""
        m, plant = self.m, self.plant
        rng = np.random.default_rng(seed)
        d = plant.new_data("SERVICE_START")
        plant.set_arms_deg(d, *frozen.load_poses()[pose])
        if move_base:                                           # 控制器不知道星体在哪、朝哪、平动多快
            d.qpos[:3] += rng.normal(0.0, 0.3, 3)
            quat = rng.normal(0.0, 1.0, 4)
            d.qpos[3:7] = quat / np.linalg.norm(quat)
        mujoco.mj_forward(m, d)
        if over is not None:
            self.contact.place(d, np.eye(3), [CL + over, 8e-3 - G.pin_length, 0.0])
        d.qvel[self.vadr] = rng.normal(0.0, 0.02, 12)
        d.qvel[3:6] = rng.normal(0.0, 2e-3, 3)
        d.qvel[plant.wheel_dof] = rng.normal(0.0, 50.0, 4)
        if move_base:
            d.qvel[:3] = rng.normal(0.0, 0.01, 3)
        d.ctrl[self.act] = rng.normal(0.0, 0.05, 12)
        d.ctrl[plant.wheel_act] = rng.normal(0.0, 2e-3, 4)
        with peg_hole.active(self.contact):
            mujoco.mj_forward(m, d)
        return d

    def seen(self, d):
        """控制器这一侧：只按观测量填的模型状态（星体位姿取初始值）和 mj_rne 的偏置力。"""
        m, plant = self.m, self.plant
        est = plant.new_data("SERVICE_START")
        est.qpos[self.qadr] = d.qpos[self.qadr]
        est.qvel[:] = 0.0
        est.qvel[3:6] = d.qvel[3:6]
        est.qvel[self.vadr] = d.qvel[self.vadr]
        est.qvel[plant.wheel_dof] = d.qvel[plant.wheel_dof]
        mujoco.mj_fwdPosition(m, est)
        mujoco.mj_comVel(m, est)
        bias = np.zeros(m.nv)
        mujoco.mj_rne(m, est, 0, bias)
        return est, bias

    def estimate(self, d):
        est, bias = self.seen(d)
        wrench = {arm: np.concatenate(self.plant.ft_wrench(d, arm)) for arm in "AB"}
        force = self.estimator.generalized_force(est, bias, wrench["A"], wrench["B"], d.ctrl[self.act], d.ctrl[self.plant.wheel_act])
        return est, bias, force

    def true_contact_force(self, d):
        out = np.zeros(self.m.nv)
        for body in self.plant.part_body.values():
            mujoco.mj_applyFT(self.m, d, d.xfrc_applied[body, :3], d.xfrc_applied[body, 3:], d.xipos[body], body, out)
        return out


class ContactEstimate(Base):
    def test_recovers_the_contact_force_while_everything_is_moving(self):
        d = self.truth(seed=1, over=20e-6)
        want = self.true_contact_force(d)
        self.assertGreater(np.max(np.abs(want)), 0.1)                   # 真有接触
        _, _, got = self.estimate(d)
        self.assertLess(np.max(np.abs(got - want)), 1e-8)

    def test_reads_zero_in_free_motion_whatever_the_arms_are_doing(self):
        # 不接触时传感器读到的全是远端自己的惯性力，要扣干净
        d = self.truth(seed=2, pose=frozen.POSE_S00)
        self.assertEqual(np.max(np.abs(d.xfrc_applied)), 0.0)
        self.assertGreater(np.linalg.norm(self.plant.ft_wrench(d, "A")[0]), 1e-4)
        _, _, got = self.estimate(d)
        self.assertLess(np.max(np.abs(got)), 1e-9)

    def test_predicts_how_much_the_contact_changes_the_joint_accelerations(self):
        # 控制器不知道星体的位姿和平动速度；它要的只是“接触让关节加速度变了多少”，这个量与星体位姿无关
        d = self.truth(seed=3, over=60e-6, move_base=True)       # 压得够深：销以随机速度离开孔壁时接触力也不会掉到零
        with_contact = d.qacc[self.vadr].copy()
        est, _, force = self.estimate(d)
        free = mujoco.MjData(self.m)
        mujoco.mj_copyData(free, self.m, d)
        free.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.m, free)                                 # 回调没装：同一状态、同一力矩、没有接触
        delta = np.zeros((1, self.m.nv))
        mujoco.mj_solveM(self.m, est, delta, np.ascontiguousarray(force[None, :]))
        self.assertGreater(np.max(np.abs(with_contact - free.qacc[self.vadr])), 1e-3)
        self.assertLess(np.max(np.abs(delta[0, self.vadr] - (with_contact - free.qacc[self.vadr]))), 1e-8)

    def test_uses_the_torques_that_were_acting_when_the_sensors_were_read(self):
        # 换一组力矩去解释同一份读数，估出来的接触力就不对：估计依赖“取读数时正作用着的力矩”
        d = self.truth(seed=4, over=20e-6)
        est, bias = self.seen(d)
        wrench = {arm: np.concatenate(self.plant.ft_wrench(d, arm)) for arm in "AB"}
        wrong = self.estimator.generalized_force(est, bias, wrench["A"], wrench["B"], np.zeros(12), np.zeros(4))
        self.assertGreater(np.max(np.abs(wrong - self.true_contact_force(d))), 1e-4)


class InverseDynamicsWithContact(Base):
    def test_joints_get_the_requested_accelerations_in_spite_of_the_contact(self):
        d = self.truth(seed=5, over=20e-6, move_base=True)
        est, bias, force = self.estimate(d)
        rng = np.random.default_rng(6)
        qdd, tau_w = rng.normal(0.0, 0.05, 12), rng.normal(0.0, 2e-3, 4)
        d.ctrl[self.act] = closed_loop.joint_torques(self.plant, est, qdd, tau_w, bias, external=force)
        d.ctrl[self.plant.wheel_act] = tau_w
        with peg_hole.active(self.contact):
            mujoco.mj_forward(self.m, d)
        self.assertGreater(np.max(np.abs(d.xfrc_applied)), 0.1)
        self.assertLess(np.max(np.abs(d.qacc[self.vadr] - qdd)), 1e-8)

    def test_without_the_contact_term_the_same_torques_miss(self):
        d = self.truth(seed=5, over=20e-6, move_base=True)
        est, bias, _ = self.estimate(d)
        rng = np.random.default_rng(6)
        qdd, tau_w = rng.normal(0.0, 0.05, 12), rng.normal(0.0, 2e-3, 4)
        d.ctrl[self.act] = closed_loop.joint_torques(self.plant, est, qdd, tau_w, bias)
        d.ctrl[self.plant.wheel_act] = tau_w
        with peg_hole.active(self.contact):
            mujoco.mj_forward(self.m, d)
        self.assertGreater(np.max(np.abs(d.qacc[self.vadr] - qdd)), 1e-3)


def last_second(record, values):
    return np.asarray(values)[record.t[:len(values)] >= record.t[-1] - 1.0]


class WheelsMode(unittest.TestCase):
    """贴端面：从离端面 0.3 mm 走到压过头 0.5 mm，再停 2 s。销肩被端面顶住，参考还在往前压。"""

    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        ref = insertion_scan.straight_insertion(cls.plant, G, duration=1.0, dt=1e-3, start=-0.3e-3, stop=0.5e-3, hold=2.0)
        cls.off = closed_loop.run(cls.plant, G, ref, make_layer(), spec=obs_layer.SensorSpec.ideal())
        cls.on = closed_loop.run(cls.plant, G, ref, make_layer(), spec=obs_layer.SensorSpec.ideal(),
                                 config=closed_loop.TrackerConfig(contact_ft="wheels"))

    def test_the_pin_moves_just_as_it_does_without_the_sensor(self):
        # 关节力矩的算法没变，基线的柔顺没变：销相对孔的运动、接触力都与不用传感器时一样。
        # 途中差不到 1 µm（触底那一下安全层看到的飞轮力矩不同，2026-12-31 实测最大 0.42 µm），停稳后重合。
        self.assertLess(np.max(np.abs(self.on.rel_pos - self.off.rel_pos)), 1e-6)
        self.assertLess(np.max(np.abs(self.on.tilt - self.off.tilt)), 5e-5)
        self.assertLess(np.max(np.abs(self.on.rel_pos[-1] - self.off.rel_pos[-1])), 5e-8)
        self.assertGreater(abs(self.off.contact_force[-1, 1]), 5e-3)
        self.assertAlmostEqual(self.on.contact_force[-1, 1], self.off.contact_force[-1, 1], delta=1e-3 * abs(self.off.contact_force[-1, 1]))

    def test_without_the_sensor_the_body_keeps_turning_while_the_pin_is_pressed(self):
        turned = np.ptp(last_second(self.off, np.degrees(self.off.base_angle)))
        self.assertGreater(turned, 0.01)

    def test_with_the_sensor_the_body_holds_still(self):
        off = np.ptp(last_second(self.off, np.degrees(self.off.base_angle)))
        on = np.ptp(last_second(self.on, np.degrees(self.on.base_angle)))
        self.assertLess(on, 0.05 * off)

    def test_wheels_are_no_longer_loaded_by_an_arm_that_is_not_moving(self):
        off = np.max(np.abs(last_second(self.off, self.off.wheel_torque)))
        on = np.max(np.abs(last_second(self.on, self.on.wheel_torque)))
        self.assertGreater(off, 1e-4)
        self.assertLess(on, 0.05 * off)
        self.assertLess(np.max(np.abs(self.on.wheel_speed[-1])), 0.2 * np.max(np.abs(self.off.wheel_speed[-1])))

    def test_safety_layer_is_not_relaxed_and_momentum_is_conserved(self):
        for out in (self.off, self.on):
            s = out.summary()
            self.assertEqual(s["feasible_fraction"], 1.0)
            self.assertLess(s["momentum_drift_Nms"], 1e-9)


class FullMode(unittest.TestCase):
    """碰孔壁：参考线横向偏 0.35 mm（间隙 0.2 mm），销经倒角进孔后被参考线带着压向孔壁，再停 1.5 s。

    接触力抵掉以后，唯一的平衡点是跟踪误差为零：销一直往孔壁里压，直到压到参考线上。压得慢——两次取数之间
    接触力还在变，等效于沿接触法向加了一个阻尼（量级是 接触刚度 × 控制周期 ÷ 2），而基线在这个方向上的
    跟踪刚度只有约 5 N/m。所以这里看的是“在往里压、力在涨、误差在缩”，不是“已经压到位”。"""

    OFFSET = 0.35e-3

    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        ref = insertion_scan.straight_insertion(cls.plant, G, duration=0.6, dt=1e-3, start=-11.3e-3, stop=-10.3e-3,
                                                lateral=(cls.OFFSET, 0.0), hold=1.5)
        cls.off = closed_loop.run(cls.plant, G, ref, make_layer(), spec=obs_layer.SensorSpec.ideal())
        cls.on = closed_loop.run(cls.plant, G, ref, make_layer(), spec=obs_layer.SensorSpec.ideal(),
                                 config=closed_loop.TrackerConfig(contact_ft="full"))

    def test_without_the_sensor_the_wall_pushes_the_pin_back_to_the_clearance(self):
        self.assertAlmostEqual(self.off.rel_pos[-1, 0], CL, delta=5e-6)

    def test_with_the_contact_cancelled_the_pin_is_driven_into_the_wall(self):
        self.assertGreater(self.on.rel_pos[-1, 0], CL + 10e-6)

    def test_and_it_is_still_going_in_when_the_record_ends(self):
        self.assertGreater(self.on.rel_pos[-1, 0] - self.on.rel_pos[-501, 0], 1e-6)          # 最后 0.5 s 又进去 1 µm 以上
        self.assertLess(abs(self.off.rel_pos[-1, 0] - self.off.rel_pos[-501, 0]), 2e-6)      # 不用传感器时基本停住

    def test_contact_force_is_far_above_the_soft_baseline(self):
        off = float(np.hypot(self.off.contact_force[-1, 0], self.off.contact_force[-1, 2]))
        on = float(np.hypot(self.on.contact_force[-1, 0], self.on.contact_force[-1, 2]))
        self.assertGreater(on, 1.0)
        self.assertGreater(on, 100.0 * off)

    def test_joint_tracking_error_keeps_shrinking_instead_of_settling(self):
        def error(out, i):
            return np.linalg.norm(out.q[i] - out.q_ref[i])

        self.assertLess(error(self.on, -1), 0.95 * error(self.off, -1))
        self.assertLess(error(self.on, -1), 0.98 * error(self.on, -501))                     # 还在缩
        self.assertGreater(error(self.off, -1), 0.99 * error(self.off, -501))                # 不用传感器时停在一个定值上

    def test_momentum_is_conserved(self):
        self.assertLess(self.on.summary()["momentum_drift_Nms"], 1e-9)


class Config(unittest.TestCase):
    def test_default_is_the_baseline_without_the_sensor(self):
        self.assertEqual(closed_loop.TrackerConfig().contact_ft, "off")

    def test_unknown_mode_is_refused(self):
        plant = make_plant()
        ref = insertion_scan.straight_insertion(plant, G, duration=0.5, dt=1e-3, stop=-0.0395)
        with self.assertRaises(ValueError):
            closed_loop.Tracker(plant, G, ref, make_layer(), closed_loop.TrackerConfig(contact_ft="both"))


class TruthIsolation(unittest.TestCase):
    """两种用法都只拿观测量：读数、上个周期自己下发的力矩、模型常数。"""

    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()
        cls.ref = insertion_scan.straight_insertion(cls.plant, G, duration=1.0, dt=1e-3, stop=-0.0395)
        cls.data = cls.plant.new_data("SERVICE_START")
        cls.data.qpos[np.r_[cls.plant.arm_qpos["A"], cls.plant.arm_qpos["B"]]] = cls.ref.q[0]
        mujoco.mj_forward(cls.plant.model, cls.data)
        cls.obs = obs_layer.Observer(cls.plant, G, obs_layer.SensorSpec.ideal()).reset(cls.data)

    def tracker(self, mode):
        return closed_loop.Tracker(self.plant, G, self.ref, make_layer(), closed_loop.TrackerConfig(contact_ft=mode))

    def test_output_depends_only_on_the_observation(self):
        for mode in ("wheels", "full"):
            tracker = self.tracker(mode)
            tracker.step(self.obs)
            snap = tracker.snapshot()

            def replayed(obs, tracker=tracker, snap=snap):
                tracker.restore(snap)
                c = tracker.step(obs)
                return np.r_[c.arm_torque, c.wheel_torque]

            self.assertFalse(obs_layer.reads_truth(replayed, self.obs, self.plant, self.data), mode)

    def test_snapshot_carries_the_torques_the_estimate_depends_on(self):
        # 估计用到上个周期下发的力矩；回放时这份状态必须一起恢复，否则同一份观测会给出不同的输出
        for mode in ("wheels", "full"):
            tracker = self.tracker(mode)
            tracker.step(self.obs)
            snap = tracker.snapshot()
            first = tracker.step(self.obs)
            tracker.step(self.obs)
            tracker.restore(snap)
            again = tracker.step(self.obs)
            self.assertEqual(np.max(np.abs(again.arm_torque - first.arm_torque)), 0.0, mode)
            self.assertEqual(np.max(np.abs(again.wheel_torque - first.wheel_torque)), 0.0, mode)

    def test_never_triggers_the_passive_force_callback(self):
        for mode in ("wheels", "full"):
            tracker = self.tracker(mode)
            calls = []
            mujoco.set_mjcb_passive(lambda m, d: calls.append(1))
            try:
                tracker.step(self.obs)
            finally:
                mujoco.set_mjcb_passive(None)
            self.assertEqual(calls, [], mode)


if __name__ == "__main__":
    unittest.main()
