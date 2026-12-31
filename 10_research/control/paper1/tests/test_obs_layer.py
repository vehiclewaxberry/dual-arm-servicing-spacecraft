"""观测层：控制器只拿得到传感器量；真值只给评估用。"""
import dataclasses
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from s29core import frozen, obs_layer, peg_hole, s29_model

DT = 0.25e-3
G = peg_hole.Geometry.s29()
IDEAL = obs_layer.SensorSpec.ideal()


def still(observer, data, count):
    """仿真不走，只让观测层按节拍出 count 次读数（看噪声统计用）。"""
    out = []
    while len(out) < count:
        obs = observer.step(data)
        if obs is not None:
            out.append(obs)
    return out


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = s29_model.build(s29_model.BuildOptions(timestep=DT))
        cls.poses = frozen.load_poses()

    def start(self, pose=frozen.POSE_S00):
        d = self.plant.new_data("SERVICE_START")
        self.plant.set_arms_deg(d, *self.poses[pose])
        mujoco.mj_forward(self.plant.model, d)
        return d

    def drive(self, d, steps, observer, torque=1e-3):
        """给两臂一点力矩让状态动起来；每步问一次观测层，返回这段时间里出的观测。"""
        out = []
        for k in range(steps):
            d.ctrl[self.plant.arm_act["A"]] = torque * np.sin(0.01 * k + np.arange(6))
            d.ctrl[self.plant.arm_act["B"]] = torque * np.cos(0.01 * k + np.arange(6))
            d.ctrl[self.plant.wheel_act] = [0.004, -0.002, 0.003, -0.004]
            mujoco.mj_step(self.plant.model, d)
            obs = observer.step(d)
            if obs is not None:
                out.append((obs, d.time))
        return out


class Timing(Base):
    def test_period_must_be_a_multiple_of_the_simulation_step(self):
        with self.assertRaises(ValueError):
            obs_layer.Observer(self.plant, G, dataclasses.replace(IDEAL, period=0.6e-3))

    def test_one_observation_per_period(self):
        ob = obs_layer.Observer(self.plant, G, IDEAL)           # 1 ms 一次，仿真 0.25 ms 一步
        d = self.start()
        first = ob.reset(d)
        self.assertEqual(first.t, 0.0)
        got = self.drive(d, 40, ob)
        self.assertEqual(len(got), 10)
        for k, (obs, t_sim) in enumerate(got):
            self.assertAlmostEqual(obs.t, (k + 1) * 1e-3, delta=1e-12)
            self.assertAlmostEqual(obs.t, t_sim, delta=1e-12)


class Channels(Base):
    def test_ideal_spec_returns_the_true_values(self):
        ob = obs_layer.Observer(self.plant, G, IDEAL)
        d = self.start()
        ob.reset(d)
        obs = self.drive(d, 80, ob)[-1][0]
        qadr = np.r_[self.plant.arm_qpos["A"], self.plant.arm_qpos["B"]]
        self.assertLess(np.max(np.abs(obs.q - d.qpos[qadr])), 1e-15)
        self.assertLess(np.max(np.abs(obs.wheel_speed - d.qvel[self.plant.wheel_dof])), 1e-12)
        self.assertLess(np.max(np.abs(obs.base_rate - d.qvel[3:6])), 1e-15)
        mujoco.mj_forward(self.plant.model, d)
        for arm, got in (("A", obs.wrench_a), ("B", obs.wrench_b)):
            self.assertLess(np.max(np.abs(got - np.concatenate(self.plant.ft_wrench(d, arm)))), 1e-12)
        rot, pos = peg_hole.relative_pose(self.plant, G, d)
        self.assertLess(np.max(np.abs(obs.pose_pos - pos)), 1e-15)
        self.assertLess(np.max(np.abs(obs.pose_rot - rot)), 1e-15)

    def test_encoder_counts_and_difference_velocity(self):
        res = 2 * np.pi / 2 ** 17
        ob = obs_layer.Observer(self.plant, G, dataclasses.replace(IDEAL, encoder_resolution=res))
        d = self.start()
        prev = ob.reset(d)
        self.assertEqual(np.max(np.abs(prev.qd)), 0.0)
        qadr = np.r_[self.plant.arm_qpos["A"], self.plant.arm_qpos["B"]]
        stream = [prev] + [obs for obs, _ in self.drive(d, 200, ob, torque=0.01)]
        for earlier, later in zip(stream[:-1], stream[1:]):
            counts = later.q / res
            self.assertLess(np.max(np.abs(counts - np.round(counts))), 1e-6)
            self.assertLess(np.max(np.abs(later.qd - (later.q - earlier.q) / 1e-3)), 1e-9)   # 相邻两次读数的差分
        self.assertGreater(np.max(np.abs(stream[-1].qd)), 0.0)
        self.assertLessEqual(np.max(np.abs(stream[-1].q - d.qpos[qadr])), res / 2 * (1 + 1e-9))

    def test_wheel_speed_is_quantised(self):
        res = 2 * np.pi / 60
        ob = obs_layer.Observer(self.plant, G, dataclasses.replace(IDEAL, wheel_speed_resolution=res))
        d = self.start()
        ob.reset(d)
        obs = self.drive(d, 400, ob)[-1][0]
        self.assertGreater(np.max(np.abs(obs.wheel_speed)), 1.0)
        self.assertLess(np.max(np.abs(obs.wheel_speed / res - np.round(obs.wheel_speed / res))), 1e-9)

    def test_force_torque_delay_is_whole_periods(self):
        ob = obs_layer.Observer(self.plant, G, dataclasses.replace(IDEAL, ft_delay=3e-3))
        ref = obs_layer.Observer(self.plant, G, IDEAL)
        d = self.start()
        ob.reset(d)
        ref.reset(d)
        delayed, prompt = [], []
        for k in range(160):
            d.ctrl[self.plant.arm_act["A"]] = 0.02 * np.sin(0.05 * k + np.arange(6))
            mujoco.mj_step(self.plant.model, d)
            a, b = ob.step(d), ref.step(d)
            if a is not None:
                delayed.append(a.wrench_a)
                prompt.append(b.wrench_a)
        self.assertGreater(np.max(np.abs(prompt[-1] - prompt[-4])), 1e-6)
        for k in range(3, len(delayed)):
            self.assertTrue(np.array_equal(delayed[k], prompt[k - 3]))

    def test_force_torque_bias_noise_and_resolution(self):
        spec = dataclasses.replace(IDEAL, ft_force_bias=0.05, ft_torque_bias=0.002, ft_force_noise=0.02,
                                   ft_torque_noise=0.001)
        d = self.start()
        streams = {}
        for seed in (1, 2):
            ob = obs_layer.Observer(self.plant, G, spec, seed=seed)
            ob.reset(d)
            streams[seed] = np.array([o.wrench_a for o in still(ob, d, 4000)])
        truth = np.concatenate(self.plant.ft_wrench(d, "A"))
        mean1, mean2 = streams[1].mean(axis=0) - truth, streams[2].mean(axis=0) - truth
        self.assertGreater(np.max(np.abs(mean1 - mean2)[:3]), 5e-3)          # 偏置每个种子抽一次
        self.assertLess(np.max(np.abs(mean1[:3])), 0.25)
        std = streams[1].std(axis=0)
        self.assertLess(np.max(np.abs(std[:3] / 0.02 - 1.0)), 0.1)
        self.assertLess(np.max(np.abs(std[3:] / 0.001 - 1.0)), 0.1)
        res = 1.0 / 16
        ob = obs_layer.Observer(self.plant, G, dataclasses.replace(spec, ft_force_resolution=res), seed=1)
        ob.reset(d)
        got = still(ob, d, 1)[0].wrench_a[:3] / res
        self.assertLess(np.max(np.abs(got - np.round(got))), 1e-9)

    def test_relative_pose_is_slow_late_and_biased(self):
        level = obs_layer.SensorSpec.ideal().with_pose_error(2)                  # 0.3 mm / 0.5°
        spec = dataclasses.replace(level, pose_period=20e-3, pose_delay=5e-3)
        ob = obs_layer.Observer(self.plant, G, spec, seed=3)
        d = self.start()
        first = ob.reset(d)
        rot0, pos0 = peg_hole.relative_pose(self.plant, G, d)
        self.assertAlmostEqual(np.linalg.norm(first.pose_pos - pos0), 0.3e-3, delta=1e-12)
        angle = np.linalg.norm(Rotation.from_matrix(first.pose_rot @ rot0.T).as_rotvec())
        self.assertAlmostEqual(np.degrees(angle), 0.5, delta=1e-9)
        stamps = [obs.pose_time for obs, _ in self.drive(d, 240, ob, torque=0.02)]   # 60 个周期
        self.assertEqual(stamps[:4], [0.0] * 4)                 # 20 ms 拍的像 25 ms 才到
        self.assertEqual(len(set(stamps)), 3)                   # 0、20、40 ms 三帧
        self.assertAlmostEqual(stamps[24], 20e-3, delta=1e-12)
        self.assertAlmostEqual(stamps[23], 0.0, delta=1e-12)

    def test_pose_error_levels(self):
        want = ((0.1e-3, 0.25), (0.3e-3, 0.5), (0.5e-3, 1.0))
        for level, (pos, deg) in enumerate(want, start=1):
            spec = obs_layer.SensorSpec.ideal().with_pose_error(level)
            self.assertEqual(spec.pose_position_bias, pos)
            self.assertAlmostEqual(np.degrees(spec.pose_angle_bias), deg, delta=1e-12)

    def test_same_seed_same_stream(self):
        spec = obs_layer.SensorSpec()
        d = self.start()
        runs = []
        for seed in (5, 5, 6):
            ob = obs_layer.Observer(self.plant, G, spec, seed=seed)
            ob.reset(d)
            runs.append(np.array([o.wrench_b for o in still(ob, d, 20)]))
        self.assertTrue(np.array_equal(runs[0], runs[1]))
        self.assertFalse(np.array_equal(runs[0], runs[2]))


class Isolation(Base):
    def observation(self):
        ob = obs_layer.Observer(self.plant, G, obs_layer.SensorSpec(), seed=0)
        d = self.start()
        return ob.reset(d), d

    def test_observation_holds_plain_read_only_copies(self):
        obs, d = self.observation()
        for f in dataclasses.fields(obs):
            v = getattr(obs, f.name)
            self.assertIsInstance(v, (float, np.ndarray), f.name)
            if isinstance(v, np.ndarray):
                self.assertFalse(v.flags.writeable, f.name)
                self.assertTrue(v.flags.owndata, f.name)
                for truth in (d.qpos, d.qvel, d.sensordata, d.xpos, d.xmat):
                    self.assertFalse(np.shares_memory(v, truth), f.name)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            obs.t = 1.0

    def test_honest_controller_passes_the_perturbation_audit(self):
        obs, d = self.observation()

        def honest(o):
            return -2.0 * (o.q - 0.1) - 0.1 * o.qd + 0.01 * o.wrench_a[:3].sum() + o.pose_pos[1]

        before = (d.qpos.copy(), d.qvel.copy())
        self.assertFalse(obs_layer.reads_truth(honest, obs, self.plant, d))
        self.assertTrue(np.array_equal(before[0], d.qpos) and np.array_equal(before[1], d.qvel))   # 审计后状态复原

    def test_controllers_that_peek_at_the_simulation_are_caught(self):
        # 负控：故意让控制器绕过观测去读仿真状态，审计必须报出来
        obs, d = self.observation()
        qadr = np.r_[self.plant.arm_qpos["A"], self.plant.arm_qpos["B"]]
        cheats = {
            "读关节真值": lambda o: -2.0 * (d.qpos[qadr] - 0.1),
            "读整星角动量": lambda o: -2.0 * o.q[:3] + self.plant.angular_momentum(d),
            "读真实相对位姿": lambda o: o.q[:3] + peg_hole.relative_pose(self.plant, G, d)[1],
            "读腕部力真值": lambda o: o.q[:3] + self.plant.ft_wrench(d, "B")[0],
        }
        for name, cheat in cheats.items():
            self.assertTrue(obs_layer.reads_truth(cheat, obs, self.plant, d), name)


if __name__ == "__main__":
    unittest.main()
