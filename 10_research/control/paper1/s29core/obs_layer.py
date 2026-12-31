"""观测层：把“控制器能知道的”和“仿真里的真值”分开。

控制器的接口只有 Observation：一份只读的数值拷贝，里面没有通向仿真状态的引用。
真值（关节真角度、真实相对位姿、接触力、整星动量……）只在评估与记录里直接从 MjData 取。

各路传感器的模型
  关节编码器    按分辨率取整；关节速度是相邻两次读数的差分。
  飞轮转速      按分辨率取整。
  腕部力传感器  延迟若干个周期，加常值偏置（每个种子抽一次）、白噪声，再按分辨率取整。
                读数是“远端作用在传感器上”的力与力矩，传感器坐标系、对传感器原点。
  陀螺          星体角速度（机体系）加常值偏置与白噪声。
  相对位姿      销坐标系在孔坐标系里的位姿：低帧率、迟到、带常值偏差（位置偏差与角度偏差的大小固定、方向随机）
                和白噪声；两帧之间保持上一帧。

默认数值都是占位（见 SensorSpec 的注释），不是任何器件数据单上的数。
"""
from __future__ import annotations

import collections
import dataclasses
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import peg_hole

# 论文一的三档初始误差：位置偏差（m）、角度偏差（°）
POSE_ERROR_LEVELS = ((0.1e-3, 0.25), (0.3e-3, 0.5), (0.5e-3, 1.0))


@dataclass(frozen=True)
class SensorSpec:
    period: float = 1.0e-3                         # 控制器取数周期，s
    encoder_resolution: float = 2 * np.pi / 2 ** 17    # rad，占位
    wheel_speed_resolution: float = 2 * np.pi / 60     # rad/s（1 rpm），占位
    ft_delay: float = 2.0e-3                       # s，须是周期的整数倍
    ft_force_bias: float = 0.05                    # N，1σ，每个种子抽一次，占位
    ft_torque_bias: float = 0.002                  # N·m
    ft_force_noise: float = 0.02                   # N，1σ，占位
    ft_torque_noise: float = 0.001                 # N·m
    ft_force_resolution: float = 1.0 / 16          # N，占位（商用小量程六维力传感器的量级，待核）
    ft_torque_resolution: float = 1.0 / 752        # N·m，占位
    gyro_bias: float = 1.0e-5                      # rad/s，1σ，占位
    gyro_noise: float = 1.0e-5                     # rad/s，1σ，占位
    pose_period: float = 0.1                       # s，须是周期的整数倍
    pose_delay: float = 0.05                       # s
    pose_position_bias: float = POSE_ERROR_LEVELS[0][0]            # m，大小固定、方向随机
    pose_angle_bias: float = np.radians(POSE_ERROR_LEVELS[0][1])   # rad
    pose_position_noise: float = 2.0e-5            # m，1σ，占位
    pose_angle_noise: float = 1.0e-4               # rad，1σ，占位

    @classmethod
    def ideal(cls) -> "SensorSpec":
        """没有量化、偏置、噪声、延迟；相对位姿每个周期一帧。只用来对照和测试。"""
        zero = {f.name: 0.0 for f in dataclasses.fields(cls) if f.name not in ("period", "pose_period")}
        return cls(period=1.0e-3, pose_period=1.0e-3, **zero)

    def with_pose_error(self, level: int) -> "SensorSpec":
        position, degrees = POSE_ERROR_LEVELS[level - 1]
        return dataclasses.replace(self, pose_position_bias=position, pose_angle_bias=np.radians(degrees))


@dataclass(frozen=True)
class Observation:
    t: float
    q: np.ndarray               # 12，A1…A6、B1…B6，rad
    qd: np.ndarray              # 12，rad/s
    wheel_speed: np.ndarray     # 4，rad/s
    wrench_a: np.ndarray        # 6，力(3) 力矩(3)
    wrench_b: np.ndarray
    base_rate: np.ndarray       # 3，rad/s，机体系
    pose_pos: np.ndarray        # 3，销根在孔坐标系里的位置，m
    pose_rot: np.ndarray        # 3×3，销坐标系在孔坐标系里的姿态
    pose_time: float            # 这一帧相对位姿是什么时候拍的


def _frozen(values) -> np.ndarray:
    out = np.array(values, dtype=float, copy=True)
    out.setflags(write=False)
    return out


def _quantise(values, resolution):
    return np.round(values / resolution) * resolution if resolution > 0.0 else values


def _whole(interval, base, name):
    count = int(round(interval / base))
    if abs(count * base - interval) > 1e-9 * base:
        raise ValueError("%s = %g s 不是 %g s 的整数倍" % (name, interval, base))
    return count


def _direction(rng) -> np.ndarray:
    v = rng.standard_normal(3)
    return v / np.linalg.norm(v)


class Observer:
    """每个仿真步之后调一次 step(data)；到了取数周期返回一份 Observation，否则返回 None。
    取数时会对 data 跑一遍 mj_forward（传感器量要用当前状态重算），不改状态量。"""

    def __init__(self, plant, geom: peg_hole.Geometry, spec: SensorSpec | None = None, seed: int = 0):
        self.plant, self.model, self.geom = plant, plant.model, geom
        self.spec = spec or SensorSpec()
        sp = self.spec
        self._every = _whole(sp.period, self.model.opt.timestep, "period")
        if self._every < 1:
            raise ValueError("取数周期比仿真步长还短")
        self._ft_lag = _whole(sp.ft_delay, sp.period, "ft_delay")
        self._pose_every = max(1, _whole(sp.pose_period, sp.period, "pose_period"))
        self._pose_lag = _whole(sp.pose_delay, sp.period, "pose_delay")
        self._qadr = np.r_[plant.arm_qpos["A"], plant.arm_qpos["B"]]
        self._rng = np.random.default_rng(seed)
        scale = np.r_[[sp.ft_force_bias] * 3, [sp.ft_torque_bias] * 3]
        self._ft_bias = {arm: self._rng.standard_normal(6) * scale for arm in "AB"}
        self._gyro_bias = self._rng.standard_normal(3) * sp.gyro_bias
        self._pose_shift = _direction(self._rng) * sp.pose_position_bias
        self._pose_turn = Rotation.from_rotvec(_direction(self._rng) * sp.pose_angle_bias).as_matrix()
        self._ft_noise = np.r_[[sp.ft_force_noise] * 3, [sp.ft_torque_noise] * 3]
        self._ft_res = np.r_[[sp.ft_force_resolution] * 3, [sp.ft_torque_resolution] * 3]
        self._calls = self._tick = 0
        self._q_last = None
        self._ft_queue: dict = {}
        self._pose_queue: collections.deque = collections.deque()
        self._pose_now = None
        self.latest: Observation | None = None

    def reset(self, data) -> Observation:
        self._calls = self._tick = 0
        self._q_last = None
        self._ft_queue = {arm: collections.deque() for arm in "AB"}
        self._pose_queue.clear()
        self._pose_now = None
        return self._sample(data)

    def step(self, data) -> Observation | None:
        self._calls += 1
        if self._calls % self._every:
            return None
        self._tick += 1
        return self._sample(data)

    # ------------------------------------------------------------------ 各路读数
    def _wrench(self, data, arm) -> np.ndarray:
        queue = self._ft_queue[arm]
        queue.append(np.concatenate(self.plant.ft_wrench(data, arm)))
        while len(queue) > self._ft_lag + 1:
            queue.popleft()
        raw = queue[0] + self._ft_bias[arm] + self._rng.standard_normal(6) * self._ft_noise
        return np.where(self._ft_res > 0.0, np.round(raw / np.where(self._ft_res > 0.0, self._ft_res, 1.0)) * self._ft_res, raw)

    def _pose(self, data):
        sp = self.spec
        if self._tick % self._pose_every == 0:
            rot, pos = peg_hole.relative_pose(self.plant, self.geom, data)
            jitter = Rotation.from_rotvec(self._rng.standard_normal(3) * sp.pose_angle_noise).as_matrix()
            seen = (pos + self._pose_shift + self._rng.standard_normal(3) * sp.pose_position_noise,
                    jitter @ self._pose_turn @ rot, float(data.time))
            self._pose_queue.append((self._tick + self._pose_lag, seen))
        if self._pose_now is None:                       # 起始时刻的那一帧直接可用，当作初始估计
            self._pose_now = self._pose_queue.popleft()[1]
        while self._pose_queue and self._pose_queue[0][0] <= self._tick:
            self._pose_now = self._pose_queue.popleft()[1]
        return self._pose_now

    def _sample(self, data) -> Observation:
        sp = self.spec
        mujoco.mj_forward(self.model, data)
        q = _quantise(data.qpos[self._qadr], sp.encoder_resolution)
        qd = np.zeros(12) if self._q_last is None else (q - self._q_last) / sp.period
        self._q_last = q
        pose_pos, pose_rot, pose_time = self._pose(data)
        self.latest = Observation(
            t=float(data.time),
            q=_frozen(q),
            qd=_frozen(qd),
            wheel_speed=_frozen(_quantise(data.qvel[self.plant.wheel_dof], sp.wheel_speed_resolution)),
            wrench_a=_frozen(self._wrench(data, "A")),
            wrench_b=_frozen(self._wrench(data, "B")),
            base_rate=_frozen(data.qvel[3:6] + self._gyro_bias + self._rng.standard_normal(3) * sp.gyro_noise),
            pose_pos=_frozen(pose_pos),
            pose_rot=_frozen(pose_rot),
            pose_time=pose_time,
        )
        return self.latest


def reads_truth(controller, obs: Observation, plant, data, seed: int = 0) -> bool:
    """扰动审计：同一份观测下，把仿真状态搅乱再问一次控制器，输出变了就说明它绕过观测读了真值。
    审计完把状态复原。只能查出“读了并且用了”的情形。"""
    model = plant.model
    rng = np.random.default_rng(seed)
    saved = (data.qpos.copy(), data.qvel.copy(), data.act.copy(), float(data.time))
    first = np.array(controller(obs), dtype=float, copy=True)
    try:
        data.qpos[7:] += 0.05 * rng.standard_normal(model.nq - 7)
        data.qvel[:] += 0.1 * rng.standard_normal(model.nv)
        mujoco.mj_forward(model, data)
        second = np.array(controller(obs), dtype=float, copy=True)
    finally:
        data.qpos[:], data.qvel[:], data.act[:], data.time = saved
        mujoco.mj_forward(model, data)
    return not np.array_equal(first, second)
