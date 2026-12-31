"""动态闭环：销孔接触、观测层、安全层在同一个 MuJoCo 仿真里。

每个控制周期（观测层的取数周期）：
    观测 → 基线跟踪律（名义关节加速度 → 安全层 → 关节力矩、飞轮力矩）→ 保持到下一个周期
两个周期之间仿真按自己的步长走，销孔接触在每一步的每一级都重算。

基线跟踪律只做一件事：把安全层给出的关节加速度按模型算成关节力矩（不含接触力前馈）。
它不是论文的残差变阻抗控制器，只是让回路转得起来的最小实现。它的柔顺度算得出来：
静止时末端在某个方向上的刚度 = kp × 那个方向的末端等效质量（kp 取 25 /s² 时约 4–36 N/m）。

跟踪律只拿 Observation 和模型常数；模型量在它自己的 MjData 上算，那份数据由观测量填。
姿态：陀螺读数积分当姿态误差，比例加微分给出星体上要的力矩，交给安全层并进飞轮力矩里。

腕部力传感器的三种用法（TrackerConfig.contact_ft），都还是基线：
  "off"     不用。销被顶住时下发的关节加速度没有实现，而飞轮力矩是按它算的：星体慢转、飞轮被白白加载。
  "wheels"  关节力矩照旧（柔顺不变）；由传感器读数估出接触力，把飞轮力矩按“关节实际会有的加速度”算。
  "full"    关节力矩也把估出的接触力抵掉：关节照下发的加速度走，唯一的平衡点是跟踪误差为零（销一直压到参考线上）。
            取数那一刻是精确的，两次取数之间接触力还在变，等效于沿接触法向多了一个阻尼（量级：接触刚度 × 控制周期 ÷ 2），
            所以是慢慢压进去，不是一步到位；压的过程中下发的加速度仍没有完全实现，飞轮力矩也就仍不完全对。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from . import insertion_scan, momentum_map, obs_layer, peg_hole, safety_qp


@dataclass(frozen=True)
class TrackerConfig:
    gains: tuple = (25.0, 10.0)                 # 关节跟踪 kp（1/s²）、kd（1/s）
    attitude_gains: tuple = (0.75, 3.0)         # 姿态保持 N·m/rad、N·m·s/rad（整星惯量约 3 kg·m² 时约 0.5 rad/s、临界阻尼）
    observer_bandwidth: float | None = None     # rad/s。None：直接用观测层的差分速度；否则用带加速度前馈的 α–β 滤波
    contact_ft: str = "off"                     # 腕部力传感器的用法："off"、"wheels"、"full"（见本文件开头）


CONTACT_FT_MODES = ("off", "wheels", "full")


@dataclass
class Command:
    arm_torque: np.ndarray
    wheel_torque: np.ndarray
    qdd: np.ndarray
    qdd_des: np.ndarray
    active: set
    slack: dict
    feasible: bool


def joint_torques(plant, data, qdd, wheel_torque, bias=None, external=None) -> np.ndarray:
    """让两臂十二个关节得到加速度 qdd 的关节力矩。星体自由漂浮、飞轮电机力矩已给定。
    external 是已知的外力（广义力，nv 维，例如估出的接触力）；缺省不计外力。
    data 的位置量须已算出（质量阵已分解）；bias 缺省取 data.qfrc_bias。

    正动力学 q̈ = M⁻¹(τ − c + Q)。取臂的那几行：q̈_臂 = (M⁻¹)_臂臂 τ_臂 + [M⁻¹(τ_轮 − c + Q)]_臂，解 τ_臂。"""
    model = plant.model
    arm = np.r_[plant.arm_dof["A"], plant.arm_dof["B"]]
    wheel = plant.wheel_dof
    if model.nv != 6 + len(arm) + len(wheel):
        raise ValueError("模型里有既不是臂关节也不是飞轮的自由度（两指没锁？），本算法不适用")
    rhs = np.zeros((len(arm) + 1, model.nv))
    rhs[np.arange(len(arm)), arm] = 1.0
    rhs[-1] = -(data.qfrc_bias if bias is None else bias)
    rhs[-1, wheel] += wheel_torque
    if external is not None:
        rhs[-1] += external
    solved = np.zeros_like(rhs)
    mujoco.mj_solveM(model, data, solved, rhs)
    return np.linalg.solve(solved[:-1][:, arm].T, np.asarray(qdd, float) - solved[-1, arm])


class ContactEstimator:
    """由两只腕部力传感器的读数估计接触力（广义力，nv 维）。只用观测量、取数时正作用着的力矩和模型常数。

    传感器读的是远端（夹爪座、两指、持件）作用在它上面的力，里面有远端自己的惯性力。把远端的质量拿掉得到
    “臂侧模型”：臂侧模型在传感器读数这个外力下的动力学是精确的，由它解出取数那一刻的加速度，再用整机模型反算接触力
        v̇ = M_臂侧⁻¹ (S τ − c_臂侧 + Q_传感器)，Q_接触 = M v̇ + c − S τ。"""

    def __init__(self, plant):
        self.plant, self.model = plant, plant.model
        model = self.model
        self._arm = np.r_[plant.arm_dof["A"], plant.arm_dof["B"]]
        self.cut = copy.copy(model)
        for arm in "AB":
            root = plant.gripper_body[arm]
            for body in range(model.nbody):
                up = body
                while up not in (0, root):
                    up = model.body_parentid[up]
                if up == root:                                  # 传感器以远：夹爪座和它下面的所有体
                    self.cut.body_mass[body] = 0.0
                    self.cut.body_inertia[body] = 0.0
        self._data = mujoco.MjData(self.cut)
        mujoco.mj_setConst(self.cut, self._data)
        self._bias = np.zeros(model.nv)
        self._jp, self._jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def generalized_force(self, data, bias, wrench_a, wrench_b, arm_torque, wheel_torque) -> np.ndarray:
        """data：整机模型的 MjData，位置量、速度量已按观测填好并算过 mj_fwdPosition、mj_comVel；bias 是它的 mj_rne 结果。
        wrench_*：读数（站点坐标系，力 3 + 力矩 3）。arm_torque、wheel_torque：取读数时正作用着的力矩。"""
        model, cut, c, plant = self.model, self.cut, self._data, self.plant
        c.qpos[:] = data.qpos
        c.qvel[:] = data.qvel
        mujoco.mj_fwdPosition(cut, c)
        mujoco.mj_comVel(cut, c)
        mujoco.mj_rne(cut, c, 0, self._bias)
        applied = np.zeros(model.nv)
        applied[self._arm] = arm_torque
        applied[plant.wheel_dof] = wheel_torque
        sensed = np.zeros(model.nv)
        for arm, wrench in (("A", wrench_a), ("B", wrench_b)):
            site = plant.ft_site[arm]
            rot = data.site_xmat[site].reshape(3, 3)
            mujoco.mj_jac(model, data, self._jp, self._jr, data.site_xpos[site], plant.gripper_body[arm])
            sensed += self._jp.T @ (rot @ np.asarray(wrench[:3], float)) + self._jr.T @ (rot @ np.asarray(wrench[3:], float))
        acc = np.zeros((1, model.nv))
        mujoco.mj_solveM(cut, c, acc, np.ascontiguousarray((applied - self._bias + sensed)[None, :]))
        out = np.zeros(model.nv)
        mujoco.mj_mulM(model, data, out, acc[0])
        return out + bias - applied


class Tracker:
    def __init__(self, plant, geom: peg_hole.Geometry, reference, layer: safety_qp.SafetyLayer,
                 config: TrackerConfig | None = None, contact_stiffness: float | None = None, period: float | None = None):
        self.plant, self.model = plant, plant.model
        self.ref, self.layer = reference, layer
        self.cfg = config or TrackerConfig()
        if self.cfg.contact_ft not in CONTACT_FT_MODES:
            raise ValueError("contact_ft 只能是 %s，给的是 %r" % ("、".join(CONTACT_FT_MODES), self.cfg.contact_ft))
        self._ft = None if self.cfg.contact_ft == "off" else ContactEstimator(plant)
        self.period = float(reference.t[1] - reference.t[0]) if period is None else float(period)
        self._contact = peg_hole.PegHoleContact(plant, geom)             # 只取它的几何与体编号，不装回调
        self._stiffness = 2.0 * self._contact.law.stiffness if contact_stiffness is None else float(contact_stiffness)
        self._mm = momentum_map.MomentumMap(plant)
        self._est = plant.new_data("SERVICE_START")                       # 由观测量填的模型状态
        self._scratch = mujoco.MjData(self.model)
        self._qadr = np.r_[plant.arm_qpos["A"], plant.arm_qpos["B"]]
        self._vadr = np.r_[plant.arm_dof["A"], plant.arm_dof["B"]]
        self._limit = self.model.actuator_ctrlrange[np.r_[plant.arm_act["A"], plant.arm_act["B"]], 1].copy()
        self._bias = np.zeros(self.model.nv)
        self._alpha = self._beta = None
        if self.cfg.observer_bandwidth is not None:
            rho = np.exp(-self.cfg.observer_bandwidth * self.period)
            self._alpha, self._beta = 1.0 - rho * rho, (1.0 - rho) ** 2
        self.reset()

    # ------------------------------------------------------------------ 内部状态（只有这几样）
    def reset(self) -> None:
        self._k = 0
        self._q = self._qd = None
        self._acc = np.zeros(12)
        self._theta = np.zeros(3)
        self._torque = np.zeros(12)                         # 上个周期下发的关节力矩、飞轮力矩（估接触力时用）
        self._tau = np.zeros(len(self.plant.wheel_dof))

    def snapshot(self):
        return (self._k, None if self._q is None else self._q.copy(), None if self._qd is None else self._qd.copy(),
                self._acc.copy(), self._theta.copy(), self._torque.copy(), self._tau.copy())

    def restore(self, snap) -> None:
        self._k, q, qd, acc, theta, torque, tau = snap
        self._q = None if q is None else q.copy()
        self._qd = None if qd is None else qd.copy()
        self._acc, self._theta = acc.copy(), theta.copy()
        self._torque, self._tau = torque.copy(), tau.copy()

    # ------------------------------------------------------------------ 一个控制周期
    def step(self, obs: obs_layer.Observation) -> Command:
        cfg, model, period = self.cfg, self.model, self.period
        ref = self.ref
        k = min(self._k, len(ref.t) - 1)
        if self._q is None:
            q, qd = np.array(obs.q), np.zeros(12)
        elif self._alpha is None:
            q, qd = np.array(obs.q), np.array(obs.qd)
        else:                                               # 用上个周期下发的加速度预报，再用编码器读数修正
            q = self._q + self._qd * period + 0.5 * self._acc * period ** 2
            qd = self._qd + self._acc * period
            miss = obs.q - q
            q, qd = q + self._alpha * miss, qd + self._beta / period * miss
        if self._k:
            self._theta = self._theta + obs.base_rate * period
        attitude = -cfg.attitude_gains[0] * self._theta - cfg.attitude_gains[1] * obs.base_rate

        d = self._est
        d.qpos[self._qadr] = q
        d.qvel[:] = 0.0
        d.qvel[3:6] = obs.base_rate
        d.qvel[self._vadr] = qd
        d.qvel[self.plant.wheel_dof] = obs.wheel_speed
        mujoco.mj_fwdPosition(model, d)                     # 不用 mj_forward：它会调被动力回调（销孔接触挂在那里）
        mujoco.mj_comVel(model, d)
        mujoco.mj_rne(model, d, 0, self._bias)
        to_body = d.xmat[self.plant.root_body].reshape(3, 3).T
        jac, eta, v_max = insertion_scan._contact_task(self._contact, d, self._scratch, self._vadr, qd, self._stiffness)
        rows, bounds = safety_qp.contact_speed_rows(jac, qd, eta, v_max, self.layer.cfg.alpha_contact)
        kp, kd = cfg.gains
        want = ref.qdd[k] + kd * (ref.qd[k] - qd) + kp * (ref.q[k] - q)
        coupling, momentum_bias = self._mm.arm_block_body(d), to_body @ self._mm.bias(d)
        external, shift = None, 0.0
        if self._ft is not None:
            force = self._ft.generalized_force(d, self._bias, obs.wrench_a, obs.wrench_b, self._torque, self._tau)
            if cfg.contact_ft == "full":
                external = force                            # 关节力矩把它抵掉，关节照下发的加速度走
            else:                                           # 关节力矩照旧：接触让关节加速度偏离下发值 shift
                solved = np.zeros((1, model.nv))
                mujoco.mj_solveM(model, d, solved, np.ascontiguousarray(force[None, :]))
                shift = solved[0, self._vadr]
                momentum_bias = momentum_bias + coupling @ shift
        sol = self.layer.solve(safety_qp.Inputs(
            q=q, qd=qd, wheel_speed=np.array(obs.wheel_speed), H=coupling,
            bias=momentum_bias, qdd_des=want, attitude_torque=attitude, contact_G=rows, contact_h=bounds))
        torque = np.clip(joint_torques(self.plant, d, sol.qdd, sol.tau, self._bias, external), -self._limit, self._limit)
        self._q, self._qd, self._acc = q, qd, sol.qdd + shift
        self._torque, self._tau = torque, np.array(sol.tau, float)
        self._k += 1
        return Command(torque, sol.tau, sol.qdd, want, sol.active, sol.slack, sol.feasible)


# ---------------------------------------------------------------------------------------------- 记录
@dataclass
class Record:
    period: float
    pin_length: float
    wheel_inertia: float
    wheel_speed_max: float
    t: np.ndarray                   # N+1，各控制周期起点，最后一个是结束时刻
    q: np.ndarray                   # (N+1)×12，真值
    q_ref: np.ndarray
    rel_pos: np.ndarray             # (N+1)×3，销根在孔坐标系里的位置，真值
    tilt: np.ndarray                # N+1，销轴与孔轴的夹角，rad
    contact_force: np.ndarray       # (N+1)×3，销件受的接触合力，孔坐标系
    contact_point: np.ndarray       # (N+1)×3，按力的大小加权的接触点，孔坐标系；不接触时是 NaN
    features: list                  # N+1，各时刻在接触的部位
    ft_true: dict                   # {"A","B"} → (N+1)×6，腕部力传感器的理想读数
    ft_seen: dict                   # 观测层给控制器的读数
    wheel_speed: np.ndarray         # (N+1)×4
    base_angle: np.ndarray          # N+1，星体相对起始姿态转过的角度
    axial_peak: np.ndarray          # N，本周期内各仿真步上 |F_轴向| 的最大值
    radial_peak: np.ndarray
    arm_torque: np.ndarray          # N×12
    wheel_torque: np.ndarray        # N×4
    qdd: np.ndarray
    qdd_des: np.ndarray
    feasible: np.ndarray
    active: list
    momentum_t: np.ndarray
    momentum: np.ndarray            # 整星对系统质心的角动量，世界系
    normal_sum: np.ndarray          # N+1，各接触点法向力之和（两点顶住时合力很小而它很大）
    normal_sum_peak: np.ndarray     # N，本周期内各仿真步上法向力之和的最大值
    normal_single_peak: np.ndarray  # N，本周期内单个接触点法向力的最大值
    warnings: int = 0               # MuJoCo 的告警次数（发散时它会把状态重置；不为零的记录不能用）

    def summary(self) -> dict:
        n = len(self.axial_peak)
        tail = slice(-max(1, int(round(0.1 / self.period))), None)       # 最后 0.1 s
        touching = np.flatnonzero(np.maximum(self.axial_peak, self.radial_peak) > 0.0)
        inside = self.rel_pos[:, 1] + self.pin_length * np.cos(self.tilt) > 0.0
        names = sorted(set().union(*self.active)) if self.active else []
        lateral = np.hypot(self.rel_pos[:, 0], self.rel_pos[:, 2])
        return {
            "duration_s": float(self.t[-1]),
            "axial_max_N": float(self.axial_peak.max()),
            "radial_max_N": float(self.radial_peak.max()),
            "axial_end_N": float(np.mean(np.abs(self.contact_force[tail, 1]))),
            "radial_end_N": float(np.mean(np.hypot(self.contact_force[tail, 0], self.contact_force[tail, 2]))),
            "normal_sum_max_N": float(self.normal_sum_peak.max()),
            "normal_single_max_N": float(self.normal_single_peak.max()),
            "normal_sum_end_N": float(np.mean(self.normal_sum[tail])),
            "first_contact_s": float(self.t[touching[0]]) if len(touching) else None,
            "features": sorted(set().union(*self.features)),
            "tracking_error_max_rad": float(np.max(np.abs(self.q - self.q_ref))),
            "final_rel_pos_m": self.rel_pos[-1].tolist(),
            "lateral_max_inside_m": float(lateral[inside].max()) if inside.any() else 0.0,
            "tilt_max_inside_deg": float(np.degrees(self.tilt[inside].max())) if inside.any() else 0.0,
            "base_angle_max_rad": float(self.base_angle.max()),
            "momentum_drift_Nms": float(np.max(np.linalg.norm(self.momentum - self.momentum[0], axis=1))),
            "wheel_torque_peak_Nm": float(np.max(np.abs(self.wheel_torque))),
            "wheel_speed_peak_fraction": float(np.max(np.abs(self.wheel_speed)) / self.wheel_speed_max),
            "arm_torque_peak_Nm": float(np.max(np.abs(self.arm_torque))),
            "qp_deviation_max": float(np.max(np.abs(self.qdd - self.qdd_des))),
            "feasible_fraction": float(np.mean(self.feasible)),
            "active_fraction": {name: sum(name in a for a in self.active) / n for name in names},
            "mujoco_warnings": int(self.warnings),
        }


def warning_count(data) -> int:
    """这份数据上 MuJoCo 一共告警了多少次（各类之和）。"""
    return int(sum(data.warning[i].number for i in range(len(data.warning))))


def _angle(rot) -> float:
    sin = 0.5 * np.linalg.norm([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    return float(np.arctan2(sin, 0.5 * (np.trace(rot) - 1.0)))


def run(plant, geom: peg_hole.Geometry, reference, layer: safety_qp.SafetyLayer, spec: obs_layer.SensorSpec | None = None,
        seed: int = 0, config: TrackerConfig | None = None, law: peg_hole.Law | None = None, wheel_speed0=None,
        momentum_every: int = 50) -> Record:
    """从参考的第一个点起，把整条参考走完。参考的采样间隔须等于观测层的取数周期。"""
    model = plant.model
    spec = spec or obs_layer.SensorSpec()
    if abs(float(reference.t[1] - reference.t[0]) - spec.period) > 1e-12:
        raise ValueError("参考的采样间隔须等于控制周期 %g s" % spec.period)
    contact = peg_hole.PegHoleContact(plant, geom, law)
    observer = obs_layer.Observer(plant, geom, spec, seed)
    tracker = Tracker(plant, geom, reference, layer, config, 2.0 * contact.law.stiffness, spec.period)
    substeps = int(round(spec.period / model.opt.timestep))
    ticks = len(reference.t) - 1
    qadr = np.r_[plant.arm_qpos["A"], plant.arm_qpos["B"]]
    arm_act = np.r_[plant.arm_act["A"], plant.arm_act["B"]]
    d = plant.new_data("SERVICE_START")
    d.qpos[qadr] = reference.q[0]
    d.qvel[:] = 0.0
    if wheel_speed0 is not None:
        d.qvel[plant.wheel_dof] = wheel_speed0
    state = {k: [] for k in ("t", "q", "rel", "tilt", "force", "point", "features", "fa", "fb", "sa", "sb", "wheel", "angle",
                             "normal")}
    cmd = {k: [] for k in ("axial", "radial", "arm", "tau", "qdd", "want", "feasible", "active", "nsum", "nmax")}
    momentum_t, momentum = [], []

    def snap(obs, rot0):
        rot, pos = contact.relative_pose(d)
        now = contact.last
        weights = [np.linalg.norm(c.force) for c in now.points]
        state["t"].append(float(d.time))
        state["q"].append(d.qpos[qadr].copy())
        state["rel"].append(pos)
        state["tilt"].append(float(np.arctan2(np.hypot(rot[0, 1], rot[2, 1]), rot[1, 1])))
        state["force"].append(now.force.copy())
        state["normal"].append(float(now.normal_sum))
        state["point"].append(np.average([c.point for c in now.points], axis=0, weights=weights) if now.points
                              else np.full(3, np.nan))
        state["features"].append({c.feature for c in now.points})
        state["fa"].append(np.concatenate(plant.ft_wrench(d, "A")))
        state["fb"].append(np.concatenate(plant.ft_wrench(d, "B")))
        state["sa"].append(np.array(obs.wrench_a))
        state["sb"].append(np.array(obs.wrench_b))
        state["wheel"].append(d.qvel[plant.wheel_dof].copy())
        state["angle"].append(_angle(rot0.T @ d.xmat[plant.root_body].reshape(3, 3)))

    with peg_hole.active(contact):
        mujoco.mj_forward(model, d)
        rot0 = d.xmat[plant.root_body].reshape(3, 3).copy()
        obs = observer.reset(d)                             # 取数时会按当前状态重算一遍，接触力也在其中
        for k in range(ticks):
            snap(obs, rot0)
            if k % momentum_every == 0:
                momentum_t.append(float(d.time))
                momentum.append(plant.angular_momentum(d))
            out = tracker.step(obs)
            d.ctrl[arm_act] = out.arm_torque
            d.ctrl[plant.wheel_act] = out.wheel_torque
            axial = radial = nsum = nmax = 0.0
            for _ in range(substeps):
                mujoco.mj_step(model, d)
                force = contact.last.force
                axial, radial = max(axial, abs(force[1])), max(radial, float(np.hypot(force[0], force[2])))
                nsum, nmax = max(nsum, contact.last.normal_sum), max(nmax, contact.last.normal_max)
                seen = observer.step(d)
            obs = seen
            for key, value in (("axial", axial), ("radial", radial), ("arm", out.arm_torque), ("tau", out.wheel_torque),
                               ("qdd", out.qdd), ("want", out.qdd_des), ("feasible", out.feasible), ("active", out.active),
                               ("nsum", nsum), ("nmax", nmax)):
                cmd[key].append(value)
        snap(obs, rot0)
        momentum_t.append(float(d.time))
        momentum.append(plant.angular_momentum(d))
    return Record(
        period=spec.period, pin_length=geom.pin_length, wheel_inertia=layer.wheels.J_w, wheel_speed_max=layer.wheels.omega_max,
        t=np.array(state["t"]), q=np.array(state["q"]), q_ref=np.asarray(reference.q), rel_pos=np.array(state["rel"]),
        tilt=np.array(state["tilt"]), contact_force=np.array(state["force"]), contact_point=np.array(state["point"]),
        features=state["features"], ft_true={"A": np.array(state["fa"]), "B": np.array(state["fb"])},
        ft_seen={"A": np.array(state["sa"]), "B": np.array(state["sb"])}, wheel_speed=np.array(state["wheel"]),
        base_angle=np.array(state["angle"]), axial_peak=np.array(cmd["axial"]), radial_peak=np.array(cmd["radial"]),
        arm_torque=np.array(cmd["arm"]), wheel_torque=np.array(cmd["tau"]), qdd=np.array(cmd["qdd"]),
        qdd_des=np.array(cmd["want"]), feasible=np.array(cmd["feasible"]), active=cmd["active"],
        momentum_t=np.array(momentum_t), momentum=np.array(momentum),
        normal_sum=np.array(state["normal"]), normal_sum_peak=np.array(cmd["nsum"]), normal_single_peak=np.array(cmd["nmax"]),
        warnings=warning_count(d),
    )
