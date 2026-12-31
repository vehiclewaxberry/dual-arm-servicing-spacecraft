"""名义插装参考与安全层在它上面的运动学滚动。

参考   A 臂停在 S00；B 臂把孔件沿孔轴直线送到销上（销根到孔口中心），五次曲线，两端静止。
滚动   每个控制周期：按当前状态组一次安全层的二次规划，关节加速度照解出来的走（理想跟踪），
       飞轮动量按解出来的电机力矩积分（不计摩擦），星体姿态当作被保持住。
       只回答“四组约束在这条参考上能不能同时满足、哪一组先顶上”。接触力、传感器、关节力矩都不在里面。
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from . import frozen, momentum_map, params, peg_hole, safety_qp


@dataclass
class Reference:
    t: np.ndarray
    q: np.ndarray           # N×12，A1…A6、B1…B6，rad
    qd: np.ndarray
    qdd: np.ndarray
    rel_pos: np.ndarray     # N×3，销根在孔坐标系里的位置


def _turn(vec) -> np.ndarray:
    """轴角向量对应的转动矩阵。"""
    vec = np.asarray(vec, float)
    angle = float(np.linalg.norm(vec))
    if angle == 0.0:
        return np.eye(3)
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, vec / angle, angle)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def straight_insertion(plant, geom: peg_hole.Geometry, duration: float, dt: float, start: float | None = None,
                       stop: float = 0.0, lateral=(0.0, 0.0), hold: float = 0.0, tilt=(0.0, 0.0)) -> Reference:
    """start、stop：销根在孔坐标系里沿孔轴的起、止位置（m）。0 是销肩贴上孔口端面，负值在外，正值是压过头。
    start 缺省取 S00 的位置（−40 mm）。lateral：整条线相对 S00 那条线的横向偏移 (x, z)，指销根。hold：到位后停住多久。
    tilt：销相对孔在 S00 的姿态上再转一个小角，轴角向量在孔坐标系 x、z 上的分量（rad），整条线都带着。"""
    contact = peg_hole.PegHoleContact(plant, geom)
    d = plant.new_data("SERVICE_START")
    plant.set_arms_deg(d, *frozen.load_poses()[frozen.POSE_S00])
    mujoco.mj_forward(plant.model, d)
    rot0, pos0 = contact.relative_pose(d)
    rot0 = _turn([tilt[0], 0.0, tilt[1]]) @ rot0
    first = np.array([pos0[0] + lateral[0], pos0[1] if start is None else start, pos0[2] + lateral[1]])
    last = np.array([first[0], stop, first[2]])
    moved = start is not None or any(bool(v) for v in (*lateral, *tilt))
    steps, rest = int(round(duration / dt)), int(round(hold / dt))
    t = np.arange(steps + rest + 1) * dt
    x = np.minimum(t / duration, 1.0)
    s = 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5
    qadr = np.r_[plant.arm_qpos["A"], plant.arm_qpos["B"]]
    q, rel = np.zeros((len(t), 12)), np.zeros((len(t), 3))
    for k in range(steps + 1):
        if k or moved:
            contact.place(d, rot0, first + s[k] * (last - first))
        q[k], rel[k] = d.qpos[qadr], contact.relative_pose(d)[1]
    q[steps:], rel[steps:] = q[steps], rel[steps]
    qd = np.gradient(q, t, axis=0)
    qd[0] = 0.0
    qd[steps:] = 0.0
    qdd = np.gradient(qd, t, axis=0)
    return Reference(t, q, qd, qdd, rel)


@dataclass
class Rollout:
    reference: Reference
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    qdd_des: np.ndarray
    tau: np.ndarray                 # 各周期的飞轮电机力矩
    wheel_momentum: np.ndarray      # 各周期起点的轮动量
    arm_momentum: np.ndarray        # H q̇，机体系
    feasible: np.ndarray
    active: list
    slack: dict
    rel_pos: np.ndarray             # 各周期起点销根在孔坐标系里的位置
    final_rel_pos: np.ndarray
    wheel_speed_max: float
    wheel_inertia: float
    q_min: np.ndarray
    q_max: np.ndarray

    def summary(self) -> dict:
        names = sorted(set().union(*self.active)) if self.active else []
        n = len(self.active)
        return {
            "feasible_fraction": float(np.mean(self.feasible)),
            "active_fraction": {name: sum(name in a for a in self.active) / n for name in names},
            "tracking_error_max_rad": float(np.max(np.abs(self.q - self.reference.q))),
            "qp_deviation_max": float(np.max(np.abs(self.qdd - self.qdd_des))),
            "final_rel_pos_error_m": float(np.linalg.norm(self.final_rel_pos - self.reference.rel_pos[-1])),
            "lateral_deviation_max_m": float(np.max(np.linalg.norm(
                (self.rel_pos - self.reference.rel_pos[:-1])[:, [0, 2]], axis=1))),      # 垂直孔轴的偏离
            "arm_momentum_peak_Nms": float(np.max(np.linalg.norm(self.arm_momentum, axis=1))),   # |H q̇|，三轴合成
            "wheel_momentum_peak_Nms": float(np.max(np.abs(self.wheel_momentum))),                # 单只轮
            "wheel_torque_peak_Nm": float(np.max(np.abs(self.tau))),
            "wheel_speed_peak_fraction": float(np.max(np.abs(self.wheel_momentum)) / self.wheel_inertia / self.wheel_speed_max),
            "joint_margin_min_rad": float(np.min(np.minimum(self.q - self.q_min, self.q_max - self.q))),
            "slack_max": {name: float(np.max(v)) for name, v in self.slack.items()},
        }


def _contact_task(contact, data, scratch, arm_cols, qd_arm, stiffness):
    """销相对孔在孔口处的速度雅可比（孔坐标系，只留臂的列）、J̇q̇，以及各向的接触前限速。"""
    model = contact.model

    def jac_at(d):
        rb = d.xmat[contact.body_b].reshape(3, 3)
        mouth = d.xpos[contact.body_b] + rb @ contact.datum_b
        ja, jb = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, d, ja, None, mouth, contact.body_a)
        mujoco.mj_jac(model, d, jb, None, mouth, contact.body_b)
        return rb.T @ (ja - jb)

    jac = np.ascontiguousarray(jac_at(data))
    solved = np.zeros_like(jac)
    mujoco.mj_solveM(model, data, solved, jac)
    mass = 1.0 / np.einsum("ij,ij->i", jac, solved)
    limits = (params.CONTACT_FORCE_LIMIT_RADIAL_N, params.CONTACT_FORCE_LIMIT_AXIAL_N, params.CONTACT_FORCE_LIMIT_RADIAL_N)
    v_max = np.array([safety_qp.approach_speed_limit(f, stiffness, m) for f, m in zip(limits, mass)])
    eps, shifted = 1e-4, []
    for sign in (1.0, -1.0):
        scratch.qpos[:] = data.qpos
        mujoco.mj_integratePos(model, scratch.qpos, data.qvel, sign * eps)
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        shifted.append(jac_at(scratch))
    eta = ((shifted[0] - shifted[1]) / (2 * eps))[:, arm_cols] @ qd_arm
    return jac[:, arm_cols], eta, v_max


def rollout(plant, layer: safety_qp.SafetyLayer, geom: peg_hole.Geometry, reference: Reference,
            wheel_speed0=None, law: peg_hole.Law | None = None, gains=(25.0, 10.0)) -> Rollout:
    model = plant.model
    contact = peg_hole.PegHoleContact(plant, geom, law)
    mm = momentum_map.MomentumMap(plant)
    d, scratch = plant.new_data("SERVICE_START"), mujoco.MjData(model)
    qadr = np.r_[plant.arm_qpos["A"], plant.arm_qpos["B"]]
    vadr = np.r_[plant.arm_dof["A"], plant.arm_dof["B"]]
    ref, kp, kd = reference, gains[0], gains[1]
    steps = len(ref.t) - 1
    dt = float(ref.t[1] - ref.t[0])
    wheels = layer.wheels
    q, qd = ref.q[0].copy(), ref.qd[0].copy()
    omega = np.zeros(4) if wheel_speed0 is None else np.asarray(wheel_speed0, float).copy()
    rec = {k: [] for k in ("q", "qd", "qdd", "qdd_des", "tau", "h", "arm", "feasible", "active", "rel")}
    slack = {name: [] for name in safety_qp.BLOCKS}

    def set_state():
        d.qpos[qadr] = q
        d.qvel[:] = 0.0
        d.qvel[vadr] = qd
        d.qvel[plant.wheel_dof] = omega
        mujoco.mj_forward(model, d)

    for k in range(steps):
        set_state()
        to_body = d.xmat[plant.root_body].reshape(3, 3).T
        H = mm.arm_block_body(d)
        jac, eta, v_max = _contact_task(contact, d, scratch, vadr, qd, 2.0 * contact.law.stiffness)
        g, h = safety_qp.contact_speed_rows(jac, qd, eta, v_max, layer.cfg.alpha_contact)
        want = ref.qdd[k] + kd * (ref.qd[k] - qd) + kp * (ref.q[k] - q)
        sol = layer.solve(safety_qp.Inputs(q=q, qd=qd, wheel_speed=omega, H=H, bias=to_body @ mm.bias(d),
                                           qdd_des=want, contact_G=g, contact_h=h))
        for key, value in (("q", q.copy()), ("qd", qd.copy()), ("qdd", sol.qdd), ("qdd_des", want), ("tau", sol.tau),
                           ("h", wheels.momentum(omega)), ("arm", H @ qd), ("feasible", sol.feasible), ("active", sol.active),
                           ("rel", contact.relative_pose(d)[1])):
            rec[key].append(value)
        for name in slack:
            slack[name].append(sol.slack[name])
        q = q + qd * dt + 0.5 * sol.qdd * dt * dt
        qd = qd + sol.qdd * dt
        omega = omega + sol.tau / wheels.J_w * dt
    set_state()
    out = Rollout(
        reference=Reference(ref.t[:-1], ref.q[:-1], ref.qd[:-1], ref.qdd[:-1], ref.rel_pos),
        q=np.array(rec["q"]), qd=np.array(rec["qd"]), qdd=np.array(rec["qdd"]), qdd_des=np.array(rec["qdd_des"]),
        tau=np.array(rec["tau"]), wheel_momentum=np.array(rec["h"] + [wheels.momentum(omega)]),
        arm_momentum=np.array(rec["arm"] + [mm.arm_block_body(d) @ qd]),
        feasible=np.array(rec["feasible"]), active=rec["active"], slack={k: np.array(v) for k, v in slack.items()},
        rel_pos=np.array(rec["rel"]), final_rel_pos=contact.relative_pose(d)[1], wheel_speed_max=wheels.omega_max, wheel_inertia=wheels.J_w,
        q_min=layer.q_min, q_max=layer.q_max,
    )
    return out
