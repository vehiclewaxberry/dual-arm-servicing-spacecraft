"""S29-R 被控对象：读冻结的 B2_S29.xml，在内存里拼装，不写回冻结文件。

拼装的三样东西（各自可关）：
  转子     四只飞轮转子体（hinge + 不限幅电机）。转子从星体同一位置精确扣出，整星质量、质心、惯量不变。
           限矩、限速、降额不在这里做（见 wheels.py），MuJoCo 不替控制器夹。
  力传感器 每臂在 gripper_link 原点放一个站点，挂 force、torque 两个传感器，量的是 link6 与 gripper_link 之间的作用。
  持件     两件工件从星体（存放座位置）扣出，各自挂到所属臂的 gripper_link 上；零件坐标系取冻结模型里
           T2_PART_x_F03 站点的坐标系，它在对接位姿与机体系重合。
  锁两指   （默认关）去掉四个指关节和它们的执行器，指体按夹持开度固定在夹爪座上。夹持时两指压在工件上，
           本来就不动；不锁的话它们在动力学仿真里是没有摩擦的自由滑块。质量特性不变。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from . import frozen, massprops, params

ROOT_BODY = "CUBE_WORLD"
ARMS = ("A", "B")
DEG = np.pi / 180.0


@dataclass(frozen=True)
class BuildOptions:
    rotors: bool = True
    rotor_inertia: str = "nominal"       # nominal | lower | upper
    ft_sensors: bool = True
    held_parts: bool = True
    lock_fingers: bool = False
    visual_meshes: bool | None = None    # False：去掉只用于显示的网格（省内存，动力学不变）；None：资产目录里有网格文件就带，没有就不带
    timestep: float | None = None        # None：沿用冻结模型的 0.003 s


class S29Plant:
    def __init__(self, model: mujoco.MjModel, options: BuildOptions):
        self.model = model
        self.options = options
        self.root_body = model.body(ROOT_BODY).id
        self.total_mass = float(model.body_mass.sum())
        self.arm_qpos, self.arm_dof, self.arm_act = {}, {}, {}
        self.gripper_body, self.part_body = {}, {}
        self.ft_site, self._ft_adr = {}, {}
        for arm in ARMS:
            joints = [model.joint("arm_%s__joint%d" % (arm, i)) for i in range(1, 7)]
            self.arm_qpos[arm] = np.array([j.qposadr[0] for j in joints])
            self.arm_dof[arm] = np.array([j.dofadr[0] for j in joints])
            self.arm_act[arm] = np.array([model.actuator("arm_%s__joint%d__tau" % (arm, i)).id for i in range(1, 7)])
            self.gripper_body[arm] = model.body("arm_%s__gripper_link" % arm).id
            if options.held_parts:
                self.part_body[arm] = model.body("part_%s" % arm).id
            if options.ft_sensors:
                self.ft_site[arm] = model.site("arm_%s__FT" % arm).id
                self._ft_adr[arm] = (int(model.sensor("arm_%s__ft_force" % arm).adr[0]),
                                     int(model.sensor("arm_%s__ft_torque" % arm).adr[0]))
        self.wheel_names = params.WHEEL_NAMES if options.rotors else ()
        spins = [model.joint(w + "_spin") for w in self.wheel_names]
        self.wheel_qpos = np.array([j.qposadr[0] for j in spins], dtype=int)
        self.wheel_dof = np.array([j.dofadr[0] for j in spins], dtype=int)
        self.wheel_act = np.array([model.actuator(w + "_motor").id for w in self.wheel_names], dtype=int)
        self.wheel_axes_body = np.array([params.WHEEL_AXES_BODY[w] for w in self.wheel_names], float).T.reshape(3, -1)
        self.J_w = params.ROTOR_INERTIA_KGM2[options.rotor_inertia] if options.rotors else None
        self._scratch = mujoco.MjData(model)

    # ------------------------------------------------------------ 状态
    def new_data(self, key: str = "SERVICE_START") -> mujoco.MjData:
        data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, data, self.model.key(key).id)
        mujoco.mj_forward(self.model, data)
        return data

    def set_arms_deg(self, data, qa_deg, qb_deg) -> None:
        data.qpos[self.arm_qpos["A"]] = np.asarray(qa_deg, float) * DEG
        data.qpos[self.arm_qpos["B"]] = np.asarray(qb_deg, float) * DEG

    def _synced(self, data) -> mujoco.MjData:
        """在副本上按 data 的当前状态重算导出量，不动 data。"""
        mujoco.mj_copyData(self._scratch, self.model, data)
        mujoco.mj_forward(self.model, self._scratch)
        return self._scratch

    # ------------------------------------------------------------ 评测用的真值量（不给控制器）
    def composite(self, data):
        """整星 (质量, 质心, 对质心惯量)，世界系。"""
        return massprops.model_composite(self.model, self._synced(data))

    def angular_momentum(self, data) -> np.ndarray:
        """整星对系统质心的角动量，世界系。转子是真实刚体，它的自转计在内。"""
        s = self._synced(data)
        mujoco.mj_subtreeVel(self.model, s)
        return s.subtree_angmom[self.root_body].copy()

    def linear_momentum(self, data) -> np.ndarray:
        s = self._synced(data)
        mujoco.mj_subtreeVel(self.model, s)
        return self.total_mass * s.subtree_linvel[self.root_body]

    # ------------------------------------------------------------ 传感器原始读数
    def ft_wrench(self, data, arm: str):
        """腕部力传感器的理想读数：远端（夹爪座、两指、持件）作用在传感器上的力与力矩，
        站点坐标系，力矩对站点原点。data.sensordata 须已由 mj_forward 或 mj_step 算出。
        MuJoCo 的原始读数是父体作用在子体上的力（实测与牛顿平衡差一个负号），这里取反。"""
        af, at = self._ft_adr[arm]
        return -data.sensordata[af:af + 3], -data.sensordata[at:at + 3]


# ---------------------------------------------------------------- 拼装
def _frame_with_z(axis) -> np.ndarray:
    z = np.asarray(axis, float)
    z = z / np.linalg.norm(z)
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def _set_inertial(body, mass, com, inertia_com) -> None:
    diag, quat = massprops.principal(inertia_com)
    body.mass = float(mass)
    body.ipos = [float(v) for v in com]
    body.iquat = [float(v) for v in quat]
    body.inertia = [float(v) for v in diag]
    body.explicitinertial = True


def _add_rotors(spec, root, choice: str):
    """返回要从星体扣掉的 [(质量, 质心, 对质心惯量)]，机体系。"""
    jw = params.ROTOR_INERTIA_KGM2[choice]
    jt = params.ROTOR_TRANSVERSE_RATIO * jw
    removed = []
    for name in params.WHEEL_NAMES:
        axis = np.array(params.WHEEL_AXES_BODY[name])
        com = np.array(params.WHEEL_BASE_CENTER_M[name]) + params.ROTOR_COM_OFFSET_M * axis
        rot = _frame_with_z(axis)
        removed.append((params.ROTOR_MASS_KG, com, rot @ np.diag([jt, jt, jw]) @ rot.T))
        body = root.add_body(name=name + "_rotor", pos=com.tolist(), quat=massprops.quat_from_rot(rot).tolist())
        body.mass = params.ROTOR_MASS_KG
        body.ipos = [0.0, 0.0, 0.0]
        body.iquat = [1.0, 0.0, 0.0, 0.0]
        body.inertia = [jt, jt, jw]
        body.explicitinertial = True
        body.add_joint(name=name + "_spin", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0])
        motor = spec.add_actuator(name=name + "_motor", target=name + "_spin", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.set_to_motor()
        motor.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        motor.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    return removed


def _gripper_frames(model, poses):
    """冻结模型（星体在原点、无转动）在各姿态下两只 gripper_link 的位姿，以及两处零件站点的位姿。"""
    data = mujoco.MjData(model)
    out = {}
    for name in (frozen.POSE_SEAT, frozen.POSE_S00, frozen.POSE_ST16):
        mujoco.mj_resetDataKeyframe(model, data, model.key("SERVICE_START").id)
        for arm, q in zip(ARMS, poses[name]):
            adr = [model.joint("arm_%s__joint%d" % (arm, i)).qposadr[0] for i in range(1, 7)]
            data.qpos[adr] = np.asarray(q, float) * DEG
        mujoco.mj_kinematics(model, data)
        for arm in ARMS:
            bid = model.body("arm_%s__gripper_link" % arm).id
            sid = model.site("T2_PART_%s_F03" % arm).id
            t = np.eye(4)
            t[:3, :3] = data.xmat[bid].reshape(3, 3)
            t[:3, 3] = data.xpos[bid]
            out[name, arm] = (t, data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy())
    return out


def _frozen_model(visual_meshes: bool = True) -> mujoco.MjModel:
    """冻结模型单独编译一份，只用来查编号、取运动学量。visual_meshes=False 时不读网格文件（省几百兆内存）。"""
    path = str(frozen.verified("B2_S29.xml"))
    if visual_meshes:
        return mujoco.MjModel.from_xml_path(path)
    spec = mujoco.MjSpec.from_file(path)
    _drop_visual_meshes(spec)
    return spec.compile()


def _add_held_parts(spec, visual_meshes: bool = True):
    """把两件工件挂到各自的 gripper_link 上。返回要从星体扣掉的 [(质量, 质心, 对质心惯量)]。"""
    base = _frozen_model(visual_meshes)
    frames = _gripper_frames(base, frozen.load_poses())
    removed = []
    for arm in ARMS:
        part = params.PARTS[arm]
        mated = frozen.POSE_S00 if part["mated_pose"] == "S00" else frozen.POSE_ST16
        t_mated, site_pos, site_rot = frames[mated, arm]
        if np.max(np.abs(site_pos)) > 1e-6 or np.max(np.abs(site_rot - np.eye(3))) > 1e-6:
            raise RuntimeError("T2_PART_%s_F03 在 %s 姿态不与机体系重合，零件坐标系的前提不成立" % (arm, mated))
        move = t_mated @ np.linalg.inv(frames[frozen.POSE_SEAT, arm][0])      # 存放座 → 对接位，随夹爪刚体移动
        com_seat = np.array(part["com_seat_m"])
        inertia_seat = np.array(part["I_com_kgm2"])
        com_part = move[:3, :3] @ com_seat + move[:3, 3]                       # 对接位的机体系坐标 = 零件系坐标
        inertia_part = move[:3, :3] @ inertia_seat @ move[:3, :3].T
        site = spec.site("T2_PART_%s_F03" % arm)
        grip = spec.body("arm_%s__gripper_link" % arm)
        body = grip.add_body(name="part_%s" % arm, pos=list(site.pos), quat=list(site.quat))
        _set_inertial(body, part["mass_kg"], com_part, inertia_part)
        removed.append((part["mass_kg"], com_seat, inertia_seat))
    return removed


def _lock_fingers(spec, visual_meshes: bool = True) -> list:
    """去掉指关节与执行器，指体按夹持开度固定。返回被去掉的 qpos 下标（冻结模型里的编号）。"""
    base = _frozen_model(visual_meshes)
    dropped = []
    for arm in ARMS:
        for i in (1, 2):
            name = "arm_%s__gripper_joint%d" % (arm, i)
            joint = spec.joint(name)
            if joint.type != mujoco.mjtJoint.mjJNT_SLIDE:
                raise RuntimeError("%s 不是滑动关节，锁指的做法不适用" % name)
            body = joint.parent
            shift = massprops.rot_from_quat(body.quat) @ np.array(joint.axis, float) * params.FINGER_GRASP_M[arm]
            body.pos = (np.array(body.pos, float) + shift).tolist()
            dropped.append(int(base.joint(name).qposadr[0]))
            spec.delete(spec.actuator(name + "__tau"))
            spec.delete(joint)
    return dropped


def _subtract_from_root(root, removed) -> None:
    rot = massprops.rot_from_quat(root.iquat)
    parts = [(float(root.mass), np.array(root.ipos), rot @ np.diag(np.array(root.inertia)) @ rot.T)]
    parts += [(-m, c, -np.asarray(i, float)) for m, c, i in removed]      # 扣除：质量与自身惯量都取负
    _set_inertial(root, *massprops.combine(parts))


def _add_ft_sensors(spec) -> None:
    for arm in ARMS:
        site = "arm_%s__FT" % arm
        spec.body("arm_%s__gripper_link" % arm).add_site(name=site, pos=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
        spec.add_sensor(name="arm_%s__ft_force" % arm, type=mujoco.mjtSensor.mjSENS_FORCE,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site)
        spec.add_sensor(name="arm_%s__ft_torque" % arm, type=mujoco.mjtSensor.mjSENS_TORQUE,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site)


def _drop_visual_meshes(spec) -> None:
    """冻结模型的几何体全是不参与碰撞的显示网格。去掉它们和网格数据；遇到会参与碰撞的就报错，不悄悄删。"""
    for geom in list(spec.geoms):
        if geom.contype or geom.conaffinity:
            raise ValueError("几何体 %s 参与碰撞，不能当显示件去掉" % geom.name)
        spec.delete(geom)
    for mesh in list(spec.meshes):
        spec.delete(mesh)


def build(options: BuildOptions = BuildOptions()) -> S29Plant:
    if options.visual_meshes is None:                # 返回的 plant.options 里记的是实际建的那一种
        options = replace(options, visual_meshes=frozen.meshes_available())
    spec = mujoco.MjSpec.from_file(str(frozen.verified("B2_S29.xml")))
    if options.timestep is not None:
        spec.option.timestep = float(options.timestep)
    root = spec.body(ROOT_BODY)
    removed = []
    extra_qpos = 0
    if options.held_parts:
        removed += _add_held_parts(spec, options.visual_meshes)
    if options.rotors:
        removed += _add_rotors(spec, root, options.rotor_inertia)
        extra_qpos += len(params.WHEEL_NAMES)
    if removed:
        _subtract_from_root(root, removed)
    if options.ft_sensors:
        _add_ft_sensors(spec)
    if options.lock_fingers:
        dropped = set(_lock_fingers(spec, options.visual_meshes))
        for key in spec.keys:
            key.qpos = [v for i, v in enumerate(key.qpos) if i not in dropped]
    if extra_qpos:
        for key in spec.keys:
            key.qpos = list(key.qpos) + [0.0] * extra_qpos
    if not options.visual_meshes:
        _drop_visual_meshes(spec)
    return S29Plant(spec.compile(), options)
