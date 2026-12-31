"""s29_model 回归：在冻结 B2_S29.xml 之上内存拼装转子、腕部力传感器、持件，不改冻结文件。

验收口径（第一周清单第 2 项）：总质量 68.41369504 kg；惯量对 REFERENCE_29.json；自由漂浮角动量守恒。
"""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mujoco
import numpy as np

from s29core import frozen, params, s29_model

M_FROZEN = 68.41369504356356          # B2_S29_props.json#mass_kg
DEG = np.pi / 180.0
# 关节力矩激励的幅值（N·m，J1…J6）。取到作业速度量级（约 0.3 rad/s 以内），不把关节推到限位：
# 限位约束一激活，RK4 在 3 ms 步长下的动量漂移会到 1e-5 量级（2026-12-30 实测），那是另一条判据。
FREE_MOTION_TORQUE = np.array([0.01, 0.01, 0.01, 0.001, 0.0005, 0.0002])


def composite_by_hand(model, data):
    """逐体求和的整星质量、质心、对质心惯量（与生产代码各写各的）。"""
    m = model.body_mass.copy()
    com = (m[:, None] * data.xipos).sum(0) / m.sum()
    inertia = np.zeros((3, 3))
    for j in range(1, model.nbody):
        a = data.ximat[j].reshape(3, 3)
        r = data.xipos[j] - com
        inertia += a @ np.diag(model.body_inertia[j]) @ a.T + m[j] * (np.eye(3) * (r @ r) - np.outer(r, r))
    return float(m.sum()), com, inertia


def shifted(mass, com, inertia_com, about):
    """刚体对任意点的惯量（平行轴）。"""
    r = np.asarray(com) - np.asarray(about)
    return np.asarray(inertia_com) + mass * (np.eye(3) * (r @ r) - np.outer(r, r))


def body_frame(model, data, name):
    i = model.body(name).id
    t = np.eye(4)
    t[:3, :3] = data.xmat[i].reshape(3, 3)
    t[:3, 3] = data.xpos[i]
    return t


def build(**kw):
    base = dict(rotors=False, ft_sensors=False, held_parts=False)
    base.update(kw)
    return s29_model.build(s29_model.BuildOptions(**base))


class Baseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = build()

    def test_dimensions_equal_frozen_model(self):
        m = self.plant.model
        self.assertEqual((m.nq, m.nv, m.nbody, m.nu, m.nsensor), (23, 22, 22, 16, 0))

    def test_total_mass_equals_frozen_ledger(self):
        self.assertAlmostEqual(float(self.plant.model.body_mass.sum()), M_FROZEN, delta=1e-9)

    def test_reference29_within_project_tolerance(self):
        ref = json.loads(frozen.verified("REFERENCE_29.json").read_text(encoding="utf8"))
        for key, phase in (("PARK_O01", "O01"), ("SERVICE_START", "SVC00")):
            d = self.plant.new_data(key)
            mass, com, inertia = self.plant.composite(d)
            r = ref[phase]["PREDICTED"]
            self.assertLessEqual(abs(mass / r["m_kg"] - 1.0), 1e-3, key)
            self.assertLessEqual(np.linalg.norm(com * 1e3 - np.array(r["com_mm"])), 2.0, key)
            p = np.sort(np.linalg.eigvalsh(inertia)) / np.sort(r["principal_kgm2"])
            self.assertLessEqual(np.max(np.abs(p - 1.0)), 2e-2, key)

    def test_composite_matches_independent_body_sum(self):
        d = self.plant.new_data("SERVICE_START")
        mass, com, inertia = self.plant.composite(d)
        m2, c2, i2 = composite_by_hand(self.plant.model, d)
        self.assertAlmostEqual(mass, m2, delta=1e-12)
        self.assertLess(np.max(np.abs(com - c2)), 1e-12)
        self.assertLess(np.max(np.abs(inertia - i2)), 1e-10)

    def test_build_leaves_frozen_xml_untouched(self):
        p = frozen.ASSET_DIR / "B2_S29.xml"
        before = (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        s29_model.build()
        after = (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        self.assertEqual(before, after)


class Rotors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = build()
        cls.plant = build(rotors=True)

    def test_adds_four_rotor_dofs_and_motors(self):
        m = self.plant.model
        self.assertEqual((m.nq, m.nv, m.nbody, m.nu), (27, 26, 26, 20))
        self.assertEqual(len(self.plant.wheel_dof), 4)

    def test_composite_mass_properties_unchanged(self):
        for key in ("PARK_O01", "SERVICE_START"):
            m0, c0, i0 = self.base.composite(self.base.new_data(key))
            m1, c1, i1 = self.plant.composite(self.plant.new_data(key))
            self.assertAlmostEqual(m1, m0, delta=1e-9, msg=key)
            self.assertLess(np.max(np.abs(c1 - c0)), 1e-9, key)
            self.assertLess(np.max(np.abs(i1 - i0)), 1e-9, key)

    def test_spin_axes_match_parameter_table(self):
        d = self.plant.new_data("SERVICE_START")
        for k, name in enumerate(params.WHEEL_NAMES):
            jid = self.plant.model.joint(name + "_spin").id
            want = np.array(params.WHEEL_AXES_BODY[name])
            self.assertLess(np.max(np.abs(d.xaxis[jid] - want)), 1e-12, name)
            self.assertLess(np.max(np.abs(self.plant.wheel_axes_body[:, k] - want)), 1e-15, name)

    def test_axial_momentum_equals_motor_impulse(self):
        # 转子绝对轴向角动量的变化只来自电机力矩：J_w (Ω_rel + a·ω_base) = τ T
        tau, steps = 0.008, 200
        for k, name in enumerate(params.WHEEL_NAMES):
            d = self.plant.new_data("SERVICE_START")
            d.ctrl[self.plant.wheel_act[k]] = tau
            for _ in range(steps):
                mujoco.mj_step(self.plant.model, d)
            a = self.plant.wheel_axes_body[:, k]
            axial = self.plant.J_w * (d.qvel[self.plant.wheel_dof[k]] + a @ d.qvel[3:6])
            self.assertAlmostEqual(axial, tau * steps * self.plant.model.opt.timestep, delta=1e-8, msg=name)

    def test_angular_momentum_matches_independent_body_sum(self):
        m = self.plant.model
        d = self.plant.new_data("SERVICE_START")
        rng = np.random.default_rng(7)
        d.qvel[:] = 0.05 * rng.standard_normal(m.nv)
        d.qvel[self.plant.wheel_dof] = [120.0, -80.0, 40.0, 200.0]
        mujoco.mj_forward(m, d)
        mass, com, _ = composite_by_hand(m, d)
        vel = np.zeros(6)
        lin, ang = np.zeros(3), np.zeros(3)
        rows = []
        for j in range(1, m.nbody):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, j, vel, 0)
            rows.append((m.body_mass[j], d.xipos[j].copy(), vel[:3].copy(), vel[3:].copy(), d.ximat[j].reshape(3, 3).copy(), m.body_inertia[j].copy()))
            lin += m.body_mass[j] * vel[3:]
        vcom = lin / mass
        for mj_, c, w, v, a, diag in rows:
            ang += a @ np.diag(diag) @ a.T @ w + mj_ * np.cross(c - com, v - vcom)
        self.assertLess(np.max(np.abs(self.plant.angular_momentum(d) - ang)), 1e-10)
        self.assertLess(np.max(np.abs(self.plant.linear_momentum(d) - lin)), 1e-10)

    def test_free_floating_momentum_conserved_with_wheels_and_arms(self):
        m = self.plant.model
        d = self.plant.new_data("SERVICE_START")
        d.qvel[3:6] = [0.002, -0.001, 0.0015]
        d.qvel[self.plant.arm_dof["A"]] = [0.02, -0.03, 0.01, 0.02, -0.01, 0.03]
        d.qvel[self.plant.arm_dof["B"]] = [-0.02, 0.01, 0.02, -0.03, 0.02, -0.01]
        l0 = self.plant.angular_momentum(d)
        p0 = self.plant.linear_momentum(d)
        self.assertGreater(np.linalg.norm(l0), 1e-3)
        worst_l = worst_p = 0.0
        active = 0
        for k in range(400):
            t = k * m.opt.timestep
            d.ctrl[:] = 0.0
            d.ctrl[self.plant.arm_act["A"]] = FREE_MOTION_TORQUE * np.sin(2.0 * t + np.arange(6))
            d.ctrl[self.plant.arm_act["B"]] = FREE_MOTION_TORQUE * np.cos(3.0 * t + np.arange(6))
            d.ctrl[self.plant.wheel_act] = 0.008 * np.array([1.0, -1.0, 1.0, -1.0]) * np.sign(np.sin(5.0 * t) + 0.5)
            mujoco.mj_step(m, d)
            active = max(active, d.nefc)
            worst_l = max(worst_l, np.max(np.abs(self.plant.angular_momentum(d) - l0)))
            worst_p = max(worst_p, np.max(np.abs(self.plant.linear_momentum(d) - p0)))
        self.assertEqual(active, 0, "激励把关节推到了限位，守恒判据只对无约束段成立")
        self.assertGreater(np.max(np.abs(d.qvel[self.plant.wheel_dof])), 10.0)
        self.assertLess(worst_l, 1e-12)
        self.assertLess(worst_p, 1e-12)

    def test_lower_inertia_choice_sets_rotor_inertia(self):
        low = build(rotors=True, rotor_inertia="lower")
        self.assertEqual(low.J_w, 7.84e-5)
        self.assertEqual(self.plant.J_w, 9.55e-5)
        bid = low.model.body("RW1_rotor").id
        self.assertAlmostEqual(float(low.model.body_inertia[bid].max()), 7.84e-5, delta=1e-15)


class ForceTorque(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = build(ft_sensors=True)

    def test_adds_force_and_torque_sensor_per_arm(self):
        self.assertEqual(self.plant.model.nsensor, 4)
        self.assertEqual(self.plant.model.nsensordata, 12)

    def test_reports_tool_on_sensor_wrench_from_newton_balance(self):
        # 静止起步，在夹爪座质心加外力 F：传感器读数（远端作用在传感器上的力与力矩，站点坐标系、对站点原点）
        # 应等于 F 减去远端各体的惯性项。
        m = self.plant.model
        for arm, f_ext in (("A", [3.0, -2.0, 1.5]), ("B", [-1.0, 4.0, 2.5])):
            d = self.plant.new_data("SERVICE_START")
            gid = self.plant.gripper_body[arm]
            d.xfrc_applied[gid, :3] = f_ext
            mujoco.mj_forward(m, d)
            mujoco.mj_rnePostConstraint(m, d)
            sid = self.plant.ft_site[arm]
            s_pos = d.site_xpos[sid].copy()
            r_site = d.site_xmat[sid].reshape(3, 3)
            distal = [j for j in range(m.nbody) if j == gid or m.body_parentid[j] == gid]
            self.assertEqual(len(distal), 3)
            force = np.array(f_ext, float)
            torque = np.cross(d.xipos[gid] - s_pos, f_ext)
            acc = np.zeros(6)
            for j in distal:
                mujoco.mj_objectAcceleration(m, d, mujoco.mjtObj.mjOBJ_BODY, j, acc, 0)
                a = d.ximat[j].reshape(3, 3)
                force -= m.body_mass[j] * acc[3:]
                torque -= a @ np.diag(m.body_inertia[j]) @ a.T @ acc[:3] + np.cross(d.xipos[j] - s_pos, m.body_mass[j] * acc[3:])
            f_read, t_read = self.plant.ft_wrench(d, arm)
            self.assertGreater(np.linalg.norm(f_read), 0.5, arm)
            self.assertLess(np.max(np.abs(r_site @ f_read - force)), 1e-9, arm)
            self.assertLess(np.max(np.abs(r_site @ t_read - torque)), 1e-9, arm)


class HeldParts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = build()
        cls.plant = build(held_parts=True)
        cls.poses = frozen.load_poses()

    def test_total_mass_unchanged(self):
        self.assertAlmostEqual(float(self.plant.model.body_mass.sum()), M_FROZEN, delta=1e-9)

    def test_bus_loses_exactly_the_part_masses(self):
        b0 = float(self.base.model.body("CUBE_WORLD").mass[0])
        b1 = float(self.plant.model.body("CUBE_WORLD").mass[0])
        moved = sum(params.PARTS[k]["mass_kg"] for k in "AB")
        self.assertAlmostEqual(b0 - b1, moved, delta=1e-12)
        for arm in "AB":
            self.assertAlmostEqual(float(self.plant.model.body_mass[self.plant.part_body[arm]]), params.PARTS[arm]["mass_kg"], delta=1e-15)

    def test_part_com_sits_at_station_position(self):
        # 存放座到作业位是纯平移：A 件 (+40, −20, −90) mm 到 S00；B 件 (+40, −36, −90) mm 到 ST16。
        want = {"A": (frozen.POSE_S00, [0.6159323189382044, 0.15874197479609413, 0.4516317743992362]),
                "B": (frozen.POSE_ST16, [0.6159024692970672, 0.2418193814129038, 0.4516553311658641])}
        for arm, (pose, com) in want.items():
            d = self.plant.new_data("SERVICE_START")
            self.plant.set_arms_deg(d, *self.poses[pose])
            mujoco.mj_forward(self.plant.model, d)
            got = d.xipos[self.plant.part_body[arm]]
            self.assertLess(np.linalg.norm(got - np.array(com)), 1e-5, arm)

    def test_composite_equals_baseline_with_parts_moved_seat_to_hand(self):
        pose = self.poses[frozen.POSE_S00]
        d0 = self.base.new_data("SERVICE_START")
        self.base.set_arms_deg(d0, *pose)
        mujoco.mj_forward(self.base.model, d0)
        m0, c0, i0 = composite_by_hand(self.base.model, d0)
        origin = np.zeros(3)
        total_i = shifted(m0, c0, i0, origin)
        moment = m0 * c0
        seat = {}
        for arm in "AB":
            ds = self.base.new_data("SERVICE_START")
            self.base.set_arms_deg(ds, *self.poses[frozen.POSE_SEAT])
            mujoco.mj_forward(self.base.model, ds)
            seat[arm] = body_frame(self.base.model, ds, "arm_%s__gripper_link" % arm)
        for arm in "AB":
            p = params.PARTS[arm]
            mk, cs, isd = p["mass_kg"], np.array(p["com_seat_m"]), np.array(p["I_com_kgm2"])
            x = body_frame(self.base.model, d0, "arm_%s__gripper_link" % arm) @ np.linalg.inv(seat[arm])
            ch = x[:3, :3] @ cs + x[:3, 3]
            ih = x[:3, :3] @ isd @ x[:3, :3].T
            total_i += shifted(mk, ch, ih, origin) - shifted(mk, cs, isd, origin)
            moment += mk * (ch - cs)
        com = moment / m0
        want_i = total_i - m0 * (np.eye(3) * (com @ com) - np.outer(com, com))
        d1 = self.plant.new_data("SERVICE_START")
        self.plant.set_arms_deg(d1, *pose)
        mujoco.mj_forward(self.plant.model, d1)
        m1, c1, i1 = self.plant.composite(d1)
        self.assertAlmostEqual(m1, m0, delta=1e-9)
        self.assertLess(np.max(np.abs(c1 - com)), 1e-9)
        self.assertLess(np.max(np.abs(i1 - want_i)), 1e-9)
        self.assertGreater(np.linalg.norm(c1 - c0), 1e-5)


class FullPlant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = s29_model.build()

    def test_default_build_has_rotors_sensors_and_held_parts(self):
        m = self.plant.model
        self.assertEqual((m.nv, m.nu, m.nsensor, m.nbody), (26, 20, 4, 28))
        self.assertAlmostEqual(float(m.body_mass.sum()), M_FROZEN, delta=1e-9)

    def test_ft_distal_mass_includes_held_part(self):
        m = self.plant.model
        gid = self.plant.gripper_body["A"]
        distal = [j for j in range(m.nbody) if j == gid or m.body_parentid[j] == gid]
        got = float(m.body_mass[distal].sum())
        want = 0.4500696626563535 + 0.1792848537094519 + 0.22650244778106765 + params.PARTS["A"]["mass_kg"]
        self.assertAlmostEqual(got, want, delta=1e-12)

    def test_full_plant_conserves_angular_momentum(self):
        m = self.plant.model
        d = self.plant.new_data("SERVICE_START")
        d.qvel[3:6] = [0.001, 0.002, -0.001]
        l0 = self.plant.angular_momentum(d)
        worst = 0.0
        active = 0
        for k in range(300):
            d.ctrl[:] = 0.0
            d.ctrl[self.plant.arm_act["B"]] = FREE_MOTION_TORQUE * np.sin(4.0 * k * m.opt.timestep + np.arange(6))
            d.ctrl[self.plant.wheel_act] = [0.008, -0.004, 0.006, -0.008]
            mujoco.mj_step(m, d)
            active = max(active, d.nefc)
            worst = max(worst, np.max(np.abs(self.plant.angular_momentum(d) - l0)))
        self.assertEqual(active, 0)
        self.assertLess(worst, 1e-12)



class LockedFingers(unittest.TestCase):
    """夹持时两指压在工件上，等于锁死。锁死是在内存里把指关节去掉、指体按夹持开度固定，冻结文件不动。"""

    @classmethod
    def setUpClass(cls):
        cls.free = s29_model.build()
        cls.locked = s29_model.build(s29_model.BuildOptions(lock_fingers=True))

    def at_s00(self, plant, fingers=None):
        d = plant.new_data("SERVICE_START")
        plant.set_arms_deg(d, *frozen.load_poses()[frozen.POSE_S00])
        if fingers:
            for arm in "AB":
                for i in (1, 2):
                    d.qpos[plant.model.joint("arm_%s__gripper_joint%d" % (arm, i)).qposadr[0]] = fingers[arm]
        mujoco.mj_forward(plant.model, d)
        return d

    @unittest.skipUnless(frozen.available("TRAJ_CYCLE1.csv"), "名义轨迹不在资产目录里（在发布包里）")
    def test_grasp_opening_comes_from_the_frozen_cycle(self):
        tr = frozen.load_trajectory(1)
        rows = (tr["t"] > 199.0) & (tr["t"] < 346.0)              # 持件插装到保持结束
        f = tr["fingers_mm"][rows] * 1e-3
        for cols, arm in (((0, 1), "A"), ((2, 3), "B")):
            self.assertLess(np.max(np.abs(f[:, cols] - params.FINGER_GRASP_M[arm])), 1e-6)

    def test_finger_joints_and_their_actuators_are_gone(self):
        m = self.locked.model
        self.assertEqual((m.nq, m.nv, m.nu), (self.free.model.nq - 4, self.free.model.nv - 4, self.free.model.nu - 4))
        names = [m.joint(j).name for j in range(m.njnt)]
        self.assertFalse([n for n in names if "gripper_joint" in n])
        self.assertEqual(m.nbody, self.free.model.nbody)          # 指体还在

    def test_every_body_sits_where_the_free_model_has_it_at_the_grasp_opening(self):
        a = self.at_s00(self.free, params.FINGER_GRASP_M)
        b = self.at_s00(self.locked)
        for i in range(self.free.model.nbody):
            j = self.locked.model.body(self.free.model.body(i).name).id
            self.assertLess(np.max(np.abs(a.xpos[i] - b.xpos[j])), 1e-12, self.free.model.body(i).name)
            self.assertLess(np.max(np.abs(a.xmat[i] - b.xmat[j])), 1e-12)

    def test_mass_properties_are_unchanged(self):
        ma, ca, ia = self.free.composite(self.at_s00(self.free, params.FINGER_GRASP_M))
        mb, cb, ib = self.locked.composite(self.at_s00(self.locked))
        self.assertAlmostEqual(mb, M_FROZEN, delta=1e-9)
        self.assertAlmostEqual(ma, mb, delta=1e-12)
        self.assertLess(np.max(np.abs(ca - cb)), 1e-12)
        self.assertLess(np.max(np.abs(ia - ib)), 1e-12)

    def test_keyframes_still_load_and_wheels_start_at_rest(self):
        d = self.locked.new_data("SERVICE_START")
        self.assertEqual(np.max(np.abs(d.qpos[self.locked.wheel_qpos])), 0.0)
        ref = self.free.new_data("SERVICE_START")
        self.assertLess(np.max(np.abs(d.qpos[self.locked.arm_qpos["B"]] - ref.qpos[self.free.arm_qpos["B"]])), 1e-15)



class NoMeshFilesOnDisk(unittest.TestCase):
    """公开仓库主分支只有模型和参数表，没有网格文件。visual_meshes 不指定时：有网格就带，没有就不带。"""

    LIGHT = ("B2_S29.xml", "B2_S29_props.json", "REFERENCE_29.json", "JOINT_RANGES.csv", "POSES.csv", "ACTUATOR_LIMITS.csv")

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        light = Path(cls._tmp.name) / "parameters"
        light.mkdir()
        for name in cls.LIGHT:
            shutil.copyfile(frozen.ASSET_DIR / name, light / name)
        with mock.patch.object(frozen, "ASSET_DIR", light):
            cls.plant = s29_model.build()
            cls.locked = s29_model.build(s29_model.BuildOptions(lock_fingers=True))

    def test_default_build_works_and_carries_no_meshes(self):
        m = self.plant.model
        self.assertEqual((m.nmesh, m.nmeshvert, m.ngeom), (0, 0, 0))

    def test_the_plant_says_what_was_actually_built(self):
        self.assertIs(self.plant.options.visual_meshes, False)
        self.assertIs(self.locked.options.visual_meshes, False)

    def test_total_mass_is_still_the_frozen_value(self):
        self.assertAlmostEqual(self.plant.total_mass, M_FROZEN, delta=1e-12)
        self.assertAlmostEqual(self.locked.total_mass, M_FROZEN, delta=1e-12)

    def test_it_is_the_same_plant_as_an_explicit_lean_build(self):
        lean = s29_model.build(s29_model.BuildOptions(lock_fingers=True, visual_meshes=False))
        a, b = self.locked.model, lean.model
        for name in ("nq", "nv", "nu", "nbody", "njnt", "nsite", "nsensor", "nkey"):
            self.assertEqual(getattr(a, name), getattr(b, name), name)
        for name in ("body_mass", "body_inertia", "body_ipos", "body_pos", "body_quat", "jnt_axis", "jnt_range", "key_qpos"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


@unittest.skipUnless(frozen.meshes_available(), "资产目录里没有网格文件（在发布包里）")
class DefaultBuildWithMeshFiles(unittest.TestCase):
    def test_default_build_carries_the_meshes(self):
        plant = s29_model.build()
        self.assertGreater(plant.model.nmeshvert, 100000)
        self.assertIs(plant.options.visual_meshes, True)


@unittest.skipUnless(frozen.meshes_available(), "资产目录里没有网格文件（在发布包里）")
class WithoutVisualMeshes(unittest.TestCase):
    """冻结模型的几何体全是显示用的网格（约一百万个三角面，不参与碰撞）。批量仿真时去掉它们，
    每个进程省几百兆内存；动力学不该有任何变化。"""

    @classmethod
    def setUpClass(cls):
        cls.full = s29_model.build(s29_model.BuildOptions(lock_fingers=True))
        cls.lean = s29_model.build(s29_model.BuildOptions(lock_fingers=True, visual_meshes=False))

    def test_frozen_geoms_never_collide(self):
        m = self.full.model
        self.assertGreater(m.ngeom, 0)
        self.assertFalse(np.any(m.geom_contype) or np.any(m.geom_conaffinity))

    def test_meshes_and_geoms_are_gone(self):
        self.assertGreater(self.full.model.nmeshvert, 100000)
        self.assertEqual((self.lean.model.nmesh, self.lean.model.nmeshvert, self.lean.model.ngeom), (0, 0, 0))

    def test_mass_properties_tree_and_keyframes_are_identical(self):
        a, b = self.full.model, self.lean.model
        for name in ("nq", "nv", "nu", "nbody", "njnt", "nsite", "nsensor", "nkey"):
            self.assertEqual(getattr(a, name), getattr(b, name), name)
        for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "body_parentid",
                     "jnt_type", "jnt_axis", "jnt_pos", "jnt_range", "dof_armature", "dof_damping", "actuator_ctrlrange",
                     "actuator_gear", "site_pos", "site_quat", "key_qpos"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
        self.assertEqual(self.full.total_mass, self.lean.total_mass)
        self.assertEqual(self.full.part_body, self.lean.part_body)

    def test_same_motion_under_the_same_torques(self):
        rng = np.random.default_rng(3)
        ctrl = rng.uniform(-0.2, 0.2, size=(150, self.full.model.nu))
        states = []
        for plant in (self.full, self.lean):
            d = plant.new_data("SERVICE_START")
            for u in ctrl:
                d.ctrl[:] = u
                mujoco.mj_step(plant.model, d)
            states.append(np.r_[d.qpos, d.qvel, np.concatenate(plant.ft_wrench(d, "A")), plant.angular_momentum(d)])
        np.testing.assert_array_equal(states[0], states[1])


if __name__ == "__main__":
    unittest.main()
