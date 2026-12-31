"""销孔接触接进整星模型：相对位姿、摆位、作用与反作用、力传感器读数、动量守恒。"""
import unittest

import mujoco
import numpy as np

from s29core import frozen, kinematics, momentum_map, peg_hole, s29_model

G = peg_hole.Geometry.s29()
LAW = peg_hole.Law()
CL = G.hole_radius - G.pin_radius
UM = 1e-6
DT = 0.25e-3


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = s29_model.build(s29_model.BuildOptions(timestep=DT))
        cls.contact = peg_hole.PegHoleContact(cls.plant, G, LAW)
        cls.poses = frozen.load_poses()

    def at(self, pose):
        d = self.plant.new_data("SERVICE_START")
        self.plant.set_arms_deg(d, *self.poses[pose])
        mujoco.mj_forward(self.plant.model, d)
        return d

    def wall_contact(self, over=UM, depth=8e-3):
        """B 臂把孔件摆到：销尖在孔内 depth，销轴平行孔轴，横向偏出间隙 over。"""
        d = self.at(frozen.POSE_ST16)
        self.contact.place(d, np.eye(3), [CL + over, depth - G.pin_length, 0.0])
        return d


class RelativePose(Base):
    def test_mated_and_start_poses(self):
        rot, pos = self.contact.relative_pose(self.at(frozen.POSE_ST16))
        self.assertLess(np.max(np.abs(rot - np.eye(3))), 1e-7)
        self.assertLess(np.max(np.abs(pos)), 1e-7)                       # 插到底：销根在孔口中心
        rot, pos = self.contact.relative_pose(self.at(frozen.POSE_S00))
        self.assertLess(np.max(np.abs(pos - [0.0, -0.040, 0.0])), 1e-7)  # 起始：销根在孔口外 40 mm
        self.assertAlmostEqual(pos[1] + G.pin_length, -27.95e-3, delta=1e-7)   # 销尖离孔口 27.95 mm

    def test_site_solver_reaches_a_requested_pose(self):
        d = self.at(frozen.POSE_ST16)
        sid = self.plant.model.site("T2_PART_B_F03").id
        want_pos = d.site_xpos[sid] + [0.3e-3, 5e-3, -0.2e-3]
        want_rot = rot_x(np.radians(0.5)) @ d.site_xmat[sid].reshape(3, 3)
        before_a = d.qpos[self.plant.arm_qpos["A"]].copy()
        before_base = d.qpos[:7].copy()
        kinematics.solve_site(self.plant, d, "B", "T2_PART_B_F03", want_pos, want_rot)
        self.assertLess(np.max(np.abs(d.site_xpos[sid] - want_pos)), 1e-11)
        self.assertLess(np.max(np.abs(d.site_xmat[sid].reshape(3, 3) - want_rot)), 1e-10)
        self.assertTrue(np.array_equal(d.qpos[self.plant.arm_qpos["A"]], before_a))
        self.assertTrue(np.array_equal(d.qpos[:7], before_base))

    def test_place_sets_the_requested_relative_pose(self):
        d = self.at(frozen.POSE_ST16)
        want_rot, want_pos = rot_x(np.radians(0.3)), np.array([0.05e-3, -6e-3, -0.08e-3])
        self.contact.place(d, want_rot, want_pos)
        rot, pos = self.contact.relative_pose(d)
        self.assertLess(np.max(np.abs(rot - want_rot)), 1e-10)
        self.assertLess(np.max(np.abs(pos - want_pos)), 1e-11)


class Forces(Base):
    def test_no_force_unless_the_contact_is_active(self):
        d = self.wall_contact()
        mujoco.mj_forward(self.plant.model, d)
        self.assertEqual(np.max(np.abs(d.xfrc_applied)), 0.0)
        with peg_hole.active(self.contact):
            mujoco.mj_forward(self.plant.model, d)
            self.assertGreater(np.linalg.norm(d.xfrc_applied[self.plant.part_body["A"], :3]), LAW.stiffness * UM)
        self.assertIsNone(mujoco.get_mjcb_passive())
        self.contact.clear(d)
        mujoco.mj_forward(self.plant.model, d)
        self.assertEqual(np.max(np.abs(d.xfrc_applied)), 0.0)

    def test_applied_pair_equals_the_pure_evaluation_and_sums_to_zero(self):
        d = self.wall_contact()
        with peg_hole.active(self.contact):
            mujoco.mj_forward(self.plant.model, d)
        a, b = self.plant.part_body["A"], self.plant.part_body["B"]
        out = peg_hole.evaluate(G, LAW, *self.contact.relative_pose(d))
        r_hole = d.xmat[b].reshape(3, 3)
        self.assertLess(np.max(np.abs(d.xfrc_applied[a, :3] - r_hole @ out.force)), 1e-9)
        self.assertAlmostEqual(np.linalg.norm(out.force), 2 * LAW.stiffness * UM, delta=1e-3)
        self.assertLess(np.max(np.abs(d.xfrc_applied[a, :3] + d.xfrc_applied[b, :3])), 1e-12)
        about_origin = sum(np.cross(d.xipos[j], d.xfrc_applied[j, :3]) + d.xfrc_applied[j, 3:] for j in (a, b))
        self.assertLess(np.max(np.abs(about_origin)), 1e-12)
        others = np.setdiff1d(np.arange(self.plant.model.nbody), [a, b])
        self.assertEqual(np.max(np.abs(d.xfrc_applied[others])), 0.0)

    def test_contact_leaves_the_total_momentum_rate_at_zero(self):
        # 作用与反作用：接触让两臂、星体都有加速度，但整星的线动量、角动量变化率为零
        m = self.plant.model
        d = self.wall_contact(over=10 * UM)
        with peg_hole.active(self.contact):
            mujoco.mj_forward(m, d)
            mujoco.mj_rnePostConstraint(m, d)
            angular = momentum_map.MomentumMap(self.plant).matrix(d) @ d.qacc      # 静止起步，偏置项为零
        acc, linear = np.zeros(6), np.zeros(3)
        for j in range(1, m.nbody):
            mujoco.mj_objectAcceleration(m, d, mujoco.mjtObj.mjOBJ_BODY, j, acc, 0)
            linear += m.body_mass[j] * acc[3:]
        self.assertGreater(np.max(np.abs(d.qacc)), 0.1)
        self.assertLess(np.max(np.abs(angular)), 1e-12)
        self.assertLess(np.max(np.abs(linear)), 1e-12)

    def test_force_torque_sensor_sees_the_contact(self):
        m = self.plant.model
        d = self.wall_contact(over=10 * UM)
        with peg_hole.active(self.contact):
            mujoco.mj_forward(m, d)
            mujoco.mj_rnePostConstraint(m, d)
        for arm in "AB":
            gid, sid = self.plant.gripper_body[arm], self.plant.ft_site[arm]
            s_pos, r_site = d.site_xpos[sid], d.site_xmat[sid].reshape(3, 3)
            distal = [j for j in range(m.nbody) if j == gid or m.body_parentid[j] == gid]
            self.assertEqual(len(distal), 4)                      # 夹爪座、两指、工件
            force, torque, acc = np.zeros(3), np.zeros(3), np.zeros(6)
            for j in distal:
                mujoco.mj_objectAcceleration(m, d, mujoco.mjtObj.mjOBJ_BODY, j, acc, 0)
                inertia = d.ximat[j].reshape(3, 3) @ np.diag(m.body_inertia[j]) @ d.ximat[j].reshape(3, 3).T
                force += d.xfrc_applied[j, :3] - m.body_mass[j] * acc[3:]
                torque += (d.xfrc_applied[j, 3:] + np.cross(d.xipos[j] - s_pos, d.xfrc_applied[j, :3])
                           - inertia @ acc[:3] - np.cross(d.xipos[j] - s_pos, m.body_mass[j] * acc[3:]))
            f_read, t_read = self.plant.ft_wrench(d, arm)
            self.assertGreater(np.linalg.norm(f_read), 0.05 * 2 * LAW.stiffness * 10 * UM, arm)
            self.assertLess(np.max(np.abs(r_site @ f_read - force)), 1e-9, arm)
            self.assertLess(np.max(np.abs(r_site @ t_read - torque)), 1e-9, arm)


class StepSize(Base):
    def test_effective_mass_at_the_mouth_is_far_below_the_part_mass(self):
        # 腕部三个关节是理想力矩源，没有转子惯量：销在孔口处横向的等效质量只有约 0.18 kg
        mass = self.contact.effective_mass(self.wall_contact())
        self.assertGreater(mass, 0.15)
        self.assertLess(mass, 0.22)

    def test_default_law_is_resolved_at_a_quarter_millisecond(self):
        omega_dt, damping_dt = self.contact.step_numbers(self.wall_contact())
        self.assertLess(omega_dt, 0.3)
        self.assertLess(damping_dt, 0.5)
        self.assertGreater(omega_dt, 0.1)                       # 也别软到不像接触

    def test_ten_times_stiffer_law_needs_a_smaller_step(self):
        stiff = peg_hole.PegHoleContact(self.plant, G, peg_hole.Law(stiffness=1.0e6, damping=420.0))
        self.assertGreater(stiff.step_numbers(self.wall_contact())[0], 0.3)


class Dynamics(Base):
    def test_release_from_contact_conserves_momentum_and_gains_no_energy(self):
        m = self.plant.model
        d = self.wall_contact(over=2 * UM)
        l0, p0 = self.plant.angular_momentum(d), self.plant.linear_momentum(d)
        spring = 2 * 0.5 * LAW.stiffness * (2 * UM) ** 2          # 两个接触点存的弹性能
        worst_l = worst_p = peak = 0.0
        active = 0
        with peg_hole.active(self.contact):
            mujoco.mj_forward(m, d)
            first = np.linalg.norm(d.xfrc_applied[self.plant.part_body["A"], :3])
            for _ in range(200):
                mujoco.mj_step(m, d)
                active = max(active, d.nefc)
                worst_l = max(worst_l, np.max(np.abs(self.plant.angular_momentum(d) - l0)))
                worst_p = max(worst_p, np.max(np.abs(self.plant.linear_momentum(d) - p0)))
                peak = max(peak, np.linalg.norm(d.xfrc_applied[self.plant.part_body["A"], :3]))
            last = np.linalg.norm(d.xfrc_applied[self.plant.part_body["A"], :3])
            mujoco.mj_energyVel(m, d)
            kinetic = float(d.energy[1])
        self.assertEqual(active, 0)
        self.assertAlmostEqual(first, 2 * LAW.stiffness * 2 * UM, delta=1e-2)
        self.assertLessEqual(peak, first * (1 + 1e-9))            # 放开后压入量不会再变大
        self.assertEqual(last, 0.0)                               # 已经分开
        self.assertLess(worst_l, 1e-12)
        self.assertLess(worst_p, 1e-12)
        self.assertGreater(kinetic, 0.0)
        self.assertLessEqual(kinetic, spring)
        self.assertTrue(np.all(np.isfinite(d.qpos)))


if __name__ == "__main__":
    unittest.main()
