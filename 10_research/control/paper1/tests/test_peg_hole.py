"""销孔接触（纯几何与力律，不经 MuJoCo）。

坐标：孔坐标系 H 原点在孔口中心，+y 沿孔轴指向孔内；销坐标系 P 原点在销根（肩面中心），+y 沿销轴指向销尖。
evaluate(geom, law, rot, pos, vel, omega)：rot、pos 是 P 在 H 里的姿态与销根位置；返回作用在销件上的力（H 系）。
期望值全部由几何手算或闭式给出，不用被测代码自己的中间量。
"""
import unittest

import numpy as np
from scipy.optimize import brentq

from s29core import peg_hole

G = peg_hole.Geometry.s29()
LAW = peg_hole.Law()
K = LAW.stiffness
L = G.pin_length
CL = G.hole_radius - G.pin_radius
UM = 1e-6
COS30, SIN30 = np.cos(np.pi / 6), 0.5


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def straight(depth, ex=0.0, ez=0.0, geom=G):
    """销轴平行孔轴，销尖端面在 s = depth，横向偏 (ex, ez)。"""
    return np.eye(3), np.array([ex, depth - geom.pin_length, ez])


def tilted(tip_center, tilt, geom=G):
    """销轴在 y–z 面内朝 +z 偏 tilt，销尖端面中心放在 tip_center。"""
    rot = rot_x(tilt)
    return rot, np.asarray(tip_center, float) - rot @ np.array([0.0, geom.pin_length, 0.0])


def run(pose, geom=G, law=LAW, vel=None, omega=None):
    return peg_hole.evaluate(geom, law, pose[0], pose[1], vel=vel, omega=omega)


class GeometryRecord(unittest.TestCase):
    def test_nominal_dimensions_follow_the_project_record(self):
        self.assertEqual((G.pin_radius, G.pin_length, G.hole_depth), (4.0e-3, 12.05e-3, 16.0e-3))
        self.assertAlmostEqual(CL, 0.2e-3, delta=1e-15)
        self.assertAlmostEqual(G.pin_radius - G.pin_chamfer_radial, 3.5e-3, delta=1e-15)      # 端面半径
        self.assertAlmostEqual(G.pin_chamfer_axial, 0.5e-3 / np.tan(np.pi / 6), delta=1e-15)  # 0.866 mm
        self.assertEqual(G.shoulder_radius, 20.0e-3)
        self.assertEqual(tuple(G.datum_a), (0.618, 0.200, 0.450))
        self.assertEqual(tuple(G.datum_b), (0.618, 0.200, 0.450))

    def test_chamfer_volumes_match_the_project_record(self):
        # keys.json#A.analytic_chamfer_mm3 = 5.2146731721733754，#B.analytic_chamfer_mm3 = 5.940192917867065
        self.assertAlmostEqual(G.pin_chamfer_volume() * 1e9, 5.2146731721733754, delta=1e-9)
        self.assertAlmostEqual(G.hole_chamfer_volume() * 1e9, 5.940192917867065, delta=1e-9)

    def test_clearance_levels(self):
        for cl in (0.20e-3, 0.10e-3, 0.05e-3):
            g = peg_hole.Geometry.s29(radial_clearance=cl)
            self.assertAlmostEqual(g.hole_radius - g.pin_radius, cl, delta=1e-15)


class FreeSpace(unittest.TestCase):
    def test_coaxial_pin_touches_nothing_until_the_shoulder_seats(self):
        for depth in np.linspace(-5e-3, L - 1e-7, 60):
            self.assertEqual(run(straight(depth)).points, [], depth)

    def test_offset_inside_the_clearance_touches_nothing(self):
        for depth in (2e-3, 6e-3, 11e-3):
            for ang in np.linspace(0, 2 * np.pi, 7):
                e = CL - 0.5 * UM
                self.assertEqual(run(straight(depth, e * np.cos(ang), e * np.sin(ang))).points, [])


class WallContact(unittest.TestCase):
    def test_offset_beyond_clearance_gives_two_springs_and_a_restoring_force(self):
        out = run(straight(8e-3, ex=CL + UM))
        self.assertEqual(sorted(p.feature for p in out.points), ["bore_edge", "pin_shank_end"])
        for p in out.points:
            self.assertAlmostEqual(p.depth, UM, delta=1e-11)
            self.assertLess(np.max(np.abs(p.normal - [-1.0, 0.0, 0.0])), 1e-9)
        self.assertLess(np.max(np.abs(out.force - [-2 * K * UM, 0.0, 0.0])), 1e-5)
        # 两个力分别作用在 s = 0.866 mm（孔口棱）和 s = 8 − 0.866 mm（销杆末端棱）
        self.assertAlmostEqual(out.torque[2], K * UM * 8e-3, delta=1e-8)

    def test_force_direction_follows_the_offset_direction(self):
        for ang in (0.3, 1.7, 4.0):
            e = CL + UM
            out = run(straight(8e-3, e * np.cos(ang), e * np.sin(ang)))
            want = -2 * K * UM * np.array([np.cos(ang), 0.0, np.sin(ang)])
            self.assertLess(np.max(np.abs(out.force - want)), 2e-4, ang)     # 棱上取样的折线误差在 1e-4 N 量级

    def test_force_is_continuous_in_the_offset_direction(self):
        # 最深点在取样点之间移动时力不能跳
        e = CL + 0.3 * UM
        mags = [np.linalg.norm(run(straight(8e-3, e * np.cos(a), e * np.sin(a))).force)
                for a in np.linspace(0.0, np.pi / 180.0, 41)]
        self.assertLess(np.ptp(mags) / np.mean(mags), 1e-3)
        self.assertAlmostEqual(np.mean(mags), 2 * K * 0.3 * UM, delta=2e-4)

    def test_tighter_clearance_levels_close_earlier(self):
        for cl in (0.10e-3, 0.05e-3):
            g = peg_hole.Geometry.s29(radial_clearance=cl)
            self.assertEqual(run(straight(8e-3, ex=cl - 0.5 * UM, geom=g), geom=g).points, [])
            out = run(straight(8e-3, ex=cl + UM, geom=g), geom=g)
            self.assertLess(np.max(np.abs(out.force - [-2 * K * UM, 0.0, 0.0])), 1e-5)


def exact_two_point_tilt(r, big_r, span):
    """圆柱（半径 r）在孔（半径 R）里的两点接触角：一端棱顶在孔壁、另一侧孔口棱顶在柱面。
    span 是柱端棱圆心到孔口棱平面沿孔轴的距离。平面几何：span·sinθ + r(1 + cos²θ) = 2R·cosθ。"""
    return brentq(lambda th: span * np.sin(th) + r * (1 + np.cos(th) ** 2) - 2 * big_r * np.cos(th), 0.0, 0.5)


class TwoPointContact(unittest.TestCase):
    def test_small_angle_value_at_full_pin_length_is_1p90_deg(self):
        # 小角度近似 2c/L 与平面几何的精确解只差 (1 − θ²/2) 一个因子
        self.assertAlmostEqual(np.degrees(2 * CL / L), 1.902, delta=1e-3)
        self.assertAlmostEqual(np.degrees(exact_two_point_tilt(4.0e-3, 4.2e-3, L)), 1.901, delta=1e-3)

    def test_unchamfered_model_reproduces_the_closed_form(self):
        g = peg_hole.Geometry.s29(chamfer=False)
        for span in (6e-3, 9e-3, 11e-3):
            th = exact_two_point_tilt(g.pin_radius, g.hole_radius, span)
            self.assertAlmostEqual(peg_hole.two_point_tilt(g, span), th, delta=1e-10)   # 求根器自身的容差是 2e-12
            for sign, expect_contact in ((-1.0, False), (1.0, True)):
                a = th + sign * 2e-6
                # 销尖棱离孔壁留 1 nm，剩下只看孔口棱是否顶到柱面
                pose = tilted([0.0, span, g.hole_radius - g.pin_radius * np.cos(a) - 1e-9], a, g)
                feats = [p.feature for p in run(pose, g).points]
                self.assertEqual(feats, ["bore_edge"] if expect_contact else [], (span, sign))

    def test_past_the_limit_the_two_forces_form_a_restoring_couple(self):
        g = peg_hole.Geometry.s29(chamfer=False)
        span = 9e-3
        a = exact_two_point_tilt(g.pin_radius, g.hole_radius, span) + 2e-5
        out = run(tilted([0.0, span, g.hole_radius - g.pin_radius * np.cos(a) + 2e-8], a, g), g)
        self.assertEqual(sorted(p.feature for p in out.points), ["bore_edge", "pin_tip_rim"])
        self.assertLess(out.torque[0], -1e-5)            # 绕 x 的力矩与倾斜方向相反

    def test_wedged_pin_has_large_normals_that_cancel_in_the_resultant(self):
        # 两点顶住时两处法向力方向相反：合力的径向分量很小，各点的法向力却可以很大。两个量要分开给
        g = peg_hole.Geometry.s29(0.05e-3)
        tip_depth = 8.0e-3
        a = peg_hole.two_point_tilt(g, tip_depth) + np.radians(0.3)          # 比刚性上限多歪 0.3°

        def pose(z):
            return tilted([0.0, tip_depth, z], a, g)

        z0 = brentq(lambda z: run(pose(z), g).force[2], -0.3e-3, 0.3e-3, xtol=1e-13)   # 两处法向力横向相抵的位置
        out = run(pose(z0), g)
        self.assertEqual(sorted(p.feature for p in out.points), ["bore_edge", "pin_shank_end"])
        normals = [float(p.force @ p.normal) for p in out.points]            # 静止、无摩擦：每点的力就是法向力
        self.assertAlmostEqual(out.normal_sum, sum(normals), places=12)
        self.assertAlmostEqual(out.normal_max, max(normals), places=12)
        self.assertGreater(min(normals), 0.5)
        self.assertLess(np.hypot(out.force[0], out.force[2]), 1e-3 * out.normal_sum)
        self.assertEqual(run(straight(-5e-3)).normal_sum, 0.0)                # 不接触时是零

    def test_chamfers_shorten_the_guiding_length(self):
        # 真实件：起作用的是销杆末端棱（离端面 0.866 mm）和孔口倒角底棱（s = 0.866 mm）
        for tip_depth in (6e-3, 9e-3, 11e-3):
            th = peg_hole.two_point_tilt(G, tip_depth)
            span = tip_depth - G.pin_chamfer_axial - G.hole_chamfer_axial
            self.assertAlmostEqual(th, exact_two_point_tilt(G.pin_radius, G.hole_radius, span), delta=1e-4)
            for sign, expect_contact in ((-1.0, False), (1.0, True)):
                a = th + sign * 2e-6
                # 销杆末端棱离孔壁留 1 nm；它的圆心在端面中心后面 0.866 mm（沿销轴）
                z_c = G.hole_radius - G.pin_radius * np.cos(a) + G.pin_chamfer_axial * np.sin(a) - 1e-9
                feats = [p.feature for p in run(tilted([0.0, tip_depth, z_c], a)).points]
                self.assertEqual(feats, ["bore_edge"] if expect_contact else [], (tip_depth, sign))
        self.assertAlmostEqual(np.degrees(peg_hole.two_point_tilt(G, 11e-3)), 2.47, delta=0.01)


class Chamfer(unittest.TestCase):
    def test_cone_on_cone_centres_the_pin(self):
        depth = 0.5e-3
        ex = (G.pin_chamfer_radial + G.hole_chamfer_radial + CL) - np.tan(np.pi / 6) * depth + UM / COS30
        out = run(straight(depth, ex=ex))
        self.assertEqual(sorted(p.feature for p in out.points), ["bore_mouth_rim", "pin_tip_rim"])
        for p in out.points:
            self.assertAlmostEqual(p.depth, UM, delta=2e-10)
        want = 2 * K * UM * np.array([-COS30, -SIN30, 0.0])     # 径向指回孔心，轴向把销往外推
        self.assertLess(np.max(np.abs(out.force - want)), 2e-3)

    def test_capture_range_is_both_chamfers_plus_clearance(self):
        self.assertAlmostEqual(G.capture_radius(), 1.2e-3, delta=1e-15)
        inside = run(straight(0.05e-3, ex=1.19e-3))
        self.assertTrue(all(p.normal[0] < -0.5 for p in inside.points) and len(inside.points) > 0)

    def test_beyond_capture_the_end_face_lands_flat_with_no_centring(self):
        out = run(straight(UM, ex=2.0e-3))
        self.assertGreater(len(out.points), 0)
        self.assertLess(out.force[1], -0.9 * K * UM)
        self.assertGreater(out.force[1], -2.1 * K * UM)
        self.assertLess(abs(out.force[0]), 0.1 * abs(out.force[1]))


class Seat(unittest.TestCase):
    def test_shoulder_stops_the_pin_at_full_depth(self):
        out = run(straight(L + UM))
        self.assertEqual([p.feature for p in out.points], ["shoulder"])
        self.assertLess(np.max(np.abs(out.force - [0.0, -K * UM, 0.0])), 1e-9)
        self.assertLess(np.max(np.abs(out.torque)), 1e-9)

    def test_tilted_seat_gives_a_restoring_moment(self):
        th = 1e-5
        rot = rot_x(th)                                        # 肩面 −z 一侧压得更深
        out = peg_hole.evaluate(G, LAW, rot, np.array([0.0, UM, 0.0]))
        ring = K * G.shoulder_radius ** 2 * th / 2             # 均布弹簧环的转动刚度 k R²/2
        self.assertLess(out.torque[0], -ring)
        self.assertGreater(out.torque[0], -1.3 * ring)


class FrictionAndDamping(unittest.TestCase):
    def test_fast_sliding_gives_coulomb_friction_against_the_motion(self):
        for v in (0.1, -0.1):
            out = run(straight(8e-3, ex=CL + UM), vel=np.array([0.0, v, 0.0]))
            self.assertAlmostEqual(out.force[0], -2 * K * UM, delta=1e-5)
            self.assertAlmostEqual(out.force[1], -np.sign(v) * LAW.mu * 2 * K * UM, delta=1e-3 * LAW.mu * 2 * K * UM)

    def test_slow_sliding_is_viscous_and_never_stiffer_than_the_cap(self):
        v = 1e-8
        out = run(straight(8e-3, ex=CL + UM), vel=np.array([0.0, v, 0.0]))
        self.assertLess(out.force[1], 0.0)
        self.assertLessEqual(abs(out.force[1]), 2 * LAW.tangential_damping_cap * v * (1 + 1e-9))

    def test_normal_damping_adds_on_approach_and_never_pulls(self):
        speed = 0.2 * K * UM / LAW.damping                     # 阻尼力取弹簧力的两成
        base = run(straight(8e-3, ex=CL + UM)).force[0]
        closing = run(straight(8e-3, ex=CL + UM), vel=np.array([speed, 0.0, 0.0])).force[0]
        opening = run(straight(8e-3, ex=CL + UM), vel=np.array([-speed, 0.0, 0.0])).force[0]
        self.assertAlmostEqual(closing - base, -2 * LAW.damping * speed, delta=1e-9)
        self.assertAlmostEqual(opening - base, 2 * LAW.damping * speed, delta=1e-9)
        self.assertTrue(closing < base < opening < 0.0)
        fast_out = run(straight(8e-3, ex=CL + UM), vel=np.array([-1.0, 0.0, 0.0]))
        self.assertEqual(fast_out.points, [])
        self.assertEqual(np.max(np.abs(fast_out.force)), 0.0)

    def test_angular_velocity_gives_each_point_its_own_velocity(self):
        # 销绕销根转（vel 是销根的速度，这里为零）：离销根越远的接触点压入越快，法向力越大；
        # 两点都朝 −y 滑，摩擦朝 +y
        w = 0.5
        out = run(straight(8e-3, ex=CL + UM), omega=np.array([0.0, 0.0, -w]))
        deep = next(p for p in out.points if p.feature == "pin_shank_end")
        shallow = next(p for p in out.points if p.feature == "bore_edge")
        arm_deep = L - G.pin_chamfer_axial                       # 接触点到销根沿轴的距离
        arm_shallow = G.hole_chamfer_axial + (L - 8e-3)
        self.assertAlmostEqual(deep.force @ deep.normal, K * UM + LAW.damping * w * arm_deep, delta=1e-6)
        self.assertAlmostEqual(shallow.force @ shallow.normal, K * UM + LAW.damping * w * arm_shallow, delta=1e-6)
        self.assertGreater(deep.force[1], 0.0)
        self.assertGreater(shallow.force[1], 0.0)



class BroadPhase(unittest.TestCase):
    """粗筛：一圈棱必然碰不到对方时不去取样。粗筛只许省事，不许改结果。"""

    def test_skipping_rims_never_changes_the_result(self):
        from scipy.spatial.transform import Rotation

        rng = np.random.default_rng(3)
        touching = 0
        geoms = (G, peg_hole.Geometry.s29(0.05e-3), peg_hole.Geometry.s29(chamfer=False))
        for k in range(600):
            geom = geoms[k % 3]
            rot = Rotation.from_rotvec(rng.normal(0.0, np.radians(0.8), 3)).as_matrix()
            pos = np.array([rng.uniform(-0.5e-3, 0.5e-3), rng.uniform(-0.014, 0.0003), rng.uniform(-0.5e-3, 0.5e-3)])
            vel, omega = rng.normal(0.0, 1e-3, 3), rng.normal(0.0, 1e-2, 3)
            a = peg_hole.evaluate(geom, LAW, rot, pos, vel, omega)
            b = peg_hole.evaluate(geom, LAW, rot, pos, vel, omega, broad_phase=False)
            self.assertEqual([c.feature for c in a.points], [c.feature for c in b.points])
            self.assertTrue(np.array_equal(a.force, b.force) and np.array_equal(a.torque, b.torque))
            touching += bool(b.points)
        self.assertGreater(touching, 100)                 # 两种情形都要有
        self.assertLess(touching, 500)

    def test_centred_pin_inside_the_bore_needs_no_sampling(self):
        calls = []
        original = peg_hole._Profile.signed_distance

        def counting(self, rho, s):
            calls.append(len(np.atleast_1d(rho)))
            return original(self, rho, s)

        peg_hole._Profile.signed_distance = counting
        try:
            out = run(straight(depth=8.0e-3, ex=0.05e-3))
            self.assertEqual(calls, [])
            self.assertEqual(out.points, [])
            run(straight(depth=8.0e-3, ex=0.25e-3))        # 偏出间隙：必须取样
            self.assertTrue(calls)
        finally:
            peg_hole._Profile.signed_distance = original


if __name__ == "__main__":
    unittest.main()
