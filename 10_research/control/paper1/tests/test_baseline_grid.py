"""九格基线表：三档初始误差 × 三档间隙，基线跟踪律。

初始误差的定义   参考线整条带着误差走：销尖端面中心偏离孔轴 offset，销轴相对孔轴歪 tilt。
                 offset_dir 是销尖偏的方向，lean_dir 是销尖相对销根歪向的方向（孔口平面内，从 +x 转向 +z）。
到位的判据       照 S29 的 insert.json：销端面最浅的一点插到 12.000 mm 以深（criterion_mm），
                 力不超过轴向 20 N、径向 6 N（含等号），安全层没有让过步。
"""
import types
import unittest

import mujoco
import numpy as np

from s29core import baseline_grid, closed_loop, frozen, insertion_scan, obs_layer, params, peg_hole, s29_model, safety_qp, wheels

DEG = np.pi / 180.0
DT = 2.5e-4
G = peg_hole.Geometry.s29()
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T


def make_plant():
    return s29_model.build(s29_model.BuildOptions(lock_fingers=True, timestep=DT))


def make_layer():
    ranges = frozen.load_joint_ranges()
    return safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(AXES))


def pose_at(plant, geom, q):
    d = plant.new_data("SERVICE_START")
    d.qpos[np.r_[plant.arm_qpos["A"], plant.arm_qpos["B"]]] = q
    mujoco.mj_forward(plant.model, d)
    return peg_hole.relative_pose(plant, geom, d)


class Grid(unittest.TestCase):
    def test_nine_cells_with_eight_directions_each(self):
        jobs = baseline_grid.grid()
        self.assertEqual(len(jobs), 72)
        self.assertEqual(len({j.name for j in jobs}), 72)
        cells = {}
        for j in jobs:
            cells.setdefault((j.clearance, j.case.offset, j.case.tilt), set()).add((j.case.offset_dir, j.case.lean_dir))
        self.assertEqual(len(cells), 9)
        self.assertTrue(all(len(v) == 8 for v in cells.values()))
        self.assertEqual(sorted({c[0] for c in cells}), [0.05e-3, 0.10e-3, 0.20e-3])
        self.assertEqual(sorted({(round(c[1] * 1e3, 6), round(c[2] / DEG, 6)) for c in cells}),
                         [(0.1, 0.25), (0.3, 0.5), (0.5, 1.0)])

    def test_every_error_is_inside_the_chamfer_capture_range(self):
        for j in baseline_grid.grid():
            self.assertLess(j.case.offset, peg_hole.Geometry.s29(j.clearance).capture_radius())


class ErrorCaseGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = make_plant()

    def test_tip_offset_and_lean_come_out_as_requested(self):
        case = baseline_grid.ErrorCase(offset=0.3e-3, tilt=0.5 * DEG, offset_dir=90 * DEG, lean_dir=180 * DEG)
        ref = baseline_grid.reference(self.plant, G, case, duration=0.1, dt=0.01, start=-14.0e-3, stop=-13.9e-3)
        for k in (0, len(ref.t) - 1):
            rot, root = pose_at(self.plant, G, ref.q[k])
            axis = rot[:, 1]                                              # 销轴在孔坐标系里的方向
            tip = root + G.pin_length * axis
            np.testing.assert_allclose(tip[[0, 2]], [0.0, 0.3e-3], atol=2e-8)            # 销尖偏向 +z
            self.assertAlmostEqual(np.arccos(axis[1]) / DEG, 0.5, delta=1e-6)
            np.testing.assert_allclose(axis[[0, 2]] / np.hypot(axis[0], axis[2]), [-1.0, 0.0], atol=1e-5)   # 销尖歪向 −x

    def test_zero_error_is_the_nominal_reference(self):
        kw = dict(duration=0.1, dt=0.01, start=-14.0e-3, stop=-13.9e-3)
        ref = baseline_grid.reference(self.plant, G, baseline_grid.ErrorCase(0.0, 0.0, 0.0, 0.0), **kw)
        np.testing.assert_allclose(ref.q, insertion_scan.straight_insertion(self.plant, G, **kw).q, atol=1e-12)


def fake_record(root_y_mm, tilt_deg, axial=0.01, radial=0.001, feasible=True, period=1e-3):
    """只带 judge 要用的量。root_y_mm、tilt_deg：各时刻的销根轴向位置与销的倾斜。"""
    root_y = np.asarray(root_y_mm, float) * 1e-3
    n = len(root_y) - 1
    rel = np.zeros((n + 1, 3))
    rel[:, 1] = root_y
    return types.SimpleNamespace(
        period=period, t=np.arange(n + 1) * period, rel_pos=rel, tilt=np.broadcast_to(np.asarray(tilt_deg, float) * DEG, (n + 1,)).copy(),
        axial_peak=np.broadcast_to(np.asarray(axial, float), (n,)).copy(), radial_peak=np.broadcast_to(np.asarray(radial, float), (n,)).copy(),
        feasible=np.broadcast_to(np.asarray(feasible, bool), (n,)).copy(), features=[set()] * (n + 1))


def approach(end_mm, n=4000, ramp=2000):
    """销根从 −40 mm 匀速走到 end_mm，然后停住。"""
    return np.r_[np.linspace(-40.0, end_mm, ramp), np.full(n + 1 - ramp, end_mm)]


class Judge(unittest.TestCase):
    def test_pin_fully_home_counts_as_seated(self):
        out = baseline_grid.judge(fake_record(approach(-0.01), 0.05), G)
        self.assertTrue(out["seated"] and out["success"])
        self.assertEqual(out["outcome"], "seated")
        # 端面最浅点 = 销根 + 销长·cos − 端面半径·sin；端面半径是 4.0 − 0.5 mm
        low = -0.01 + 12.05 * np.cos(0.05 * DEG) - 3.5 * np.sin(0.05 * DEG)
        self.assertAlmostEqual(out["face_low_end_mm"], low, places=9)
        self.assertAlmostEqual(out["tilt_end_deg"], 0.05, places=9)

    def test_seat_time_is_when_the_face_passes_the_criterion_for_good(self):
        root = approach(-0.01)
        out = baseline_grid.judge(fake_record(root, 0.0), G)
        first = int(np.flatnonzero(root + 12.05 >= 12.0)[0])
        self.assertAlmostEqual(out["seat_time_s"], first * 1e-3, places=9)
        self.assertAlmostEqual(out["entered_s"], int(np.flatnonzero(root + 12.05 > 0.0)[0]) * 1e-3, places=9)

    def test_a_dip_before_the_final_window_delays_the_seat_time(self):
        root = approach(-0.01)
        root[2500:2600] = -0.2                                            # 到位后又退出来 0.1 s
        out = baseline_grid.judge(fake_record(root, 0.0), G)
        self.assertTrue(out["seated"])
        self.assertAlmostEqual(out["seat_time_s"], 2.6, places=9)

    def test_a_dip_inside_the_final_window_is_not_seated(self):
        root = approach(-0.01)
        root[3500] = -0.2                                                 # 最后 1 s 里有一拍不够深
        out = baseline_grid.judge(fake_record(root, 0.0), G)
        self.assertFalse(out["seated"] or out["success"])
        self.assertIsNone(out["seat_time_s"])

    def test_tilted_pin_with_centre_deep_enough_is_still_short(self):
        # 中心深 12.04 mm，但歪 1°：端面最浅点 = 12.04 − 3.5·sin1° < 12（S29 自检 tilted_rim_short_centre_pass 的同类情形）
        out = baseline_grid.judge(fake_record(approach(-0.008), 1.0), G)
        self.assertGreater(out["center_depth_end_mm"], 12.0)
        self.assertLess(out["face_low_end_mm"], 12.0)
        self.assertEqual(out["outcome"], "inserted_short")
        self.assertFalse(out["success"])

    def test_pin_that_never_reaches_the_mouth_is_outside(self):
        out = baseline_grid.judge(fake_record(approach(-20.0), 0.0), G)
        self.assertEqual(out["outcome"], "outside")
        self.assertIsNone(out["entered_s"])

    def test_force_limits_are_inclusive(self):
        root = approach(-0.01)
        at = baseline_grid.judge(fake_record(root, 0.0, axial=params.CONTACT_FORCE_LIMIT_AXIAL_N, radial=params.CONTACT_FORCE_LIMIT_RADIAL_N), G)
        self.assertTrue(at["force_ok"] and at["success"])
        for kw in ({"axial": 20.01}, {"radial": 6.01}):
            over = baseline_grid.judge(fake_record(root, 0.0, **kw), G)
            self.assertFalse(over["force_ok"] or over["success"])
            self.assertTrue(over["seated"])                               # 到位与力超限分开记

    def test_one_relaxed_tick_of_the_safety_layer_fails_the_run(self):
        feasible = np.ones(4000, bool)
        feasible[1234] = False
        out = baseline_grid.judge(fake_record(approach(-0.01), 0.0, feasible=feasible), G)
        self.assertFalse(out["constraints_ok"] or out["success"])
        self.assertTrue(out["seated"])


class Settle(unittest.TestCase):
    """评判窗口里销是不是真的停住了。没停住的算例，“停稳后的深度”只是记录结束那一刻的数。"""

    T = np.linspace(0.0, 5.0, 501)

    def test_a_pin_at_rest_is_settled(self):
        out = baseline_grid.settle(self.T, np.full(501, 11.9e-3), np.full(501, 0.2 * DEG))
        self.assertTrue(out["settled"])
        self.assertAlmostEqual(out["depth_change_mm"], 0.0)
        self.assertAlmostEqual(out["tilt_change_deg"], 0.0)

    def test_a_pin_still_creeping_in_is_not_settled(self):
        depth = 8.0e-3 + 0.08e-3 * self.T                       # 每秒还往里走 0.08 mm
        out = baseline_grid.settle(self.T, depth, np.full(501, 1.3 * DEG))
        self.assertFalse(out["settled"])
        self.assertAlmostEqual(out["depth_change_mm"], 0.08, places=6)

    def test_a_pin_still_tilting_is_not_settled(self):
        tilt = (0.5 + 0.02 * self.T) * DEG
        out = baseline_grid.settle(self.T, np.full(501, 11.9e-3), tilt)
        self.assertFalse(out["settled"])
        self.assertAlmostEqual(out["tilt_change_deg"], 0.02, places=6)

    def test_only_the_judging_window_counts(self):
        depth = np.where(self.T < 3.9, 5.0e-3 + 1.0e-3 * self.T, 5.0e-3 + 1.0e-3 * 3.9)   # 3.9 s 以前在走，之后不动
        self.assertTrue(baseline_grid.settle(self.T, depth, np.zeros(501))["settled"])
        self.assertFalse(baseline_grid.settle(self.T, depth, np.zeros(501), window=2.0)["settled"])

    def test_change_is_the_spread_inside_the_window_not_end_minus_start(self):
        depth = np.full(501, 11.9e-3)
        depth[450] += 0.03e-3                                    # 窗口中间晃了一下又回来
        out = baseline_grid.settle(self.T, depth, np.zeros(501))
        self.assertAlmostEqual(out["depth_change_mm"], 0.03, places=6)
        self.assertFalse(out["settled"])


class ChamferCapture(unittest.TestCase):
    """间隙 0.1 mm、销尖偏 0.3 mm、歪 0.5°：销尖在倒角范围内，应被倒角导进孔，进孔后贴在孔壁上。
    只走过孔口这 1 mm（故意走得快，只看停稳以后）。"""

    @classmethod
    def setUpClass(cls):
        cls.geom = peg_hole.Geometry.s29(0.10e-3)
        cls.plant = make_plant()
        cls.case = baseline_grid.ErrorCase(offset=0.3e-3, tilt=0.5 * DEG, offset_dir=0.0, lean_dir=0.0)
        cls.ref = baseline_grid.reference(cls.plant, cls.geom, cls.case, duration=1.0, dt=1e-3, start=-10.8e-3, stop=-9.8e-3, hold=0.8)
        cls.out = closed_loop.run(cls.plant, cls.geom, cls.ref, make_layer(), spec=obs_layer.SensorSpec.ideal())
        cls.verdict = baseline_grid.judge(cls.out, cls.geom)

    def test_starts_clear_of_the_hole_part(self):
        self.assertEqual(np.max(np.abs(self.out.contact_force[0])), 0.0)

    def test_full_section_of_the_pin_ends_inside_the_bore_against_the_wall(self):
        g = self.geom
        rot, root = pose_at(self.plant, g, self.out.q[-1])
        section = root + (g.pin_length - g.pin_chamfer_axial) * rot[:, 1]       # 销杆满直径那一圈的圆心
        self.assertGreater(section[1], g.hole_chamfer_axial)                       # 已过孔口倒角
        offset = np.hypot(section[0], section[2])
        self.assertLess(offset, g.hole_radius - g.pin_radius + 3e-6)               # 被孔壁挡在间隙以内
        self.assertGreater(offset, 0.8 * (g.hole_radius - g.pin_radius))           # 参考要它偏 0.3 mm，所以贴着壁

    def test_judged_as_inside_but_not_home(self):
        v = self.verdict
        self.assertEqual(v["outcome"], "inserted_short")
        self.assertIsNotNone(v["entered_s"])
        self.assertTrue(v["force_ok"] and v["constraints_ok"])
        self.assertFalse(v["success"])
        self.assertGreater(v["radial_max_N"], 0.0)


if __name__ == "__main__":
    unittest.main()
