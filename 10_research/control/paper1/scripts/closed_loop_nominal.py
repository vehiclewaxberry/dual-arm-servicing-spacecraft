"""动态闭环里的名义插装，以及与 S29 记录的插装力对照。

用法   python -B -X utf8 scripts/closed_loop_nominal.py
输出   results/closed_loop_nominal.json、results/closed_loop_nominal_N1.npz 和屏幕上的表。只读冻结资产。

三组算例
  N1、N2  S00 → ST16 直线 40 mm、40 s，到位后停 2 s。参考终点是销肩刚好贴上端面（间隙 0、速度 0）。
          N1 用理想传感器，N2 用观测层的默认（占位）指标。
  T…      贴端面：从离端面 0.3 mm 走到压过头 0.3 mm，中点速度最大，正好在那时触底。换几档触底速度。
          用来看“触底峰值力随速度怎么变”，并与 S29 的 0.11 N 对照。

S29 记录的数取自 insert.json（见下面 S29_RECORD），它的轴向峰值就是销肩对端面的法向力。
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s29core import closed_loop, frozen, insertion_scan, obs_layer, params, peg_hole, s29_model, safety_qp, wheels  # noqa: E402

PERIOD = 1.0e-3
STEP = 2.5e-4
GEOM = peg_hole.Geometry.s29()
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T
# 项目 S29/00_CURRENT/checks/current/insert.json，周期 1 与周期 2
S29_RECORD = {
    "Q7_insertion.axial_max_N": [0.11152453431028121, 0.10349846003302261],
    "Q7_insertion.radial_max_N": [0.002648894502608678, 0.002402647697267057],
    "Q8_hold.axial_max_N": [0.02369512856153909, 0.024560247122680127],
    "Q8_hold.radial_max_N": [0.0012637438757196239, 0.0013271259842954596],
    "speeds.Q7/ST16.peak_mm_s": [0.4517237669904058, 0.4516887916666943],
    "alignment.inside_mouth_offset_max_mm": [0.011064770266385176, 0.012262178365721056],
    "alignment.inside_tilt_max_deg": [0.007501208171157486, 0.008118250663165119],
    "hold.tilt_max_deg": [0.005897645319587929, 0.006702855622145123],
    "mu_run_input": 0.16,
}


def main() -> None:
    plant = s29_model.build(s29_model.BuildOptions(lock_fingers=True, timestep=STEP))
    ranges = frozen.load_joint_ranges()
    law = peg_hole.Law()

    def layer():
        return safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(AXES))

    def one(name, reference, spec, config=None, seed=0, extra=None):
        t0 = time.time()
        out = closed_loop.run(plant, GEOM, reference, layer(), spec=spec, seed=seed, config=config)
        s = out.summary()
        tail = slice(-100, None)
        point = out.contact_point[-1]
        s.update(
            case=name,
            wall_seconds=round(time.time() - t0, 1),
            tilt_end_deg=float(np.degrees(out.tilt[-1])),
            contact_point_radius_end_mm=None if np.isnan(point[0]) else float(1e3 * np.hypot(point[0], point[2])),
            ft_force_seen_minus_true_rms_N={arm: float(np.sqrt(np.mean((out.ft_seen[arm][:, :3] - out.ft_true[arm][:, :3]) ** 2)))
                                            for arm in "AB"},
            ft_force_true_end_N={arm: float(np.linalg.norm(out.ft_true[arm][tail, :3].mean(axis=0))) for arm in "AB"},
            ft_force_true_max_N={arm: float(np.max(np.linalg.norm(out.ft_true[arm][:, :3], axis=1))) for arm in "AB"},
            wheel_speed_peak_rpm=float(np.max(np.abs(out.wheel_speed)) * 60 / (2 * np.pi)),
        )
        s.update(extra or {})
        print("  %-28s 用时 %5.0f s  轴向峰值 %.4f N  径向峰值 %.5f N" % (name, s["wall_seconds"], s["axial_max_N"], s["radial_max_N"]), flush=True)
        return s, out

    rows = []
    nominal = insertion_scan.straight_insertion(plant, GEOM, duration=40.0, dt=PERIOD, hold=2.0)
    s, out = one("N1 名义 40 s，理想传感器", nominal, obs_layer.SensorSpec.ideal())
    rows.append(s)
    keep = slice(None, None, 10)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    np.savez_compressed(results / "closed_loop_nominal_N1.npz", t=out.t[keep], rel_pos=out.rel_pos[keep], tilt=out.tilt[keep],
                        contact_force=out.contact_force[keep], wheel_speed=out.wheel_speed[keep], base_angle=out.base_angle[keep],
                        q=out.q[keep], q_ref=out.q_ref[keep], ft_true_B=out.ft_true["B"][keep])
    s, _ = one("N2 名义 40 s，占位传感器", nominal, obs_layer.SensorSpec(), closed_loop.TrackerConfig(observer_bandwidth=20.0))
    rows.append(s)

    half = 0.3e-3
    for speed in (0.1e-3, 0.25e-3, 0.45e-3, 1.0e-3):
        duration = round(1.875 * 2 * half / speed, 3)
        ref = insertion_scan.straight_insertion(plant, GEOM, duration=duration, dt=PERIOD, start=-half, stop=half, hold=1.5)
        s, out = one("T 触底 %.2f mm/s" % (speed * 1e3), ref, obs_layer.SensorSpec.ideal(),
                     extra={"touchdown_speed_nominal_mm_s": speed * 1e3, "overtravel_mm": half * 1e3})
        k = int(np.flatnonzero(out.axial_peak > 0.0)[0])
        s["touchdown_speed_measured_mm_s"] = float((out.rel_pos[k, 1] - out.rel_pos[k - 1, 1]) / PERIOD * 1e3)
        rows.append(s)

    (results / "closed_loop_nominal.json").write_text(json.dumps({
        "what": "动态闭环（接触、观测层、安全层同在一个仿真里）的名义插装与触底算例",
        "control_period_s": PERIOD, "sim_step_s": STEP,
        "contact_law": {"stiffness_N_m": law.stiffness, "damping_Ns_m": law.damping, "mu": law.mu},
        "tracker": {"gains": closed_loop.TrackerConfig().gains, "attitude_gains": closed_loop.TrackerConfig().attitude_gains,
                    "note": "基线跟踪律，不是论文的控制器"},
        "s29_record": S29_RECORD, "frozen_assets_sha256": frozen.PINNED_SHA256, "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")

    head = ("算例", "轴向峰值 N", "径向峰值 N", "停稳轴向 N", "停稳径向 N", "接触部位", "孔内偏心 µm", "孔内倾斜 °", "跟踪误差 µrad",
            "星体转角 µrad", "轮力矩峰 %", "顶上的约束", "角动量漂移")
    print(" | ".join(head))
    for s in rows:
        active = "、".join("%s %.0f%%" % (k, 100 * v) for k, v in s["active_fraction"].items()) or "无"
        print(" | ".join((
            s["case"], "%.4f" % s["axial_max_N"], "%.5f" % s["radial_max_N"], "%.5f" % s["axial_end_N"], "%.6f" % s["radial_end_N"],
            "、".join(s["features"]) or "无", "%.2f" % (1e6 * s["lateral_max_inside_m"]), "%.4f" % s["tilt_max_inside_deg"],
            "%.1f" % (1e6 * s["tracking_error_max_rad"]), "%.1f" % (1e6 * s["base_angle_max_rad"]),
            "%.1f" % (100 * s["wheel_torque_peak_Nm"] / params.WHEEL_TORQUE_MAX_NM), active, "%.1e" % s["momentum_drift_Nms"])))


if __name__ == "__main__":
    main()
