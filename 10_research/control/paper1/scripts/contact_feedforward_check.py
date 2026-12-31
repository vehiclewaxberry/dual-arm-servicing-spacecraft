"""销被顶住时，基线跟踪律给飞轮的力矩对不对。

用法   python -B -X utf8 scripts/contact_feedforward_check.py
输出   results/contact_feedforward_check.json 和屏幕上的几行。只读冻结资产，约五分钟。

基线按“下发的关节加速度”算飞轮力矩（A τ = −(H q̈ + Ḣ q̇ + T_att)）。销肩压在端面上、参考又压过头时，
下发的加速度是 kp·e，不为零，而关节实际不动。这个脚本做一个贴端面算例（从离端面 0.3 mm 走到压过头 1.0 mm，
然后停 4 s），看停住以后：下发的加速度、实际的加速度、飞轮力矩、轮速、星体转角。两档增益各一遍。
再用腕部力传感器的两种用法各跑一遍（closed_loop.TrackerConfig.contact_ft）：
  wheels  关节力矩照旧，飞轮力矩按关节实际会有的加速度算；
  full    关节力矩也把接触力抵掉（销会一直往端面里压，接触力随之涨）。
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
OVERTRAVEL = 1.0e-3
WINDOWS = ((3.5, 4.5), (4.5, 5.5), (5.5, 6.5))
CASES = ((25.0, 10.0, "off"), (25.0, 10.0, "wheels"), (25.0, 10.0, "full"), (400.0, 40.0, "off"), (400.0, 40.0, "wheels"))


def main() -> None:
    geom = peg_hole.Geometry.s29()
    axes = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T
    plant = s29_model.build(s29_model.BuildOptions(lock_fingers=True, timestep=STEP, visual_meshes=False))
    ranges = frozen.load_joint_ranges()
    rows = []
    for kp, kd, mode in CASES:
        ref = insertion_scan.straight_insertion(plant, geom, duration=2.5, dt=PERIOD, start=-0.3e-3, stop=OVERTRAVEL, hold=4.0)
        layer = safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(axes))
        t0 = time.time()
        out = closed_loop.run(plant, geom, ref, layer, spec=obs_layer.SensorSpec.ideal(),
                              config=closed_loop.TrackerConfig(gains=(kp, kd), contact_ft=mode))
        actual = np.diff(out.q, n=2, axis=0) / PERIOD ** 2                 # 实际关节加速度（真值的二阶差分）
        s = out.summary()
        row = {"kp": kp, "kd": kd, "contact_ft": mode, "wall_seconds": round(time.time() - t0, 1), "windows": [],
               "axial_max_N": s["axial_max_N"], "mujoco_warnings": s["mujoco_warnings"],
               "active_fraction": s["active_fraction"], "feasible_fraction": s["feasible_fraction"],
               "momentum_drift_Nms": s["momentum_drift_Nms"],
               "wheel_torque_peak_fraction": s["wheel_torque_peak_Nm"] / params.WHEEL_TORQUE_MAX_NM,
               "wheel_speed_peak_fraction": s["wheel_speed_peak_fraction"]}
        print("kp %g、kd %g、力传感器 %s（用时 %.0f s）" % (kp, kd, mode, row["wall_seconds"]))
        for a, b in WINDOWS:
            i, j = int(round(a / PERIOD)), int(round(b / PERIOD))
            w = {
                "from_s": a, "to_s": b,
                "commanded_acc_mean_norm_rad_s2": float(np.linalg.norm(out.qdd[i:j].mean(axis=0))),
                "actual_acc_mean_norm_rad_s2": float(np.linalg.norm(actual[i:j].mean(axis=0))),
                "joint_error_mean_norm_rad": float(np.linalg.norm((out.q_ref - out.q)[i:j].mean(axis=0))),
                "wheel_torque_mean_mNm": (1e3 * out.wheel_torque[i:j].mean(axis=0)).tolist(),
                "wheel_speed_change_rad_s": (out.wheel_speed[j] - out.wheel_speed[i]).tolist(),
                "base_angle_deg": [float(np.degrees(out.base_angle[i])), float(np.degrees(out.base_angle[j]))],
                "axial_force_mean_N": float(np.abs(out.contact_force[i:j, 1]).mean()),
            }
            row["windows"].append(w)
            print("  %.1f–%.1f s  下发加速度 %.4f rad/s²  实际 %.5f  飞轮力矩均值 %s mN·m  星体转角 %.3f → %.3f °  轴向力 %.4f N" % (
                a, b, w["commanded_acc_mean_norm_rad_s2"], w["actual_acc_mean_norm_rad_s2"], np.round(w["wheel_torque_mean_mNm"], 3),
                w["base_angle_deg"][0], w["base_angle_deg"][1], w["axial_force_mean_N"]))
        rows.append(row)
    out_file = ROOT / "results" / "contact_feedforward_check.json"
    out_file.write_text(json.dumps({
        "what": "销肩压在端面上、参考压过头时，基线按下发的加速度给飞轮力矩的后果",
        "reference": {"start_mm": -0.3, "overtravel_mm": OVERTRAVEL * 1e3, "move_s": 2.5, "hold_s": 4.0},
        "control_period_s": PERIOD, "sim_step_s": STEP, "frozen_assets_sha256": frozen.PINNED_SHA256, "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")
    print("写到", out_file)


if __name__ == "__main__":
    main()
