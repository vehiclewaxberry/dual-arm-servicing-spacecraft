"""“关节力矩也把接触力抵掉”那种基线（contact_ft="full"）的到位，对接触刚度的敏感性。

用法   python -B -X utf8 scripts/ft_full_stiffness_check.py [--workers 2]
输出   results/ft_full_stiffness_check.json 和屏幕上的几行。只读冻结资产；1e6 N/m 那一档步长 0.05 ms，要十几分钟。

为什么要看：这种基线下唯一的平衡点是跟踪误差为零，销被压到参考线上。参考线带着初始误差（0.1 mm、0.25°），
歪着的销肩外缘先碰端面，要走到参考线就得把销肩压进端面里。模型里的接触是罚函数弹簧（刚度是待补的假设值），
压进去多深由几何定，所以力 ≈ 刚度 × 压入量，跟刚度成正比；“到位”判据（端面最浅处 ≥ 12.000 mm）是靠压进去才满足的。
这里取九格里最容易的一个算例（间隙 0.20 mm、误差 0.1 mm / 0.25°、偏向 0°、歪向 0°），换三档刚度。
阻尼按阻尼比不变跟着改（∝ 刚度的平方根）。
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import concurrent.futures  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s29core import baseline_grid, closed_loop, frozen, obs_layer, params, peg_hole, s29_model, safety_qp, wheels  # noqa: E402

PERIOD = 1.0e-3
DURATION, HOLD = 40.0, 5.0
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T
CLEARANCE = 0.20e-3
CASE = baseline_grid.ErrorCase(*baseline_grid.ERROR_LEVELS[0], 0.0, 0.0)
CASES = ((1.0e5, 2.5e-4), (3.0e5, 1.25e-4), (1.0e6, 5.0e-5))        # (刚度 N/m, 仿真步长 s)


def run_one(task) -> dict:
    stiffness, step = task
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)        # 降一档优先级
    except Exception:
        pass
    t0 = time.time()
    geom = peg_hole.Geometry.s29(CLEARANCE)
    plant = s29_model.build(s29_model.BuildOptions(lock_fingers=True, timestep=step, visual_meshes=False))
    base = peg_hole.Law()
    law = dataclasses.replace(base, stiffness=stiffness, damping=base.damping * np.sqrt(stiffness / base.stiffness))
    ranges = frozen.load_joint_ranges()
    layer = safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(AXES))
    ref = baseline_grid.reference(plant, geom, CASE, duration=DURATION, dt=PERIOD, hold=HOLD)
    rec = closed_loop.run(plant, geom, ref, layer, spec=obs_layer.SensorSpec.ideal(), law=law,
                          config=closed_loop.TrackerConfig(contact_ft="full"))
    limit = plant.model.actuator_ctrlrange[np.r_[plant.arm_act["A"], plant.arm_act["B"]], 1]
    used = np.abs(rec.arm_torque) / limit
    tail = slice(-int(round(baseline_grid.JUDGE_WINDOW / PERIOD)), None)
    center = rec.rel_pos[:, 1] + geom.pin_length * np.cos(rec.tilt)
    shoulder_gap = (geom.pin_length - center) - geom.shoulder_radius * np.sin(rec.tilt)   # 销肩外缘到端面，负的就是压进去了
    row = {"contact_stiffness_N_m": stiffness, "contact_damping_Ns_m": law.damping, "sim_step_s": step}
    row.update(rec.summary())
    row.update(baseline_grid.judge(rec, geom))
    row.update(
        axial_hold_mean_N=float(np.mean(np.abs(rec.contact_force[tail, 1]))),
        shoulder_rim_press_in_end_mm=float(-np.min(shoulder_gap[tail]) * 1e3),
        joint_torque_used_peak=float(used.max()),                        # 关节力矩峰值占各自上限的比例，取最大的那个关节
        joint_torque_at_limit_fraction=float(np.mean(np.any(used >= 1.0 - 1e-9, axis=1))),
        wheel_torque_peak_fraction=float(np.max(np.abs(rec.wheel_torque)) / params.WHEEL_TORQUE_MAX_NM),
        base_angle_max_deg=float(np.degrees(rec.base_angle.max())),
        wall_seconds=round(time.time() - t0, 1),
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, CASES))
    for r in rows:
        print("刚度 %.0e N/m  步长 %.3f ms  %s  端面最浅 %.3f mm  歪 %.3f°  轴向峰 %.2f N  停住时 %.2f N  销肩压进端面 %.3f mm  "
              "关节力矩用到上限的 %.0f%%（顶到上限的时间占 %.1f%%）  告警 %d  用时 %.0f s" % (
                  r["contact_stiffness_N_m"], r["sim_step_s"] * 1e3, r["outcome"], r["face_low_end_mm"], r["tilt_end_deg"],
                  r["axial_max_N"], r["axial_hold_mean_N"], r["shoulder_rim_press_in_end_mm"], 100 * r["joint_torque_used_peak"],
                  100 * r["joint_torque_at_limit_fraction"], r["mujoco_warnings"], r["wall_seconds"]), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "ft_full_stiffness_check.json").write_text(json.dumps({
        "what": "contact_ft=full 的基线在九格最容易的一个算例上换三档接触刚度",
        "case": {"clearance_mm": CLEARANCE * 1e3, "offset_mm": CASE.offset * 1e3, "tilt_deg": float(np.degrees(CASE.tilt)),
                 "offset_dir_deg": 0.0, "lean_dir_deg": 0.0, "duration_s": DURATION, "hold_s": HOLD},
        "limits_N": {"axial": params.CONTACT_FORCE_LIMIT_AXIAL_N, "radial": params.CONTACT_FORCE_LIMIT_RADIAL_N},
        "frozen_assets_sha256": frozen.PINNED_SHA256, "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
