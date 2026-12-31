"""九格基线表：三档初始误差 × 三档间隙，每格八个误差方向，基线跟踪律走名义参考（40 s，到位后停 5 s）。

用法   python -B -X utf8 scripts/baseline_grid.py [--workers 6] [--kp 25 --kd 10] [--sensors ideal]
                                                                       [--contact-ft off|wheels|full] [--overtravel-mm 0]
                                                                       [--only c050_e3,c200_e1] [--tag 名字]
       --contact-ft 是腕部力传感器的用法（见 s29core/closed_loop.py 开头）：off 不用；wheels 只用来把飞轮力矩算对；
       full 关节力矩也把接触力抵掉。
输出   results/baseline_grid/<tag>/runs/<算例>.json     每个算例一行（已有就跳过，可以断了再跑）
       results/baseline_grid/<tag>/traces/<算例>.npz    每 10 ms 一个点的轨迹
       results/baseline_grid_<tag>.json、_CN.md          九格汇总（加 --report 只汇总已有结果，不跑算例）
只读冻结资产。算例与判据的定义在 s29core/baseline_grid.py。基线跟踪律不是论文的控制器。
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import concurrent.futures  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s29core import baseline_grid, closed_loop, frozen, obs_layer, params, peg_hole, s29_model, safety_qp, wheels  # noqa: E402

PERIOD, STEP = 1.0e-3, 2.5e-4
DURATION, HOLD = 40.0, 5.0
DEG = baseline_grid.DEG
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T


def _low_priority() -> None:
    """工作进程降一档优先级，免得挤占这台机器上别的事。"""
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)        # BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


def run_job(task: dict) -> dict:
    out_dir = pathlib.Path(task["out_dir"])
    path = out_dir / "runs" / (task["name"] + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    t0 = time.time()
    case = baseline_grid.ErrorCase(task["offset"], task["tilt"], task["offset_dir"], task["lean_dir"])
    geom = peg_hole.Geometry.s29(task["clearance"])
    plant = s29_model.build(s29_model.BuildOptions(lock_fingers=True, timestep=STEP, visual_meshes=False))
    ranges = frozen.load_joint_ranges()
    layer = safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(AXES))
    ref = baseline_grid.reference(plant, geom, case, duration=task["duration"], dt=PERIOD, hold=task["hold"],
                                  stop=task.get("stop", 0.0))
    ideal = task["sensors"] == "ideal"
    config = closed_loop.TrackerConfig(gains=(task["kp"], task["kd"]), observer_bandwidth=None if ideal else 20.0,
                                       contact_ft=task.get("contact_ft", "off"))
    rec = closed_loop.run(plant, geom, ref, layer, spec=obs_layer.SensorSpec.ideal() if ideal else obs_layer.SensorSpec(),
                          seed=task["seed"], config=config)
    tail = slice(-int(round(baseline_grid.JUDGE_WINDOW / PERIOD)), None)
    rot_end, _ = peg_hole.relative_pose(plant, geom, _data_at(plant, rec.q[-1]))
    tip_end = rec.rel_pos[-1] + geom.pin_length * rot_end[:, 1]
    row = {
        "name": task["name"], "cell": task["cell"], "clearance_mm": task["clearance"] * 1e3, "level": task["level"],
        "offset_mm": case.offset * 1e3, "tilt_deg": case.tilt / DEG, "offset_dir_deg": case.offset_dir / DEG,
        "lean_dir_deg": case.lean_dir / DEG, "kp": task["kp"], "kd": task["kd"], "sensors": task["sensors"], "seed": task["seed"],
        "overtravel_mm": task.get("stop", 0.0) * 1e3, "contact_ft": task.get("contact_ft", "off"),
    }
    row.update(rec.summary())
    row.update(baseline_grid.judge(rec, geom))
    row["wedged"] = bool(row["outcome"] == "inserted_short" and "shoulder" not in set().union(*rec.features[tail])
                         and {"bore_edge", "pin_shank_end"} <= set().union(*rec.features[tail]))   # 两点顶住，销肩没贴上端面
    row.update(
        axial_lag_max_mm=float(np.max(ref.rel_pos[:, 1] - rec.rel_pos[:, 1]) * 1e3),          # 销比参考落后多少（沿孔轴）
        axial_hold_mean_N=float(np.mean(np.abs(rec.contact_force[tail, 1]))),
        radial_hold_mean_N=float(np.mean(np.hypot(rec.contact_force[tail, 0], rec.contact_force[tail, 2]))),
        normal_sum_hold_mean_N=float(np.mean(rec.normal_sum[tail])),
        features_end=sorted(set().union(*rec.features[tail])),
        base_angle_max_deg=float(np.degrees(rec.base_angle.max())),
        contact_seconds=float(np.count_nonzero(np.maximum(rec.axial_peak, rec.radial_peak) > 0.0) * PERIOD),
        root_offset_end_mm=float(np.hypot(rec.rel_pos[-1, 0], rec.rel_pos[-1, 2]) * 1e3),
        tip_offset_end_mm=float(np.hypot(tip_end[0], tip_end[2]) * 1e3),
        two_point_tilt_limit_deg=float(peg_hole.two_point_tilt(geom, geom.pin_length) / DEG),  # 插到底时销在孔里最多能歪多少
        wheel_torque_peak_fraction=float(np.max(np.abs(rec.wheel_torque)) / params.WHEEL_TORQUE_MAX_NM),
        wall_seconds=round(time.time() - t0, 1),
    )
    step = 10
    names = sorted(set().union(*rec.features))
    mask = np.array([sum(1 << names.index(f) for f in fs) for fs in rec.features[::step]], dtype=np.int32)
    n = (len(rec.axial_peak) // step) * step
    (out_dir / "traces").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "traces" / (task["name"] + ".npz"), t=rec.t[::step], rel_pos=rec.rel_pos[::step], rel_pos_ref=ref.rel_pos[::step],
        tilt=rec.tilt[::step], contact_force=rec.contact_force[::step], contact_point=rec.contact_point[::step],
        normal_sum=rec.normal_sum[::step], normal_sum_peak=rec.normal_sum_peak[:n].reshape(-1, step).max(axis=1),
        axial_peak=rec.axial_peak[:n].reshape(-1, step).max(axis=1), radial_peak=rec.radial_peak[:n].reshape(-1, step).max(axis=1),
        q_error=(rec.q - rec.q_ref)[::step], wheel_speed=rec.wheel_speed[::step], base_angle=rec.base_angle[::step],
        feature_mask=mask, feature_names=np.array(names))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")
    tmp.replace(path)
    return row


def _data_at(plant, q):
    import mujoco
    d = plant.new_data("SERVICE_START")
    d.qpos[np.r_[plant.arm_qpos["A"], plant.arm_qpos["B"]]] = q
    mujoco.mj_forward(plant.model, d)
    return d


def from_trace(out_dir: pathlib.Path, row: dict) -> dict:
    """从存下来的轨迹补三个量：评判窗口里销停住没有、深度和倾斜还变多少、星体还转多少。轨迹不在就原样返回。"""
    f = out_dir / "traces" / (row["name"] + ".npz")
    if not f.exists():
        return row
    geom = peg_hole.Geometry.s29()
    with np.load(f) as z:
        t, tilt = z["t"], z["tilt"]
        depth = z["rel_pos"][:, 1] + geom.pin_length * np.cos(tilt)
        turn = float(np.degrees(np.ptp(z["base_angle"][t >= t[-1] - baseline_grid.JUDGE_WINDOW - 1e-9])))
    out = dict(row)
    out.update(baseline_grid.settle(t, depth, tilt), base_turn_last_deg=turn)
    return out


def aggregate(rows: list) -> list:
    cells = []
    for clearance in baseline_grid.CLEARANCES:
        for level, (offset, tilt) in enumerate(baseline_grid.ERROR_LEVELS, start=1):
            mine = [r for r in rows if r["cell"] == "c%03d_e%d" % (round(clearance * 1e6), level)]
            if not mine:
                continue
            seated = [r for r in mine if r["seated"]]
            cells.append({
                "cell": mine[0]["cell"], "clearance_mm": clearance * 1e3, "offset_mm": offset * 1e3, "tilt_deg": tilt / DEG,
                "runs": len(mine),
                "success": sum(r["success"] for r in mine),
                "force_fail": sum(not r["force_ok"] for r in mine),
                "relaxed": sum(not r["constraints_ok"] for r in mine),
                # 2026-12-31 傍晚以前跑的算例没记告警数：那些格填 None，表里写“未记”
                "warned": sum(bool(r["mujoco_warnings"]) for r in mine) if all("mujoco_warnings" in r for r in mine) else None,
                "seated": len(seated),
                "inserted_short": sum(r["outcome"] == "inserted_short" for r in mine),
                "outside": sum(r["outcome"] == "outside" for r in mine),
                "wedged": sum(r["wedged"] for r in mine),
                "not_settled": sum(not r.get("settled", True) for r in mine),
                "depth_change_last_mm_max": max(r.get("depth_change_mm", 0.0) for r in mine),
                "tilt_change_last_deg_max": max(r.get("tilt_change_deg", 0.0) for r in mine),
                "base_turn_last_deg_max": max(r.get("base_turn_last_deg", 0.0) for r in mine),
                "normal_sum_max_N": max(r["normal_sum_max_N"] for r in mine),
                "normal_single_max_N": max(r["normal_single_max_N"] for r in mine),
                "normal_sum_hold_mean_N_max": max(r["normal_sum_hold_mean_N"] for r in mine),
                "base_angle_max_deg": max(r["base_angle_max_deg"] for r in mine),
                "face_low_end_mm_min": min(r["face_low_end_mm"] for r in mine),
                "face_low_end_mm_median": float(np.median([r["face_low_end_mm"] for r in mine])),
                "tilt_end_deg_max": max(r["tilt_end_deg"] for r in mine),
                "tilt_end_deg_median": float(np.median([r["tilt_end_deg"] for r in mine])),
                "seat_time_s_max": max((r["seat_time_s"] for r in seated), default=None),
                "axial_max_N": max(r["axial_max_N"] for r in mine),
                "radial_max_N": max(r["radial_max_N"] for r in mine),
                "axial_hold_mean_N_max": max(r["axial_hold_mean_N"] for r in mine),
                "radial_hold_mean_N_max": max(r["radial_hold_mean_N"] for r in mine),
                "axial_lag_max_mm": max(r["axial_lag_max_mm"] for r in mine),
                "force_ok": all(r["force_ok"] for r in mine),
                "constraints_ok": all(r["constraints_ok"] for r in mine),
                "wheel_torque_peak_fraction": max(r["wheel_torque_peak_fraction"] for r in mine),
                "wheel_speed_peak_fraction": max(r["wheel_speed_peak_fraction"] for r in mine),
                "base_angle_max_rad": max(r["base_angle_max_rad"] for r in mine),
                "momentum_drift_Nms": max(r["momentum_drift_Nms"] for r in mine),
                "active": sorted(set().union(*(r["active_fraction"].keys() for r in mine))),
                "features": sorted(set().union(*(r["features"] for r in mine))),
                "two_point_tilt_limit_deg": mine[0]["two_point_tilt_limit_deg"],
            })
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--kp", type=float, default=closed_loop.TrackerConfig().gains[0])
    ap.add_argument("--kd", type=float, default=closed_loop.TrackerConfig().gains[1])
    ap.add_argument("--sensors", choices=("ideal", "placeholder"), default="ideal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="", help="只跑名字里含这些子串的算例，逗号分隔")
    ap.add_argument("--tag", default="")
    ap.add_argument("--duration", type=float, default=DURATION, help="参考走完 40 mm 的时间，s（缺省是名义的 40 s）")
    ap.add_argument("--hold", type=float, default=HOLD, help="到位后停住的时间，s")
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--overtravel-mm", type=float, default=0.0, help="参考终点压过端面多少，mm（名义是 0）")
    ap.add_argument("--report", action="store_true", help="不跑算例，只把已有的结果汇总成表")
    ap.add_argument("--contact-ft", choices=closed_loop.CONTACT_FT_MODES, default="off", help="腕部力传感器的用法")
    args = ap.parse_args()
    tag = args.tag or ("kp%g_%s" % (args.kp, args.sensors) + ("_over%g" % args.overtravel_mm if args.overtravel_mm else "")
                       + ("_ft-%s" % args.contact_ft if args.contact_ft != "off" else ""))
    out_root = pathlib.Path(args.out_root)
    out_dir = out_root / "baseline_grid" / tag
    picks = [s for s in args.only.split(",") if s]
    jobs = [j for j in baseline_grid.grid() if not picks or any(p in j.name for p in picks)]
    tasks = [dict(name=j.name, cell=j.cell, clearance=j.clearance, level=j.level, offset=j.case.offset, tilt=j.case.tilt,
                  offset_dir=j.case.offset_dir, lean_dir=j.case.lean_dir, kp=args.kp, kd=args.kd, sensors=args.sensors,
                  seed=args.seed, duration=args.duration, hold=args.hold, stop=args.overtravel_mm * 1e-3,
                  contact_ft=args.contact_ft, out_dir=str(out_dir))
             for j in jobs]
    if args.report:
        rows = [json.loads(f.read_text(encoding="utf8")) for f in sorted((out_dir / "runs").glob("*.json"))]
        finish(out_root, tag, [r for r in rows if not picks or any(p in r["name"] for p in picks)])
        return
    print("算例 %d 个，%d 个进程，输出 %s" % (len(tasks), args.workers, out_dir), flush=True)
    t0, rows = time.time(), []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_low_priority) as pool:
        for row in pool.map(run_job, tasks):
            rows.append(row)
            print("  %-20s %-14s 端面最浅 %7.3f mm  歪 %.3f°  轴向峰 %.4f N  径向峰 %.4f N  用时 %4.0f s  （累计 %.0f s）" % (
                row["name"], row["outcome"], row["face_low_end_mm"], row["tilt_end_deg"], row["axial_max_N"], row["radial_max_N"],
                row["wall_seconds"], time.time() - t0), flush=True)
    finish(out_root, tag, rows)


OUTCOME_CN = {"seated": "到位", "inserted_short": "进孔未到位", "outside": "没进孔"}
FT_CN = {"off": "不用", "wheels": "只用来把飞轮力矩算对（关节柔顺不变）", "full": "关节力矩也把接触力抵掉"}


def finish(out_root: pathlib.Path, tag: str, rows: list) -> None:
    """汇总成九格，写 JSON 和中文表。rows 可以不全（没跑完时先看一眼）。"""
    rows = [from_trace(out_root / "baseline_grid" / tag, r) for r in sorted(rows, key=lambda r: r["name"])]
    cells = aggregate(rows)
    law = peg_hole.Law()
    total = len(baseline_grid.grid())
    first = rows[0]
    (out_root / ("baseline_grid_%s.json" % tag)).write_text(json.dumps({
        "what": "九格基线表：三档初始误差 × 三档间隙，每格八个误差方向，基线跟踪律走名义参考",
        "reference": {"total_s": first["duration_s"], "control_period_s": PERIOD, "sim_step_s": STEP},
        "tracker": {"kp": first["kp"], "kd": first["kd"], "sensors": first["sensors"], "seed": first["seed"],
                    "overtravel_mm": first.get("overtravel_mm", 0.0), "contact_ft": first.get("contact_ft", "off"),
                    "note": "基线跟踪律，不是论文的控制器"},
        "contact_law": {"stiffness_N_m": law.stiffness, "damping_Ns_m": law.damping, "mu": law.mu},
        "criteria": {"seat_depth_mm": baseline_grid.SEAT_DEPTH * 1e3, "judge_window_s": baseline_grid.JUDGE_WINDOW,
                     "axial_limit_N": params.CONTACT_FORCE_LIMIT_AXIAL_N, "radial_limit_N": params.CONTACT_FORCE_LIMIT_RADIAL_N,
                     "settle_depth_tol_mm": baseline_grid.SETTLE_DEPTH_TOL * 1e3,
                     "settle_tilt_tol_deg": baseline_grid.SETTLE_TILT_TOL / DEG,
                     "source": "项目 S29 insert.json：criterion_mm、limits、hold.judged.full_face_*；停住的容差是自取"},
        "directions": {"offset_dirs_deg": baseline_grid.OFFSET_DIRS_DEG, "lean_relative_deg": baseline_grid.LEAN_RELATIVE_DEG},
        "runs_done": len(rows), "runs_total": total, "complete": len(rows) == total,
        "frozen_assets_sha256": frozen.PINNED_SHA256, "cells": cells, "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")

    def cell(clearance, level):
        hit = [c for c in cells if c["cell"] == "c%03d_e%d" % (round(clearance * 1e6), level)]
        return hit[0] if hit else None

    levels = list(enumerate(baseline_grid.ERROR_LEVELS, start=1))
    head = "| 径向间隙 | " + " | ".join("误差 %.1f mm / %.2f°" % (o * 1e3, t / DEG) for _, (o, t) in levels) + " |"
    rule = "|---|" + "---|" * len(levels)

    def block(title, fmt):
        out = ["**%s**" % title, "", head, rule]
        for clearance in baseline_grid.CLEARANCES:
            cs = [cell(clearance, level) for level, _ in levels]
            out.append("| %.2f mm | " % (clearance * 1e3) + " | ".join("—" if c is None else fmt(c) for c in cs) + " |")
        return out + [""]

    md = ["# 九格基线表（%s）" % tag, "",
          "基线跟踪律 kp %g /s²、kd %g /s，传感器：%s，参考终点压过端面 %g mm，腕部力传感器：%s。已跑 %d / %d 个算例。" % (
              first["kp"], first["kd"], "理想" if first["sensors"] == "ideal" else "占位指标", first.get("overtravel_mm", 0.0),
              FT_CN[first.get("contact_ft", "off")], len(rows), total),
          "每格八个误差方向（销尖偏向 ±x、±z，销尖歪向与偏移同向或反向）。到位判据：最后 %g s 里销端面最浅一点都在 %.3f mm 以深。" % (
              baseline_grid.JUDGE_WINDOW, baseline_grid.SEAT_DEPTH * 1e3), ""]
    md += block("到位的算例数 / 进孔未到位（其中两点顶住、销肩没贴上端面的）/ 没进孔",
                lambda c: "%d / %d（%d）/ %d" % (c["seated"], c["inserted_short"], c["wedged"], c["outside"]))
    md += block("算成功的（到位、合力不超限、安全层没让步）/ 合力超限的（轴向 > 20 N 或径向 > 6 N）/ 安全层让过步的 / 仿真器告过警的",
                lambda c: "%d / %d / %d / %s" % (c["success"], c["force_fail"], c["relaxed"],
                                                 "未记" if c["warned"] is None else "%d" % c["warned"]))
    md += block("停稳后销端面最浅一点的深度，mm（八个方向里最差 / 中位；要 ≥ 12.000）",
                lambda c: "%.3f / %.3f" % (c["face_low_end_mm_min"], c["face_low_end_mm_median"]))
    md += block("停稳后销的倾斜，°（最大 / 中位）", lambda c: "%.3f / %.3f" % (c["tilt_end_deg_max"], c["tilt_end_deg_median"]))
    md += block("接触合力峰值，N（轴向 / 径向；上限 20 / 6，S29 的判法按合力）", lambda c: "%.4f / %.4f" % (c["axial_max_N"], c["radial_max_N"]))
    md += block("各接触点法向力，N（法向力之和的峰值 / 单点峰值 / 停稳后法向力之和；两点顶住时合力里看不出来）",
                lambda c: "%.3f / %.3f / %.3f" % (c["normal_sum_max_N"], c["normal_single_max_N"], c["normal_sum_hold_mean_N_max"]))
    md += block("停稳后的接触力，N（轴向 / 径向，最后 1 s 平均，八个方向里最大）",
                lambda c: "%.4f / %.4f" % (c["axial_hold_mean_N_max"], c["radial_hold_mean_N_max"]))
    md += block("销比参考最多落后多少，mm（沿孔轴）", lambda c: "%.2f" % c["axial_lag_max_mm"])
    md += block("最后 %g s 里还没停住的算例数 / 深度最多还变多少 mm / 倾斜最多还变多少 °（没停住的，上面“停稳后”的数只是记录结束时的数）"
                % baseline_grid.JUDGE_WINDOW,
                lambda c: "%d / %.3f / %.3f" % (c["not_settled"], c["depth_change_last_mm_max"], c["tilt_change_last_deg_max"]))
    md += block("飞轮力矩峰值占上限 % / 飞轮转速峰值占上限 %（安全层限在 80）/ 安全层顶上的约束 / 有没有让步",
                lambda c: "%.1f / %.1f / %s / %s" % (100 * c["wheel_torque_peak_fraction"], 100 * c["wheel_speed_peak_fraction"],
                                                     "、".join(c["active"]) or "无", "没有" if c["constraints_ok"] else "有"))
    md += block("星体姿态最大偏转 ° / 最后 %g s 里还转了多少 °" % baseline_grid.JUDGE_WINDOW,
                lambda c: "%.2f / %.3f" % (c["base_angle_max_deg"], c["base_turn_last_deg_max"]))
    md += ["**逐个算例**", "",
           "| 算例 | 间隙 mm | 销尖偏移 mm | 倾斜 ° | 偏向 ° | 歪向 ° | 结果 | 端面最浅 mm | 停稳倾斜 ° | 进孔时刻 s | 到位时刻 s | 轴向峰 N | 径向峰 N | 法向力之和峰 N | 停稳轴向 N | 停稳径向 N | 停稳法向力之和 N | 停稳时接触部位 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| %s | %.2f | %.1f | %.2f | %.0f | %.0f | %s | %.3f | %.3f | %s | %s | %.4f | %.4f | %.3f | %.4f | %.4f | %.3f | %s |" % (
            r["name"], r["clearance_mm"], r["offset_mm"], r["tilt_deg"], r["offset_dir_deg"], r["lean_dir_deg"],
            OUTCOME_CN[r["outcome"]], r["face_low_end_mm"], r["tilt_end_deg"],
            "—" if r["entered_s"] is None else "%.2f" % r["entered_s"], "—" if r["seat_time_s"] is None else "%.2f" % r["seat_time_s"],
            r["axial_max_N"], r["radial_max_N"], r["normal_sum_max_N"], r["axial_hold_mean_N"], r["radial_hold_mean_N"],
            r["normal_sum_hold_mean_N"], "、".join(r["features_end"]) or "无"))
    (out_root / ("baseline_grid_%s_CN.md" % tag)).write_text("\n".join(md) + "\n", encoding="utf8", newline="\n")
    print("\n".join(md[:md.index("**逐个算例**")]))


if __name__ == "__main__":
    main()
