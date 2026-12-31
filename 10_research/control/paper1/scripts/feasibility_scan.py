"""名义插装（S00 → ST16，40 mm）上四组约束的联合可行性扫描。

用法   python -B -X utf8 scripts/feasibility_scan.py
输出   results/feasibility_scan.json 和屏幕上的表。只读冻结资产，不写别处。

每一行是一次运动学滚动（insertion_scan.rollout）：关节加速度理想跟踪、姿态理想保持、飞轮无摩擦。
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s29core import frozen, insertion_scan, params, peg_hole, s29_model, safety_qp, wheels  # noqa: E402

DEG = np.pi / 180.0
PERIOD = 0.01                                   # 控制周期，s
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T
GEOM = peg_hole.Geometry.s29()


def main() -> None:
    plant = s29_model.build(s29_model.BuildOptions(lock_fingers=True))      # 夹持时两指不动；影响接触前限速用的等效质量
    ranges = frozen.load_joint_ranges()
    references = {}

    def reference(duration):
        if duration not in references:
            references[duration] = insertion_scan.straight_insertion(plant, GEOM, duration, PERIOD)
        return references[duration]

    def run(name, duration, wheel_kw=None, preload=0.0, margin_deg=0.0, stiffness=None):
        array = wheels.WheelArray(AXES, **(wheel_kw or {}))
        layer = safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], array,
                                      safety_qp.Config(joint_margin=margin_deg * DEG))
        law = peg_hole.Law() if stiffness is None else dataclasses.replace(peg_hole.Law(), stiffness=stiffness)
        ref = reference(duration)
        start = np.zeros(4)
        if preload:
            free = insertion_scan.rollout(plant, safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], array), GEOM, ref, law=law)
            worst = int(np.argmax(np.max(np.abs(free.wheel_momentum), axis=0)))
            at = int(np.argmax(np.abs(free.wheel_momentum[:, worst])))
            start[worst] = np.sign(free.wheel_momentum[at, worst]) * preload * 0.8 * array.omega_max
        s = insertion_scan.rollout(plant, layer, GEOM, ref, wheel_speed0=start, law=law).summary()
        s.update(case=name, duration_s=duration, mean_speed_mm_s=40.0 / duration, preload_of_barrier=preload,
                 joint_margin_pad_deg=margin_deg, wheel=wheel_kw or {}, contact_stiffness_N_m=2.0 * law.stiffness)
        return s

    t0 = time.time()
    rows = []
    for duration in (40.0, 20.0, 10.0, 8.0, 7.0, 5.0, 2.0, 1.0):
        rows.append(run("名义", duration))
    for preload in (0.5, 0.9, 0.99):
        for duration in (40.0, 5.0):
            rows.append(run("最吃力的轮预载到屏障的 %.0f %%" % (100 * preload), duration, preload=preload))
    for duration in (40.0, 5.0, 2.0):
        rows.append(run("满速力矩降到一半（k_fs 0.5）", duration, wheel_kw={"k_fullspeed": 0.5}))
        rows.append(run("转子惯量取下限", duration, wheel_kw={"J_w": params.ROTOR_INERTIA_KGM2["lower"]}))
    for pad in (1.0, 2.0, 2.5):
        rows.append(run("线束范围再收 %.1f°" % pad, 40.0, margin_deg=pad))
    for duration in (40.0, 5.0):
        rows.append(run("接触刚度取 10 倍", duration, stiffness=1.0e6))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "feasibility_scan.json").write_text(json.dumps({
        "what": "S00→ST16 名义插装上四组约束的联合可行性（运动学滚动）",
        "control_period_s": PERIOD, "frozen_assets_sha256": frozen.PINNED_SHA256, "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")

    head = ("算例", "时长 s", "峰速 mm/s", "可行", "顶上的约束（占时）", "QP 改动 rad/s²", "跟踪误差 °", "横向偏离 mm", "末端偏差 mm",
            "轮力矩峰 %", "轮转速峰 %", "线束余量 °", "松弛量")
    print(" | ".join(head))
    for s in rows:
        active = "、".join("%s %.0f%%" % (k, 100 * v) for k, v in s["active_fraction"].items()) or "无"
        print(" | ".join((
            s["case"], "%g" % s["duration_s"], "%.2f" % (1.875 * s["mean_speed_mm_s"]), "%.0f%%" % (100 * s["feasible_fraction"]),
            active, "%.2e" % s["qp_deviation_max"], "%.4f" % (s["tracking_error_max_rad"] / DEG),
            "%.4f" % (1e3 * s["lateral_deviation_max_m"]),
            "%.4f" % (1e3 * s["final_rel_pos_error_m"]), "%.1f" % (100 * s["wheel_torque_peak_Nm"] / params.WHEEL_TORQUE_MAX_NM),
            "%.1f" % (100 * s["wheel_speed_peak_fraction"]), "%.3f" % (s["joint_margin_min_rad"] / DEG),
            "、".join("%s %.2e" % (k, v) for k, v in s["slack_max"].items() if v > 1e-7) or "0")))
    print("用时 %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
