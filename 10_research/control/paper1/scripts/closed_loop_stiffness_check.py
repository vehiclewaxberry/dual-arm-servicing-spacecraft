"""触底峰值力对接触刚度的敏感性：同一个触底算例（0.45 mm/s，压过头 0.3 mm，停 1.5 s），换三档接触刚度。

用法   python -B -X utf8 scripts/closed_loop_stiffness_check.py
输出   results/closed_loop_stiffness_check.json。

接触刚度是占位值（peg_hole.Law），没有实物数据。阻尼按阻尼比不变跟着改（∝ 刚度的平方根）。
刚度取 1e6 N/m 时仿真步长降到 0.05 ms（步长判据见 PegHoleContact.step_numbers）。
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

from s29core import closed_loop, frozen, insertion_scan, obs_layer, params, peg_hole, s29_model, safety_qp, wheels  # noqa: E402

PERIOD = 1.0e-3
GEOM = peg_hole.Geometry.s29()
AXES = np.array([params.WHEEL_AXES_BODY[w] for w in params.WHEEL_NAMES]).T
SPEED, HALF = 0.45e-3, 0.3e-3
CASES = ((1.0e4, 2.5e-4), (1.0e5, 2.5e-4), (1.0e6, 5.0e-5))        # (刚度 N/m, 仿真步长 s)


def main() -> None:
    ranges = frozen.load_joint_ranges()
    base = peg_hole.Law()
    rows = []
    for stiffness, step in CASES:
        t0 = time.time()
        plant = s29_model.build(s29_model.BuildOptions(lock_fingers=True, timestep=step))
        law = dataclasses.replace(base, stiffness=stiffness, damping=base.damping * np.sqrt(stiffness / base.stiffness))
        ref = insertion_scan.straight_insertion(plant, GEOM, duration=round(1.875 * 2 * HALF / SPEED, 3), dt=PERIOD,
                                                start=-HALF, stop=HALF, hold=1.5)
        layer = safety_qp.SafetyLayer(ranges["wire_min"], ranges["wire_max"], wheels.WheelArray(AXES))
        out = closed_loop.run(plant, GEOM, ref, layer, spec=obs_layer.SensorSpec.ideal(), law=law)
        s = out.summary()
        s.update(contact_stiffness_N_m=stiffness, contact_damping_Ns_m=law.damping, sim_step_s=step,
                 wall_seconds=round(time.time() - t0, 1), tilt_end_deg=float(np.degrees(out.tilt[-1])))
        rows.append(s)
        print("刚度 %.0e N/m  步长 %.2f ms  轴向峰值 %.4f N  径向峰值 %.5f N  停稳轴向 %.5f N  角动量漂移 %.1e  用时 %.0f s" % (
            stiffness, step * 1e3, s["axial_max_N"], s["radial_max_N"], s["axial_end_N"], s["momentum_drift_Nms"], s["wall_seconds"]), flush=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "closed_loop_stiffness_check.json").write_text(json.dumps({
        "what": "触底 0.45 mm/s、压过头 0.3 mm 的算例换三档接触刚度",
        "touchdown_speed_mm_s": SPEED * 1e3, "overtravel_mm": HALF * 1e3, "frozen_assets_sha256": frozen.PINNED_SHA256, "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
