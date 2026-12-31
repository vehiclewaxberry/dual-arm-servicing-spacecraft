"""把几组九格基线表并排放在一起（每格一行，每组一列）。只读已有的汇总文件，不跑算例。

用法   python -B -X utf8 scripts/baseline_grid_compare.py --tags kp25_ideal,kp25_ideal_ft-wheels,kp25_ideal_ft-full
                                                                               [--names 不用,只修飞轮,也抵关节] [--out 名字]
输入   results/baseline_grid_<tag>.json（scripts/baseline_grid.py 出的）
输出   results/baseline_grid_compare_<out>_CN.md、.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

# （标题，取值函数）。c 是 scripts/baseline_grid.py 的 aggregate() 给出的一格
TABLES = (
    ("到位 / 算成功（每格 8 个算例；成功 = 到位、合力不超限、安全层没让步）",
     lambda c: "%d / %d" % (c["seated"], c["success"])),
    ("没进孔 / 两点顶住 / 最后 1 s 还没停住 / 合力超限 / 仿真器告警（算例数）",
     lambda c: "%d / %d / %d / %d / %s" % (c["outside"], c["wedged"], c["not_settled"], c["force_fail"],
                                           "未记" if c["warned"] is None else "%d" % c["warned"])),
    ("结束时端面最浅处的深度 mm（到位判据 12.000）：最差 / 中位",
     lambda c: "%.3f / %.3f" % (c["face_low_end_mm_min"], c["face_low_end_mm_median"])),
    ("结束时销的倾斜 °：最大 / 中位",
     lambda c: "%.3f / %.3f" % (c["tilt_end_deg_max"], c["tilt_end_deg_median"])),
    ("接触合力峰值 N：轴向 / 径向（S29 的上限 20 / 6）",
     lambda c: "%.3g / %.3g" % (c["axial_max_N"], c["radial_max_N"])),
    ("停住那 5 s 里合力的平均 N（各算例里最大的）：轴向 / 径向",
     lambda c: "%.3g / %.3g" % (c["axial_hold_mean_N_max"], c["radial_hold_mean_N_max"])),
    ("单个接触点法向力峰值 N / 各接触点法向力之和的峰值 N",
     lambda c: "%.3g / %.3g" % (c["normal_single_max_N"], c["normal_sum_max_N"])),
    ("星体姿态最大偏转 ° / 最后 1 s 里还转了多少 °",
     lambda c: "%.3f / %.4f" % (c["base_angle_max_deg"], c["base_turn_last_deg_max"])),
    ("飞轮力矩峰值占上限 % / 飞轮转速峰值占上限 %（安全层限在 80）",
     lambda c: "%.1f / %.1f" % (100 * c["wheel_torque_peak_fraction"], 100 * c["wheel_speed_peak_fraction"])),
    ("顶到过的约束",
     lambda c: "、".join(c["active"]) or "无"),
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="逗号分开的几组 tag")
    ap.add_argument("--names", default=None, help="逗号分开的列名，缺省用 tag")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tags = args.tags.split(",")
    names = args.names.split(",") if args.names else tags
    if len(names) != len(tags):
        raise SystemExit("--names 的个数要与 --tags 一样")
    data = [json.loads((ROOT / "results" / ("baseline_grid_%s.json" % t)).read_text(encoding="utf8")) for t in tags]
    for t, d in zip(tags, data):
        if not d["complete"]:
            print("注意：%s 只跑了 %d / %d 个算例" % (t, d["runs_done"], d["runs_total"]))
    cells = [c["cell"] for c in data[0]["cells"]]
    by = [{c["cell"]: c for c in d["cells"]} for d in data]
    first = {c["cell"]: c for c in data[0]["cells"]}

    md = ["# 九格基线表对照（%s）" % " 对 ".join(names), "",
          "每格 8 个误差方向。各组的定义见各自的汇总文件：" + "、".join("`results/baseline_grid_%s.json`" % t for t in tags) + "。",
          "数字全是仿真复算结果；接触刚度、摩擦、销肩半径是待补的假设值。", ""]
    out = {"tags": tags, "names": names, "tables": []}
    for title, value in TABLES:
        md += ["**%s**" % title, "", "| 间隙 mm | 初始误差 | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        rows = {}
        for cell in cells:
            vals = [value(b[cell]) if cell in b else "—" for b in by]
            rows[cell] = vals
            md.append("| %.2f | %.1f mm / %.2f° | %s |" % (first[cell]["clearance_mm"], first[cell]["offset_mm"], first[cell]["tilt_deg"], " | ".join(vals)))
        md.append("")
        out["tables"].append({"title": title, "rows": rows})
    name = args.out or "_".join(tags)
    (ROOT / "results" / ("baseline_grid_compare_%s_CN.md" % name)).write_text("\n".join(md), encoding="utf8", newline="\n")
    (ROOT / "results" / ("baseline_grid_compare_%s.json" % name)).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
