"""基线跟踪律在销上的静态柔顺矩阵。

用法   python -B -X utf8 scripts/baseline_compliance.py
输出   results/baseline_compliance.json 和屏幕上的几行。只读冻结资产，几秒钟。

基线跟踪律下发关节加速度 kp·e，再按模型换成关节力矩。销上受一个力 f 时，关节停下来的条件是
kp·e = −(M⁻¹Jᵀf) 的关节分量，所以销相对孔的位移是 C·f，C = J M⁻¹ Jᵀ / kp（J 是销相对孔的 6 维雅可比，
对星体和飞轮的列为零）。C 的非对角项说明：沿孔轴推销，销会不会歪。
"""
from __future__ import annotations

import json
import pathlib
import sys

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s29core import closed_loop, frozen, peg_hole, s29_model  # noqa: E402


def compliance(plant, geom, data, depth: float, kp: float) -> np.ndarray:
    """孔坐标系里，[位移 x y z；转角 x y z] 对 [力 x y z；力矩 x y z]，作用点在孔轴上孔口以下 depth。"""
    m = plant.model
    a, b = plant.part_body["A"], plant.part_body["B"]
    rb = data.xmat[b].reshape(3, 3)
    point = data.xpos[b] + rb @ np.array(geom.datum_b) + rb @ np.array([0.0, depth, 0.0])
    jac = np.zeros((6, m.nv))
    for body, sign in ((a, 1.0), (b, -1.0)):
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, data, jp, jr, point, body)
        jac[:3] += sign * rb.T @ jp
        jac[3:] += sign * rb.T @ jr
    jac = np.ascontiguousarray(jac)
    solved = np.zeros_like(jac)
    mujoco.mj_solveM(m, data, solved, jac)
    return jac @ solved.T / kp


def main() -> None:
    geom = peg_hole.Geometry.s29()
    kp = closed_loop.TrackerConfig().gains[0]
    plant = s29_model.build(s29_model.BuildOptions(lock_fingers=True, visual_meshes=False))
    data = plant.new_data("SERVICE_START")
    plant.set_arms_deg(data, *frozen.load_poses()[frozen.POSE_ST16])
    mujoco.mj_forward(plant.model, data)
    rows = []
    for label, depth in (("孔口中心", 0.0), ("孔内 6 mm", 6.0e-3)):
        c = compliance(plant, geom, data, depth, kp)
        row = {
            "point": label, "depth_mm": depth * 1e3,
            "stiffness_N_m_xyz": (1.0 / np.diag(c)[:3]).tolist(),
            "rotational_stiffness_Nm_rad_xyz": (1.0 / np.diag(c)[3:]).tolist(),
            "tilt_per_axial_newton_rad": {"about_x": float(c[3, 1]), "about_z": float(c[5, 1])},
            "equivalent_lever_arm_mm": {"about_x": float(1e3 * c[3, 1] / c[3, 3]), "about_z": float(1e3 * c[5, 1] / c[5, 5])},
            "compliance_matrix": c.tolist(),
        }
        rows.append(row)
        print("%s：刚度 x/y/z %s N/m；转动刚度绕 x/y/z %s N·m/rad；轴向 1 N → 绕 x %.4f rad、绕 z %.4f rad" % (
            label, np.round(row["stiffness_N_m_xyz"], 2), np.round(row["rotational_stiffness_Nm_rad_xyz"], 4), c[3, 1], c[5, 1]))
    out = ROOT / "results" / "baseline_compliance.json"
    out.write_text(json.dumps({
        "what": "基线跟踪律在销上的静态柔顺矩阵（ST16 位姿，两指锁死），C = J M^-1 J^T / kp",
        "kp": kp, "pose": frozen.POSE_ST16, "frame": "孔坐标系，y 是孔轴",
        "frozen_assets_sha256": frozen.PINNED_SHA256, "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")
    print("写到", out)


if __name__ == "__main__":
    main()
