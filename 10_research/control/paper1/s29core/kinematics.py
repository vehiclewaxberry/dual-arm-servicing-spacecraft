"""运动学小工具。data 的运动学须是最新的（mj_forward 或 mj_kinematics + mj_comPos 之后）。"""
from __future__ import annotations

import mujoco
import numpy as np


def solve_site(plant, data, arm: str, site_name: str, pos, rot, tol: float = 1e-12, max_iter: int = 60) -> int:
    """只动 arm 臂的六个关节，把站点摆到世界位姿 (pos, rot)；星体、另一臂、速度都不动。
    牛顿迭代，收敛后跑一遍 mj_forward。返回迭代次数，不收敛就报错。"""
    model = plant.model
    sid = model.site(site_name).id
    qadr, dadr = plant.arm_qpos[arm], plant.arm_dof[arm]
    pos, rot = np.asarray(pos, float), np.asarray(rot, float)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    quat, turn = np.zeros(4), np.zeros(3)
    for it in range(max_iter):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        shift = pos - data.site_xpos[sid]
        mujoco.mju_mat2Quat(quat, (rot @ data.site_xmat[sid].reshape(3, 3).T).ravel())
        mujoco.mju_quat2Vel(turn, quat, 1.0)                    # 还差的转动，轴角向量
        if max(np.max(np.abs(shift)), np.max(np.abs(turn))) < tol:
            mujoco.mj_forward(model, data)
            return it
        mujoco.mj_jacSite(model, data, jacp, jacr, sid)
        data.qpos[qadr] += np.linalg.solve(np.vstack([jacp[:, dadr], jacr[:, dadr]]), np.concatenate([shift, turn]))
    raise RuntimeError("solve_site 没有收敛：%s 臂 %s" % (arm, site_name))


def site_jacobian(model, data, site_name: str) -> np.ndarray:
    """站点的 6×nv 雅可比，世界系：前三行线速度，后三行角速度。"""
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, model.site(site_name).id)
    return np.vstack([jacp, jacr])
