"""刚体质量属性的小工具：平行轴、合并（质量可为负，用来扣除）、主轴分解。"""
from __future__ import annotations

import mujoco
import numpy as np


def rot_from_quat(quat) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, float))
    return out.reshape(3, 3)


def quat_from_rot(rot) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.asarray(rot, float).reshape(9))
    return out


def about_point(mass: float, com, inertia_com, point) -> np.ndarray:
    """对任意点的惯量张量。"""
    r = np.asarray(com, float) - np.asarray(point, float)
    return np.asarray(inertia_com, float) + mass * (np.eye(3) * (r @ r) - np.outer(r, r))


def combine(parts):
    """parts: [(质量, 质心, 对质心惯量), ...]，同一坐标系。质量为负即扣除。返回 (质量, 质心, 对质心惯量)。"""
    mass = sum(p[0] for p in parts)
    com = sum(p[0] * np.asarray(p[1], float) for p in parts) / mass
    inertia = sum(about_point(p[0], p[1], p[2], com) for p in parts)
    return float(mass), com, inertia


def principal(inertia):
    """对称惯量张量 → (主惯量 3, 主轴四元数)。主轴取右手系。"""
    w, v = np.linalg.eigh(np.asarray(inertia, float))
    if np.linalg.det(v) < 0.0:
        v[:, 0] = -v[:, 0]
    return w, quat_from_rot(v)


def model_composite(model, data):
    """整个模型在当前位形下的 (质量, 质心, 对质心惯量)，世界系。data 的运动学须是最新的。"""
    parts = []
    for j in range(1, model.nbody):
        if model.body_mass[j] <= 0.0:
            continue
        a = data.ximat[j].reshape(3, 3)
        parts.append((float(model.body_mass[j]), data.xipos[j].copy(), a @ np.diag(model.body_inertia[j]) @ a.T))
    return combine(parts)
