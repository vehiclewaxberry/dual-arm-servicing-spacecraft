"""三维右手系，列向量。四元数为 [w,x,y,z]，表示局部坐标到惯性坐标的主动旋转。"""
import numpy as np


def skew(a):
    x, y, z = a
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation(axis, angle):
    """Rodrigues 公式。输入 axis 必须是单位轴。"""
    K = skew(axis)
    return np.eye(3) + np.sin(angle)*K + (1.-np.cos(angle))*(K @ K)


def from_rpy(rpy):
    x, y, z = np.eye(3)
    r, p, h = rpy
    return rotation(z, h) @ rotation(y, p) @ rotation(x, r)


def from_quat(q):
    n = np.linalg.norm(q)
    if n < 1.e-12 or not np.isfinite(n):
        raise ValueError("无效四元数")
    K = skew(q[1:]/n)
    return np.eye(3) + (2*q[0]/n)*K + 2*(K @ K)


def quat_rate(q, omega):
    """omega 在惯性系表达，因此角速度四元数左乘 q。"""
    return 0.5*np.r_[-omega @ q[1:], q[0]*omega + skew(omega) @ q[1:]]
