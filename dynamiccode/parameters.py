"""S29-R 数值输入。统一使用 m、kg、s、rad，惯量均绕各体自身质心。"""
from pathlib import Path
import numpy as np
from rotations import from_rpy

DATA = Path(__file__).resolve().parent / 'data'


def table(filename, start, stop):
    return np.loadtxt(DATA / filename, delimiter=',', encoding='utf-8-sig',
                      skiprows=1, usecols=range(start, stop), ndmin=2)


def inertia_matrix(row):
    xx, yy, zz, xy, xz, yz = row
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def load_mass(tier='PREDICTED'):
    """返回质量 m[21]、局部质心 c[21,3]、局部质心惯量 I[21,3,3]。"""
    if tier not in ('BASIC', 'PREDICTED'):
        raise ValueError('tier 只能取 BASIC 或 PREDICTED')
    rows = table(tier.lower()+'.csv', 2, 12)
    if rows.shape != (21, 10) or not np.all(np.isfinite(rows)):
        raise ValueError('刚体参数不完整')
    m = rows[:, 0].copy()
    c = rows[:, 1:4].copy()
    I = np.array([inertia_matrix(a) for a in rows[:, 4:]])
    eig = np.linalg.eigvalsh(I)
    if np.any(m <= 0) or np.any(eig <= 0) or np.any(eig[:, :2].sum(axis=1) < eig[:, 2]-1.e-14):
        raise ValueError('非物理质量或惯量')
    return m, c, I


# 两种质量版本共用几何。第 0 行是基座，1..10 是 A 臂，11..20 是 B 臂，
# 21 和 22 仅为工具中心点，无独立的惯量或自由度。
g = np.vstack((np.zeros(12), table('joints.csv', 3, 15)))
parent = g[:, 0].astype(int)
kind = g[:, 1].astype(int)             # 0 固定，1 转动，2 移动
index = g[:, 2].astype(int)            # 在 q 中的列，固定变换不使用
index[0] = -1
offset = g[:, 3:6]                     # 父系描述的零位平移
R0 = np.array([from_rpy(a) for a in g[:, 6:9]])
axis = g[:, 9:12]                      # 关节局部坐标轴
if not np.array_equal(index[kind != 0], np.arange(16)):
    raise ValueError('关节顺序错误')
if np.any(parent[1:] >= np.arange(1, len(parent))):
    raise ValueError('刚体树必须按父体在前排列')
limits = np.genfromtxt(DATA/'joints.csv', delimiter=',', skip_header=1,
                       usecols=(15,16,17), encoding='utf-8-sig')[kind[1:] != 0]
lower, upper, effort = limits.T
arm = index[kind == 1]                 # 12 个关节，顺序 A1..6，B1..6
finger = index[kind == 2]              # 4 个夹指，顺序 Ag1, Ag2, Bg1, Bg2
poses = table('poses.csv', 1, 17)      # 10 组姿态表，角度已换算为 rad
park, service = table('keyframes.csv', 1, 17)   # XML 高精度关键帧


def check_limits(q):
    if (np.shape(q) != (16,) or not np.isfinite(q).all() or
            np.any(q < lower-1.e-12) or np.any(q > upper+1.e-12)):
        raise ValueError('关节越界或数值无效，停止计算，不截断轨迹')
