"""自由漂浮基座与两条机械臂的耦合刚体动力学。无重力、无接触、无阻尼。
r 是机体系原点位置，Q 是 wxyz 四元数，q 是 16 个关节坐标。
u = [v_C(3), omega_C(3), qdot(16)]。v_C 和 omega_C 均用惯性系分量。
"""
import numpy as np
from rotations import from_quat, rotation, skew, quat_rate
from parameters import parent, kind, index, offset, R0, axis, arm, finger, check_limits


def kinematics(r, Q, q, u, c):
    """递推各坐标系位姿、质心雅可比与广义加速度为零时的偏置加速度。
    输出 p,R 为 23 个系原点和转阵。x,Jv,Jw,a,alpha 前 21 行对应各体质心，
    末 2 行对应工具点。所有输出向量均在惯性系。
    """
    n = len(parent)
    p = np.zeros((n, 3))
    R = np.zeros((n, 3, 3))
    Jv = np.zeros((n, 3, 22))
    Jw = np.zeros((n, 3, 22))
    a = np.zeros((n, 3))
    alpha = np.zeros((n, 3))
    p[0], R[0] = r, from_quat(Q)
    Jv[0, :, :3] = np.eye(3)
    Jw[0, :, 3:6] = np.eye(3)

    # 第一遍只处理关节/连杆原点。不能在子体递推前把父体原点换成质心。
    for i in range(1, n):
        j, k = parent[i], index[i]
        R[i] = R[j] @ R0[i]
        d = R[j] @ offset[i]
        s = R[i] @ axis[i]
        if kind[i] == 1:
            R[i] = R[i] @ rotation(axis[i], q[k])
        elif kind[i] == 2:
            d = d + s*q[k]
        p[i] = p[j] + d
        Jv[i] = Jv[j] - skew(d) @ Jw[j]
        Jw[i] = Jw[j]
        W = skew(Jw[j] @ u)
        a[i] = a[j] + skew(alpha[j]) @ d + W @ (W @ d)
        alpha[i] = alpha[j]
        if kind[i] == 1:
            Jw[i, :, 6+k] += s
            alpha[i] += (W @ s)*u[6+k]
        elif kind[i] == 2:
            Jv[i, :, 6+k] += s
            a[i] += 2*(W @ s)*u[6+k]

    # 第二遍从原点移到对应的质心。工具点保持在原点。
    x = p.copy()
    for i in range(len(c)):
        d = R[i] @ c[i]
        x[i] += d
        Jv[i] -= skew(d) @ Jw[i]
        W = skew(Jw[i] @ u)
        a[i] += skew(alpha[i]) @ d + W @ (W @ d)
    return p, R, x, Jv, Jw, a, alpha


def mass_bias(r, Q, q, u, m, c, I):
    """H udot + h = [F_C, M_C, tau]，基座力矩取关于机体系原点 C。"""
    _, R, _, Jv, Jw, a, alpha = kinematics(r, Q, q, u, c)
    n = len(m)
    Jv, Jw = Jv[:n], Jw[:n]
    II = R[:n] @ I @ R[:n].transpose(0, 2, 1)
    w = Jw @ u
    gyro = np.cross(w, (II @ w[:, :, None])[:, :, 0])
    N = (II @ alpha[:n, :, None])[:, :, 0] + gyro
    Vt = Jv.transpose(0, 2, 1)
    Wt = Jw.transpose(0, 2, 1)
    H = (Vt @ (m[:, None, None]*Jv) + Wt @ (II @ Jw)).sum(axis=0)
    h = (Vt @ (m[:, None]*a[:n])[:, :, None] + Wt @ N[:, :, None]).sum(axis=0)
    return H, h[:, 0]


def arm_equations(r, Q, v, omega, theta, dtheta, fingers_m, m, c, I):
    """四指锁定。直接输入两臂 12 个转角与角速度，返回 18 维方程及其基座消元结果。
    theta 顺序为 A1..6, B1..6。fingers_m 按 Ag1,Ag2,Bg1,Bg2 输入。
    """
    if np.shape(theta) != (12,) or np.shape(dtheta) != (12,) or np.shape(fingers_m) != (4,):
        raise ValueError("转角、角速度、指位分别需要 12、12、4 个值")
    q = np.zeros(16)
    q[arm], q[finger] = theta, fingers_m
    check_limits(q)
    u = np.zeros(22)
    u[:3], u[3:6], u[6+arm] = v, omega, dtheta
    H, h = mass_bias(r, Q, q, u, m, c, I)
    free = np.r_[0:6, 6+arm]
    H18, h18 = H[np.ix_(free, free)], h[free]
    Hbb, Hbm, Hmb, Hmm = H18[:6,:6], H18[:6,6:], H18[6:,:6], H18[6:,6:]
    Me = Hmm - Hmb @ np.linalg.solve(Hbb, Hbm)
    he = h18[6:] - Hmb @ np.linalg.solve(Hbb, h18[:6])
    return H18, h18, Me, he


def forward(r, Q, q, u, tau, m, c, I, lock=False):
    """16 个内部广义力，返回基座及全部关节加速度。lock=True 时四指锁定。
    锁定时要求四指速度及输入为零，约束反力由 H @ udot + h 的相应行给出。
    """
    if np.shape(u) != (22,) or np.shape(tau) != (16,):
        raise ValueError('u 需 22 维，tau 需 16 维')
    H, h = mass_bias(r, Q, q, u, m, c, I)
    rhs = np.r_[np.zeros(6), tau] - h
    if not lock:
        return np.linalg.solve(H, rhs)
    if np.any(u[6+finger] != 0) or np.any(tau[finger] != 0):
        raise ValueError('锁指工况要求夹指速度和驱动输入均为零')
    free = np.r_[0:6, 6+arm]
    udot = np.zeros(22)
    udot[free] = np.linalg.solve(H[np.ix_(free, free)], rhs[free])
    return udot


def inverse(r, Q, q, u, qdd, m, c, I):
    """给定 16 维关节加速度，由基座无外载方程求其反作用加速度和所需关节力。"""
    H, h = mass_bias(r, Q, q, u, m, c, I)
    base_acc = np.linalg.solve(H[:6, :6], -h[:6] - H[:6, 6:] @ qdd)
    tau = H[6:, :6] @ base_acc + H[6:, 6:] @ qdd + h[6:]
    return base_acc, tau


def composite(r, Q, q, m, c, I):
    """合成整星质心与绕整星质心的惯量，均在惯性系表达。"""
    _, R, x, *_ = kinematics(r, Q, q, np.zeros(22), c)
    n = len(m)
    center = (m @ x[:n])/m.sum()
    tensor = np.zeros((3, 3))
    for i in range(n):
        S = skew(x[i]-center)
        tensor += R[i] @ I[i] @ R[i].T + m[i]*(S.T @ S)
    return center, tensor


def observables(r, Q, q, u, m, c, I):
    """逐体求总质心、线动量、绕惯性系固定原点的角动量、总动能、两工具点位置。"""
    p, R, x, Jv, Jw, _, _ = kinematics(r, Q, q, u, c)
    n = len(m)
    v, w = Jv[:n] @ u, Jw[:n] @ u
    mv = m[:, None]*v
    II = R[:n] @ I @ R[:n].transpose(0, 2, 1)
    L = (II @ w[:, :, None])[:, :, 0]
    P = mv.sum(axis=0)
    H_O = (L + np.cross(x[:n], mv)).sum(axis=0)
    T = 0.5*np.sum(v*mv + w*L)
    return m @ x[:n]/m.sum(), P, H_O, T, p[21:23].copy()


def derivative(t, y, drive, m, c, I, lock):
    """一阶方程，状态 y = [r(3), Q(4), q(16), u(22)]。"""
    r, Q, q, u = y[:3], y[3:7], y[7:23], y[23:]
    check_limits(q)
    tau = drive(t, y)
    acc = forward(r, Q, q, u, tau, m, c, I, lock)
    return np.r_[u[:3], quat_rate(Q, u[3:6]), u[6:], acc]


def step(t, y, dt, drive, m, c, I, lock=False):
    """固定步长 RK4。仅将姿态四元数归一化，保留全部积分所得位移与速度。"""
    k1 = derivative(t, y, drive, m, c, I, lock)
    k2 = derivative(t+dt/2, y+dt*k1/2, drive, m, c, I, lock)
    k3 = derivative(t+dt/2, y+dt*k2/2, drive, m, c, I, lock)
    k4 = derivative(t+dt, y+dt*k3, drive, m, c, I, lock)
    z = y + dt*(k1+2*k2+2*k3+k4)/6
    z[3:7] /= np.linalg.norm(z[3:7])
    check_limits(z[7:23])
    return z
