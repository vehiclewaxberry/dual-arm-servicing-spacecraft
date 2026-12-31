"""S29-R 浮动坐标系下的双向刚柔耦合。y[:45] 与刚体程序一致，后接两翼的
η_NY, η_PY, dη_NY, dη_PY 以及阻尼累计耗能。v_C、ω_C 均为惯性系分量。
"""
import numpy as np
from dynamics import mass_bias, observables
from parameters import load_mass, service, finger, check_limits
from rotations import from_quat, quat_rate, skew
from solar_wing import wing_data, reduce_wings, split_base


def prepare(case='NOMINAL', tier='PREDICTED', n=12, nb=4, nt=2):
    spec, root = wing_data(case, tier)
    freq, A, shape, hinges = reduce_wings(spec, root, n, nb, nt)
    m, c, I = split_base(*load_mass(tier), A)
    return m, c, I, A, freq, spec['zeta'], shape, hinges


def initial(freq):
    return np.r_[np.zeros(3), 1., 0., 0., 0., service, np.zeros(22 + 4*len(freq) + 1)]


def wing_kinematics(R, omega, B, eta, rate):
    """质量加权的相对位置、速度雅可比、偏置加速度。QR 后的行只用于内积。"""
    X = B[:, 1:].reshape(len(B), 3, len(eta) + 1)
    d = (X[:, :, 0] + X[:, :, 1:] @ eta) @ R.T
    U = R @ X[:, :, 1:]
    J = np.empty((len(B), 3, 6 + len(eta)))
    J[:, :, :3] = B[:, 0, None, None] * np.eye(3)
    x, y, z = d.T
    J[:, 0, 3:6] = np.column_stack((np.zeros_like(z), z, -y))
    J[:, 1, 3:6] = np.column_stack((-z, np.zeros_like(z), x))
    J[:, 2, 3:6] = np.column_stack((y, -x, np.zeros_like(z)))
    J[:, :, 6:] = U
    W = skew(omega)
    bias = (d @ W.T + 2*(U @ rate)) @ W.T
    return d, J, bias


def coupled(y, m, c, I, A, freq, zeta):
    """M a + b = [0_6; tau; 0]。b 包含刚体与柔性惯性偏置、弹性力及阻尼。"""
    k = len(freq)
    if y.shape != (46 + 4*k,) or not np.isfinite(y).all():
        raise ValueError('状态维数不符或数值无效')
    q, u = y[7:23], y[23:45]
    check_limits(q)
    M = np.zeros((22 + 2*k, 22 + 2*k))
    b = np.zeros(22 + 2*k)
    M[:22, :22], b[:22] = mass_bias(y[:3], y[3:7], q, u, m, c, I)
    R = from_quat(y[3:7])
    eta, rate = y[45:-1].reshape(2, 2, k)
    for i in range(2):
        _, J, bias = wing_kinematics(R, u[3:6], A[i], eta[i], rate[i])
        cols = np.r_[0:6, 22 + i*k:22 + (i + 1)*k]
        J = J.reshape(-1, 6 + k)
        M[np.ix_(cols, cols)] += J.T @ J
        b[cols] += J.T @ bias.ravel()
    b[22:] += (freq**2 * eta + 2*zeta*freq*rate).ravel()
    return M, b


def rhs(t, y, drive, m, c, I, A, freq, zeta, lock=True, frozen=False):
    k = len(freq)
    tau = np.asarray(drive(t, y[:45]))
    u = y[23:45]
    if tau.shape != (16,) or not np.isfinite(tau).all() or zeta < 0:
        raise ValueError('驱动力维数或阻尼错误')
    if lock and (np.any(u[6 + finger]) or np.any(tau[finger])):
        raise ValueError('锁指时夹指驱动和速度必须为零')
    if frozen and np.any(y[45:-1]):
        raise ValueError('锁翼回归只适用于零变形、零模态速度')
    M, b = coupled(y, m, c, I, A, freq, zeta)
    force = -b
    force[6:22] += tau
    active = np.ones(len(b), bool)
    if lock:
        active[6 + finger] = False
    if frozen:
        active[22:] = False
    acc = np.zeros_like(b)
    acc[active] = np.linalg.solve(M[np.ix_(active, active)], force[active])
    rate = y[45 + 2*k:-1].reshape(2, k)
    power = np.sum(2*zeta*freq*rate**2)
    return np.r_[u[:3], quat_rate(y[3:7], u[3:6]), u[6:], acc[:22], rate.ravel(), acc[22:], power]


def march(y0, times, drive, m, c, I, A, freq, zeta, lock=True, frozen=False):
    """固定步长或指定输出节点的 RK4，每一步检查关节限位和数值有效性。"""
    times = np.asarray(times, float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.min(np.diff(times)) <= 0:
        raise ValueError('时间节点必须有限且严格递增')
    def f(t, y):
        return rhs(t, y, drive, m, c, I, A, freq, zeta, lock, frozen)
    data = np.empty((len(times), len(y0)))
    data[0] = y0
    for j, h in enumerate(np.diff(times)):
        y, t = data[j], times[j]
        a = f(t, y)
        b = f(t + h/2, y + h*a/2)
        c1 = f(t + h/2, y + h*b/2)
        d = f(t + h, y + h*c1)
        z = y + h*(a + 2*b + 2*c1 + d)/6
        z[3:7] /= np.linalg.norm(z[3:7])
        check_limits(z[7:23])
        if not np.isfinite(z).all():
            raise ArithmeticError('积分发散')
        data[j + 1] = z
    return data


def totals(y, m, c, I, A, freq):
    """由逐体动量和翼积分独立计算质心、动量、动能、应变能与工具中心。"""
    r, Q, q, u = y[:3], y[3:7], y[7:23], y[23:45]
    center, P, L, T, tcp = observables(r, Q, q, u, m, c, I)
    total = np.sum(m)
    first = total * center
    R = from_quat(Q)
    eta, rate = y[45:-1].reshape(2, 2, -1)
    for i in range(2):
        w = A[i, :, 0]
        d, J, _ = wing_kinematics(R, u[3:6], A[i], eta[i], rate[i])
        x = w[:, None]*r + d
        v = J @ np.r_[u[:6], rate[i]]
        total += w @ w
        first += w @ x
        P += w @ v
        L += np.cross(x, v).sum(axis=0)
        T += 0.5*np.sum(v*v)
    return first/total, P, L, T, 0.5*np.sum((freq*eta)**2), tcp


def recover(Y, shape, hinges):
    """返回形状 (时间, 翼, 节点) 的面外挠度、坡度、扭转，以及 R0/H1/H2/H3 四处铰转角。"""
    k = shape.shape[-1]
    eta = Y[:, 45:45 + 2*k].reshape(len(Y), 2, k)
    w, theta, phi = (eta @ H.T for H in shape)
    return w, theta, phi, eta @ hinges.T


def limits(Y, shape, hinges):
    w, d, p, h = recover(Y, shape, hinges)
    peak = np.array([np.max(abs(a)) for a in (w, d, p, h)])
    if not np.all(peak <= [.05, .05, .05, .05]):
        raise ValueError('超过 S29-R 线弹性小变形范围（挠度、坡度、扭转、铰相对转角）')
    return peak
