"""S29-R 展开太阳翼刚柔耦合有限元与模态缩减。
每侧为四段结构链（连接架 YOKE + 3 块蜂窝太阳翼板 P1/P2/P3），展向沿 ±Y（总翼展约 3.55 m），
板面位于 Y-Z 平面（-X 迎日，中面 X = -14 mm），面外拍动弯曲沿 +X，扭转绕各自外展轴 ±Y。
几何与分段质量取自 S29-R 冻结 B-Rep 与成员账；刚度分档（LOW/NOMINAL/HIGH）取自 S29-R 铰链与
翼板工程候选包络，尚未经实物模态试验标定。SI 单位。
"""
import csv
from pathlib import Path
import numpy as np
from rotations import skew

HERE = Path(__file__).resolve().parent
WING_TABLE = HERE / 's29r_wing_parameters.csv'


def wing_data(case='NOMINAL', tier='PREDICTED'):
    """读取 S29-R 四段太阳翼参数与对称根铰坐标。
    返回 (spec, root)，其中 spec 为字典，root 形状 (2, 3) 对应 [-Y 翼根, +Y 翼根]。
    """
    if tier not in ('BASIC', 'PREDICTED'):
        raise ValueError('tier 只能取 BASIC 或 PREDICTED')
    with WING_TABLE.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['case'] == case]
    if len(rows) != 1:
        raise ValueError('工况应为 LOW、NOMINAL 或 HIGH')
    r = rows[0]
    fv = lambda k: float(r[k])
    lengths = np.array([fv('L_yoke_m'), fv('L_p1_m'), fv('L_p2_m'), fv('L_p3_m')])
    chords = np.array([fv('chord_yoke_m'), fv('chord_panel_m'), fv('chord_panel_m'), fv('chord_panel_m')])
    thicks = np.array([fv('thick_yoke_m'), fv('thick_panel_m'), fv('thick_panel_m'), fv('thick_panel_m')])
    suffix = 'pred_kg' if tier == 'PREDICTED' else 'basic_kg'
    masses = np.array([fv('m_yoke_' + suffix), fv('m_p1_' + suffix),
                       fv('m_p2_' + suffix), fv('m_p3_' + suffix)])
    EI = np.array([fv('EI_yoke_Nm2'), fv('EI_panel_Nm2'), fv('EI_panel_Nm2'), fv('EI_panel_Nm2')])
    GJ = np.array([fv('GJ_yoke_Nm2'), fv('GJ_panel_Nm2'), fv('GJ_panel_Nm2'), fv('GJ_panel_Nm2')])
    k_hinges = np.array([fv('k_R0_Nm_rad'), fv('k_H1_Nm_rad'), fv('k_H2_Nm_rad'), fv('k_H3_Nm_rad')])
    zeta = fv('zeta')
    if (not np.isfinite(np.r_[lengths, chords, thicks, masses, EI, GJ, k_hinges, zeta]).all()
            or np.min(np.r_[lengths, chords, thicks, masses, EI, GJ, k_hinges]) <= 0 or zeta < 0):
        raise ValueError('S29-R 翼参数不完整或非物理')
    root = np.array([[fv('root_x_m'), fv('root_y_ny_m'), fv('root_z_m')],
                     [fv('root_x_m'), fv('root_y_py_m'), fv('root_z_m')]])
    spec = {
        'lengths': lengths, 'chords': chords, 'thicks': thicks, 'masses': masses,
        'EI': EI, 'GJ': GJ, 'k_hinges': k_hinges, 'zeta': zeta,
    }
    return spec, root


def beam_rows(n, lengths, element, xi):
    """四段（YOKE + P1 + P2 + P3）共用节点挠度，段间转角左右独立。消去根部挠度与扭转。
    element 取 0..4n-1，xi 为单元内无量纲坐标 [0, 1]，正展向从翼根指向梢部。
    """
    nseg = len(lengths)
    e, t = np.broadcast_arrays(np.asarray(element, int), np.asarray(xi, float))
    e, t = e.ravel(), t.ravel()
    seg = e // n
    l = lengths[seg] / n
    ne = nseg * n
    # 自由度排列：[w(0..ne), slope(每段 n+1), twist(0..ne)]，返回前消去根部 w(0) 与 twist(0)
    a = ne + 1 + e + seg
    cols = np.column_stack((e, a, e + 1, a + 1))
    first_twist = 2 * ne + nseg + 1
    N = np.zeros((len(e), first_twist + ne + 1))
    S, B, T, D = (np.zeros_like(N) for _ in range(4))
    i = np.arange(len(e))[:, None]
    N[i, cols] = np.column_stack((1 - 3*t*t + 2*t**3, l*t*(1 - t)**2, 3*t*t - 2*t**3, l*t*t*(t - 1)))
    S[i, cols] = np.column_stack((6*t*(t - 1)/l, 1 - 4*t + 3*t*t, 6*t*(1 - t)/l, t*(3*t - 2)))
    B[i, cols] = np.column_stack(((12*t - 6)/l**2, (6*t - 4)/l, (6 - 12*t)/l**2, (6*t - 2)/l))
    tc = first_twist + np.column_stack((e, e + 1))
    T[i, tc] = np.column_stack((1 - t, t))
    D[i, tc] = np.column_stack((-1.0/l, 1.0/l))
    free = np.r_[1:first_twist, first_twist + 1:N.shape[1]]
    return tuple(A[:, free] for A in (N, S, B, T, D))


def element_matrices(spec, n=12):
    """四段变截面一致质量与刚度矩阵。四点高斯积分精确到七次，多项式最高六次。"""
    lengths = spec['lengths']
    chords = spec['chords']
    thicks = spec['thicks']
    masses = spec['masses']
    EI = spec['EI']
    GJ = spec['GJ']
    k_hinges = spec['k_hinges']
    nseg = len(lengths)
    if not isinstance(n, int) or n < 1:
        raise ValueError('每段单元数应为正整数')
    x, w = np.polynomial.legendre.leggauss(4)
    ne = nseg * n
    e = np.repeat(np.arange(ne), 4)
    t = np.tile((x + 1)/2, ne)
    seg = e // n
    l_elem = lengths[seg] / n
    ds = np.tile(w/2, ne) * l_elem
    s_offsets = np.r_[0.0, np.cumsum(lengths[:-1])]
    span = s_offsets[seg] + ((e % n) + t) * l_elem
    rho_lin = masses[seg] / lengths[seg]
    dm = ds * rho_lin
    N, S, B, T, D = beam_rows(n, lengths, e, t)
    # 根部 R0 转角以及段间 H1/H2/H3 相对转角
    starts = beam_rows(n, lengths, np.arange(nseg) * n, 0.)[1]
    ends = beam_rows(n, lengths, np.arange(1, nseg) * n - 1, 1.)[1]
    H = starts.copy()
    H[1:] -= ends
    def gram(A, weight):
        return A.T @ (weight[:, None] * A)
    # 面外弯曲沿 X（厚度方向），弦向沿 Z：弯曲截面转动惯量取 thick^2/12，扭转极惯量取 (chord^2+thick^2)/12
    M = (gram(N, dm)
         + gram(S, dm * (thicks[seg]**2 / 12.0))
         + gram(T, dm * ((chords[seg]**2 + thicks[seg]**2) / 12.0)))
    K = gram(B, ds * EI[seg]) + gram(D, ds * GJ[seg]) + H.T @ (k_hinges[:, None] * H)
    return M, K, H, span, dm, chords[seg], thicks[seg], N, S, T


def modes(M, K, n, nb, nt, nseg=4):
    """弯曲与扭转分块求广义对称特征值，振型按一致质量归一化。"""
    split = M.shape[0] - nseg * n
    if not (1 <= nb <= split and 1 <= nt <= nseg * n):
        raise ValueError('保留阶数超出可用模态数')
    V = np.zeros((len(M), nb + nt))
    for s, dest, count in ((slice(0, split), slice(0, nb), nb),
                           (slice(split, None), slice(nb, nb + nt), nt)):
        L = np.linalg.cholesky(M[s, s])
        F = np.linalg.solve(K[s, s], L)
        C = L.T @ F
        val, U = np.linalg.eigh((C + C.T) / 2)
        if val[0] <= 0:
            raise ValueError('固定根参考的质量或刚度非正定')
        Phi = np.linalg.solve(L.T, U[:, ::-1][:, :count])
        Phi *= np.sign(Phi[np.argmax(abs(Phi), axis=0), np.arange(count)])
        V[s, dest] = Phi
    freq = np.sqrt(np.diag(V.T @ K @ V))
    if not np.allclose(V.T @ M @ V, np.eye(nb + nt), atol=1e-10, rtol=1e-10):
        raise ValueError('模态质量正交性检查失败')
    return freq, V


def mass_points(root, span, dm, chord_s, thick_s, N, S, T, compress=True):
    """截面 2×2 高斯积分，构造 sqrt(dm)*[1, X0, U1, ...]，使 X = X0 + U eta。
    S29-R 翼板位于 Y-Z 平面：展向 s 沿 side*Y，弦向 z 沿 Z，厚向 x 沿 X。
    面外拍动挠度 w 沿 +X，扭转 phi 绕各自外展轴 side*Y（右手系）：
      dx = w + side * z * phi
      dy = -side * x * slope
      dz = -side * x * phi
    """
    npts = len(span)
    x = np.repeat(thick_s, 4) * np.tile([-1., 1., -1., 1.], npts) / np.sqrt(12.0)
    z = np.repeat(chord_s, 4) * np.tile([-1., -1., 1., 1.], npts) / np.sqrt(12.0)
    y = np.repeat(span, 4)
    W, slope, twist = (np.repeat(u, 4, axis=0) for u in (N, S, T))
    coeff = np.sqrt(np.repeat(dm / 4.0, 4))
    basis = []
    for i, side in enumerate((-1., 1.)):
        X = np.zeros((len(x), 3, N.shape[1] + 1))
        X[:, :, 0] = root[i] + np.column_stack((x, side * y, z))
        X[:, 0, 1:] = W + side * z[:, None] * twist
        X[:, 1, 1:] = -side * x[:, None] * slope
        X[:, 2, 1:] = -side * x[:, None] * twist
        A = coeff[:, None] * np.column_stack((np.ones(len(x)), X.reshape(len(x), -1)))
        basis.append(np.linalg.qr(A, mode='r') if compress else A)
    return np.stack(basis)


def reduce_wings(spec, root, n=12, nb=4, nt=2, compress=True):
    M, K, H, s, dm, ch, th, N, S, T = element_matrices(spec, n)
    omega, V = modes(M, K, n, nb, nt, nseg=len(spec['lengths']))
    A = mass_points(root, s, dm, ch, th, N @ V, S @ V, T @ V, compress)
    ne = len(spec['lengths']) * n
    e = np.repeat(np.arange(ne), 2)
    t = np.tile([0., 1.], ne)
    w, d, _, p, _ = beam_rows(n, spec['lengths'], e, t)
    recovery = np.stack((w @ V, d @ V, p @ V))
    return omega, A, recovery, H @ V


def split_base(m, c, I, A):
    """从聚合平台中扣除两侧 S29-R 展开翼（YOKE+P1+P2+P3）在未变形时的零、一、二阶质量矩。
    舱壁固定根座与压紧机构仍计在剩余平台中，保持原 S29-R 刚体极限严格一致。
    """
    m, c, I = m.copy(), c.copy(), I.copy()
    S = skew(c[0])
    Ic = I[0] + m[0] * (S.T @ S)
    first = m[0] * c[0]
    for wing in A:
        w = wing[:, 0]
        X = wing[:, 1:].reshape(len(w), 3, -1)[:, :, 0]
        m[0] -= w @ w
        first -= w @ X
        G = X.T @ X
        Ic -= np.trace(G) * np.eye(3) - G
    if m[0] <= 0:
        raise ValueError('扣除太阳翼后的平台质量非正')
    c[0] = first / m[0]
    S = skew(c[0])
    I[0] = Ic - m[0] * (S.T @ S)
    eig = np.linalg.eigvalsh(I[0])
    if eig[0] <= 0 or eig[0] + eig[1] < eig[2]:
        raise ValueError('分离后剩余平台惯量不满足物理条件')
    return m, c, I
