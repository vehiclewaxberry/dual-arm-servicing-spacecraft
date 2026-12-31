"""数值核验。python verify.py。全程不依赖 MuJoCo、图形网格或作者控制器。"""
import csv
import numpy as np
from parameters import (table, load_mass, inertia_matrix, park, service, poses,
                        check_limits, arm, finger, offset)
from rotations import skew
from dynamics import (arm_equations, mass_bias, kinematics, composite, observables, forward,
                      inverse, step)
from demo import run, OUT, Q0

ZERO = np.zeros(3)
REST = np.zeros(22)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_tables(tier, m, c, I, cad):
    for i, q in enumerate((park, service)):
        center, A = composite(ZERO, Q0, q, m, c, I)
        ref = cad[i]
        B = inertia_matrix(ref[4:])
        dG = 1000*np.linalg.norm(center-ref[1:4])
        dI = np.max(np.abs(A-B))
        principal = np.linalg.eigvalsh(B)
        rel = np.max(np.abs(np.linalg.eigvalsh(A)/principal-1.))
        print(tier, ('O01','SVC00')[i], 'CAD |dG| mm %.10g, max |dI| kg m^2 %.9g, max principal rel %.9g'
              % (dG, dI, rel))
        require(abs(m.sum()-ref[0]) < 1.e-9, '整星质量错误')
        if i == 0:
            require(dG < 1.e-9 and dI < 1.e-10, '停放姿态未复现')
        else:
            require(dG < 0.05 and rel < 5.e-4, 'SVC00 超过上游回归检查界限')
    # 若本机有作者总表，额外校验全部姿态的 13 个数值列。公示质心单位是 mm。
    source = OUT.parent.parent/'01_project'/'model_inputs'/'spacecraft_dynamics_summary.csv'
    if source.exists():
        with source.open(encoding='utf-8-sig', newline='') as f:
            ref_rows = [row for row in csv.reader(f)
                        if row[0] == 'WHOLE_SPACECRAFT_POSE' and row[1] == tier]
        require(len(ref_rows) == 10, '参考姿态表不完整')
    worst = 0.
    for i, q in enumerate(poses):
        check_limits(q)
        G, A = composite(ZERO, Q0, q, m, c, I)
        H, h = mass_bias(ZERO, Q0, q, REST, m, c, I)
        np.linalg.cholesky(H)
        require(not h.any(), '静止状态偏置不为零')
        worst = max(worst, np.max(abs(H-H.T)))
        S = skew(G)
        # 利用独立的移轴公式重构 H 的基座块及交叉项。
        B = np.block([[m.sum()*np.eye(3), -m.sum()*S],
                      [m.sum()*S, A + m.sum()*S.T @ S]])
        np.testing.assert_allclose(H[:6,:6], B, atol=5.e-13, rtol=0)
        if source.exists():
            ref = np.array(ref_rows[i][6:], float)
            actual = np.r_[m.sum(), G, A.diagonal(), A[0,1], A[0,2], A[1,2],
                           np.linalg.eigvalsh(A)]
            ref[1:4] /= 1000
            np.testing.assert_allclose(actual, ref, atol=5.01e-10, rtol=0)
    require(worst < 1.e-12, '质量矩阵不对称')
    print(tier, '10/10 SPD, max |H-H.T| %.4g' % worst,
          'upstream 10 poses OK' if source.exists() else '(optional upstream summary absent)')


def check_equations(m, c, I):
    # 非零基座位姿、速度和非零夹指速度的单点检验。数值仅用于单元测试。
    q = poses[2].copy()
    r = np.array([0.3, -0.2, 0.1])
    Q = np.array([1., 2., -1., 3.])/np.sqrt(15.)
    u = 0.17*np.sin(np.arange(1., 23.))
    u[6+finger] *= .05
    qdd = .2*np.cos(np.arange(16.))
    qdd[finger] *= .1
    H, h = mass_bias(r, Q, q, u, m, c, I)
    base, tau = inverse(r, Q, q, u, qdd, m, c, I)
    acc = forward(r, Q, q, u, tau, m, c, I)
    np.testing.assert_allclose(acc, np.r_[base,qdd], atol=2.e-12, rtol=0)
    H18, h18, Me, he = arm_equations(r, Q, u[:3], u[3:6], q[arm], u[6+arm],
                                    q[finger], m, c, I)
    vlock, tlock = u.copy(), tau.copy()
    vlock[6+finger], tlock[finger] = 0., 0.
    a18 = forward(r, Q, q, vlock, tlock, m, c, I, lock=True)[np.r_[0:6, 6+arm]]
    np.testing.assert_allclose(H18 @ a18+h18, np.r_[np.zeros(6), tau[arm]], atol=1.e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.solve(Me,tau[arm]-he), a18[6:], atol=1.e-11, rtol=0)
    P, L, T = observables(r, Q, q, u, m, c, I)[1:4]
    np.testing.assert_allclose((H @ u)[:6], np.r_[P,L-np.cross(r,P)], atol=2.e-13, rtol=0)
    np.testing.assert_allclose(0.5*u @ H @ u, T, atol=2.e-13, rtol=0)

    # 令 u 不变，解析构造 t=±eps 的基座位姿，差分验证全部偏置项。
    w = u[3:6]
    speed = np.linalg.norm(w)
    dq = np.r_[-w @ Q[1:], Q[0]*w+skew(w) @ Q[1:]]/speed

    def displaced(dt):
        Q1 = np.cos(.5*speed*dt)*Q + np.sin(.5*speed*dt)*dq
        r1, q1 = r+dt*u[:3], q+dt*u[6:]
        H1, _ = mass_bias(r1, Q1, q1, u, m, c, I)
        P1, L1 = observables(r1, Q1, q1, u, m, c, I)[1:3]
        _, R1, x1, Jv1, Jw1, _, _ = kinematics(r1, Q1, q1, u, c)
        return (np.r_[P1, L1, (H1 @ u)[6:]], R1, x1, Jv1 @ u, Jw1 @ u)

    eps = 1.e-5
    plus, minus = displaced(eps), displaced(-eps)
    dp, dR, dx, dv, dw = [(a-b)/(2*eps) for a, b in zip(plus, minus)]
    _, R, _, V, W, av, aw = kinematics(r, Q, q, u, c)
    Wmat = np.array([skew(z) for z in W @ u])
    err = max(np.max(abs(dx-V@u)), np.max(abs(dR-Wmat@R)),
              np.max(abs(dv-av)), np.max(abs(dw-aw)))
    require(err < 2.e-9, '运动学差分检查失败')
    # 固定惯性原点动量导数给出基座力和力矩。关节项用拉格朗日方程独立差分。
    dp[3:6] -= np.cross(r, dp[:3])
    for k in range(16):
        ds = np.zeros(16)
        ds[k] = eps
        Tp = observables(r, Q, q+ds, u, m, c, I)[3]
        Tm = observables(r, Q, q-ds, u, m, c, I)[3]
        dp[6+k] -= (Tp-Tm)/(2*eps)
    diff = abs(h-dp)
    require(diff.max() < 2.e-8, '速度二次项差分检查失败')
    print('kinematic FD %.4g, bias FD [base F, base M, joints] %.4g %.4g %.4g'
          % (err, diff[:3].max(), diff[3:6].max(), diff[6:].max()))

    # 无驱动、非零初始动量的自由运动。不能用恒为零的静止解代替。
    def coast(t, y):
        return np.zeros(16)

    y = np.r_[r, Q, q, u]
    dt = 0.002
    G0 = observables(r, Q, q, u, m, c, I)[0]
    for k in range(50):
        y = step(k*dt, y, dt, coast, m, c, I)
        G1, P1, L1, T1, _ = observables(y[:3], y[3:7], y[7:23], y[23:], m, c, I)
        np.testing.assert_allclose(np.r_[G1,P1,L1,T1],
            np.r_[G0+(k+1)*dt*P/m.sum(),P,L,T], atol=2.e-10, rtol=0)
    print('unforced nonzero momentum and energy OK')


def convergence():
    rows = []
    for locked in (True,False):
        previous = None
        for dt in (.02, .01, .005):
            Y, res = run(dt, save=False, lock=locked)
            require(np.max(res[1:5]) < 1.e-9, '动量、质心或能量平衡失败')
            require(res[5] > 0 and abs(res[8]) > 0, '未检测到基座或 B 臂的耦合响应')
            delta = ['', ''] if previous is None else [
                np.max(np.linalg.norm(previous[:,1:4]-Y[::2,1:4],axis=1)),
                np.max(abs(previous[:,57]-Y[::2,57]))]
            rows.append([18 if locked else 22, *res, *delta])
            previous = Y
        require(rows[-1][-2] < rows[-2][-2] and rows[-1][-1] < rows[-2][-1],
                '步长减半后，公共时刻的基座误差没有减小')
        print('DOF', rows[-1][0], 'dt=.01 vs .005, max |dC| m %.5g, max |dtheta| deg %.5g'
              % tuple(rows[-1][-2:]))
    with (OUT/'convergence.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow('dof,dt_s,max_dG_m,max_P_kg_m_s,max_L_kg_m2_s,max_dE_J,peak_deg,final_dC_m,dA1_deg,dB1_deg,max_dC_vs_coarse_m,max_dtheta_vs_coarse_deg'.split(','))
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    print('mount spacing (m)', np.linalg.norm(offset[1]-offset[11]))
    cad = table('cad_reference.csv', 2, 12)
    for i, tier in enumerate(('PREDICTED','BASIC')):
        m, c, I = load_mass(tier)
        print(tier, 'bus A B total kg', m[0], m[1:11].sum(), m[11:].sum(), m.sum())
        check_tables(tier, m, c, I, cad[2*i:2*i+2])
        check_equations(m, c, I)
    convergence()
    print('PASS')


if __name__ == '__main__':
    main()
