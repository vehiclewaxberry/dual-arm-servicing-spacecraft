"""SVC00 装配态的耗散。用原 4B2T 与约束壳系统的实际极点交叉检查投影。"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import eig
from scipy.sparse import bmat, block_diag, csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigs, norm, splu

from ringdown import Study, assembly
from setup_case import baseline
from torsion_modes import read_matrices

# 分别在这几段附近求解。窗口只定位模态，分支需由两个翼尖的实际振型判别。
BANDS = {'B1': (1., .42), 'B2': (4.86, .25), 'B3': (14.98, .4),
         'T1': (19.3, 1.), 'B4': (25.46, 1.), 'T2': (81., 9.)}


def key_for(frequency, w, phi):
    for name, (center, halfwidth) in BANDS.items():
        if abs(frequency-center) >= halfwidth:
            continue
        tips = w if name[0] == 'B' else phi
        if min(abs(tips)) < (.05 if name[0] == 'B' else .5):
            continue
        correlation = (tips[0]*tips[1].conjugate()).real/abs(tips[0]*tips[1])
        if abs(correlation) < .8:
            raise ArithmeticError(f'{name} 不能根据翼尖相位判支')
        return name, 'same' if correlation > 0 else 'opposite'
    return None


def beam():
    """消去锁指后的 18 个自由刚体坐标，保留两翼 12 个模态和完整非比例阻尼。"""
    from wing_dynamics import prepare, initial, coupled
    from parameters import finger
    m, com, inertia, a, omega, zeta, shape, _ = prepare()
    mass, _ = coupled(initial(omega), m, com, inertia, a, omega, 0.)
    free = np.setdiff1d(np.arange(len(mass)), 6+finger)
    g = mass[np.ix_(free, free)]
    m_eff = g[18:, 18:]-g[18:, :18]@np.linalg.solve(g[:18, :18], g[:18, 18:])
    frequencies = np.tile(omega, 2)
    k = np.diag(frequencies**2)
    r = np.diag(2*zeta*frequencies)
    w, phi = (np.kron(np.eye(2), shape[j, -1]) for j in (0, 2))
    zero, eye = np.zeros_like(k), np.eye(len(k))
    roots, vectors = eig(np.block([[zero, eye], [-k, -r]]), np.block([[eye, zero], [zero, m_eff]]))
    results = {}
    for p, v in zip(roots, vectors.T, strict=True):
        if p.imag <= 0.:
            continue
        x = v[:len(k)]
        x /= np.sqrt(np.vdot(x, m_eff @ x).real)
        key = key_for(abs(p)/(2*np.pi), w@x, phi@x)
        residual = np.linalg.norm((k+p*r+p*p*m_eff)@x)/np.linalg.norm(p*p*(m_eff@x))
        if key is None or key in results or residual > 1.e-7 or p.real >= 0:
            raise ArithmeticError(f'梁模态判别或残差异常 {p} {residual}')
        results[key] = p
    if len(results) != 12:
        raise ArithmeticError('原求解器极点缺失')
    return results


def export(study):
    parts, fit, beta, c = assembly(study)
    system, rig, wings = parts[:3]
    base = rig.bodies[0]
    o = base.GetOffset_w()
    n = system.GetNumCoordsVelLevel()
    w, phi, b = np.zeros((2, n)), np.zeros((2, n)), np.zeros((8, n))
    for i, side in enumerate((-1, 1)):
        panel = wings.panels[4*i+3]
        row = panel['rows'][-1]
        for j, weight in zip(row, wings.weights, strict=True):
            node = panel['nodes'][j]
            w[i, node.NodeGetOffsetVelLevel()] += weight
            w[i, o] -= weight
            w[i, o+4] -= weight*(node.GetPos().z-base.GetPos().z)
            w[i, o+5] += weight*(node.GetPos().y-base.GetPos().y)
        phi[i, o+4] = -side
        for sign, j in zip((-1, 1), row[[0, -1]], strict=True):
            phi[i, panel['nodes'][j].NodeGetOffsetVelLevel()] = sign*side/wings.chord
    for i, (inner, outer, side, _) in enumerate(wings.hinges):
        b[i, inner.GetOffset_w()+5] = side
        b[i, outer.GetOffset_w()+5] = -side
    first = wings.panels[0]['nodes'][0].NodeGetOffsetVelLevel()
    with TemporaryDirectory(prefix='s29_damping_') as temp:
        prefix = str(Path(temp)/'wing')
        system.WriteSystemMatrices(True, True, True, True, prefix, False)
        m, k, r, cq = read_matrices(prefix)
    if (not all(a.shape == (n, n) for a in (m, k, r)) or cq.shape[1] != n
            or any(norm(a-a.T) > 1.e-9*norm(a) for a in (m, k, r))):
        raise ArithmeticError('装配矩阵形状或对称性异常')
    # 壳、铰的速度坐标不重叠。独立核实 C 的实际装配、跨翼零耦合和壳切线。
    b = csc_matrix(b)
    expected = b.T@block_diag((c, c))@b
    shell_r = block_diag((csc_matrix((first, first)), r[first:, first:]), format='csc')
    # 仅壳对照时铰矩阵应为严格零。此时用非零的整体系阻尼范数归一化。
    hinge_norm = norm(expected)
    error = norm(r-shell_r-expected)/(hinge_norm if hinge_norm else norm(r))
    weights = np.zeros(n)
    root_cells = np.zeros(n, dtype=bool)
    for panel, factor in zip(wings.panels, np.tile(np.broadcast_to(beta, (4,)), 2), strict=True):
        for node in panel['nodes']:
            start = node.NodeGetOffsetVelLevel()
            weights[start:start+6] = factor
            root_cells[start:start+6] = panel is wings.panels[0] or panel is wings.panels[4]
    kr = norm(shell_r-diags(weights)@k)/norm(shell_r)
    if not (error < 1.e-10 and (not study.eas or kr < 1.e-9)):
        raise ArithmeticError(f'耗散装配误差 {error} {kr}')
    local = np.diag(fit['local_Nms_rad'])
    local_r = shell_r+b.T@block_diag((local, local))@b
    return ((m, k, r, cq), (w, phi), (shell_r, local_r), (error, kr),
            (root_cells, o, first))


def pairs(matrices, tips, band, damped):
    """对二次特征问题作约束移位求逆。保留基座、被动臂和约束反力，无罚刚度。"""
    m, k, r, cq = matrices
    n = m.shape[0]
    d = cq*1.e6
    zeros = np.zeros(d.shape[0])
    shift = 2*np.pi*BANDS[band][0]
    num = 8 if band == 'T2' else 3
    if damped:
        # (A-sI)^-1 [a,b] 对应 v=a+s x，
        # (K+sR+s²M)x + Dᵀl = -M b -(R+sM)a，Dx=0。
        s = 1j*shift
        lu = splu(bmat([[k+s*r+s*s*m, d.T], [d, None]], format='csc'))

        def inverse(z):
            a, b = z[:n], z[n:]
            state = lu.solve(np.r_[-m@(b+s*a)-r@a, zeros])
            return np.r_[state[:n], a+s*state[:n], state[n:]]
        size, dtype = 2*n, complex
    else:
        s = shift**2
        lu = splu(bmat([[k-s*m, d.T], [d, None]], format='csc'))

        def inverse(z):
            return lu.solve(np.r_[m@z, zeros])
        size, dtype = n, float
    op = LinearOperator((size, size), lambda z: inverse(z)[:size], dtype=dtype)
    mu, vectors = eigs(op, k=num, which='LM', tol=1.e-11,
                       v0=np.random.default_rng(29).normal(size=size))
    result = {}
    for inv, v in zip(mu, vectors.T, strict=True):
        value = s+1/inv
        if not damped:
            if value.real <= 0:
                continue
            if abs(value.imag) > 1.e-7 or np.max(abs(v.imag)) > 1.e-7:
                raise ArithmeticError('无阻尼特征对出现虚部')
            v, inv, value = v.real, inv.real, value.real
        freq = (abs(value) if damped else np.sqrt(value))/(2*np.pi)
        state = inverse(v)/inv
        x = state[:n]
        state /= np.sqrt(np.vdot(x, m@x).real)
        reaction = state[size:]
        key = key_for(freq, tips[0]@x, tips[1]@x)
        if not key or key[0] != band:
            continue
        inertia = (value**2 if damped else -value)*(m@x)
        residual = k@x + d.T@reaction + inertia
        if damped:
            residual += value*(r@x)
        error = np.linalg.norm(residual)/np.linalg.norm(inertia)
        closure = np.max(abs(cq@x))
        if (key in result or not error < 1.e-5 or not closure < 1.e-6
                or (damped and value.real >= 0)):
            raise ArithmeticError(f'壳特征对重复、非被动或残差异常 {key} {value} {error} {closure}')
        result[key] = value, x.copy(), error, closure
    if len(result) != 2:
        raise ArithmeticError(f'未找到 {band} 双翼两支 {result.keys()}')
    return result


def analyze(n, damping):
    reference = beam()
    matrices, tips, controls, errors, _ = export(Study(n=n, damping=damping))
    m, k, r, _ = matrices
    for band in BANDS:
        undamped = pairs(matrices, tips, band, False)
        damped = pairs(matrices, tips, band, True)
        for key in sorted(undamped, reverse=True):
            b = reference[key]
            p, v, err_p, c_p = damped[key]
            lam, x, err, c = undamped[key]
            omega = np.sqrt(lam)
            match = abs(np.vdot(v, m@x))**2
            zeta = -p.real/abs(p)
            ref = -b.real/abs(b)
            if not (match > .95 and abs(x@(k@x)/lam-1) < 1.e-6):
                raise ArithmeticError(f'有阻尼和无阻尼振型或能量不匹配 {key} {match}')
            yield dict(damping=damping, n=n, mode=key[0], branch=key[1], beam_Hz=abs(b)/(2*np.pi),
                       beam_zeta=ref, undamped_Hz=omega/(2*np.pi),
                       shell_only_zeta_proj=x@(controls[0]@x)/(2*omega),
                       local_zeta_proj=x@(controls[1]@x)/(2*omega),
                       chrono_zeta_proj=x@(r@x)/(2*omega), chrono_Hz=abs(p)/(2*np.pi),
                       chrono_zeta=zeta, zeta_rel=zeta/ref-1, MAC=match,
                       force_rel=max(err, err_p), constraint_max=max(c, c_p),
                       R_hinge_rel=errors[0], R_shell_rel=errors[1])


VALIDATION = {'shell': (12, 16), 'local': (16,), 'coupled': (16,),
              'zoned': (12, 16, 20), 'modal': (12, 16, 20)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', nargs='+', type=int)
    parser.add_argument('--damping', choices=VALIDATION)
    parser.add_argument('--suite', action='store_true', help='按提交记录顺序重算五类耗散、十组网格')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.suite and (args.n or args.damping):
        parser.error('--suite 不能与 --n 或 --damping 组合')
    selected = VALIDATION if args.suite else {args.damping or 'modal': args.n or [12, 16, 20]}
    with baseline(), args.output.open('x', encoding='utf8', newline='') as f:
        writer = None
        for damping, grids in selected.items():
            for n in grids:
                for row in analyze(n, damping):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(damping, n, row['mode'], row['branch'], row['chrono_Hz'], row['chrono_zeta'], flush=True)
