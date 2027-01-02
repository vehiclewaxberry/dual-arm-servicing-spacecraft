"""SVC00 装配态的双翼一阶扭转对，独立于积分步长和衰减拟合。

示例 python -B torsion_modes.py --calibration 8 --ns 4 8 12 16 20 24 32 40 --output t1.csv
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import LinearOperator, eigs, norm, splu

from setup_case import baseline
from simulation import Case


def read_matrices(prefix):
    """Chrono 10 WriteSystemMatrices 以零基 COO 写出，末尾含矩阵维度定位项。"""
    def read(key):
        row, col, val = np.loadtxt(f'{prefix}_{key}.dat').T
        if not np.isfinite(val).all():
            raise ArithmeticError('装配矩阵含非有限项')
        matrix = coo_matrix((val, (row.astype(int), col.astype(int)))).tocsc()
        matrix.eliminate_zeros()
        return matrix
    return tuple(map(read, ('M', 'K', 'R', 'Cq')))


def modes(matrices, tip, base_y, start_shell, beta):
    """约束移位逆求解。保留自由基座、被动臂、约束乘子，不对约束施加罚刚度。"""
    M, K, R, C = matrices
    n = M.shape[0]
    if (not all(A.shape == (n, n) for A in (K, M, R)) or C.shape[1] != n
            or any(norm(A-A.T) > 1e-9*norm(A) for A in (M, K, R))):
        raise ArithmeticError('装配矩阵形状或对称性异常')
    shell = slice(start_shell, n)
    K_shell, R_shell = K[shell, shell], R[shell, shell]
    # R 对壳切线的全矩阵偏差与对模态投影偏差分别报告，不能假定 R = βK。
    mismatch = norm(R_shell-beta*K_shell)/norm(R_shell)
    shift = (2*np.pi*19.3)**2
    D = C*1e6  # 等价缩放约束行、列，改善主元尺度
    lu = splu(bmat([[K-shift*M, D.T], [D, None]], format='csc'))
    zeros = np.zeros(C.shape[0])

    def solve(x):
        return lu.solve(np.r_[M@x, zeros])

    op = LinearOperator((n, n), lambda x: solve(x)[:n], dtype=float)
    mu, vec = eigs(op, k=4, which='LM', tol=1e-11,
                   v0=np.random.default_rng(11).normal(size=n))
    eig = shift + 1/mu
    branches = {}
    for value, x in zip(eig, vec.T):
        if not (2*np.pi*18)**2 < value.real < (2*np.pi*21)**2:
            continue
        if abs(value.imag) > 1e-8 or np.max(abs(x.imag)) > 1e-8:
            raise ArithmeticError('无阻尼扭转特征对出现虚部')
        # 再解一次增广系统，同时得到约束反力，减小高刚度项放大的舍入误差。
        state = solve(x.real)*(value.real-shift)
        state /= np.sqrt(state[:n] @ (M@state[:n]))
        x, multipliers = state[:n], state[n:]
        omega = np.sqrt(value.real)
        # 与 Wings.observe 的两个外展轴右手角等价的一阶导数，含平台自转扣除。
        ny, py = tip @ x
        if min(abs(ny), abs(py)) < 1e-4 or abs(abs(ny/py)-1) > 1e-3:
            raise ArithmeticError('翼尖扭转振型不满足双翼对称关系')
        branch = 'opposite' if ny*py < 0 else 'same'
        if branch in branches:
            raise ArithmeticError('扭转支重复')
        sigma = .5*x @ (R@x)
        beta_proj = 2*sigma/(x[shell] @ (K_shell@x[shell]))
        err_k = abs(x @ (K@x)/value.real-1)
        err_c = np.max(abs(C@x))
        inertia = value.real*(M@x)
        err_force = np.linalg.norm(K@x+D.T@multipliers-inertia)/np.linalg.norm(inertia)
        if not (err_k < 1e-6 and err_c < 1e-6 and err_force < 1e-5 and sigma > 0):
            raise ArithmeticError(f'特征对残差或耗散异常 {err_k}, {err_c}, {err_force}, {sigma}')
        branches[branch] = dict(branch=branch, frequency_hz=omega/(2*np.pi),
                                projected_sigma_s=sigma, projected_zeta=sigma/omega,
                                tip_ny_over_py=ny/py, base_y_over_py=x[base_y]/py,
                                shell_R_rel=mismatch, beta_s=beta, projected_beta_s=beta_proj,
                                energy_rel=err_k, constraint_max=err_c, force_rel=err_force)
    if (set(branches) != {'same', 'opposite'} or
            abs(branches['same']['base_y_over_py']) > 1e-5 or
            abs(branches['opposite']['base_y_over_py']) < 1e-5):
        raise ArithmeticError('未辨认出与基座绕 Y 自转耦合的反向支')
    return [branches['same'], branches['opposite']]


def analyze(ns, beta, gxy, yoke_nc=None):
    from simulation import assemble_decay
    config = Case(ns=ns, nc=ns//2, calibrated=True, nu=0.)
    system, rig, wings = assemble_decay(config, beta, gxy, yoke_nc)
    base_y = rig.bodies[0].GetOffset_w()+4
    start_shell = wings.panels[0]['nodes'][0].NodeGetOffsetVelLevel()
    tip = np.zeros((2, system.GetNumCoordsVelLevel()))
    for i, side in enumerate((-1, 1)):
        panel = wings.panels[4*i+3]
        tip[i, base_y] = -side
        for sign, j in zip((-1, 1), panel['rows'][-1, [0, -1]]):
            tip[i, panel['nodes'][j].NodeGetOffsetVelLevel()] = sign*side/wings.chord
    with TemporaryDirectory(prefix='s29_modes_') as temp:
        prefix = str(Path(temp)/'wing')
        system.WriteSystemMatrices(True, True, True, True, prefix, False)
        matrices = read_matrices(prefix)
    return modes(matrices, tip, base_y, start_shell, beta)


def run(ns_list, calibration, series='uniform'):
    """在 baseline 上下文内调用。每一系列冻结一次静标 Gxy。"""
    from calibration import calibrate
    from solar_wing import wing_data
    from decay_drive import torsion_beta
    spec, _ = wing_data()
    beta = torsion_beta(Case())
    gxy = calibrate(spec, calibration, calibration//2)
    rows = []
    for ns in ns_list:
        yoke_nc = 2*ns if series == 'root' else ns//2
        for result in analyze(ns, beta, gxy, yoke_nc):
            rows.append(dict(series=series, calibration_ns=calibration, ns=ns, nc=ns//2,
                             yoke_nc=yoke_nc, **result))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ns', nargs='+', type=int, default=[4, 8, 12, 16, 20, 24, 32, 40])
    parser.add_argument('--calibration', type=int, choices=(8, 32), default=8)
    parser.add_argument('--series', choices=('uniform', 'root'), default='uniform')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if any(ns < 4 or ns % 2 for ns in args.ns):
        parser.error('每段展向网格数须为不小于 4 的偶数')
    with baseline():
        rows = run(args.ns, args.calibration, args.series)
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
