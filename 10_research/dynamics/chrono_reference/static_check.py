"""固定平台，分别加载单翼并核对静弯曲、静扭转及线性应变能。

示例：python -B static_check.py --case ALL --output static.csv
弯曲为翼尖 +X 均布合力，扭转为绕外展轴的纯力偶，均在初始构型上定义。
"""
import argparse
import csv
from contextlib import redirect_stdout
from pathlib import Path
import sys

import numpy as np
import pychrono as ch

from ledger import Ledger
from setup_case import baseline
from simulation import Case


CASES = ('LOW', 'NOMINAL', 'HIGH')
MESHES = [(2, 2), (4, 2), (4, 4), (8, 4), (12, 6), (16, 8), (24, 12)]
FORCE, TORQUE = .01, .01  # N, N m


def beam(spec):
    """原梁完整静力解、主程序 4 弯 2 扭解，以及分段积分的独立校核。"""
    from solar_wing import beam_rows, element_matrices, modes
    L = spec['lengths']
    d = np.r_[np.cumsum(L[::-1])[::-1], 0.]  # 各铰至梢部力臂，末端补零
    hinge = FORCE * np.sum(d[:-1]**2/spec['k_hinges'])
    panel = FORCE * np.sum((d[:-1]**3-d[1:]**3)/(3*spec['EI']))
    twist = TORQUE * np.sum(L/spec['GJ'])

    n = 12
    M, K = element_matrices(spec, n)[:2]
    w, _, _, phi, _ = beam_rows(n, L, len(L)*n-1, 1.)
    tip = np.vstack((w, phi))
    loads = np.array([FORCE, TORQUE])
    full = loads * np.diag(tip @ np.linalg.solve(K, tip.T))
    np.testing.assert_allclose(full, [hinge+panel, twist], rtol=1.e-6, atol=0.)
    omega, modeset = modes(M, K, n, 4, 2)
    reduced = loads * np.sum(((tip @ modeset)/omega)**2, axis=1)
    return dict(beam_w_m=full[0], beam_hinges_w_m=hinge, beam_phi_rad=full[1],
                reduced_w_m=reduced[0], reduced_phi_rad=reduced[1])


def linear_energy(cells, initial, final):
    """从动态程序的同一势能函数取二次项，对应 DoStaticLinear 参考切线。"""
    delta = final-initial

    def even(s):
        return (cells.strain_energy(*(initial+s*delta))
                + cells.strain_energy(*(initial-s*delta)))/2

    # Green 应变至多二次，偶部仅含 s^0、s²、s^4。消去常数与四次项。
    return (16*even(.5) - even(1.) - 15*even(0.))/3


def solve(spec, roots, cfg, side, torsion):
    """采用动态程序的壳、边框、弹性铰与读数。每个静载工况从零重新装配。"""
    from assembly import xyz
    from wings import Wings

    system = ch.ChSystemSMC()
    system.SetGravitationalAcceleration(ch.ChVector3d())
    system.SetNumThreads(1)
    system.SetSolver(ch.ChSolverSparseLU())
    base = ch.ChBody()
    base.SetFixed(True)
    system.Add(base)
    if cfg.calibrated:
        from calibration import calibrate
        gxy = calibrate(spec)
    else:
        gxy = None
    wing = Wings(system, base, spec, roots, cfg.ns, cfg.nc, cfg.nu, cfg.frame_mass, gxy)
    i = int(side == 1)
    panel = wing.panels[4*i+3]
    tip = [panel['nodes'][j] for j in panel['rows'][-1]]
    b = wing.chord
    z = np.linspace(-b/2, b/2, cfg.nc+1)
    if torsion:
        # t_x(z) = side * 12 M z / b³，按端边线性形函数精确积分。
        q = np.zeros_like(z)
        q[:-1] += 2*z[:-1] + z[1:]
        q[1:] += z[:-1] + 2*z[1:]
        q *= side * 2/(b*b*cfg.nc)
        np.testing.assert_allclose([q.sum(), q@z], [0., side], atol=1.e-13, rtol=0.)
        load = TORQUE
    else:
        q = wing.weights
        np.testing.assert_allclose([q.sum(), q@z], [1., 0.], atol=1.e-13, rtol=0.)
        load = FORCE
    for n, weight in zip(tip, q):
        n.SetForce(ch.ChVector3d(load*weight, 0., 0.))
    system.Setup()
    cells = Ledger([], wing.panels).cells

    def state():
        return np.array([(xyz(n.GetPos()), xyz(n.GetSlope1()))
                         for n in cells.nodes])[cells.q].transpose(2, 0, 1, 3)

    initial = state()
    if not system.DoStaticLinear():
        raise ArithmeticError('线性静力求解失败')
    obs = wing.observe(np.array([0., 0., 0., 1., 0., 0., 0.]))
    shell = linear_energy(cells, initial, state())
    hinge = obs['V_hinge']
    # 扭转时，翼尖可出现截面畸变。载荷功必须用共轭位移，不能直接代入端点角。
    conjugate = q @ (np.array([n.GetPos().x for n in tip])-roots[i, 0])
    work = .5 * load * conjugate
    if not (work > 0 and shell > 0 and hinge >= 0):
        raise ArithmeticError('静力载荷功或应变能无效')
    error = (shell+hinge)/work-1
    np.testing.assert_allclose(error, 0., atol=1.e-4)
    if torsion:
        return dict(ancf_phi_rad=obs['phi'][i], work_phi_rad=conjugate,
                    torsion_shell_J=shell, torsion_hinges_J=hinge, torsion_work_rel=error)
    np.testing.assert_allclose(obs['w'][i], conjugate, rtol=1.e-9, atol=1.e-14)
    return dict(ancf_w_m=obs['w'][i], bending_shell_J=shell,
                bending_hinges_J=hinge, bending_work_rel=error)


def run(cases=CASES, meshes=MESHES, sides=(-1, 1), calibrated=False):
    """在 setup_case.baseline() 内调用，返回每个工况和每侧翼的对照表。"""
    from solar_wing import wing_data
    rows = []
    for case in cases:
        spec, roots = wing_data(case, Case.tier)
        ref = beam(spec)
        for ns, nc in meshes:
            cfg = Case(case=case, ns=ns, nc=nc, calibrated=calibrated,
                       nu=0. if calibrated else Case.nu)
            for side in sides:
                b = solve(spec, roots, cfg, side, False)
                t = solve(spec, roots, cfg, side, True)
                rows.append(dict(case=case, calibrated=calibrated, side='NY' if side == -1 else 'PY',
                                 ns=ns, nc=nc, force_N=FORCE, torque_Nm=TORQUE,
                                 **ref, **b, **t,
                                 bending_diff_pct=100*(b['ancf_w_m']/ref['beam_w_m']-1),
                                 torsion_diff_pct=100*(t['ancf_phi_rad']/ref['beam_phi_rad']-1)))
    return rows


def mesh(s):
    ns, nc = map(int, s.split('x'))
    if min(ns, nc) < 1:
        raise argparse.ArgumentTypeError('网格数须为正整数')
    return ns, nc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrated', action='store_true', help='使用 8×4 静扭转标定的正交壳')
    parser.add_argument('--case', choices=(*CASES, 'ALL'), default='NOMINAL')
    parser.add_argument('--side', choices=('NY', 'PY', 'BOTH'), default='BOTH')
    parser.add_argument('--mesh', type=mesh, nargs='+', default=MESHES, metavar='NSxNC')
    parser.add_argument('--output', type=Path, help='默认向标准输出写 CSV')
    args = parser.parse_args()
    sides = {'NY': (-1,), 'PY': (1,), 'BOTH': (-1, 1)}[args.side]
    with redirect_stdout(sys.stderr), baseline():
        rows = run(CASES if args.case == 'ALL' else [args.case], args.mesh, sides, args.calibrated)

    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    if args.output:
        with args.output.open('w', encoding='utf-8', newline='') as out:
            write(out)
    else:
        write(sys.stdout)


if __name__ == '__main__':
    main()
