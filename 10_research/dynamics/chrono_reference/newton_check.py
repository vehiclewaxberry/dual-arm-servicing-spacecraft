"""对同一份 Chrono 二进制切换 EAS，比较单元中心差分和四组整星失败工况。"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import eigh

from ringdown import Study, assembly
from setup_case import baseline

CASES = ((8, 4000, 'zero'), (12, 4000, 'zero'), (12, 2000, 'shell'), (16, 2000, 'shell'))


def cell(n, beta, dt, gxy, eas):
    """实际 YOKE 单格，24 个自由度。位置扰动 ε 米，厚向向量扰动 50ε。"""
    import pychrono as ch
    import pychrono.fea as fea
    from assembly import xyz
    from wings import make_panel
    from solar_wing import wing_data
    from ledger import _Cells

    spec, _ = wing_data()
    length, width, h, mass, ei = (spec[k][0] for k in ('lengths', 'chords', 'thicks', 'masses', 'EI'))
    system = ch.ChSystemSMC()
    system.SetGravitationalAcceleration(ch.ChVector3d())
    system.SetNumThreads(1)
    system.SetSolver(ch.ChSolverSparseLU())
    panel = make_panel(system, np.zeros(3), 1, length/n, width/(2*n), h, mass/(2*n*n),
                       ei/(2*n), 1, 1, 0., gxy, beta, eas)
    system.Setup()
    energy = _Cells([panel])
    element = fea.CastToChElementShellANCF_3423(panel['mesh'].GetElement(0))
    order = panel['quads'][0]
    nodes = [panel['nodes'][j] for j in order]
    state = np.array([(xyz(a.GetPos()), xyz(a.GetSlope1())) for a in nodes])
    force = ch.ChVectorDynamicd(24)
    before, after = [], []

    def response(dq, velocity=None, *, record=False):
        delta = dq.reshape(state.shape)
        speed = delta*(2/dt) if velocity is None else velocity.reshape(state.shape)
        for node, (r, d), (v, w) in zip(nodes, state+delta, speed, strict=True):
            node.SetPos(ch.ChVector3d(*r))
            node.SetSlope1(ch.ChVector3d(*d))
            node.SetPosDt(ch.ChVector3d(*v))
            node.SetSlope1Dt(ch.ChVector3d(*w))
        element.ComputeInternalForces(force)
        if eas and record:
            before.append(element.GetEASResidualBefore())
            after.append(element.GetEASResidualAfter())
        return np.array(force.GetVect()).ravel()

    def matrices():
        with TemporaryDirectory(prefix='s29cell-') as folder:
            prefix = folder+'/cell'
            system.WriteSystemMatrices(True, True, True, False, prefix, False)

            def read(key):
                i, j, v = np.loadtxt(f'{prefix}_{key}.dat', ndmin=2).T
                matrix = np.zeros((24, 24))
                np.add.at(matrix, (i.astype(int), j.astype(int)), v)
                ids = np.arange(24).reshape(4, 6)[order].ravel()
                return matrix[np.ix_(ids, ids)]
            return read('K'), read('M'), read('R') if beta else np.zeros((24, 24))

    response(np.zeros(24))
    k, m, r = matrices()
    tangent = k+2*r/dt
    effective = tangent+4*m/dt**2
    # 校验独立壳能量二次型与消元后的切线一致。固定随机种子，避免刚体零空间。
    u = np.random.default_rng(29).normal(size=24)*1.e-9
    response(np.zeros(24))
    a = energy.current_strains()
    response(u)
    b = energy.current_strains()
    energy_error = abs(2*energy.elastic_form(*(y-x for x, y in zip(a, b, strict=True)))/(u@k@u)-1)
    moving_r, power_error = None, None
    if eas and beta:
        # 非零变形与非零速度。独立比较实际内力差、速度切线和应变率二次型。
        rng = np.random.default_rng(29)
        scale = np.tile([1., 1., 1., 50., 50., 50.], 4)
        q = rng.normal(size=24)*scale*2.e-7
        v = rng.normal(size=24)*scale*.002
        elastic = response(q, np.zeros_like(v))
        damped = response(q, v)
        _, _, damping = matrices()
        ds = .001*scale
        jac = np.column_stack([(response(q, v-e)-response(q, v+e))/2 for e in np.diag(ds)])/ds
        moving_r = np.linalg.norm(jac-damping)/np.linalg.norm(jac)
        response(q-dt*v, v)
        lo = energy.current_strains()
        response(q+dt*v, v)
        hi = energy.current_strains()
        power = (elastic-damped)@v
        estimate = 2*beta*energy.elastic_form(*((y-x)/(2*dt) for x, y in zip(lo, hi, strict=True)))
        power_error = abs(estimate/power-1.)
        if not (power > 0 and power_error < 1.e-7 and moving_r < 1.e-8):
            raise ArithmeticError(f'运动状态耗散异常 {power} {power_error} {moving_r}')
    for eps in (1.e-8, 1.e-10):
        response(np.zeros(24))
        before.clear()
        after.clear()
        step = eps*np.tile([1., 1., 1., 50., 50., 50.], 4)
        def probe(perturbation):
            # 两侧都从同一平衡态出发，排除上一次扰动留下的增强应变。
            response(np.zeros(24))
            return response(perturbation, record=True)
        fd = np.column_stack([(probe(-e)-probe(e))/2 for e in np.diag(step)])/step
        diff = fd-tangent
        # 对称部分相对有效切线的广义特征值，仅用于局部量级诊断。
        bound = max(abs(eigh(.5*(diff+diff.T), effective, eigvals_only=True)))
        mismatch = np.linalg.norm(diff)/np.linalg.norm(fd)
        r_error = np.linalg.norm(r-beta*k)/np.linalg.norm(r) if beta else 0.
        if not (energy_error < 1.e-5 and np.isfinite([bound, mismatch, r_error]).all()):
            raise ArithmeticError('单元能量或切线检查失败')
        if eas and not (mismatch < 1.e-5 and r_error < 1.e-9 and bound < 1.e-3
                        and np.isfinite(before+after).all() and max(after) < 1.e-12):
            raise ArithmeticError(f'EAS 一致性检查失败 {n} {eps} {mismatch} {r_error} {bound} {max(after)}')
        yield dict(n=n, dt_s=dt, beta_s=beta, eas=int(eas), epsilon_m=eps,
                   fd_relative=mismatch, effective_sym_radius=bound, R_vs_betaK=r_error,
                   energy_relative=energy_error, HE_before_max=max(before, default=None),
                   HE_after_max=max(after, default=None), moving_R_rel=moving_r,
                   moving_power_rel=power_error)


def trial(study, steps):
    """捕获原版牛顿失败，但不接受失败步，也不把其他异常归为该类。"""
    parts, _, beta, _ = assembly(study)
    system, _, wings, stepper = parts[:4]
    stepper.SetJacobianUpdateMethod(stepper.JacobianUpdate_AUTOMATIC)
    success = []
    failure = 0
    for i in range(1, steps+1):
        try:
            system.DoStepDynamics(1./study.hz)
        except RuntimeError as exc:
            if study.eas or 'Newton did not converge' not in str(exc):
                raise
            failure = i
            break
        if stepper.GetNumTerminated() or abs(system.GetChTime()-i/study.hz) > 1.e-10:
            raise ArithmeticError('检测到接受终止步或时间异常')
        success.append(stepper.GetNumStepIterations())
    return dict(n=study.n, hz=study.hz, beta_s=beta, eas=int(study.eas), torque_Nm=study.amplitude,
                requested_steps=steps, completed=len(success), failed_at=failure,
                failed_step_iters=int(stepper.GetNumStepIterations()) if failure else 0,
                max_iter_accepted=max(success, default=0), closure_m=wings.closure()[0] if not failure else None)


def write(path, rows):
    rows = list(rows)
    with path.open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(folder, steps):
    from calibration import calibrate
    from solar_wing import wing_data
    from decay_drive import torsion_beta
    folder.mkdir(parents=True, exist_ok=False)
    gxy = calibrate(wing_data()[0], 32, 16)[0]
    beta = torsion_beta(Study().case())
    write(folder/'cell.csv',
          (row for n, hz, damping in CASES for eas in (False, True)
           for row in cell(n, beta if damping == 'shell' else 0., 1./hz, gxy, eas)))
    results = []
    for n, hz, damping in CASES:
        for torque in (.05, 0.):
            for eas in (False, True):
                case = Study(n=n, hz=hz, damping=damping, amplitude=torque, eas=eas)
                row = trial(case, steps)
                results.append(row)
                print(row, flush=True)
    write(folder/'newton.csv', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 40000:
        parser.error('步数超出范围')
    with baseline():
        run(args.output, args.steps)
