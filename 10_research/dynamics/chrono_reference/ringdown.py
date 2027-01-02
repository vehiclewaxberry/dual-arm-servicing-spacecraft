"""S29-R 自由漂浮整星长时撤载试验。研究入口，原 compare/decay 的默认工况不变。"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform

import numpy as np

from compare import audit, compare, responses
from decay_drive import RELEASE, pulse
from decay_reference import reference_decay
from hinge_damping import calibration, coefficients
from hinge_load import rates
from ledger import Ledger
from setup_case import baseline, sha
from simulation import Case, _assemble


@dataclass(frozen=True)
class RingCase(Case):
    """仅本入口支持长时程。积分采用固定步长，观察间隔为 1 ms。"""
    ns: int = 16
    nc: int = 8
    steps: int = 4000
    stride: int = 4
    duration: float = 20.
    calibrated: bool = True
    nu: float = 0.

    def times(self):
        return self._time_grid(60.)


@dataclass(frozen=True)
class Study:
    n: int = 16
    hz: int = 4000
    seconds: float = 20.
    release: float = RELEASE
    amplitude: float = .05
    damping: str = 'modal'
    eas: bool = True

    def case(self):
        if (type(self.n) is not int or self.n not in (4, 8, 12, 16, 20, 24)
                or type(self.hz) is not int or self.hz not in (2000, 4000, 8000)
                or self.damping not in ('zero', 'shell', 'local', 'coupled', 'zoned', 'modal')
                or type(self.eas) is not bool or not 0 < self.release < self.seconds
                or not np.isfinite(self.amplitude)):
            raise ValueError('试验配置无效')
        cfg = RingCase(ns=self.n, nc=self.n//2, steps=self.hz, stride=self.hz//1000,
                       duration=self.seconds, torque=self.amplitude)
        if not np.any(cfg.times()[::cfg.stride] == self.release):
            raise ValueError('撤载时刻须落在采样点上')
        return cfg

    @property
    def native(self):
        return self.damping != 'zero'


def assembly(study):
    from calibration import calibrate
    from solar_wing import wing_data
    cfg = study.case()
    fit = calibration(cfg, zoned=study.damping == 'zoned', shell_modes=study.damping == 'modal')
    beta, matrix = coefficients(fit, study.damping)
    gxy = calibrate(wing_data(cfg.case, cfg.tier)[0], 32, 16)
    parts = _assemble(cfg, beta, gxy, 2*cfg.ns, release=study.release, hinge_damping=matrix,
                      consistent_eas=study.eas)
    return parts, fit, beta, matrix


def runtime(version, has_load):
    """记录实际导入的二进制文件。私有源码构建从匹配的构建目录读取版本。"""
    import pychrono as ch
    from pychrono import _core, _fea
    binary = {name: sha(Path(module.__file__)) for name, module in
              (('core', _core), ('fea', _fea))}
    if has_load:
        import _s29loads
        binary['hinge'] = sha(Path(_s29loads.__file__))
    for parent in Path(ch.__file__).resolve().parents:
        lib = parent/'lib/libChrono_core.so'
        if lib.is_file():
            binary['library'] = sha(lib)
            header = parent/'chrono/ChVersion.h'
            if (version == 'unknown' and header.is_file()
                    and '#define CHRONO_VERSION "10.0.0"' in header.read_text()):
                version = '10.0.0'
            break
    return version, binary


def shell(study, progress=False):
    """保持既有积分容差和上限。Chrono 内部可刷新旧雅可比，不接受终止步。"""
    from parameters import service
    cfg = study.case()
    times = cfg.times()
    parts, fit, beta, matrix = assembly(study)
    system, rig, wings, stepper, motor, version, gxy, mass = parts
    version, binaries = runtime(version, matrix.any())
    stepper.SetJacobianUpdateMethod(stepper.JacobianUpdate_AUTOMATIC)
    ledger = Ledger(rig.bodies + wings.edges, wings.panels)
    dt = 1./cfg.steps
    work, last_tau, last_q = 0., 0., service[0]
    iters = np.zeros(len(times)-1, dtype=np.int32)
    rows = []
    clock = 0.
    loss = np.zeros((len(times), 3))
    previous_rate = rates(wings)
    weights = np.repeat(np.tile(np.broadcast_to(beta, (4,)), 2),
                        [len(p['quads']) for p in wings.panels])
    previous_strain = ledger.cells.current_strains() if weights.any() else None
    for i, t in enumerate(times):
        if i:
            try:
                system.DoStepDynamics(dt)
            except RuntimeError as exc:
                raise RuntimeError(f'Chrono 失败，步号 {i}，t={t:g} s，{study}') from exc
            iters[i-1] = stepper.GetNumStepIterations()
            clock += dt  # 不把浮点逐次累加与 i/hz 的微小差异误判为丢步
            if (stepper.GetNumTerminated() or not 1 <= iters[i-1] <= 30
                    or abs(system.GetChTime()-clock) > 1.e-10):
                raise ArithmeticError(f'第 {i} 步未收敛或时间异常')
        y = rig.state()
        tau = motor.GetMotorTorque()
        if not np.isfinite(tau) or abs(tau-pulse(t, cfg.torque, study.release)) > 1.e-12:
            raise ArithmeticError(f'第 {i} 步力矩错误')
        work += .5*(tau+last_tau)*(y[7]-last_q)
        last_tau, last_q = tau, y[7]
        velocity = rates(wings)
        if i:
            # HHT α=0 为梯形法。逐积分步计算耗散，避免用稀疏的输出速度
            # 平方积分时混入高频交替速度。铰按翼记录完整二次型。
            mid = .5*(velocity + previous_rate)
            loss[i, 1:] = dt*np.sum((mid @ matrix)*mid, axis=1)
            if previous_strain is not None:
                current = ledger.cells.current_strains()
                delta = (a-b for a, b in zip(current, previous_strain, strict=True))
                # EAS 消元是线性投影，U(Δε) 是应变增量的二次型，非 U 的差分。
                loss[i, 0] = 2/dt*ledger.cells.elastic_form(*delta, weight=weights)
                previous_strain = current
        previous_rate = velocity
        if i % cfg.stride:
            continue
        r = ledger.measure()
        r.update(wings.observe(y, include_chord=True))
        r.update(t=t, tau=tau, y=y, work=work, tcp=rig.tcp(), nodes=wings.scene(),
                 V=r['V_shell']+r['V_hinge'], closure=wings.closure(), hinge_rate=velocity)
        rows.append(r)
        if progress and i and (t == study.release or i % (cfg.steps//2) == 0):
            print(f't={t:.3f} max_iter={iters[:i].max()} w={r["w"]} phi={r["phi"]}', flush=True)
    x = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    if not all(np.isfinite(v).all() for v in x.values()):
        raise ArithmeticError('壳时程存在无效值')
    np.testing.assert_allclose(x['mass'], mass, rtol=0, atol=1.e-10)
    if not np.isfinite(loss).all() or np.min(loss) < 0.:
        raise ArithmeticError('分步耗散无效')
    x['loss_increment'] = np.vstack((np.zeros(3), loss[1:].reshape(-1, cfg.stride, 3).sum(axis=1)))
    totals = np.cumsum(x['loss_increment'], axis=0)
    x['shell_loss'] = totals[:, 0]
    x['hinge_loss'] = totals[:, 1:].sum(axis=1)
    x['dissipation'] = x['shell_loss'] + x['hinge_loss']
    run = dict(study=asdict(study), config=asdict(cfg), chrono=version, fit=fit, beta_s=beta,
               binary_sha256=binaries, hht_alpha=stepper.GetAlpha(),
               max_attempt_iters=int(stepper.GetMaxIters()), tol=cfg.tol,
               jacobian=stepper.GetJacobianUpdateMethodAsString(stepper.GetJacobianUpdateMethod()),
               iterations=int(stepper.GetNumIterations()), setups=int(stepper.GetNumSetupCalls()),
               solves=int(stepper.GetNumSolveCalls()),
               reference_damping='native' if study.native else 'zero',
               hinge_Nms_rad=matrix.tolist(), calibration_mesh=[32, 16], gxy_Pa=gxy.tolist(),
               yoke_nc=2*cfg.ns, shells=sum(len(p['quads']) for p in wings.panels),
               steps=len(iters), max_iter=int(iters.max()), mean_iter=float(iters.mean()),
               nonconverged_steps=int(stepper.GetNumTerminated()))
    return x, iters, run


def evaluate(study, x, b):
    """只在撤载后按同步时刻比较。能量闭合另用独立耗散积分检查。"""
    cfg = study.case()
    t = cfg.times()[::cfg.stride]
    i = np.searchsorted(t, study.release)
    tau = [pulse(u, cfg.torque, study.release) for u in t]
    result = {}
    for label, run in [('chrono', x), ('reference', b)]:
        np.testing.assert_array_equal(run['t'], t)
        np.testing.assert_allclose(run['tau'], tau, rtol=0., atol=1.e-12)
        if np.ptp(run['work'][i:]) > 1.e-16 or np.min(np.diff(run['dissipation'])) < -1.e-16:
            raise ArithmeticError('撤载后仍有输入功或累计耗散异常')
        if any(run[k].shape != (len(t), 2) for k in ('w', 'phi')):
            raise ValueError('双翼数据缺失')
        energy = (run['V']+run['T'])[i:]
        if energy[0] <= 0:
            raise ArithmeticError('释放时机械能无效')
        loss = run['dissipation'][i:] - run['dissipation'][i]
        result[label] = dict(audit(run), release_J=float(energy[0]), end_J=float(energy[-1]),
                             loss_J=float(loss[-1]),
                             free_balance_rel=float(np.max(abs(energy-energy[0]+loss))/energy[0]))
    for key in ('shell', 'hinge'):
        loss = x[key+'_loss']
        result['chrono'][key+'_J'] = float(loss[-1]-loss[i])
    result['whole'] = compare(x, b)
    for key in ('phi', 'w'):
        result[key] = responses(x[key][i:], b[key][i:])
    return result


def run_case(study, out, hashes, progress=False):
    """须在 baseline() 内调用。完成两条独立积分和时程复核后才写出新目录。"""
    from verify_ringdown import verify
    if out.exists():
        raise FileExistsError(out)
    if study.amplitude == 0.:
        raise ValueError('撤载对比需要非零输入，静止试验请用 newton_check.py')
    source = sources()
    x, iterations, meta = shell(study, progress=progress)
    beam = reference_decay(study.case(), study.native, release=study.release)
    verify(study, x, beam, iterations, meta)
    if source != sources():
        raise RuntimeError('积分过程中源文件发生变化，请在固定版本上运行')
    return save(out, x, beam, iterations, meta, hashes, provenance=dict(module_sha256=source))


def sources():
    """在积分时记录研究模块、补丁和独立标定输入的摘要，便于复算定位。"""
    folder = Path(__file__).parent
    files = [*folder.glob('*.py'), *folder.glob('native/*'), folder/'validation'/'zone24.json']
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(files) if p.is_file()}


def save(out, x, b, iters, run, hashes, *, provenance=None):
    summary = dict(run=run, metrics=evaluate(Study(**run['study']), x, b),
                   input_sha256=hashes, numpy=np.__version__, python=platform.python_version(),
                   provenance=provenance if provenance is not None else dict(module_sha256=sources()))
    arrays = dict(time=x['t'], iterations=iters)
    for suffix, data in (('chrono', x), ('reference', b)):
        arrays.update({k+'_'+suffix: v for k, v in data.items() if k != 't'})
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/'comparison.npz', **arrays)
    summary['archive_sha256'] = sha(out/'comparison.npz')
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=16)
    parser.add_argument('--hz', type=int, default=4000)
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--release', type=float, default=RELEASE)
    parser.add_argument('--amplitude', type=float, default=.05)
    parser.add_argument('--damping', choices=['zero', 'shell', 'local', 'coupled', 'zoned', 'modal'], default='modal')
    parser.add_argument('--stock', action='store_true', help='仅用于对照，关闭 EAS 修复')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    case = Study(args.n, args.hz, args.seconds, args.release, args.amplitude, args.damping, not args.stock)
    with baseline() as inputs:
        record = run_case(case, args.output, inputs, progress=True)
        print(json.dumps(record['metrics'], indent=2, allow_nan=False))
