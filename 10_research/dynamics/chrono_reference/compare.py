"""运行 S29-R 成对仿真，写出便于复核的 SI 时程、差值与配置。"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np

from setup_case import baseline, sha
from simulation import Case, reference, simulate


PRESETS = {
    'main': {}, 'rigid': dict(rigid=True), 'rigid22': dict(rigid=True, lock=False),
    'release': dict(lock=False), 'rest': dict(torque=0., duration=.05),
    'low': dict(case='LOW'), 'high': dict(case='HIGH'), 'basic': dict(tier='BASIC'),
    'dt': dict(steps=4000, stride=4), 'coarse': dict(ns=2), 'fine': dict(nc=4),
    'calibrated': dict(calibrated=True, nu=0.),
    'calibrated_dt': dict(calibrated=True, nu=0., steps=4000, stride=4),
    'calibrated_fine': dict(calibrated=True, nu=0., nc=4),
    'calibrated_span': dict(calibrated=True, nu=0., ns=8),
    'calibrated_8x4': dict(calibrated=True, nu=0., ns=8, nc=4),
    'calibrated_half': dict(calibrated=True, nu=0., ns=8, nc=4, steps=4000, stride=4),
    'calibrated_dense': dict(calibrated=True, nu=0., ns=12, nc=6),
    'calibrated_release': dict(calibrated=True, nu=0., ns=8, nc=4, lock=False),
    'mass': dict(frame_mass=1e-6), 'tolerance': dict(tol=1e-5),
}


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rotation_gap(q, r):
    """最短转角，四元数变号不影响结果。用弦长保留小角度精度。"""
    p, s = q/norm(q)[..., None], r/norm(r)[..., None]
    return 4*np.arcsin(np.minimum(norm(p-s), norm(p+s))/2)


def balance(x):
    return x['T'] + x['V'] + x['dissipation'] - x['work']


def audit(x):
    """无外载。残差为相对于初值的最大漂移，按惯性系固定原点计算角动量。"""
    b = balance(x)
    d = {key: float(norm(x[k]-x[k][0]).max()) for key, k in (
        ('com_m', 'com'), ('linear_kg_m_s', 'P'), ('angular_kg_m2_s', 'H'))}
    d['energy_J'] = float(abs(b-b[0]).max())
    d['peak_work_J'] = float(abs(x['work']).max())
    if 'closure' in x:
        d['closure_m'], d['closure_sin'] = abs(x['closure']).max(axis=0).tolist()
    return d


def responses(a, b):
    na, nb, diff = (np.max(abs(x), axis=0) for x in (a, b, a-b))
    l2 = [float(u/v) if v > 1e-13 else None for u, v in
          zip(np.linalg.norm(a-b, axis=0), np.linalg.norm(b, axis=0))]
    return dict(first_peak=na.tolist(), second_peak=nb.tolist(),
                max_abs_diff=diff.tolist(), relative_l2=l2)


def gaps(a, b):
    ya, yb = a['y'], b['y']
    return (norm(ya[:, :3]-yb[:, :3]), rotation_gap(ya[:, 3:7], yb[:, 3:7]),
            norm(a['tcp']-b['tcp']))


def compare(a, b):
    """比较相同采样时刻的轨迹。第一组减第二组，L2 分母取第二组。"""
    if a['y'].shape != b['y'].shape:
        raise ValueError('采样数或状态维数不同')
    for x in (a, b):
        if not all(len(z) == len(x['y']) and np.isfinite(z).all() for z in x.values()):
            raise ValueError('时程长度不一致或有非有限值')
        np.testing.assert_allclose(norm(x['y'][:, 3:7]), 1., rtol=0., atol=1e-8)
    np.testing.assert_allclose(a['y'][0], b['y'][0], rtol=0., atol=1e-11)
    pos, angle, tcp = gaps(a, b)
    dq = abs(a['y'][:, 7:23]-b['y'][:, 7:23]).max(axis=0).reshape(2, 8)
    return dict(base_position_m=float(pos.max()), base_angle_rad=float(angle.max()),
                tcp_AB_m=tcp.max(axis=0).tolist(), joint_A1_B1_rad=dq[:, 0].tolist(),
                arm_rad=float(dq[:, :6].max()), finger_m=float(dq[:, 6:].max()),
                hinge_rad=abs(a['hinge']-b['hinge']).max(axis=0).tolist(),
                tip_m=responses(a['w'], b['w']), twist_rad=responses(a['phi'], b['phi']))


def save(folder, a, b, meta, hashes, native=None):
    cfg = Case(**meta['config'])
    t = cfg.times()[::cfg.stride]
    if len(t) != len(a['y']) or meta['nonconverged_steps']:
        raise ArithmeticError('时间轴不符或存在未收敛步')
    runs = dict(chrono=a, reference=b)
    if native is not None:
        runs['native'] = native
    summary = dict(run=meta, python=platform.python_version(), numpy=np.__version__,
                   input_sha256=hashes, wing_order=['NY', 'PY'],
                   balance={k: audit(v) for k, v in runs.items()},
                   chrono_vs_reference=compare(a, b))
    if native is not None:
        summary['chrono_vs_native'] = compare(a, native)
    summary['module_sha256'] = {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}
    cols = {'time_s': t}
    arrays = {'time': t}
    for key, x in runs.items():
        arrays.update({name+'_'+key: data for name, data in x.items()})
        for j, wing in enumerate(('NY', 'PY')):
            cols[key+'_w_'+wing+'_um'] = 1e6*x['w'][:, j]
            cols[key+'_phi_'+wing+'_urad'] = 1e6*x['phi'][:, j]
        for idx, joint in ((7, 'A1'), (15, 'B1')):
            cols[key+'_'+joint+'_rad'] = x['y'][:, idx]
        cols[key+'_balance_J'] = balance(x)-balance(x)[0]
    pos, angle, tcp = gaps(a, b)
    cols.update(base_gap_um=pos*1e6, attitude_gap_urad=angle*1e6,
                tcp_A_gap_um=tcp[:, 0]*1e6, tcp_B_gap_um=tcp[:, 1]*1e6)
    report = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder/'comparison.npz', **arrays)
    np.savetxt(folder/'history.csv', np.column_stack(list(cols.values())),
               fmt='%.15g', delimiter=',', header=','.join(cols), comments='')
    (folder/'summary.json').write_text(report+'\n', encoding='utf-8')
    return summary


def run(name, folder):
    if folder.exists():
        raise FileExistsError(f'结果目录已存在 {folder}，请指定新目录')
    cfg = Case(**PRESETS[name])
    with baseline() as hashes:
        a, meta = simulate(cfg)
        b = reference(cfg)
        native = reference(cfg, native=True) if name in ('main', 'calibrated_8x4') else None
        result = save(folder, a, b, meta, hashes, native)
    print(name, json.dumps(result['chrono_vs_reference'], indent=2))
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='新建结果目录')
    parser.add_argument('--preset', choices=[*PRESETS, 'all'], default='main')
    args = parser.parse_args()
    if args.preset != 'all':
        run(args.preset, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    primary = run('main', args.output/'main')
    checks = {}
    calibrated = refined = None
    for name in PRESETS:
        if name == 'main':
            continue
        other = run(name, args.output/name)
        if name == 'calibrated':
            calibrated = other
        elif name == 'calibrated_8x4':
            refined = other
            checks[name+'_vs_calibrated'] = compare(other, calibrated)
        elif name in ('calibrated_half', 'calibrated_dense'):
            checks[name+'_vs_calibrated_8x4'] = compare(other, refined)
        elif name in ('calibrated_dt', 'calibrated_fine', 'calibrated_span'):
            checks[name+'_vs_calibrated'] = compare(other, calibrated)
        if name in ('dt', 'coarse', 'fine', 'mass', 'tolerance'):
            checks[name+'_vs_main'] = compare(other, primary)
    (args.output/'sensitivity.json').write_text(
        json.dumps(checks, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
