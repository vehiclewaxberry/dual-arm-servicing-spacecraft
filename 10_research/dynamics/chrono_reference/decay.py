"""S29-R 的 A1 脉冲撤载试验。两个积分器独立推进，SI 单位，NY / PY 顺序。"""
import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

from compare import compare, responses
from decay_drive import RELEASE, pulse, torsion_beta
from decay_metrics import fit_decay
from decay_reference import reference_decay
from setup_case import baseline, sha
from simulation import Case, simulate


# 每段展向格数，每秒步数，是否加密连接架，是否启用壳阻尼。
PLANS = {
    'zero': (8, 2000, False, False),
    **{f'grid{n}': (n, 2000, False, True) for n in (4, 8, 12, 16, 20)},
    'half': (8, 4000, False, True),
    'root_dt': (8, 2000, True, True),
    **{f'root{n}': (n, 4000, True, True) for n in (8, 12, 16, 20)},
}


def config_for(name):
    n, steps, _, _ = PLANS[name]
    return Case(ns=n, nc=n//2, steps=steps, stride=steps//1000, calibrated=True, nu=0.)


def run_shell(name):
    cfg = config_for(name)
    _, _, root, damped = PLANS[name]
    return simulate(cfg, decay_beta=torsion_beta(cfg) if damped else 0.,
                    calibration_mesh=(32, 16) if root else (8, 4),
                    yoke_nc=2*cfg.ns if root else None)


def released(x):
    """所有时程在同一绝对时间截取，禁止通过相移或幅值归一化降低误差。"""
    t = x['t']
    if (t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0)
            or any(x[k].shape != t.shape or not np.isfinite(x[k]).all()
                   for k in ('t', 'tau', 'work'))):
        raise ValueError('时间、力矩及功须为等长有限序列，时间须严格递增')
    i = np.searchsorted(t, RELEASE)
    if i >= len(t) or t[i] != RELEASE or np.max(abs(x['tau'][i:])) > 1e-12:
        raise ValueError('缺少准确撤载时刻或自由段仍有驱动')
    if np.ptp(x['work'][i:]) > 1e-16:
        raise ValueError('撤载后驱动功变化')
    return slice(i, None)


def measure(x):
    cut = released(x)
    t = x['t'][cut]
    energy = (x['T'] + x['V'])[cut]
    if energy[0] <= 0:
        raise ValueError('释放时机械能须为正')
    def drift(key):
        return float(np.linalg.norm(x[key]-x[key][0], axis=1).max())
    result = dict(poles=[fit_decay(t, y) for y in x['phi'][cut].T],
                  mechanical_release_J=float(energy[0]), mechanical_end_J=float(energy[-1]),
                  free_energy_change_rel=float(energy[-1]/energy[0]-1),
                  free_energy_rise_J=float(np.max(np.maximum(np.diff(energy), 0))),
                  momentum_kg_m_s=drift('P'), angular_kg_m2_s=drift('H'),
                  center_m=drift('com'))
    if 'dissipation' in x:
        # 只有原求解器提供独立的模态耗散积分。
        result['free_balance_range_J'] = float(np.ptp(energy+x['dissipation'][cut]))
    if 'closure' in x:
        result['max_closure_m_sin'] = x['closure'].max(axis=0).tolist()
    return result


def gap(a, b):
    np.testing.assert_array_equal(a['t'], b['t'])
    i = released(a)
    released(b)
    return responses(a['phi'][i], b['phi'][i])


def report(cfg, shell, beam, control, meta):
    """beam 始终是原表阻尼。control 是原求解器的零阻尼对照。"""
    if meta['nonconverged_steps']:
        raise ArithmeticError('存在未收敛步')
    t = cfg.times()[::cfg.stride]
    tau = [pulse(v, cfg.torque) for v in t]
    runs = dict(chrono=shell, reference=beam, zero_reference=control)
    for x in runs.values():
        np.testing.assert_array_equal(x['t'], t)
        np.testing.assert_allclose(x['tau'], tau, atol=1.e-12, rtol=0.)
    return dict(run=meta, observations={k: measure(x) for k, x in runs.items()},
                full_vs_reference=compare(shell, beam),
                free_vs_reference=gap(shell, beam), free_vs_zero_reference=gap(shell, control),
                free_bending_m=responses(shell['w'][released(shell)], beam['w'][released(beam)]))


def save_pair(folder, shell, beam, control, summary):
    folder.mkdir(parents=True, exist_ok=False)
    arrays = dict(time=shell['t'])
    for key, data in (('chrono', shell), ('reference', beam), ('zero_reference', control)):
        arrays.update({k+'_'+key: v for k, v in data.items() if k != 't'})
    np.savez_compressed(folder/'comparison.npz', **arrays)
    (folder/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n',
                                       encoding='utf-8')


def rows(name, summary, previous, adjacent):
    meta = summary['run']
    obs = summary['observations']
    for i, wing in enumerate(('NY', 'PY')):
        a, b = (obs[key]['poles'][i] for key in ('chrono', 'reference'))
        yield dict(name=name, wing=wing, shells=meta['shell_count'], dt_s=1/meta['config']['steps'],
                   calibration_ns=meta['calibration_mesh'][0], ns=meta['config']['ns'],
                   nc=meta['config']['nc'], yoke_nc=meta['yoke_nc'], beta_s=meta['beta_s'],
                   **a, reference_hz=b['frequency_hz'], reference_zeta=b['zeta'],
                   reference_sigma_s=b['sigma_s'],
                   vs_reference_l2=summary['free_vs_reference']['relative_l2'][i],
                   vs_zero_reference_l2=summary['free_vs_zero_reference']['relative_l2'][i],
                   previous=previous, previous_vs_this_l2=adjacent['relative_l2'][i] if previous else '',
                   nonconverged=meta['nonconverged_steps'])


def study(folder, names, hashes, runner=run_shell):
    folder.mkdir(parents=True, exist_ok=False)
    refs, history, previous, table = {}, {}, {}, []
    for name in names:
        cfg = config_for(name)
        if cfg.steps not in refs:
            refs[cfg.steps] = (reference_decay(cfg), reference_decay(cfg, native=False))
        beam, control = refs[cfg.steps]
        shell, meta = runner(name)
        summary = report(cfg, shell, beam, control, meta)
        summary.update(input_sha256=hashes, numpy=np.__version__, python=platform.python_version(),
                       module_sha256={p.name: sha(p) for p in Path(__file__).parent.glob('*.py')})
        # 仅比较同标定、同时间步、同阻尼的相邻网格。另列步长对照。
        series = (tuple(meta['calibration_mesh']), cfg.steps, meta['beta_s'])
        last = previous.get(series, '')
        adjacent = gap(history[last], shell) if last else None
        if last:
            summary['previous_vs_this'] = dict(name=last, twist_rad=adjacent)
        for fine, coarse in (('half', 'grid8'), ('root8', 'root_dt')):
            if name == fine and coarse in history:
                summary['coarse_dt_vs_this'] = gap(history[coarse], shell)
        table.extend(rows(name, summary, last, adjacent))
        save_pair(folder/name, shell, beam, control, summary)
        previous[series] = name
        history[name] = {k: shell[k] for k in ('phi', 't', 'tau', 'work')}
        print(name, 'PY', table[-1]['frequency_hz'], table[-1]['zeta'], flush=True)
    with (folder/'decay.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=['pair', 'all', *PLANS], default='pair')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    chosen = {'all': list(PLANS), 'pair': ['zero', 'grid8']}.get(args.preset, [args.preset])
    with baseline() as hashes:
        study(args.output, chosen, hashes)
