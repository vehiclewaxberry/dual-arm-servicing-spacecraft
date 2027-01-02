"""对完整衰减试验、双翼时程与独立切线模态做数值回归。阈值只用于本基线。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from decay import PLANS, config_for, gap, report
from decay_drive import RELEASE


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def load_runs(folder):
    with np.load(folder/'comparison.npz', allow_pickle=False) as data:
        def unpack(key):
            fields = ('y', 'tcp', 'w', 'phi', 'hinge', 'tau', 'T', 'V', 'P', 'H', 'com', 'work')
            fields += ('closure',) if key == 'chrono' else ('dissipation',)
            return dict(t=data['time'], **{k: data[k+'_'+key] for k in fields})
        return [unpack(key) for key in ('chrono', 'reference', 'zero_reference')]


def verify(folder, mode_files):
    modes = {}
    for path in mode_files:
        with path.open(encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                if row['branch'] == 'opposite':
                    key = (row['series'], int(row['calibration_ns']), int(row['ns']))
                    require(key not in modes, f'重复模态 {key}')
                    modes[key] = row
    root = np.array([float(modes['root', 32, n]['frequency_hz']) for n in (16, 20, 24)])
    shifts = abs(np.diff(root))/root[1:]
    require(max(shifts) < .001, '末两次加密的反向扭转主频变化须分别小于 0.1%')
    prior, histories, l2 = {}, {}, {}
    for name, (n, hz, refined, damped) in PLANS.items():
        path = folder/name
        info = json.loads((path/'summary.json').read_text(encoding='utf-8'))
        meta = info['run']
        cfg = config_for(name)
        expected = 32 if refined else 8
        require(meta['calibration_mesh'] == [expected, expected//2]
                and meta['yoke_nc'] == (2*n if refined else n//2)
                and meta['steps'] == hz and meta['release_s'] == RELEASE
                and meta['shell_count'] == 2*n*(meta['yoke_nc']+3*(n//2)),
                f'{name} 网格或积分配置不匹配')
        material = meta['gxy_Pa']
        np.testing.assert_allclose(material, prior.setdefault(expected, material), rtol=1e-10)
        x, beam, control = load_runs(path)
        result = report(cfg, x, beam, control, meta)
        obs = result['observations']
        a = obs['chrono']
        require(a['momentum_kg_m_s'] < 1e-8 and a['angular_kg_m2_s'] < 1e-8
                and max(a['max_closure_m_sin']) < 1e-8, f'{name} 动量或约束异常')
        pole = modes['root' if refined else 'uniform', expected, n]
        omega = 2*np.pi*float(pole['frequency_hz'])
        sigma = float(pole['projected_sigma_s']) if damped else 0.
        # α=0 的梯形法将连续极点 p 映射为 (1+p·dt/2)/(1−p·dt/2)。
        p = complex(-sigma, np.sqrt(omega**2-sigma**2))
        discrete = hz*np.log((1+p/(2*hz))/(1-p/(2*hz)))
        for fit, ref in zip(a['poles'], obs['reference']['poles']):
            require(abs(fit['frequency_hz']-discrete.imag/(2*np.pi)) < .002
                    and abs(fit['sigma_s']+discrete.real) < .003,
                    f'{name} 时域极点与离散化模态投影不一致')
            require(fit['residual_rel'] < .01 and abs(fit['peak_sigma_s']-fit['sigma_s']) < .005,
                    f'{name} 主扭转识别不可靠')
            if damped:
                require(abs(fit['zeta']/ref['zeta']-1) < .02, f'{name} 有效阻尼差超过 2%')
            else:
                require(abs(fit['zeta']) < 1e-5, '零阻尼出现过大数值衰减')
        change = a['free_energy_change_rel']
        require(-.75 < change < -.55 if damped else abs(change) < .001,
                f'{name} 自由段机械能变化异常')
        l2[name] = max(result['free_vs_reference']['relative_l2'])
        histories[name] = {k: x[k] for k in ('phi', 't', 'tau', 'work')}
    require(l2['grid8'] < .07 and l2['zero'] > .33, '同网格阻尼对照超出回归范围')
    require(l2['root16'] < .05, '局部加密后双求解器扭角相对差超过 5%')
    pairs = [('grid8', 'half'), ('root_dt', 'root8'), ('grid16', 'grid20'), ('root12', 'root16')]
    for (a, b), limit in zip(pairs, (.02, .02, .05, .08)):
        delta = max(gap(histories[a], histories[b])['relative_l2'])
        require(delta < limit, f'{a} → {b} 时程变化超出回归范围')
        print(f'{a} → {b}  max relative L2 = {delta:.4%}')
    print('root 16 → 20 → 24  relative frequency shifts', shifts.tolist())
    print('PASS', len(PLANS), 'runs, worst NY/PY L2 vs native beam', l2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('modes', nargs='+', type=Path)
    args = parser.parse_args()
    verify(args.folder, args.modes)
