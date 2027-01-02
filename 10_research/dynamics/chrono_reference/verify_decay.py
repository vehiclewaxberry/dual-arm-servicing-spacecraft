"""对完整衰减试验、双翼时程与独立切线模态做数值回归。阈值只用于本基线。"""
import argparse
import csv
from dataclasses import asdict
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
            fields = ('y', 'tcp', 'w', 'phi', 'hinge', 'tau', 'T', 'V', 'P', 'H', 'com', 'work', 'nodes')
            fields += ('closure', 'mass', 'V_shell', 'V_hinge') if key == 'chrono' else ('dissipation',)
            return dict(t=data['time'], **{k: data[k+'_'+key] for k in fields})
        return [unpack(key) for key in ('chrono', 'reference', 'zero_reference')]


def modal_index(files):
    """完整复核表应覆盖 DECAY.md 的 18 档，每档两支。允许额外网格。"""
    required = {(s, c, n) for (s, c), sizes in {
        ('uniform', 8): (4, 8, 12, 16, 20, 24, 32, 40),
        ('uniform', 32): (16, 24, 32, 40, 48),
        ('root', 32): (8, 12, 16, 20, 24),
    }.items() for n in sizes}
    pairs = {}
    for path in files:
        with path.open(encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                series, cal, n = row['series'], int(row['calibration_ns']), int(row['ns'])
                key = (series, cal, n)
                branch = row['branch']
                require(series in ('root', 'uniform') and cal in (8, 32) and n >= 4 and n%2 == 0,
                        f'未知网格 {key}')
                group = pairs.setdefault(key, {})
                require(branch in ('opposite', 'same') and branch not in group,
                        f'模态分支无效或重复 {key} {branch}')
                require(all(np.isfinite(float(v)) for k, v in row.items() if k not in ('series', 'branch')),
                        f'非有限模态记录 {key} {branch}')
                require(int(row['nc']) == n//2 and int(row['yoke_nc']) == (2*n if series == 'root' else n//2),
                        f'连接架或翼板格数异常 {key}')
                require(float(row['frequency_hz']) > 0 and float(row['projected_sigma_s']) > 0
                        and float(row['beta_s']) > 0 and float(row['projected_zeta']) > 0
                        and 0 <= float(row['force_rel']) < 1e-5
                        and 0 <= float(row['constraint_max']) < 1e-6
                        and 0 <= float(row['energy_rel']) < 1e-6, f'模态残差或频率异常 {key}')
                require(abs(float(row['tip_ny_over_py']) - (1 if branch == 'same' else -1)) < 1e-3,
                        f'双翼振型不符 {key}')
                group[branch] = row
    require(required <= pairs.keys() and all(len(group) == 2 for group in pairs.values()),
            '缺少规定的网格或模态分支')
    return {key: group['opposite'] for key, group in pairs.items()}


def validate_signals(name, x, beam, control, cache, hz):
    for run in (x, beam, control):
        require(all(v.ndim and v.shape[0] == 1001 and np.isfinite(v).all() for v in run.values()),
                f'{name} 时程含非有限值或样本数量不对')
        require(all(run[key].shape == (1001, 2) for key in ('w', 'phi')), f'{name} 双翼数据缺失')
    require(beam['dissipation'].shape == control['dissipation'].shape == (1001,)
            and np.all(control['dissipation'] == 0) and beam['dissipation'][-1] > 0
            and np.all(np.diff(beam['dissipation']) >= -1e-16), f'{name} 阻尼对照无效')
    for which, run in (('表阻尼', beam), ('无阻尼', control)):
        # 同一时间步的所有试验复用同一组梁解。仅比较参考结果，不强求壳与梁一致。
        original = cache.setdefault((hz, which), run)
        for k in run:
            np.testing.assert_allclose(run[k], original[k], rtol=1e-10, atol=1e-14,
                                       err_msg=f'{name} 的{which}梁解不一致 {k}')


def verify(folder, mode_files):
    modes = modal_index(mode_files)
    refs, source = {}, None
    root = np.array([float(modes['root', 32, n]['frequency_hz']) for n in (16, 20, 24)])
    shifts = abs(np.diff(root))/root[1:]
    require(np.all(shifts < .001), '末两次加密的反向扭转主频变化须分别小于 0.1%')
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
        if source is None:
            source = info['input_sha256']
        require(source and info['input_sha256'] == source and meta['config'] == asdict(cfg)
                and meta['samples'] == 1001, f'{name} 配置或源输入摘要不一致')
        pole = modes['root' if refined else 'uniform', expected, n]
        expected_beta = float(pole['beta_s']) if damped else 0.
        require(np.isclose(meta['beta_s'], expected_beta, rtol=1e-9, atol=0), f'{name} 壳阻尼系数不符')
        material = meta['gxy_Pa']
        require(len(material) == 4 and all(np.isfinite(v) and v > 0 for v in material),
                f'{name} 标定参数异常')
        np.testing.assert_allclose(material, prior.setdefault(expected, material), rtol=1e-10)
        x, beam, control = load_runs(path)
        validate_signals(name, x, beam, control, refs, hz)
        result = report(cfg, x, beam, control, meta)
        if name in ('root16', 'root20'):
            # 仅保护此小幅扭转算例已有的弯曲波形。不能替代弯曲阻尼的物理验证。
            require(max(result['free_bending_m']['relative_l2']) < .06, f'{name} 挠度超出数值回归范围')
        obs = result['observations']
        a = obs['chrono']
        require(a['momentum_kg_m_s'] < 1e-8 and a['angular_kg_m2_s'] < 1e-8
                and max(a['max_closure_m_sin']) < 1e-8, f'{name} 动量或约束异常')
        omega = 2*np.pi*float(pole['frequency_hz'])
        sigma = float(pole['projected_sigma_s']) if damped else 0.
        # α=0 的梯形法将连续极点 p 映射为 (1+p·dt/2)/(1−p·dt/2)。
        p = complex(-sigma, np.sqrt(omega**2-sigma**2))
        discrete = hz*np.log((1+p/(2*hz))/(1-p/(2*hz)))
        for fit, ref in zip(a['poles'], obs['reference']['poles'], strict=True):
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
    for name in ('root16', 'root20'):
        require(l2[name] < .05, f'{name} 双求解器扭角相对差达到或超过 5%')
    # 相邻网格差与相对原梁的误差分开判断，不要求后者随网格加密单调下降。
    pairs = [('grid8', 'half', .02), ('root_dt', 'root8', .02), ('grid16', 'grid20', .05),
             ('root12', 'root16', .08), ('root16', 'root20', .05)]
    for a, b, limit in pairs:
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
