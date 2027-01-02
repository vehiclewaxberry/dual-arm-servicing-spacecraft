"""S29-R 整组试验与离线复核。每个算例都在同一初值下独立积分。"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from compare import responses
from ringdown import Study, run_case
from ringdown_id import bending_pair, identify
from setup_case import baseline
from verify_ringdown import load, require


# 同一物理激励下对比时间步、空间网格和耗散。名称不作为验证凭据。
CASES = {
    'z8': Study(8, 4000, 5., damping='zero'),
    'z12': Study(12, 4000, 5., damping='zero'),
    'base12': Study(12, 2000, 5., damping='shell'),
    'base16': Study(16, 2000, 5., damping='shell'),
    'shell16': Study(damping='shell'),
    'local16': Study(damping='local'),
    'coupled16': Study(damping='coupled'),
    'zoned16': Study(damping='zoned'),
    'zone2k': Study(hz=2000, damping='zoned'),
    'zone20': Study(20, 2000, damping='zoned'),
    'slow16': Study(16, 2000, 20., .8, .005, 'zoned'),
    'fast16uni': Study(16, 4000, 3., .012, .05, 'coupled'),
    'fast16': Study(16, 4000, 3., .012, .05, 'zoned'),
    'modal16': Study(),
    'modal20': Study(n=20),
    'modal2k': Study(hz=2000),
    'm20half': Study(20, 2000),
    'mslow': Study(16, 2000, 20., .8, .005),
    'mfast4k': Study(16, 4000, 3., .012, .05),
    'mfast8k': Study(16, 8000, 3., .012, .05),
}


def same_reference(cache, study, b):
    """同激励、同时间步的原求解器不得因壳配置变化而改变。"""
    # 同样的激励跑 5 秒和 20 秒时，连重叠的前 5 秒也须一致。
    def drive(s):
        return s.hz, s.release, s.amplitude, s.native
    for end in {s.seconds for s in CASES.values() if drive(s) == drive(study) and s.seconds <= study.seconds}:
        key = drive(study), end
        length = int(np.searchsorted(b['t'], end, side='right'))
        digest = sha256()
        for name, array in sorted(b.items()):
            digest.update(name.encode('utf8'))
            digest.update(array[:length].tobytes())
        require(cache.setdefault(key, digest.digest()) == digest.digest(), '原求解器同工况记录不一致')


def modes(name, study, x, b):
    a, ref = (identify(data, study.release) for data in (x, b))
    for row, target in zip(a, ref, strict=True):
        mode, branch = row['mode'], row['branch']
        require((mode, branch) == (target['mode'], target['branch']), '两侧模态无法配对')
        relative = row['zeta']/target['zeta']-1. if study.native else None
        if study.damping == 'modal':
            # 仅对最终标定组的可辨识主分支设置回归门槛。频率偏差另列。
            limit = .03 if mode == 'T2' else .01
            require(abs(relative) < limit, f'{name} {mode} {branch} 阻尼偏差超限')
            for r in (row, target):
                require(abs(r['alt_zeta']/r['zeta']-1.) < .01
                        and abs(r['alt_hz']/r['hz']-1.) < .001, '缩短窗口和阶次变化后辨识不稳')
        if not study.native:
            require(max(abs(row['zeta']), abs(target['zeta'])) < .00005, '零耗散出现明显衰减')
        yield dict(name=name, **row, beam_hz=target['hz'], beam_zeta=target['zeta'],
                   beam_alt_hz=target['alt_hz'], beam_alt_zeta=target['alt_zeta'],
                   beam_fit_relative=target['fit_relative'], beam_alt_fit_relative=target['alt_fit_relative'],
                   frequency_rel=row['hz']/target['hz']-1.,
                   zeta_rel=relative)


def higher(name, study, x, b):
    if study.seconds != 20. or study.release != .05:
        return
    for mode, center in [('B3', 14.98), ('B4', 25.46)]:
        for window in (1.8, 2.2):
            a, ref = (bending_pair(data, study.release, center, window) for data in (x, b))
            gap = a['sigma_s']/ref['sigma_s']-1.
            if study.damping == 'modal':
                require(abs(gap) < .02 and max(a['rms_log'], ref['rms_log']) < .01,
                        f'{name} {mode} 高阶包络偏差或对数拟合残差过大')
            yield dict(name=name, mode=mode, **a, beam_sigma_s=ref['sigma_s'],
                       beam_rms_log=ref['rms_log'], sigma_rel=gap)


def per_wing(name, study, x, b, it, info):
    i = np.searchsorted(x['t'], study.release)
    a = info['metrics']['chrono']
    d = info['metrics']['reference']
    # 区间包括两个端点。末秒的分母可能很小，随相对量同时给出两项绝对量。
    prefix, tail = {}, {}
    start = np.searchsorted(x['t'], max(study.release, study.seconds-1.))
    for key in ('w', 'phi'):
        tail[key] = responses(x[key][start:], b[key][start:])
        for end in (1, 5, 10):
            if study.release < end <= study.seconds:
                stop = np.searchsorted(x['t'], end, side='right')
                prefix[key, end] = responses(x[key][i:stop], b[key][i:stop])['relative_l2']
    for j, wing in enumerate(('NY', 'PY')):
        row = dict(name=name, wing=wing, n=study.n, hz=study.hz, damping=study.damping,
                   release_s=study.release, end_s=study.seconds, amplitude_Nm=study.amplitude,
                   steps=len(it), max_iter=int(it.max()), mean_iter=it.mean(),
                   nonconverged=info['run']['nonconverged_steps'],
                   w_l2=info['metrics']['w']['relative_l2'][j],
                   phi_l2=info['metrics']['phi']['relative_l2'][j],
                   w_max_diff_m=info['metrics']['w']['max_abs_diff'][j],
                   phi_max_diff_rad=info['metrics']['phi']['max_abs_diff'][j],
                   w_ref_peak_m=np.max(abs(b['w'][i:, j])), phi_ref_peak_rad=np.max(abs(b['phi'][i:, j])),
                   hinge_loss_J=x['loss_increment'][i+1:, j+1].sum(),
                   shell_both_J=a['shell_J'], release_J=a['release_J'], end_J=a['end_J'],
                   balance_rel=a['free_balance_rel'], beam_balance_rel=d['free_balance_rel'],
                   energy_J=a['energy_J'], peak_work_J=a['peak_work_J'], com_m=a['com_m'],
                   base_angle_rad=info['metrics']['whole']['base_angle_rad'],
                   tcp_A_m=info['metrics']['whole']['tcp_AB_m'][0],
                   tcp_B_m=info['metrics']['whole']['tcp_AB_m'][1],
                   angular_drift=a['angular_kg_m2_s'], linear_drift=a['linear_kg_m_s'],
                   closure_m=a['closure_m'], closure_sin=a['closure_sin'])
        for end in (1, 5, 10):
            for key in ('w', 'phi'):
                row[f'{key}_to_{end}s'] = prefix[key, end][j] if (key, end) in prefix else None
        for key, unit in [('w', 'm'), ('phi', 'rad')]:
            row[f'{key}_last_s_l2'] = tail[key]['relative_l2'][j]
            row[f'{key}_last_s_peak_{unit}'] = tail[key]['second_peak'][j]
            row[f'{key}_last_s_diff_{unit}'] = tail[key]['max_abs_diff'][j]
        yield row


def grid_steps(signals):
    """分母取细网格或更小时间步。两者一直采用相同的输出时刻。"""
    for a, b, factor in [('modal16', 'modal20', 'mesh'), ('modal2k', 'm20half', 'mesh'),
                         ('modal2k', 'modal16', 'step'), ('m20half', 'modal20', 'step'),
                         ('mfast4k', 'mfast8k', 'step')]:
        if a not in signals or b not in signals:
            continue
        for key in ('w', 'phi'):
            left, right = signals[a][key], signals[b][key]
            gap = responses(left, right)
            for i, wing in enumerate(('NY', 'PY')):
                yield dict(factor=factor, coarse=a, fine=b, field=key, wing=wing,
                           relative_l2=gap['relative_l2'][i], max_diff_SI=gap['max_abs_diff'][i])


def discrete(frequency, zeta, hz, scheme):
    """连续极点换算成线性单模态的离散预测。仅用于诊断，不能校正原时程。"""
    if not (0. < frequency < hz/2 and 0. <= zeta < 1.):
        raise ValueError('期望 Nyquist 以内的欠阻尼极点')
    p = 2*np.pi*frequency*(-zeta+1j*np.sqrt(1.-zeta*zeta))
    z = p/hz
    if scheme == 'HHT0':
        step = z/(1.-z/2.)
    elif scheme == 'RK4':
        step = z*(1.+z*(.5+z*(1./6.+z/24.)))
    else:
        raise ValueError('未知积分算法')
    predicted = hz*np.log1p(step)
    # 使用有阻尼振荡频率拆分相位来源，不用极点模长代替。
    return p.imag/(2*np.pi), predicted.imag/(2*np.pi), -predicted.real/abs(predicted)


def dispersion(rows):
    """对有阻尼试验分解频差。初始构型连续极点从独立的装配检验中读取。"""
    with (Path(__file__).parent/'validation'/'damped_modes.csv').open(encoding='utf8', newline='') as f:
        modes_table = {}
        for entry in csv.DictReader(f):
            key = entry['damping'], int(entry['n']), entry['mode'], entry['branch']
            require(key not in modes_table, f'装配极点重复 {key}')
            modes_table[key] = entry
    for row in rows:
        name, mode, branch = row['name'], row['mode'], row['branch']
        case = CASES[name]
        if not case.native:
            continue
        ref = modes_table[case.damping, case.n, mode, branch]
        vals = {}
        for label, method, prefix in [('chrono', 'HHT0', ''), ('beam', 'RK4', 'beam_')]:
            hz, zeta = float(ref[label+'_Hz']), float(ref[label+'_zeta'])
            continuous, prediction, pred_zeta = discrete(hz, zeta, case.hz, method)
            actual_zeta = row[prefix+'zeta']
            require(0. < actual_zeta < 1., f'{name} {mode} 辨识极点不在稳定欠阻尼范围')
            actual = row[prefix+'hz']*np.sqrt(1.-actual_zeta**2)
            vals[label] = continuous, prediction, actual, zeta, pred_zeta, actual_zeta
        c, b = vals['chrono'], vals['beam']
        model = c[0]-b[0]
        step = (c[1]-c[0])-(b[1]-b[0])
        observed = c[2]-b[2]
        yield dict(name=name, mode=mode, branch=branch, dt_s=1./case.hz,
                   model_df_Hz=model, step_df_Hz=step, observed_df_Hz=observed,
                   residual_df_Hz=observed-model-step, chrono_pred_Hz=c[1], beam_pred_Hz=b[1],
                   chrono_id_minus_pred_Hz=c[2]-c[1], beam_id_minus_pred_Hz=b[2]-b[1],
                   chrono_zeta=c[3], beam_zeta=b[3], chrono_pred_zeta=c[4], beam_pred_zeta=b[4],
                   chrono_id_zeta=c[5], beam_id_zeta=b[5])


def collect(root, names, inputs):
    tables = dict(ringdown=[], identified=[], bending_bands=[])
    reference, signals, binary = {}, {}, {}
    for name in names:
        case, x, b, it, record = load(root/name, inputs)
        require(case == CASES[name], f'{name} 实际配置与预设不符')
        for key, value in record['run']['binary_sha256'].items():
            require(binary.setdefault(key, value) == value, f'{name} 二进制版本发生变化')
        same_reference(reference, case, b)
        tables['ringdown'].extend(per_wing(name, case, x, b, it, record))
        tables['identified'].extend(modes(name, case, x, b))
        tables['bending_bands'].extend(higher(name, case, x, b))
        i = np.searchsorted(x['t'], case.release)
        signals[name] = {k: x[k][i:] for k in ('w', 'phi')}
        print(f'PASS {name} {len(it)} steps, max {it.max()} iterations', flush=True)
    tables['mesh_step'] = list(grid_steps(signals))
    tables['dispersion'] = list(dispersion(tables['identified']))
    return tables


def write(output, tables):
    output.mkdir(parents=True, exist_ok=False)
    for key, rows in tables.items():
        if not rows:
            continue
        with (output/(key+'.csv')).open('x', encoding='utf8', newline='') as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            out.writeheader()
            out.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'verify'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--case', nargs='+', choices=CASES)
    parser.add_argument('--tables', type=Path)
    args = parser.parse_args()
    selected = args.case or list(CASES)
    if len(set(selected)) != len(selected):
        parser.error('算例重复')
    if args.tables is not None and args.tables.exists():
        parser.error('请指定新的结果表目录')
    with baseline() as hashes:
        if args.action == 'run':
            for name in selected:
                path = args.root/name
                if path.exists():
                    parser.error(f'{path} 已存在，请先 verify 或单独运行其他算例')
                run_case(CASES[name], path, hashes, progress=True)
        results = collect(args.root, selected, hashes)
        if args.tables is not None:
            write(args.tables, results)
