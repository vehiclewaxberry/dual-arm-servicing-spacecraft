"""离线复核长时撤载试验。无需 PyChrono，原求解器仅用于重新提取参数。"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from hinge_damping import calibration, coefficients
from ringdown import Study, evaluate
from setup_case import baseline, sha

# 既有静扭转标定 32×16 的冻结结果，独立于时域网格。
GXY = [364065831.63394046, 3670759441.8310056, 3670759441.8310056, 9247011628.370468]
COMMON = dict(t=(), tau=(), work=(), dissipation=(), y=(45,), w=(2,), phi=(2,), hinge=(2, 4),
              nodes=(2, 2, 17, 3), com=(3,), P=(3,), H=(3,), T=(), V=(), tcp=(2, 3))
SHELL = dict(closure=(2,), mass=(), V_shell=(), V_hinge=(), hinge_rate=(2, 4),
             loss_increment=(3,), shell_loss=(), hinge_loss=())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_digests(mapping):
    return (isinstance(mapping, dict) and bool(mapping)
            and all(isinstance(s, str) and len(s) == 64 and all(c in '0123456789abcdef' for c in s)
                    for s in mapping.values()))


def match(actual, expected, path=''):
    """核对嵌套摘要，禁止缺键、非有限指标、以布尔值冒充步数。"""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), path+' 字段不一致')
        for k in expected:
            match(actual[k], expected[k], path+'/'+k)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), path+' 长度不符')
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            match(a, b, path+'/'+str(i))
    elif isinstance(expected, float):
        require(type(actual) in (int, float) and np.isfinite(actual)
                and np.isclose(actual, expected, rtol=1.e-10, atol=1.e-20), path+' 与重算不符')
    else:
        require(type(expected) is type(actual) and actual == expected, path+' 与重算不符')


def local(points, y):
    """按 wxyz 四元数逆变换到平台原点，不调用翼尖观测函数。"""
    d = points-y[:, None, None, :3]
    q = y[:, 3:7]
    q = q/np.linalg.norm(q, axis=1, keepdims=True)
    dr = -q[:, None, None, 1:]
    return d+2*np.cross(dr, np.cross(dr, d)+q[:, None, None, :1]*d)


def observations(a, cfg, roots, is_shell):
    fields = dict(COMMON)
    if is_shell:
        fields.update(SHELL, tip_line=(2, cfg.nc+1, 3))
    count = len(cfg.times()[::cfg.stride])
    require(set(fields) == set(a), '信号字段不匹配')
    for field, shape in fields.items():
        x = a[field]
        require(x.shape == (count,)+shape and x.dtype.kind == 'f' and np.isfinite(x).all(),
                f'{field} 含无效值或形状不符')
    corners = a['nodes'][:, :, :, -1, :]
    if is_shell:
        line = a['tip_line']
        np.testing.assert_array_equal(line[:, :, [0, -1]], corners)
    else:
        line = corners
    tip = local(line, a['y'])
    chord = tip[:, :, -1]-tip[:, :, 0]
    require(np.min(chord[:, :, 2]) > .36, '末端弦方向错误')
    slope = chord[:, :, 0]/chord[:, :, 2]
    phi = (np.arctan(slope) if is_shell else slope)*np.array([-1., 1.])
    # 梁端截面线性恢复，壳端截面用沿弦梯形权重，不能只取两角点平均。
    x = tip[..., 0]
    w = (.5*(x[:, :, 1:]+x[:, :, :-1])).mean(axis=2)-roots[:, 0]
    for name, expected in [('phi', phi), ('w', w)]:
        np.testing.assert_allclose(a[name], expected, atol=1.e-13, rtol=0.)
    require(max(np.max(abs(a[f])) for f in ('phi', 'w', 'hinge')) <= .05, '超出小变形试验范围')
    for key in ('V', 'T', 'dissipation'):
        require(np.min(a[key]) >= 0., key+' 为负')
    require(a['dissipation'][0] == a['work'][0] == 0., '耗散或输入功初值错误')


def check_loss(a, c, stiffness, beta):
    increments = a['loss_increment']
    require(np.min(increments) >= 0 and not increments[0].any(), '负耗散或非零初始耗散')
    accumulated = np.cumsum(increments, axis=0)
    for name, expected in (('shell_loss', accumulated[:, 0]),
                           ('hinge_loss', accumulated[:, 1]+accumulated[:, 2]),
                           ('dissipation', a['shell_loss']+a['hinge_loss']),
                           ('V', a['V_shell']+a['V_hinge'])):
        np.testing.assert_allclose(a[name], expected, atol=1.e-25, rtol=1.e-12)
    require(np.min(a['V_shell']) >= 0 and np.min(a['V_hinge']) >= 0, '负弹性能')
    spring = .5*(a['hinge']**2*stiffness).sum(axis=(1, 2))
    np.testing.assert_allclose(a['V_hinge'], spring, rtol=1.e-12, atol=1.e-23)
    # 对每个采样区间，由实际铰角增量给出 ∫ θ̇ᵀCθ̇ dt 的凸性下界。
    delta = np.diff(a['hinge'], axis=0)
    bound = 1000.*np.sum((delta@c)*delta, axis=2)
    hinge = increments[1:, 1:]
    deficit = np.maximum(bound-hinge, 0.).sum(axis=0)
    require(np.all(deficit <= 1.e-6*hinge.sum(axis=0)+1.e-22), '铰耗散低于转角增量下界')
    require((np.any(beta) and a['shell_loss'][-1] > 0.) or
            (not np.any(beta) and a['shell_loss'][-1] == 0.), '壳耗散开关不一致')
    if np.any(c):
        require(np.all(hinge.sum(axis=0) > 0.), '有阻尼翼未记录铰耗散')
    else:
        require(not hinge.any(), '无阻尼铰出现耗散')


def verify(study, x, b, iterations, meta):
    """在 baseline() 上下文内调用。校验两份独立积分的配置、原始量和收支。"""
    from parameters import load_mass, service
    from solar_wing import wing_data
    cfg = study.case()
    spec, roots = wing_data(cfg.case, cfg.tier)
    steps = len(cfg.times())-1
    require(iterations.shape == (steps,) and iterations.dtype.kind in 'iu'
            and 1 <= iterations.min() <= iterations.max() <= 30, '牛顿迭代记录无效')
    expected = dict(study=asdict(study), config=asdict(cfg), chrono='10.0.0',
                    steps=steps, nonconverged_steps=0, iterations=int(iterations.sum()),
                    solves=int(iterations.sum()), max_iter=int(iterations.max()),
                    mean_iter=float(iterations.mean()), calibration_mesh=[32, 16], yoke_nc=2*cfg.ns,
                    shells=2*cfg.ns*(2*cfg.ns+3*cfg.nc), jacobian='AUTOMATIC', hht_alpha=0.,
                    max_attempt_iters=30, tol=5.e-5, reference_damping='native' if study.native else 'zero')
    for k, value in expected.items():
        match(meta[k], value, k)
    require(type(meta['setups']) is int and 1 <= meta['setups'] <= meta['iterations'], '矩阵分解计数无效')
    np.testing.assert_allclose(meta['gxy_Pa'], GXY, rtol=1.e-10, atol=0.)
    fit = calibration(cfg, zoned=study.damping == 'zoned', shell_modes=study.damping == 'modal')
    match(meta['fit'], fit, 'fit')
    beta, c = coefficients(fit, study.damping)
    match(meta['beta_s'], beta, 'beta_s')
    match(meta['hinge_Nms_rad'], c.tolist(), 'hinge_Nms_rad')
    files = {'core', 'fea', 'library'} | ({'hinge'} if np.any(c) else set())
    require(valid_digests(meta['binary_sha256']) and set(meta['binary_sha256']) == files, '缺少二进制摘要')
    for a in (x, b):
        observations(a, cfg, roots, a is x)
        initial = np.zeros(45)
        initial[3] = 1.
        initial[7:23] = service
        np.testing.assert_allclose(a['y'][0], initial, rtol=0., atol=1.e-11)
        for field in ('P', 'H', 'w', 'phi', 'hinge'):
            np.testing.assert_allclose(a[field][0], 0., rtol=0., atol=1.e-12)
        require(a['T'][0] == 0. and a['V'][0] < 1.e-17, '初态不是无应变的静止构型')
    np.testing.assert_allclose(x['mass'], load_mass(cfg.tier)[0].sum(), atol=1.e-10, rtol=0.)
    check_loss(x, c, spec['k_hinges'], beta)
    # 仅作相对速度的符号/量级检查。1 ms 的稀疏输出不能代替逐步耗散积分。
    dq = np.diff(x['hinge'], axis=0)
    rates = x['hinge_rate']
    dv = .0005*(rates[1:]+rates[:-1])
    require(np.all(np.linalg.norm(dq-dv, axis=(0, 2)) <
                   .1*np.linalg.norm(dq, axis=(0, 2))+1.e-11), '铰角和相对角速度不一致')
    require(study.native == bool(b['dissipation'][-1] > 0.), '梁阻尼开关不一致')
    metrics = evaluate(study, x, b)
    for label in ('chrono', 'reference'):
        a = metrics[label]
        require(max(a['linear_kg_m_s'], a['angular_kg_m2_s'], a['com_m']) < 1.e-8, '动量或质心漂移')
        require(a['peak_work_J'] > 0 and a['energy_J'] < .01*a['peak_work_J'], '全过程能量收支异常')
        require(a['free_balance_rel'] < .001, '撤载后能量收支超过释放能量的 0.1%')
    require(np.min(x['closure']) >= 0 and np.max(x['closure']) < 1.e-8, '约束闭合异常')
    return metrics


def load(path, inputs):
    """读取单案并离线重算。不从已写好的误差或峰值反推结果。"""
    info = json.loads((path/'summary.json').read_text(encoding='utf8'))
    match(info['input_sha256'], inputs, 'inputs')
    provenance = info.get('provenance')
    required = {'ringdown.py', 'decay_reference.py', 'hinge_damping.py', 'ledger.py', 'simulation.py'}
    require(isinstance(provenance, dict) and valid_digests(provenance.get('module_sha256'))
            and required <= provenance['module_sha256'].keys(), '缺少计算模块摘要')
    # 分批积分另有生成两组轨迹时的快照，不能把汇总程序的摘要当作积分时版本。
    if 'shell_modules' in provenance or 'beam_modules' in provenance:
        for key in ('shell_modules', 'beam_modules'):
            require(valid_digests(provenance.get(key)) and required <= provenance[key].keys(),
                    '分批积分的源码摘要不完整')
    raw = path/'comparison.npz'
    require(sha(raw) == info['archive_sha256'], '时程摘要错误')
    with np.load(raw, allow_pickle=False) as z:
        def data(label):
            return dict(t=z['time'], **{key.removesuffix(label): z[key]
                                        for key in z.files if key.endswith(label)})
        x, b, it = data('_chrono'), data('_reference'), z['iterations']
        require(len(z.files) == len(x)+len(b), '多余或重复字段')
    meta = info['run']
    study = Study(**meta['study'])
    metrics = verify(study, x, b, it, meta)
    match(info['metrics'], metrics, 'metrics')
    return study, x, b, it, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    with baseline() as inputs:
        for path in args.paths:
            study, x, b, it, info = load(path, inputs)
            print('PASS', path.name, study, len(it), 'steps, max iter', it.max())
