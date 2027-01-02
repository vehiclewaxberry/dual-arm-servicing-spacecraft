"""仅由撤载后的双翼时程估计复极点。系数和装配矩阵均不参与辨识。"""
import numpy as np
from scipy.signal import firwin

# 只在可辨识的频带判支。支名取决于两翼复振幅的相位关系。
WINDOWS = {'B1': (.65, 1.4), 'B2': (4.65, 5.1), 'T1': (18., 21.), 'T2': (74., 90.)}


def pencil(y, rank, lag, high):
    """实数多输出矩阵铅笔。用有效卷积避免补零引入伪衰减。采样频率 1 kHz。"""
    dec, cutoff = (3, 112.) if high else (10, 33.)
    filt = firwin(201, cutoff, fs=1000., window=('kaiser', 9.))
    if (y.ndim != 2 or y.shape[1] != 4 or not np.isfinite(y).all()
            or len(y) < len(filt)+(lag+rank)*dec or rank <= 0 or lag <= 0):
        raise ValueError('辨识需要足够长的双翼挠度和扭角时程')
    samples = np.array([np.convolve(v, filt, 'valid')[::dec] for v in y.T]).T
    windows = np.lib.stride_tricks.sliding_window_view(samples, lag, axis=0)
    h = windows.transpose(1, 2, 0).reshape(-1, len(windows)).copy()
    h0, h1 = h[:, :-1], h[:, 1:]
    values, basis = np.linalg.eigh(h0@h0.T)
    if not values[-rank] > 1.e-14*values[-1]:
        raise ArithmeticError('有效数值秩不足')
    u = basis[:, :-rank-1:-1]/np.sqrt(values[:-rank-1:-1])
    roots = np.linalg.eigvals((u.T@h1)@(h0.T@u))
    if not (np.isfinite(roots).all() and min(abs(roots)) > 0):
        raise ArithmeticError('离散极点异常')
    # 真值不参与极点估计。复振幅仅用于判支与信号强度检查。
    poles = np.log(roots.astype(complex))*1000/dec
    t = np.arange(len(samples))*dec/1000
    # 增长极点从最后一点反向缩放，避免伪极点使 Vandermonde 矩阵溢出。
    z = np.exp(t[:, None]*poles - t[-1]*np.maximum(poles.real, 0.))
    coefficients = np.linalg.lstsq(z, samples, rcond=1.e-10)[0]
    fit = np.linalg.norm(z@coefficients-samples)/np.linalg.norm(samples)
    return poles, coefficients, float(fit)


def extract(y, rank, lag, modes):
    poles, coeff, residual = pencil(y, rank, lag, 'T2' in modes)
    peaks = np.max(abs(y), axis=0)
    result = {}
    for p, c in zip(poles, coeff, strict=True):
        if p.imag <= 0:
            continue
        for mode in modes:
            lower, upper = WINDOWS[mode]
            if not lower < abs(p)/(2*np.pi) < upper:
                continue
            channels = slice(2) if mode[0] == 'B' else slice(2, 4)
            a, b = c[channels]
            strength = 2*min(abs(a), abs(b))/max(peaks[channels])
            # 对本试验不报告几乎未激发的支或相位不明确的极点。
            if strength < 1.e-3:
                continue
            phase = (a*b.conjugate()).real/abs(a*b)
            if abs(phase) < .85:
                continue
            key = mode, 'same' if phase > 0 else 'opposite'
            if key in result:
                raise ArithmeticError(f'同一频带存在多个可见极点 {key}')
            result[key] = dict(hz=float(abs(p)/(2*np.pi)), sigma_s=float(-p.real),
                               zeta=float(-p.real/abs(p)), strength=float(strength),
                               phase_cos=float(phase), fit_relative=residual)
    return result


def identify(run, release):
    """两组延迟、阶次和记录长度。时域只报告 A1 实际激发且能分辨的分支。"""
    t = run['t']
    i = int(np.searchsorted(t, release))
    if i >= len(t) or t[i] != release or np.max(abs(np.diff(t)-.001)) > 1.e-12:
        raise ValueError('撤载点或采样间隔异常')
    y = np.column_stack((run['w'][i:], run['phi'][i:]))
    if release < .02:
        modes, one, two = ['T1', 'T2'], (16, 160), (18, 120)
    elif release >= .4:
        modes, one, two = ['B1'], (8, 250), (12, 180)
    else:
        modes, one, two = ['B1', 'B2', 'T1'], (16, 250), (18, 180)
    expected = {(mode, branch) for mode in modes
                for branch in (['opposite'] if mode.startswith('T') else ['same', 'opposite'])}
    first = extract(y, *one, modes)
    second = extract(y[:int(.75*len(y))], *two, modes)
    rows = []
    for key in sorted(expected):
        if key not in first or key not in second:
            raise ArithmeticError(f'缺少可辨识的主分支 {key}')
        a, b = first[key], second[key]
        rows.append(dict(mode=key[0], branch=key[1], **a,
                         alt_hz=b['hz'], alt_zeta=b['zeta'], alt_fit_relative=b['fit_relative']))
    return rows


def bending_pair(run, release, center, window):
    """B3/B4 双支过近。仅估算各阶两翼合成包络的等效衰减，不强行分支。"""
    from scipy.signal import fftconvolve
    i = int(np.searchsorted(run['t'], release))
    t, y = run['t'][i:]-release, run['w'][i:]
    if (center not in (14.98, 25.46) or window not in (1.8, 2.2)
            or t[0] != 0. or t[-1] < 7.5 or np.max(abs(np.diff(t)-.001)) > 1.e-12
            or y.shape != (len(t), 2) or not np.isfinite(y).all()):
        raise ValueError('高阶弯曲包络需要长记录和规定的频带')
    half = int(500*window)
    low = firwin(2*half+1, 1.7, window=('kaiser', 14.), fs=1000.)
    # 复解调后低通，取双翼复振幅的二范数。保留有完整卷积支持的数据。
    z = y*np.exp(-2j*np.pi*center*t[:, None])
    env = 2*fftconvolve(z, low[:, None], mode='valid', axes=0)
    times = t[half:-half]
    selected = (times >= 1.2) & (times <= 6.2)
    sample = times[selected]
    a = np.linalg.norm(env[selected], axis=1)
    if not np.min(a) > 1.e-13:
        raise ArithmeticError('高阶包络接近数值底噪')
    slope, offset = np.polyfit(sample, np.log(a), 1)
    error = np.log(a)-(slope*sample+offset)
    return dict(center_hz=center, window_s=window, sigma_s=-slope,
                equivalent_zeta=-slope/(2*np.pi*center), rms_log=np.sqrt(np.mean(error**2)),
                min_m=np.min(a), max_m=np.max(a))
