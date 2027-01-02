"""从单翼释放后的扭角时程识别主扭转极点，仅依赖 NumPy。"""
import numpy as np


def _peak_check(t, wave, freq):
    """正负两组同向峰值分别拟合 log|φ|，不使用正弦拟合的包络。"""
    dt = t[1] - t[0]
    radius = int(.2 / (dt * freq))
    slopes = []
    count = 0
    for sign in (1, -1):
        y = sign * wave
        maxima = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
        # 每个波峰附近只留最大者，忽略两端不完整的半波。
        k = np.array([i for i in maxima if radius <= i < len(y) - radius
                      and y[i] > 0 and y[i] == max(y[i-radius:i+radius+1])], dtype=int)
        if len(k) < 4:
            raise ValueError('insufficient resolved extrema')
        # 三点抛物线插值，避免峰值恰好落在两采样点之间造成假衰减。
        left, mid, right = y[k-1], y[k], y[k+1]
        offset = .5 * (right - left) / (2 * mid - left - right)
        heights = mid + .25 * (right - left) * offset
        slopes.append(-np.polyfit(t[k] + dt * offset, np.log(heights), 1)[0])
        count += len(k)
    return float(np.mean(slopes)), count


def fit_decay(t, phi):
    """在等间隔、至少约六个周期的自由段上拟合 16–23 Hz 主扭转。

    模型为常数和线性漂移加 exp(-σt)·(a cos(ωd t) + b sin(ωd t))。
    frequency_hz 为实测有阻尼频率，amplitude_rad 为输入首时刻的包络。
    σ 允许为负，以便零阻尼对照暴露数值增能。残差相对于去趋势信号。
    """
    t, phi = np.asarray(t, dtype=float), np.asarray(phi, dtype=float)
    if (t.ndim != 1 or t.shape != phi.shape or len(t) < 3
            or not np.isfinite(t).all() or not np.isfinite(phi).all()):
        raise ValueError('expected finite one-dimensional paired samples')
    t = t - t[0]
    dt = t[1]
    if dt <= 0 or dt * 23 > .1 or not np.allclose(np.diff(t), dt, rtol=1e-7, atol=1e-12):
        raise ValueError('need uniform increasing samples, at least ten per cycle')
    if t[-1] * 23 < 5.99:
        raise ValueError('record too short for six cycles')

    # 先去掉线性项并归一化。后续每轮仍同时估计线性项，避免截断周期偏差。
    trend = np.column_stack((np.ones_like(t), t))
    wave = phi - trend @ np.linalg.lstsq(trend, phi, rcond=None)[0]
    scale = np.linalg.norm(wave)
    if scale <= 1.e-12 * np.linalg.norm(phi):
        raise ValueError('no oscillation above numerical resolution')
    wave /= scale
    freq = max(np.linspace(16., 23., 71),
               key=lambda f: abs(np.exp(2j*np.pi*f*t) @ wave))
    sigma, omega = 0., 2*np.pi*freq
    for _ in range(16):
        # 可分离非线性最小二乘。每步消去四个线性系数，再更新两个极点参数。
        z = np.exp((-sigma + 1j*omega)*t)
        basis = np.column_stack((trend, z.real, z.imag))
        coeff = np.linalg.lstsq(basis, wave, rcond=None)[0]
        a, b = coeff[2:]
        residual = wave - basis @ coeff
        jac = np.column_stack((basis, -t*(a*z.real + b*z.imag), t*(b*z.real - a*z.imag)))
        ds, dw = np.linalg.lstsq(jac, residual, rcond=None)[0][-2:]
        if max(abs(ds), abs(dw)) * t[-1] < 1.e-10:
            break
        sigma, omega = sigma + ds, omega + dw
        if not (16 < omega/(2*np.pi) < 23 and abs(sigma)*t[-1] < 5):
            raise ValueError('pole outside first torsion search range')
    else:
        raise ValueError('decay fit did not converge')

    freq = omega/(2*np.pi)
    detrended = wave - trend @ coeff[:2]
    error = np.linalg.norm(residual) / np.linalg.norm(detrended)
    if freq*t[-1] < 5.99 or error > .35:
        raise ValueError('need six cycles dominated by a single torsional mode')
    peak_sigma, count = _peak_check(t, detrended, freq)
    return dict(frequency_hz=float(freq), sigma_s=float(sigma),
                zeta=float(sigma/np.hypot(sigma, omega)),
                amplitude_rad=float(scale*np.hypot(a, b)), residual_rel=float(error),
                peak_sigma_s=peak_sigma, peak_count=count, cycles=float(freq*t[-1]))
