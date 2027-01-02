"""固定根四阶弯曲耗散标定。可选独立壳模态校正扭转分区，SI 单位。"""
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def check_matrix(matrix):
    """每翼铰序 R0,H1,H2,H3。容许无阻尼控制和秩亏的对角拟合。"""
    c = np.asarray(matrix, dtype=float)
    if c.shape != (4, 4) or not np.isfinite(c).all() or not np.allclose(c, c.T, rtol=0., atol=1.e-14):
        raise ValueError('铰阻尼须为有限对称的 4×4 矩阵')
    c = .5*(c + c.T)
    if np.linalg.eigvalsh(c)[0] < 0.:
        raise ValueError('铰阻尼必须半正定')
    return c


def _diagonal(a, b):
    """四维 NNLS。枚举非负正交象限的全部面，逐面解最小二乘。"""
    best = np.zeros(4)
    for size in range(1, 5):
        for subset in combinations(range(4), size):
            x = np.zeros(4)
            x[list(subset)] = np.linalg.lstsq(a[:, subset], b, rcond=None)[0]
            if np.all(x >= 0.) and np.linalg.norm(a@x-b) < np.linalg.norm(a@best-b):
                best = x
    return best


def identify(omega, zeta, hinge, stiffness, beta, weighted_bending=None):
    """H 将质量归一化的弯曲模态幅值映射到四铰相对角。铰耗散不能重复计入壳。

    K_s = Ω² − Hᵀ diag(k) H。解 Hᵀ C H = diag(2ζω) − Σ βᵢ K_sᵢ。
    同时求独立黏性铰对四个阻尼比相对误差的非负最小二乘解，作为对照。
    """
    w, h, k = (np.asarray(x, dtype=float) for x in (omega, hinge, stiffness))
    beta = np.asarray(beta, dtype=float)
    if (w.shape != (4,) or h.shape != (4, 4) or k.shape != (4,)
            or not np.isfinite(np.r_[w, h.ravel(), k, zeta, beta.ravel()]).all()
            or min(w) <= 0 or min(k) <= 0 or zeta <= 0 or np.any(beta < 0)):
        raise ValueError('固定根参数错误')
    if np.linalg.cond(h) > 1.e6:
        raise ValueError('铰模态矩阵病态')
    target = 2*zeta*w
    ks = np.diag(w**2) - h.T @ (k[:, None]*h)
    if np.linalg.eigvalsh(ks)[0] < -1.e-10*max(w)**2:
        raise ValueError('壳应变能分解错误')
    if weighted_bending is None:
        if beta.ndim:
            raise ValueError('分区标定须提供分区加权的弯曲阻尼')
        rs = beta*ks
    else:
        rs = np.asarray(weighted_bending, dtype=float)
        if (beta.shape != (4,) or rs.shape != (4, 4) or not np.isfinite(rs).all()
                or not np.allclose(rs, rs.T, rtol=0, atol=1.e-12)
                or np.linalg.eigvalsh(rs)[0] < -1.e-12):
            raise ValueError('壳阻尼矩阵无效')
    residual = np.diag(target) - rs
    first = np.linalg.solve(h.T, residual)
    c = check_matrix(np.linalg.solve(h.T, first.T).T)
    np.testing.assert_allclose(h.T@c@h, residual, atol=1.e-12, rtol=1.e-11)
    a, b = h.T**2/target[:, None], residual.diagonal()/target
    diagonal = _diagonal(a, b)
    def projected(matrix):
        return (rs + h.T@matrix@h).diagonal()/(2*w)
    return dict(beta_s=beta.tolist(), omega_rad_s=w.tolist(), zeta=float(zeta),
                stiffness_Nm_rad=k.tolist(), hinge_shapes=h.tolist(),
                unconstrained_diagonal=np.linalg.lstsq(a, b, rcond=None)[0].tolist(),
                local_Nms_rad=diagonal.tolist(), coupled_Nms_rad=c.tolist(),
                eigenvalues_Nms_rad=np.linalg.eigvalsh(c).tolist(),
                shell_zeta=projected(np.zeros((4, 4))).tolist(),
                local_zeta=projected(np.diag(diagonal)).tolist(),
                coupled_zeta=projected(c).tolist())


def zone_basis():
    """独立 24 格无阻尼同向扭转模态，按 zone_calibration.py 复算。"""
    path = Path(__file__).parent/'validation'/'zone24.json'
    data = json.loads(path.read_text(encoding='utf8'))
    if (data['ns'], data['yoke_nc'], data['nc']) != (24, 48, 12):
        raise ValueError('扭转标定网格错误')
    rows = [data['modes'][name] for name in ('T1', 'T2')]
    omega = np.array([r['omega_rad_s'] for r in rows])
    share = np.array([[r['yoke'], r['panels']] for r in rows])
    if not (0. < omega[0] < omega[1] < np.inf and (share > 0.).all()
            and np.max(abs(share.sum(axis=1)-1)) < 1.e-6
            and all(0 <= r['base_norm'] < 1.e-6 and 0 <= r['force_rel'] < 1.e-5
                    and 0 <= r['constraint_max'] < 1.e-6 for r in rows)):
        raise ValueError('扭转分区模态异常')
    return omega, share


def zones(spec, omega, zeta, hinge, n=12, shell_modes=False):
    """按梁的实际积分点分解刚度。连接架独立一组，三块翼板共用一组。

    标定 T1、T2 的对角耗散，不对两阶之间的非比例项作零假设。
    """
    from solar_wing import element_matrices, modes, beam_rows
    m, k = element_matrices(spec, n)[:2]
    freq, v = modes(m, k, n, 4, 2)
    np.testing.assert_allclose(freq, omega, rtol=1.e-10, atol=0.)
    x, weights = np.polynomial.legendre.leggauss(4)
    elements = np.repeat(np.arange(4*n), len(x))
    which = elements//n
    ds = np.tile(weights/2, 4*n)*spec['lengths'][which]/n
    _, _, curvature, _, twist = beam_rows(n, spec['lengths'], elements, np.tile((x+1)/2, 4*n))

    def blocks(field, stiffness):
        gram = field[:, :, None]*field[:, None, :]*(ds*stiffness[which])[:, None, None]
        return np.array([gram[which == i].sum(axis=0) for i in range(4)])

    kb = blocks(curvature@v[:, :4], spec['EI'])
    kt = blocks(twist@v[:, 4:], spec['GJ'])
    hinge_k = hinge.T@(spec['k_hinges'][:, None]*hinge)
    np.testing.assert_allclose(kb.sum(axis=0)+hinge_k, np.diag(freq[:4]**2), atol=5.e-7, rtol=1.e-9)
    np.testing.assert_allclose(kt.sum(axis=0), np.diag(freq[4:]**2), atol=1.e-7, rtol=1.e-10)
    share = np.diagonal(kt, axis1=1, axis2=2).T/freq[4:, None]**2
    design = np.column_stack((share[:, 0], share[:, 1:].sum(axis=1)))
    ref_freq = freq[4:]
    if shell_modes:
        ref_freq, design = zone_basis()
    if np.linalg.cond(design) > 1.e4:
        raise ValueError('两阶扭转不能区分这两个耗散区域')
    coefficients = np.linalg.solve(design, 2*zeta/ref_freq)
    beta = coefficients[[0, 1, 1, 1]]
    rs = np.einsum('i,ijk->jk', beta, kb)
    rt = np.einsum('i,ijk->jk', beta, kt)
    fit = identify(freq[:4], zeta, hinge, spec['k_hinges'], beta, rs)
    fit.update(torsion_energy_share=share.tolist(), torsion_rad_s=freq[4:].tolist(),
               torsion_R_s_inv=rt.tolist(), torsion_zeta=(np.diag(rt)/(2*freq[4:])).tolist())
    if shell_modes:
        # 上面的 rt 是将壳系数回代梁振型所得，和下面的独立标定基底严格区分。
        fit.update(shell_rad_s=ref_freq.tolist(), zone_share=design.tolist(),
                   zone_zeta=(ref_freq*(design@coefficients)/2).tolist())
    return fit


def calibration(cfg, zoned=False, shell_modes=False):
    from solar_wing import wing_data
    from wing_dynamics import prepare
    from decay_drive import torsion_beta
    spec, _ = wing_data(cfg.case, cfg.tier)
    _, _, _, _, omega, zeta, _, hinge = prepare(cfg.case, cfg.tier)
    if zoned or shell_modes:
        if shell_modes and (cfg.case != 'NOMINAL' or cfg.tier != 'PREDICTED'):
            raise ValueError('冻结壳模态只适用于 NOMINAL/PREDICTED')
        return zones(spec, omega, zeta, hinge[:, :4], shell_modes=shell_modes)
    return identify(omega[:4], zeta, hinge[:, :4], spec['k_hinges'], torsion_beta(cfg))


def coefficients(fit, model):
    """zero、shell、local、coupled 使用标量 β，zoned、modal 使用四段 β。"""
    choices = dict(zero=np.zeros((4, 4)), shell=np.zeros((4, 4)),
                   local=np.diag(fit['local_Nms_rad']), coupled=fit['coupled_Nms_rad'],
                   zoned=fit['coupled_Nms_rad'], modal=fit['coupled_Nms_rad'])
    if (model not in choices or (model in ('zoned', 'modal')) != bool(np.ndim(fit['beta_s']))
            or (model == 'modal') != ('shell_rad_s' in fit)):
        raise ValueError('未知耗散模型')
    return (0. if model == 'zero' else fit['beta_s']), check_matrix(choices[model])


if __name__ == '__main__':
    import argparse
    from setup_case import baseline
    from simulation import Case

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with baseline():
        data = {name: calibration(Case(), zoned=name == 'zoned', shell_modes=name == 'modal')
                for name in ('coupled', 'zoned', 'modal')}
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
