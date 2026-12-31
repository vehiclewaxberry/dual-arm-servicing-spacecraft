"""S29-R 展开太阳翼刚柔耦合算例：SVC00 静止起步，A1 恒力矩 0.05 N m，持续 1 s。
直接运行生成 results/wing_*.csv，供 MATLAB 的 s29_wings.m 读取。
"""
from pathlib import Path
import numpy as np
from parameters import load_mass, service
from dynamics import step, kinematics
from demo import drive
from solar_wing import wing_data
from wing_dynamics import prepare, initial, totals, march, recover, limits

OUT = Path(__file__).resolve().parent / 'results'


def save_csv(name, header, data):
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT / name, data, delimiter=',', header=header, comments='', fmt='%.17g')


def simulate(case='NOMINAL', steps=2000, nb=4, nt=2, n=12, lock=True, tier='PREDICTED'):
    m, c, I, A, f, z, R, H = prepare(case, tier=tier, n=n, nb=nb, nt=nt)
    t = np.linspace(0., 1., steps + 1)
    if steps < 3 * f.max():
        raise ValueError('请增加步数，将最高保留模态的 ωΔt 降至 1/3 以下')
    Y = march(initial(f), t, drive, m, c, I, A, f, z, lock)
    limits(Y, R, H)
    return t, Y, f, R, H


def rigid_reference(t, lock=True, tier='PREDICTED'):
    m, c, I = load_mass(tier)
    Y = np.empty((len(t), 45))
    Y[0] = initial([])[:45]
    for j, h in enumerate(np.diff(t)):
        Y[j + 1] = step(t[j], Y[j], h, drive, m, c, I, lock)
    return Y


def residuals(Y, m, c, I, A, f):
    """恒力矩工况下的质心、动量与 T+V+累计耗散-驱动功 守恒检验。"""
    out = np.empty((len(Y), 13))
    tau = drive(0., Y[0, :45])
    for i, y in enumerate(Y):
        g, p, l, T, V, _ = totals(y, m, c, I, A, f)
        out[i] = np.r_[g, p, l, T, V, y[-1], tau @ (y[7:23] - Y[0, 7:23])]
    diff = out - out[0]
    errors = np.column_stack((np.linalg.norm(diff[:, :3], axis=1),
                              np.linalg.norm(diff[:, 3:6], axis=1),
                              np.linalg.norm(diff[:, 6:9], axis=1),
                              diff[:, 9:12].sum(axis=1) - diff[:, 12]))
    return out, errors


def scene(t, Y, R, H, spec, root):
    """导出真实惯性系坐标。每侧 4 段共 17 站（每段 4 等分，含 R0/H1/H2/H3），无视觉放大。"""
    c = load_mass()[1]
    nseg = len(spec['lengths'])
    n = R.shape[1] // (2 * nseg)
    if n % 4:
        raise ValueError('场景导出要求每段单元数为 4 的倍数')
    point = np.r_[0, 2 * np.arange(n // 4, nseg * n + 1, n // 4) - 1]
    w, _, phi, _ = recover(Y, R, H)
    # 沿四段构造 17 个展向坐标与对应弦宽
    lengths = spec['lengths']
    chords = spec['chords']
    s_offs = np.r_[0.0, np.cumsum(lengths[:-1])]
    span = np.r_[0.0, np.concatenate([s_offs[s] + np.linspace(0, lengths[s], 5)[1:] for s in range(nseg)])]
    chord_st = np.r_[chords[0], np.repeat(chords, 4)]
    frames = []
    names = ['C', 'CX', 'CY', 'CZ']
    for hand in ['A', 'B']:
        names.extend([hand + str(i) for i in range(7)] + [hand + 'tcp'])
    for side in ['NY', 'PY']:
        for edge in ['zm', 'zp']:
            names.extend([side + '_' + edge + str(j) for j in range(17)])
    for k, y in enumerate(Y):
        p, B, *_ = kinematics(y[:3], y[3:7], y[7:23], y[23:45], c)
        points = [p[0:1], p[0] + 0.4 * B[0].T, p[1:8], p[21:22], p[11:18], p[22:23]]
        for i, side in enumerate((-1., 1.)):
            for z_sgn in (-0.5, 0.5):
                z_loc = z_sgn * chord_st
                dx = w[k, i, point] + side * z_loc * phi[k, i, point]
                loc = root[i] + np.column_stack((dx, side * span, z_loc))
                points.append(p[0] + loc @ B[0].T)
        frames.append(np.r_[t[k], np.vstack(points).ravel()])
    cols = ','.join(s + '_' + u for s in names for u in 'xyz')
    save_csv('wing_scene.csv', 'time_s,' + cols, np.array(frames))


def run():
    nb, nt = 4, 2
    t, Y, f, R, H = simulate(nb=nb, nt=nt)
    m, c, I, A, _, z, _, _ = prepare(nb=nb, nt=nt)
    rigid = rigid_reference(t)
    w, _, phi, hinge = recover(Y, R, H)
    raw, err = residuals(Y, m, c, I, A, f)
    if np.max(abs(err)) > 1e-9:
        raise ArithmeticError('守恒检验未通过')
    q, p = Y[:, 3:7], rigid[:, 3:7]
    vec = p[:, 0:1]*q[:, 1:] - q[:, 0:1]*p[:, 1:] + np.cross(p[:, 1:], q[:, 1:])
    delta = 2 * np.arctan2(np.linalg.norm(vec, axis=1), abs((p * q).sum(axis=1)))
    dc = np.linalg.norm(Y[:, :3] - rigid[:, :3], axis=1)
    turn = np.rad2deg(2 * np.arctan2(np.linalg.norm(q[:, 1:], axis=1), abs(q[:, 0])))
    vals = np.column_stack((t, w[:, :, -1]*1e6, phi[:, :, -1]*1e6, delta*1e6, dc*1e6, turn,
                            np.linalg.norm(Y[:, :3], axis=1)*1e3,
                            np.rad2deg(Y[:, [7, 15]] - service[[0, 8]]), hinge.reshape(len(t), 8),
                            raw, err))
    header = ('t_s,NY_w_um,PY_w_um,NY_phi_urad,PY_phi_urad,datt_vs_rigid_urad,'
              'dC_vs_rigid_um,att_deg,C_mm,dA1_deg,dB1_deg,'
              'NY_hR0_rad,NY_hH1_rad,NY_hH2_rad,NY_hH3_rad,'
              'PY_hR0_rad,PY_hH1_rad,PY_hH2_rad,PY_hH3_rad,'
              'Gx_m,Gy_m,Gz_m,Px,Py,Pz,Lx,Ly,Lz,'
              'T_J,V_J,diss_J,work_J,G_drift_m,P_error,L_error,balance_J')
    save_csv('wing_response.csv', header, vals)
    states = ('Cx,Cy,Cz,qw,qx,qy,qz,A1,A2,A3,A4,A5,A6,Ag1,Ag2,B1,B2,B3,B4,B5,B6,Bg1,Bg2,'
              'vx,vy,vz,wx,wy,wz,dA1,dA2,dA3,dA4,dA5,dA6,dAg1,dAg2,dB1,dB2,dB3,dB4,dB5,dB6,dBg1,dBg2')
    mode_tags = [f'B{i+1}' for i in range(nb)] + [f'T{i+1}' for i in range(nt)]
    modes = ','.join(v + '_' + side + '_' + j for v in ['eta', 'rate'] for side in ['NY', 'PY']
                     for j in mode_tags)
    save_csv('wing_states.csv', 't_s,' + states + ',' + modes + ',diss_J', np.column_stack((t, Y)))
    save_csv('wing_modes.csv', 'mode_id,f_Hz,zeta', np.column_stack((np.arange(1, nb + nt + 1), f/(2*np.pi), np.full(nb + nt, z))))
    scene(t[::20], Y[::20], R, H, *wing_data())
    print(f'S29-R deployed wing (YOKE+P1+P2+P3), {18 + 2*(nb + nt)} DOF, 1 s')
    print('frequencies (fixed interface) Hz:', f / (2 * np.pi))
    print('peak NY/PY |w| um, |phi| urad, dAtt urad, dC um:', np.max(abs(vals[:, 1:7]), axis=0))
    print('max dG, dP, dL, energy balance:', abs(err).max(axis=0))
    print('final attitude deg, displacement mm, dA1 and dB1 deg:', vals[-1, 7:11])


if __name__ == '__main__':
    run()
