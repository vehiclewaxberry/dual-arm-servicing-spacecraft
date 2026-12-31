"""独立验证算例。SVC00 静止起步，四指锁定，仅驱动 A1，不施加外力或外力矩。"""
from pathlib import Path
import numpy as np
from parameters import load_mass, service, effort, arm, finger
from dynamics import step, observables, mass_bias, arm_equations

OUT = Path(__file__).resolve().parent / 'results'
Q0 = np.array([1., 0., 0., 0.])
DURATION = 1.0


def drive(t, y):
    """恒力矩试算，单位 N m。其余关节无驱动力矩，B 臂不锁死。"""
    tau = np.zeros(16)
    tau[0] = 0.05
    if np.any(np.abs(tau) > effort):
        raise ValueError('输入超过仿真限幅')
    return tau


def run(dt=0.005, tier='PREDICTED', save=True, lock=True):
    m, c, I = load_mass(tier)
    y = np.r_[np.zeros(3), Q0, service, np.zeros(22)]
    if dt <= 0:
        raise ValueError('dt 需大于零')
    steps = int(round(DURATION/dt))
    if steps < 1 or abs(steps*dt-DURATION) > 1.e-12:
        raise ValueError('dt 需正且整除 1 s')
    history = np.empty((steps+1, 64))
    tau = drive(0., y)
    for i in range(steps+1):
        t = i*dt
        r, Q, q, u = y[:3], y[3:7], y[7:23], y[23:]
        center, P, L, T, tcp = observables(r, Q, q, u, m, c, I)
        # 本例为恒转矩，关节功可由端点位移精确求出。
        work = tau @ (q-service)
        angle = np.rad2deg(2*np.arctan2(np.linalg.norm(Q[1:]), abs(Q[0])))
        history[i] = np.r_[t, y, center, P, L, T, work, angle, tcp.ravel()]
        if i < steps:
            y = step(t, y, dt, drive, m, c, I, lock)

    dr = np.linalg.norm(history[:, 46:49]-history[0, 46:49], axis=1)
    abs_P = np.linalg.norm(history[:, 49:52], axis=1)
    abs_L = np.linalg.norm(history[:, 52:55], axis=1)
    balance = np.abs(history[:, 55]-history[:, 56])
    metrics = np.array([dt, dr.max(), abs_P.max(), abs_L.max(), balance.max(),
                        history[:, 57].max(), np.linalg.norm(history[-1, 1:4]),
                        np.rad2deg(history[-1, 8]-service[0]),
                        np.rad2deg(history[-1, 16]-service[8])])
    if save:
        OUT.mkdir(exist_ok=True)
        suffix = '18' if lock else '22'
        name = tier.lower()+'_'+suffix+'dof'
        joints = 'A1,A2,A3,A4,A5,A6,Ag1,Ag2,B1,B2,B3,B4,B5,B6,Bg1,Bg2'
        rates = ','.join('d'+s for s in joints.split(','))
        header = ('t_s,Cx,Cy,Cz,Qw,Qx,Qy,Qz,'+joints+',vx,vy,vz,wx,wy,wz,'+rates+
                  ',Gx,Gy,Gz,Px,Py,Pz,Lx,Ly,Lz,T_J,W_J,theta_deg,Ax,Ay,Az,Bx,By,Bz')
        np.savetxt(OUT/(name+'.csv'), history, delimiter=',', header=header,
                   comments='', fmt='%.17g')
    return history, metrics


def main():
    OUT.mkdir(exist_ok=True)
    m, c, I = load_mass()
    H, _ = mass_bias(np.zeros(3), Q0, service, np.zeros(22), m, c, I)
    H18, _, H12, _ = arm_equations(np.zeros(3), Q0, np.zeros(3), np.zeros(3),
                                   service[arm], np.zeros(12), service[finger], m, c, I)
    for name, A in (('H22', H), ('H18', H18), ('H12_free_base', H12)):
        np.savetxt(OUT/(name+'_SVC00.csv'), A, fmt='%.17g', delimiter=',')
    for lock in (True, False):
        for tier in ('PREDICTED', 'BASIC'):
            _, a = run(tier=tier, lock=lock)
            print(tier, '18 DOF' if lock else '22 DOF',
                  'max |P| %.4e, max |L_O| %.4e, max |T-W| %.4e' % tuple(a[2:5]))
            print('peak rotation %.8f deg, final C displacement %.8f m, dA1 %.7f deg, dB1 %.7f deg'
                  % tuple(a[5:]))


if __name__ == '__main__':
    main()
