"""在 setup_case.baseline() 内复用原 4B2T 求解器，施加 A1 内力矩脉冲后自由衰减。"""
import numpy as np

from decay_drive import RELEASE, pulse
from simulation import stations


def reference_decay(cfg, native=True, *, release=RELEASE):
    """native=True 使用原表模态阻尼，False 为仅在本次积分中清零阻尼的对照。"""
    from solar_wing import wing_data
    from wing_dynamics import prepare, initial, march, totals, recover, limits

    times = cfg.times()
    spec, roots = wing_data(cfg.case, cfg.tier)
    m, c, I, A, omega, zeta, shape, hinges = prepare(cfg.case, cfg.tier)
    if not cfg.rigid and max(omega)/cfg.steps > 1/3:
        raise ValueError('参考 RK4 步长不满足最高保留模态频率限制')

    def drive(t, _state):
        # 在 RK4 每个子步按物理时间求值，避免将脉冲加载为阶梯信号。
        torque = np.zeros(16)
        torque[0] = pulse(t, cfg.torque, release)
        return torque

    full = march(initial(omega), times, drive, m, c, I, A, omega,
                 zeta if native else 0., cfg.lock, cfg.rigid)
    limits(full, shape, hinges)
    # 与 Chrono 同口径，按每个积分步的平均力矩与 A1 相对转角增量累计做功。
    tau = np.array([pulse(t, cfg.torque, release) for t in times])
    work = np.r_[0., np.cumsum(.5*(tau[1:]+tau[:-1])*np.diff(full[:, 7]))]
    sample = slice(None, None, cfg.stride)
    Y = full[sample]
    w, _, phi, h = recover(Y, shape, hinges)
    # 原模型每段 12 单元，恢复数组逐单元存起、终点；每 3 单元取一个终点。
    ids = np.r_[0, np.arange(5, shape.shape[1], 6)]
    nodes = stations(spec, roots, Y, w[:, :, ids], phi[:, :, ids])
    obs = zip(*(totals(y, m, c, I, A, omega) for y in Y))
    center, P, L, T, V, tcp = map(np.asarray, obs)
    return dict(t=times[sample], tau=tau[sample], y=Y[:, :45], nodes=nodes,
                w=w[:, :, -1], phi=phi[:, :, -1], hinge=h, tcp=tcp,
                com=center, P=P, H=L, T=T, V=V, dissipation=Y[:, -1], work=work[sample])
