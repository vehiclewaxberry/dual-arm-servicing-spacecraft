"""SVC00 自由衰减试验的唯一激励。所有量用 SI。"""
from math import pi, sin

RELEASE = .05


def pulse(t, amplitude, release=RELEASE):
    """A1 内力矩。起止处力矩、斜率均为零，净角冲量为零。"""
    if 0. < t < release:
        return amplitude*sin(2*pi*t/release)**3
    return 0.


def install(motor, config, release=RELEASE):
    """HHT α=0 在步端取样。半步点也与参考 RK4 的激励相同。"""
    import pychrono as ch
    curve = ch.ChFunctionInterp()
    curve.SetExtrapolate(False)
    for i in range(round(release * config.steps)*2+1):
        t = i/(2*config.steps)
        curve.AddPoint(t, pulse(t, config.torque, release))
    motor.SetTorqueFunction(curve)


def torsion_beta(config):
    """原 4B2T 顺序下第一扭转的固定根匹配值，单位秒。"""
    from wing_dynamics import prepare
    omega, zeta = prepare(config.case, config.tier)[4:6]
    return float(2*zeta/omega[4])
