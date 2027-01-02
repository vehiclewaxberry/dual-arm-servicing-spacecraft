"""梁等效正交壳面内剪切模量。按单段静力标定，不读取动态响应。"""
from functools import lru_cache

import numpy as np
import pychrono as ch


def compliance(length, width, thickness, mass, EI, framed_end, ns, nc, gxy):
    """+Y 单段，近端刚框固定。内三段远端带自由刚框，外段远端直接受载。"""
    from wings import make_panel
    import pychrono.fea as fea

    V = ch.ChVector3d
    system = ch.ChSystemSMC()
    system.SetGravitationalAcceleration(V())
    system.SetNumThreads(1)
    system.SetSolver(ch.ChSolverSparseLU())
    panel = make_panel(system, np.zeros(3), 1, length, width, thickness, mass,
                       EI, ns, nc, 0., gxy=gxy)
    nodes = panel['nodes']
    tip = nodes[-(nc+1):]
    for y, row in [(0., nodes[:nc+1]), (length, tip)]:
        if y and not framed_end:
            continue
        edge = ch.ChBody()
        edge.SetPos(V(0., y, 0.))
        edge.SetFixed(bool(y == 0.))
        system.Add(edge)
        for n in row:
            for link in (fea.ChLinkNodeFrame(), fea.ChLinkNodeSlopeFrame()):
                link.Initialize(n, edge)
                system.Add(link)

    # 与静扭转对照一致的线性边载，合力为零，绕 +Y 力矩为 1 N·m。
    z = np.linspace(-width/2, width/2, nc+1)
    q = np.zeros_like(z)
    q[:-1] += 2*z[:-1]+z[1:]
    q[1:] += z[:-1]+2*z[1:]
    q *= 2/(width**2*nc)
    for n, weight in zip(tip, q):
        n.SetForce(V(weight, 0., 0.))
    system.Setup()
    if not system.DoStaticLinear():
        raise ArithmeticError('单段静扭转求解失败')
    # 使用与 Wings.observe 相同的两端点连线读数，取参考构型的一阶项。
    return (tip[-1].GetPos().x-tip[0].GetPos().x)/width


@lru_cache(maxsize=64)
def _fit(length, width, thickness, mass, EI, GJ, framed_end, ns, nc):
    """正模量上对数区间二分，薄矩形自由扭转公式仅用于初始化。"""
    target = length/GJ

    def ratio(g):
        val = compliance(length, width, thickness, mass, EI, framed_end, ns, nc, g)
        if not (np.isfinite(val) and val > 0):
            raise ArithmeticError('静扭转顺应度无效')
        return val/target

    g = 3*GJ/(width*thickness**3)
    r = ratio(g)
    for _ in range(20):
        if abs(r-1) < 1.e-6:
            return g
        g2 = g/2 if r < 1 else g*2
        r2 = ratio(g2)
        if (r-1)*(r2-1) <= 0:
            lo, hi = sorted([g, g2])
            break
        g, r = g2, r2
    else:
        raise ArithmeticError('目标 GJ 超出正剪切模量可拟合范围')
    for _ in range(32):
        g = np.sqrt(lo*hi)
        r = ratio(g)
        if abs(r-1) < 1.e-6:
            return g
        if r > 1:
            lo = g
        else:
            hi = g
    raise ArithmeticError('单段剪切模量反标未收敛')


def calibrate(spec, ns=8, nc=4):
    """返回四段 Gxy (Pa)。配合 nu=0 使用。标定网格固定，验证时不随网格重拟合。"""
    if min(ns, nc) < 1:
        raise ValueError('标定网格数须为正整数')
    return np.array([_fit(*row, i < 3, ns, nc) for i, row in enumerate(zip(
        spec['lengths'], spec['chords'], spec['thicks'], spec['masses'], spec['EI'], spec['GJ']))])
