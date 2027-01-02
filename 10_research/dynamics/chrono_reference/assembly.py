"""S29-R 自由基座和双臂的 Chrono 刚体树。初始化后由 Chrono 独立积分。"""
import numpy as np
import pychrono as ch

from dynamics import kinematics
from parameters import axis, check_limits, effort, index, kind, offset, parent, service

V = ch.ChVector3d


def xyz(v):
    return np.array((v.x, v.y, v.z))


class Assembly:
    def __init__(self, bodies, links, c):
        self.bodies = bodies
        self.links = links
        self.base_origin = V(*(-c[0]))
        self.tools = [(bodies[parent[i]], V(*(offset[i] - c[parent[i]]))) for i in (21, 22)]

    def tcp(self):
        """由实际末端刚体变换得到惯性系工具点，不调用参考求解器正解。"""
        return np.array([xyz(b.TransformPointLocalToParent(p)) for b, p in self.tools])

    def state(self):
        """输出与 coupled_solver 一致的 45 维状态，原点 C 与平台质心不同。"""
        base = self.bodies[0]
        r = base.TransformPointLocalToParent(self.base_origin)
        v = base.PointSpeedLocalToParent(self.base_origin)
        q = base.GetRot()
        y = np.zeros(45)
        y[:3] = xyz(r)
        y[3:7] = (q.e0, q.e1, q.e2, q.e3)
        y[7:23] = service
        y[23:26] = xyz(v)
        y[26:29] = xyz(base.GetAngVelParent())
        for i, link in enumerate(self.links, 1):
            if isinstance(link, ch.ChLinkMotorRotationTorque):
                delta, rate = link.GetMotorAngle(), link.GetMotorAngleDt()
            elif isinstance(link, ch.ChLinkMatePrismatic):
                delta, rate = link.GetRelativePos(), link.GetRelativePosDt()
            else:
                continue
            k = index[i]
            y[7 + k] += delta
            y[29 + k] = rate
        if not np.isfinite(y).all():
            raise ArithmeticError("Chrono 刚体状态出现非有限值")
        check_limits(y[7:23])
        return y


def build(system, m, c, I, torque=0.05, lock=True, fixed_arms=False):
    """配置 SVC00 初态。传入的 m,c,I 应与是否显式建翼相符。

    固结双臂时所有关节固定，忽略 A1 驱动。其余情形以 torque 驱动 A1，
    其余转动副完全被动。lock 仅控制四指。装配时局部轴平行连杆轴，
    原点在连杆质心，保留完整有符号的质心惯量张量。
    """
    if not np.isfinite(torque) or abs(torque) > effort[0]:
        raise ValueError("A1 力矩超限或无效")
    if (m.shape, c.shape, I.shape) != ((21,), (21, 3), (21, 3, 3)):
        raise ValueError("需要 21 个刚体的质量、质心与惯量")
    if (not all(np.isfinite(a).all() for a in (m, c, I)) or np.min(m) <= 0 or
            not np.allclose(I, I.transpose(0, 2, 1), rtol=0., atol=1.e-12)):
        raise ValueError("质量、质心或惯量数据无效")
    eig = np.linalg.eigvalsh(I)
    if np.min(eig) <= 0 or np.any(eig[:, :2].sum(axis=1) < eig[:, 2] - 1.e-12):
        raise ValueError("质心惯量未通过物理性检查")
    p, R, x, *_ = kinematics(np.zeros(3), np.array([1., 0., 0., 0.]), service,
                              np.zeros(22), c)
    bodies, links = [], []
    for i, mass in enumerate(m):
        body = ch.ChBody()
        rot = ch.ChMatrix33d()
        rot.SetMatr(R[i].tolist())
        body.SetRot(rot.GetQuaternion())
        body.SetPos(V(*x[i]))
        body.SetMass(mass)
        tensor = ch.ChMatrix33d()
        tensor.SetMatr(I[i].tolist())
        body.SetInertia(tensor)
        body.EnableCollision(False)
        system.Add(body)
        bodies.append(body)
        if i == 0:
            continue
        # 两侧关节框在初始姿态重合，因此关节读数为相对 SVC00 的增量。
        if fixed_arms or kind[i] == 0 or (lock and kind[i] == 2):
            link = ch.ChLinkMateFix()
        else:
            rot.SetFromAxisZ(V(*(R[i] @ axis[i])))
            if kind[i] == 1:
                link = ch.ChLinkMotorRotationTorque()
                link.SetTorqueFunction(ch.ChFunctionConst(torque if index[i] == 0 else 0.))
            else:
                link = ch.ChLinkMatePrismatic()
        frame = ch.ChFramed(V(*p[i]), rot.GetQuaternion())
        link.Initialize(body, bodies[parent[i]], frame)
        system.Add(link)
        links.append(link)
    return Assembly(bodies, links, c)
