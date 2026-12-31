"""销孔接触：按真实几何算的解析接触模型。

为什么不用 MuJoCo 自带的几何体碰撞：MuJoCo 只碰凸体，孔要切成若干块来拼。切 24 块时多边形与圆的
偏差约 0.036 mm，而这里要比的半径间隙是 0.05–0.20 mm。所以孔和销都按回转体的精确距离场算。

几何（出处见 params.SOURCES["peg_hole"]）
  销在 A 件上：销根（肩面中心）在 A 件坐标 (618, 200, 450) mm，沿 +Y；杆半径 4.0 mm，长 12.05 mm，
  销尖倒角径向 0.5 mm × 30°（轴向 0.866 mm，端面半径 3.5 mm）。
  孔在 B 件上：孔口中心在 B 件坐标同一点，沿 +Y 进孔；半径 = 销半径 + 半径间隙（名义 0.2 mm），深 16 mm，
  孔口倒角同上。肩面按半径 20 mm 的圆盘近似（项目记录是半宽 20 mm）。

坐标
  H：原点在孔口中心，轴与 B 件坐标平行，+y 进孔。P：原点在销根，轴与 A 件坐标平行，+y 指销尖。

接触
  每条棱（销尖端面棱、销杆末端棱、肩面外缘；孔口外棱、孔口倒角底棱）对另一件的实体求有号距离。
  一条棱给一个等效接触点：压入量取棱上最深处（抛物线细化），作用点在最深处；压入弧段很宽（面贴面）时
  作用点过渡到按压入量加权的形心。法向力 k·δ + c·δ̇（不为负），摩擦按相对滑动速度正则化（不能真粘住）。
  作用在两件上的力大小相等、方向相反、作用在同一点。
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import brentq

_TAN30 = np.tan(np.pi / 6)


@dataclass(frozen=True)
class Geometry:
    pin_radius: float = 4.0e-3
    pin_length: float = 12.05e-3
    pin_chamfer_radial: float = 0.5e-3
    pin_chamfer_axial: float = 0.5e-3 / _TAN30
    hole_radius: float = 4.2e-3
    hole_depth: float = 16.0e-3
    hole_chamfer_radial: float = 0.5e-3
    hole_chamfer_axial: float = 0.5e-3 / _TAN30
    shoulder_radius: float = 20.0e-3
    datum_a: tuple = (0.618, 0.200, 0.450)
    datum_b: tuple = (0.618, 0.200, 0.450)

    @classmethod
    def s29(cls, radial_clearance: float = 0.2e-3, chamfer: bool = True) -> "Geometry":
        kw = {"hole_radius": 4.0e-3 + radial_clearance}
        if not chamfer:
            kw.update(pin_chamfer_radial=0.0, pin_chamfer_axial=0.0, hole_chamfer_radial=0.0, hole_chamfer_axial=0.0)
        return cls(**kw)

    def pin_chamfer_volume(self) -> float:
        r, c, a = self.pin_radius, self.pin_chamfer_radial, self.pin_chamfer_axial
        return np.pi * a * (r * r - (r * r + r * (r - c) + (r - c) ** 2) / 3.0)

    def hole_chamfer_volume(self) -> float:
        r, c, a = self.hole_radius, self.hole_chamfer_radial, self.hole_chamfer_axial
        return np.pi * a * (((r + c) ** 2 + (r + c) * r + r * r) / 3.0 - r * r)

    def capture_radius(self) -> float:
        """销尖还能落在倒角上被导进孔的最大横向偏差。"""
        return self.pin_chamfer_radial + self.hole_chamfer_radial + (self.hole_radius - self.pin_radius)


@dataclass(frozen=True)
class Law:
    # 刚度是“接触加夹持链”的等效值，本模型取值，没有实物数据。模型里关节是刚的，销在孔口处横向的
    # 等效质量只有约 0.18 kg（腕部关节没有转子惯量），1e5 N/m 在 0.25 ms 步长下 ω·dt ≈ 0.26。
    # 要用 1e6 N/m 做敏感性，步长要降到 0.1 ms 以下（PegHoleContact.step_numbers 给出判据）。
    stiffness: float = 1.0e5               # N/m，每个等效接触点
    damping: float = 130.0                 # N·s/m，约合 0.18 kg 上的阻尼比 0.5
    mu: float = 0.16                       # 项目插装运行的输入值（insert.json#mu_run_input）
    tangential_damping_cap: float = 500.0  # N·s/m，低速时摩擦的等效黏性系数上限（显式积分的稳定性要求）
    slip_speed_floor: float = 1.0e-5       # m/s


@dataclass
class ContactPoint:
    feature: str
    point: np.ndarray       # H 系
    normal: np.ndarray      # H 系，销件受力的方向
    depth: float
    force: np.ndarray       # 销件在这一点受的力，H 系


@dataclass
class Result:
    points: list
    force: np.ndarray       # 销件受的合力，H 系；孔件受 −force
    torque: np.ndarray      # 对 H 原点（孔口中心）
    normal_sum: float = 0.0     # 各接触点法向力之和。两点顶住时两处方向相反，合力里看不出来，所以单独给
    normal_max: float = 0.0     # 单个接触点上最大的法向力


def two_point_tilt(geom: Geometry, tip_depth: float) -> float:
    """销尖端面中心在孔内 tip_depth 处时，销在孔里能歪到的最大角度（再大就两点顶住）。
    一端是销杆末端棱顶孔壁，另一侧是孔口倒角底棱顶销杆。平面几何，rad。"""
    r, big_r = geom.pin_radius, geom.hole_radius

    def gap(th):
        span = tip_depth - geom.pin_chamfer_axial * np.cos(th) - geom.hole_chamfer_axial
        return span * np.sin(th) + r * (1 + np.cos(th) ** 2) - 2 * big_r * np.cos(th)

    return brentq(gap, 0.0, 0.5, xtol=1e-15)


class _Profile:
    """回转体的子午面轮廓：ρ ≥ 0 半平面里的多边形。到轮廓的有号距离就是到回转体的三维有号距离。"""

    def __init__(self, edges):
        edges = [(np.asarray(a, float), np.asarray(b, float), real) for a, b, real in edges
                 if np.linalg.norm(np.subtract(a, b)) > 0.0]
        self.a = np.array([e[0] for e in edges])
        self.b = np.array([e[1] for e in edges])
        real = np.array([e[2] for e in edges])
        self.ra, self.rab = self.a[real], (self.b - self.a)[real]
        self.rlen2 = np.sum(self.rab ** 2, axis=1)
        area = 0.5 * np.sum(self.a[:, 0] * self.b[:, 1] - self.b[:, 0] * self.a[:, 1])
        out = np.column_stack([self.rab[:, 1], -self.rab[:, 0]]) * np.sign(area)
        self.rnormal = out / np.linalg.norm(out, axis=1, keepdims=True)

    def signed_distance(self, rho, s):
        """返回 (sd, n_rho, n_s)：体内为负；(n_rho, n_s) 是外法向（有号距离的梯度）。"""
        p = np.column_stack([rho, s])
        rel = p[:, None, :] - self.ra[None]
        t = np.clip(np.sum(rel * self.rab[None], axis=2) / self.rlen2[None], 0.0, 1.0)
        diff = rel - t[:, :, None] * self.rab[None]
        d2 = np.sum(diff ** 2, axis=2)
        k = np.argmin(d2, axis=1)
        rows = np.arange(len(p))
        dist = np.sqrt(d2[rows, k])
        away = diff[rows, k]
        a, b = self.a[None], self.b[None]
        ss, rr = p[:, 1][:, None], p[:, 0][:, None]
        straddle = (a[:, :, 1] > ss) != (b[:, :, 1] > ss)
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = a[:, :, 0] + (ss - a[:, :, 1]) * (b[:, :, 0] - a[:, :, 0]) / (b[:, :, 1] - a[:, :, 1])
        inside = np.sum(straddle & (rr < cross), axis=1) % 2 == 1
        sign = np.where(inside, -1.0, 1.0)
        safe = np.where(dist > 1e-14, dist, 1.0)
        normal = np.where((dist > 1e-14)[:, None], sign[:, None] * away / safe[:, None], self.rnormal[k])
        return sign * dist, normal[:, 0], normal[:, 1]


class _Shapes:
    """一组几何对应的两个轮廓和五条棱。"""

    def __init__(self, g: Geometry):
        r, big_r, length = g.pin_radius, g.hole_radius, g.pin_length
        back, outer, tail = g.hole_depth + 5.0e-3, g.shoulder_radius + 5.0e-3, 5.0e-3
        mouth = (big_r + g.hole_chamfer_radial, 0.0)
        self.hole = _Profile([
            (mouth, (outer, 0.0), True),                                   # 端面
            ((outer, 0.0), (outer, back), True),
            ((outer, back), (0.0, back), True),
            ((0.0, back), (0.0, g.hole_depth), False),                     # 对称轴，不是真边界
            ((0.0, g.hole_depth), (big_r, g.hole_depth), True),            # 孔底
            ((big_r, g.hole_depth), (big_r, g.hole_chamfer_axial), True),  # 孔壁
            ((big_r, g.hole_chamfer_axial), mouth, True),                  # 孔口倒角
        ])
        self.pin = _Profile([
            ((0.0, -tail), (r, -tail), False),                             # 销根以下并入肩块，不当边界
            ((r, -tail), (r, length - g.pin_chamfer_axial), True),         # 销杆
            ((r, length - g.pin_chamfer_axial), (r - g.pin_chamfer_radial, length), True),   # 销尖倒角
            ((r - g.pin_chamfer_radial, length), (0.0, length), True),     # 端面
            ((0.0, length), (0.0, -tail), False),
        ])
        self.pin_rims = [("pin_tip_rim", r - g.pin_chamfer_radial, length)]
        if g.pin_chamfer_radial > 0.0:
            self.pin_rims.append(("pin_shank_end", r, length - g.pin_chamfer_axial))
        self.pin_rims.append(("shoulder", g.shoulder_radius, 0.0))
        self.hole_rims = [("bore_edge", big_r, g.hole_chamfer_axial)]
        if g.hole_chamfer_radial > 0.0:
            self.hole_rims.insert(0, ("bore_mouth_rim", big_r + g.hole_chamfer_radial, 0.0))


_SHAPES: dict = {}
_RIM: dict = {}


def _shapes(g: Geometry) -> _Shapes:
    if g not in _SHAPES:
        _SHAPES[g] = _Shapes(g)
    return _SHAPES[g]


def _rim_angles(n: int):
    if n not in _RIM:
        phi = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        _RIM[n] = (phi, np.cos(phi), np.sin(phi))
    return _RIM[n]


def _radial_normal(x, z, n_rho, n_axial):
    rho = np.hypot(x, z)
    safe = np.where(rho > 1e-12, rho, 1.0)
    return np.column_stack([n_rho * x / safe, n_axial, n_rho * z / safe])


def _reduce(sample, n_rim):
    """sample(cos, sin) → (sd, 点, 销件受力方向)，各按棱上的取样角排列。返回 (点, 方向, 压入量) 或 None。"""
    phi, cos, sin = _rim_angles(n_rim)
    sd, pts, normals = sample(cos, sin)
    pen = -sd
    i = int(np.argmax(pen))
    before, here, after = pen[i - 1], pen[i], pen[(i + 1) % n_rim]
    if here <= 0.0 and max(before, after) <= -1e-7:
        return None
    curve = before - 2.0 * here + after
    shift = 0.5 * (before - after) / curve if curve < -1e-18 else 0.0
    best = phi[i] + float(np.clip(shift, -0.5, 0.5)) * (2 * np.pi / n_rim)
    sd1, p1, n1 = sample(np.array([np.cos(best)]), np.array([np.sin(best)]))
    depth = max(-float(sd1[0]), float(here))
    if depth <= 0.0:
        return None
    point, normal = (p1[0], n1[0]) if -sd1[0] >= here else (pts[i], normals[i])
    mask = pen > 0.0
    wide = float(np.clip((np.count_nonzero(mask) - 12) / 24.0, 0.0, 1.0))      # 压入弧段超过约 36° 当面接触
    if wide > 0.0:
        w = pen[mask]
        point = (1.0 - wide) * point + wide * (w @ pts[mask]) / w.sum()
        normal = (1.0 - wide) * normal + wide * (w @ normals[mask]) / w.sum()
    return point, normal / np.linalg.norm(normal), depth


def _pin_rim_clear(geom: Geometry, rot, pos, rho, u) -> bool:
    """销件上半径 rho、轴向位置 u 的一圈必然碰不到孔件：整圈在孔口端面以外，或者整圈在孔的圆柱空腔里。"""
    centre = pos + rot[:, 1] * u
    s_max = centre[1] + rho * np.hypot(rot[1, 0], rot[1, 2])
    if s_max < 0.0:
        return True
    return np.hypot(centre[0], centre[2]) + rho < geom.hole_radius and s_max < geom.hole_depth


def _hole_rim_clear(geom: Geometry, rot, pos, rho, s) -> bool:
    """孔件上半径 rho、深度 s 的一圈必然碰不到销杆：整圈离销轴线比销的半径远。
    圆在垂直销轴的平面上的投影是半轴 rho 与 rho·|cosθ| 的椭圆，圆心离销轴 e，最近处不小于 rho·|cosθ| − e。"""
    axis = rot[:, 1]
    centre = np.array([0.0, s, 0.0]) - pos
    off = centre - (centre @ axis) * axis
    return rho * abs(rot[1, 1]) - np.sqrt(off @ off) > geom.pin_radius


def evaluate(geom: Geometry, law: Law, rot, pos, vel=None, omega=None, n_rim: int = 360,
             broad_phase: bool = True) -> Result:
    """rot、pos：销坐标系 P 在孔坐标系 H 里的姿态与销根位置。vel、omega：销根相对 H 的速度与 P 相对 H 的角速度，
    都在 H 系里表达。返回销件受的力与对孔口中心的力矩。
    broad_phase：先用上面两条充分条件把必然碰不到的棱略过（只省计算，不改结果；关掉是为了对照）。"""
    rot = np.asarray(rot, float)
    pos = np.asarray(pos, float)
    vel = np.zeros(3) if vel is None else np.asarray(vel, float)
    omega = np.zeros(3) if omega is None else np.asarray(omega, float)
    result = Result([], np.zeros(3), np.zeros(3))
    lean = np.hypot(rot[1, 0], rot[1, 2])
    tip_s = pos[1] + rot[1, 1] * geom.pin_length
    if max(tip_s + geom.pin_radius * lean, pos[1] + geom.shoulder_radius * lean) < -1e-6:
        return result                                    # 销件上没有一点过孔口端面
    shapes = _shapes(geom)
    found = []
    for name, rho, u in shapes.pin_rims:                 # 销件的棱对孔件实体
        if broad_phase and _pin_rim_clear(geom, rot, pos, rho, u):
            continue

        def sample(cos, sin, rho=rho, u=u):
            pts = pos + np.column_stack([rho * cos, np.full_like(cos, u), rho * sin]) @ rot.T
            sd, n_rho, n_s = shapes.hole.signed_distance(np.hypot(pts[:, 0], pts[:, 2]), pts[:, 1])
            return sd, pts, _radial_normal(pts[:, 0], pts[:, 2], n_rho, n_s)

        hit = _reduce(sample, n_rim)
        if hit:
            found.append((name,) + hit)
    for name, rho, s in shapes.hole_rims:                # 孔件的棱对销杆实体
        if broad_phase and _hole_rim_clear(geom, rot, pos, rho, s):
            continue

        def sample(cos, sin, rho=rho, s=s):
            pts = np.column_stack([rho * cos, np.full_like(cos, s), rho * sin])
            local = (pts - pos) @ rot
            sd, n_rho, n_u = shapes.pin.signed_distance(np.hypot(local[:, 0], local[:, 2]), local[:, 1])
            return sd, pts, -_radial_normal(local[:, 0], local[:, 2], n_rho, n_u) @ rot.T

        hit = _reduce(sample, n_rim)
        if hit:
            found.append((name,) + hit)
    for name, point, normal, depth in found:
        v_rel = vel + np.cross(omega, point - pos)
        f_n = law.stiffness * depth - law.damping * (normal @ v_rel)
        if f_n <= 0.0:
            continue
        v_t = v_rel - (v_rel @ normal) * normal
        v_s = max(law.slip_speed_floor, law.mu * f_n / law.tangential_damping_cap)
        force = f_n * normal - law.mu * f_n * v_t / np.sqrt(v_t @ v_t + v_s * v_s)
        result.points.append(ContactPoint(name, point, normal, depth, force))
        result.normal_sum += f_n
        result.normal_max = max(result.normal_max, f_n)
        result.force += force
        result.torque += np.cross(point, force)
    return result


# ---------------------------------------------------------------------------------------------- 接进整星模型
def relative_pose(plant, geom: Geometry, data):
    """销坐标系 P 在孔坐标系 H 里的姿态与销根位置（真值）。data 的运动学须是最新的。"""
    a, b = plant.part_body["A"], plant.part_body["B"]
    ra, rb = data.xmat[a].reshape(3, 3), data.xmat[b].reshape(3, 3)
    root = data.xpos[a] + ra @ np.array(geom.datum_a)
    return rb.T @ ra, rb.T @ (root - data.xpos[b]) - np.array(geom.datum_b)


class PegHoleContact:
    """把销孔接触接到 S29Plant 上：销在 A 臂持的工件上，孔在 B 臂持的工件上。

    力写进 data.xfrc_applied 里两只工件的那两行（这两行归本对象管），所以腕部力传感器读得到。
    用 active(contact) 打开后，MuJoCo 每次前向计算（RK4 的每一级）都会重算一遍。"""

    def __init__(self, plant, geom: Geometry | None = None, law: Law | None = None, n_rim: int = 360):
        if "A" not in plant.part_body or "B" not in plant.part_body:
            raise ValueError("模型里没有持件（BuildOptions.held_parts=False）")
        self.plant, self.model = plant, plant.model
        self.geom = geom or Geometry.s29()
        self.law = law or Law()
        self.n_rim = n_rim
        self.body_a, self.body_b = plant.part_body["A"], plant.part_body["B"]
        self.datum_a, self.datum_b = np.array(self.geom.datum_a), np.array(self.geom.datum_b)
        self.site_b = "T2_PART_B_F03"
        self.last: Result | None = None
        self._va, self._vb = np.zeros(6), np.zeros(6)
        probe = plant.new_data("SERVICE_START")
        mujoco.mj_forward(self.model, probe)
        sid = self.model.site(self.site_b).id
        if np.max(np.abs(probe.site_xpos[sid] - probe.xpos[self.body_b])) > 1e-12:
            raise ValueError("B 工件体坐标与站点 %s 不重合，place() 不能用" % self.site_b)

    def relative_pose(self, data):
        return relative_pose(self.plant, self.geom, data)

    def relative_velocity(self, data):
        """销根相对孔件的速度、销件相对孔件的角速度，H 系。data 的速度量须已算出。"""
        xbody = mujoco.mjtObj.mjOBJ_XBODY
        mujoco.mj_objectVelocity(self.model, data, xbody, self.body_a, self._va, 0)
        mujoco.mj_objectVelocity(self.model, data, xbody, self.body_b, self._vb, 0)
        ra = data.xmat[self.body_a].reshape(3, 3)
        rb = data.xmat[self.body_b].reshape(3, 3)
        root = data.xpos[self.body_a] + ra @ self.datum_a
        v_a = self._va[3:] + np.cross(self._va[:3], root - data.xpos[self.body_a])
        v_b = self._vb[3:] + np.cross(self._vb[:3], root - data.xpos[self.body_b])
        return rb.T @ (v_a - v_b), rb.T @ (self._va[:3] - self._vb[:3])

    def evaluate(self, data) -> Result:
        rot, pos = self.relative_pose(data)
        vel, omega = self.relative_velocity(data)
        return evaluate(self.geom, self.law, rot, pos, vel, omega, self.n_rim)

    def apply(self, data) -> Result:
        out = self.evaluate(data)
        data.xfrc_applied[self.body_a] = 0.0
        data.xfrc_applied[self.body_b] = 0.0
        if out.points:
            rb = data.xmat[self.body_b].reshape(3, 3)
            mouth = data.xpos[self.body_b] + rb @ self.datum_b
            force, torque = rb @ out.force, rb @ out.torque
            for body, sign in ((self.body_a, 1.0), (self.body_b, -1.0)):
                data.xfrc_applied[body, :3] = sign * force
                data.xfrc_applied[body, 3:] = sign * (torque - np.cross(data.xipos[body] - mouth, force))
        self.last = out
        return out

    def effective_mass(self, data) -> float:
        """销在孔口处相对孔件运动的最小等效质量（kg）。data 须已 mj_forward。"""
        rb = data.xmat[self.body_b].reshape(3, 3)
        mouth = data.xpos[self.body_b] + rb @ self.datum_b
        ja, jb = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, data, ja, None, mouth, self.body_a)
        mujoco.mj_jac(self.model, data, jb, None, mouth, self.body_b)
        rel = np.ascontiguousarray(ja - jb)
        solved = np.zeros_like(rel)
        mujoco.mj_solveM(self.model, data, solved, rel)
        return float(1.0 / np.linalg.eigvalsh(rel @ solved.T).max())

    def step_numbers(self, data, contacts: int = 2):
        """(ω·dt, 阻尼率·dt)：contacts 个接触点同时压在等效质量最小的方向上。
        显式 RK4 要求两者都小于约 2.8 才稳定；要算得准，前者宜小于 0.3。"""
        mass, dt = self.effective_mass(data), self.model.opt.timestep
        return (float(np.sqrt(contacts * self.law.stiffness / mass) * dt),
                float(contacts * self.law.damping / mass * dt))

    def clear(self, data) -> None:
        data.xfrc_applied[self.body_a] = 0.0
        data.xfrc_applied[self.body_b] = 0.0

    def place(self, data, rot, pos) -> None:
        """只动 B 臂，把孔件摆到使销在孔坐标系里的位姿为 (rot, pos)。纯摆位，不是动力学。"""
        from . import kinematics

        ra = data.xmat[self.body_a].reshape(3, 3)
        rb = ra @ np.asarray(rot, float).T
        root = data.xpos[self.body_a] + ra @ self.datum_a
        kinematics.solve_site(self.plant, data, "B", self.site_b, root - rb @ (self.datum_b + np.asarray(pos, float)), rb)


_ACTIVE: dict = {}


def _dispatch(model, data):
    contact = _ACTIVE.get(model._address)
    if contact is not None:
        contact.apply(data)


def install(contact: PegHoleContact) -> None:
    current = mujoco.get_mjcb_passive()
    if current is not None and current is not _dispatch:
        raise RuntimeError("MuJoCo 的被动力回调已被别处占用")
    _ACTIVE[contact.model._address] = contact
    mujoco.set_mjcb_passive(_dispatch)


def uninstall(contact: PegHoleContact) -> None:
    _ACTIVE.pop(contact.model._address, None)
    if not _ACTIVE:
        mujoco.set_mjcb_passive(None)


@contextlib.contextmanager
def active(contact: PegHoleContact):
    install(contact)
    try:
        yield contact
    finally:
        uninstall(contact)
