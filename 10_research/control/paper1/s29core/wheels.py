"""飞轮阵：包络、逐轮限位（按转速）、力矩随转速降额、带零空间的分配。

符号约定
  a_i      第 i 只轮的自转轴，机体系单位向量；A = [a_1 … a_n]（3×n）。
  τ_i      电机力矩，正值让转子绕 +a_i 加速；星体受到 −τ_i a_i，所以星体力矩 T = −A τ。
  h_i      轮动量 J_w Ω_i（Ω 是相对星体的转速）；轮组动量（机体系）H_w = A h。
限位按转速给：h_max = J_w Ω_max。转子惯量取低值时，同一转速上限对应的动量上限更低。
"""
from __future__ import annotations

import itertools

import numpy as np

from . import params


class WheelArray:
    def __init__(self, axes_body, J_w: float = params.ROTOR_INERTIA_KGM2["nominal"],
                 tau_max: float = params.WHEEL_TORQUE_MAX_NM, omega_max: float = params.WHEEL_SPEED_MAX_RAD_S,
                 k_fullspeed: float = 1.0, derate_braking: bool = True):
        """k_fullspeed：满速时可用力矩与零速时的比（数据单没有曲线，探索范围 0.5–1.0）。
        derate_braking：制动方向是否同样降额。数据单要点栏写制动 >12 mN·m，是否不对称没有依据，默认按对称（偏保守）。"""
        self.A = np.asarray(axes_body, float).reshape(3, -1)
        self.n = self.A.shape[1]
        self.J_w = float(J_w)
        self.tau_max = float(tau_max)
        self.omega_max = float(omega_max)
        self.k_fullspeed = float(k_fullspeed)
        self.derate_braking = bool(derate_braking)
        self.h_max = self.J_w * self.omega_max
        self.A_pinv = np.linalg.pinv(self.A)
        self.null = np.linalg.svd(self.A)[2][-1]          # n = 4 时零空间是一维

    # ------------------------------------------------------------ 状态量
    def momentum(self, omega) -> np.ndarray:
        return self.J_w * np.asarray(omega, float)

    def torque_limits(self, omega):
        """各轮此刻可用的电机力矩区间 (lo, hi)。到转速上限后只许制动。"""
        omega = np.asarray(omega, float)
        frac = np.clip(np.abs(omega) / self.omega_max, 0.0, 1.0)
        speeding = self.tau_max * (1.0 - (1.0 - self.k_fullspeed) * frac)
        braking = speeding if self.derate_braking else np.full_like(speeding, self.tau_max)
        hi = np.where(omega >= 0.0, speeding, braking)
        lo = -np.where(omega <= 0.0, speeding, braking)
        hi = np.where(omega >= self.omega_max, 0.0, hi)
        lo = np.where(omega <= -self.omega_max, 0.0, lo)
        return lo, hi

    # ------------------------------------------------------------ 包络（bound 可为标量或逐轮数组）
    def _bounds(self, bound) -> np.ndarray:
        return np.broadcast_to(np.asarray(bound, float), (self.n,))

    def support(self, direction, bound) -> float:
        """沿单位方向 direction 能达到的最大值（多面体的支撑函数）。"""
        u = np.asarray(direction, float)
        u = u / np.linalg.norm(u)
        return float(np.abs(u @ self.A) @ self._bounds(bound))

    def pinv_radius(self, bound) -> float:
        """固定用伪逆分配时，各方向都保证得到的半径。"""
        return float(np.min(self._bounds(bound) / np.linalg.norm(self.A_pinv, axis=1)))

    def inradius(self, bound) -> float:
        """最优分配时各方向都保证得到的半径（多面体内切球）。面的法向是两两轮轴的叉积。"""
        best = np.inf
        for i, j in itertools.combinations(range(self.n), 2):
            normal = np.cross(self.A[:, i], self.A[:, j])
            if np.linalg.norm(normal) > 1e-12:
                best = min(best, self.support(normal, bound))
        return float(best)

    def farthest(self, bound) -> float:
        """最有利方向上的最大值（多面体最远的顶点）。"""
        b = self._bounds(bound)
        return float(max(np.linalg.norm(self.A @ (b * np.array(s))) for s in itertools.product((-1.0, 1.0), repeat=self.n)))

    def rate_polytope(self, lo, hi):
        """逐轮上下界 lo ≤ τ ≤ hi 下，A τ（轮组动量变化率，机体系）能取到的集合。
        返回 (法向 K×3, 下界 K, 上界 K)：集合 = {v : 下界 ≤ 法向·v ≤ 上界}。四只轮时 K = 6，精确。"""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        normals = []
        for i, j in itertools.combinations(range(self.n), 2):
            normal = np.cross(self.A[:, i], self.A[:, j])
            if np.linalg.norm(normal) > 1e-12:
                normals.append(normal / np.linalg.norm(normal))
        normals = np.array(normals)
        along = normals @ self.A                                  # K×n
        return normals, np.minimum(along * lo, along * hi).sum(axis=1), np.maximum(along * lo, along * hi).sum(axis=1)

    # ------------------------------------------------------------ 分配
    def allocate(self, torque_body, lo, hi):
        """求电机力矩 τ 使星体力矩 −A τ = scale·torque_body，且 lo ≤ τ ≤ hi。
        盒内有解时 scale = 1，并在零空间里取离最小范数解最近的一个；无解时保持方向、把 scale 取到最大。"""
        lo = np.asarray(lo, float)
        hi = np.asarray(hi, float)
        particular = -self.A_pinv @ np.asarray(torque_body, float)
        lam_lo, lam_hi = -np.inf, np.inf
        ok = True
        for p, n, l, h in zip(particular, self.null, lo, hi):
            if abs(n) < 1e-14:
                ok = ok and (l <= p <= h)
            else:
                a, b = (l - p) / n, (h - p) / n
                lam_lo, lam_hi = max(lam_lo, min(a, b)), min(lam_hi, max(a, b))
        if ok and lam_lo <= lam_hi:
            return particular + float(np.clip(0.0, lam_lo, lam_hi)) * self.null, 1.0
        return self._allocate_scaled(particular, lo, hi)

    def _allocate_scaled(self, particular, lo, hi):
        """max s，满足 lo ≤ s·particular + λ·null ≤ hi、0 ≤ s ≤ 1。两个变量，逐对求约束线交点。"""
        rows, rhs = [], []
        for p, n, l, h in zip(particular, self.null, lo, hi):
            rows += [(p, n), (-p, -n)]
            rhs += [h, -l]
        rows += [(1.0, 0.0), (-1.0, 0.0)]
        rhs += [1.0, 0.0]
        g, c = np.array(rows), np.array(rhs)
        tol = 1e-12 * max(1.0, float(np.max(np.abs(c))))
        best = (0.0, 0.0)
        for i, j in itertools.combinations(range(len(c)), 2):
            m = g[[i, j]]
            if abs(np.linalg.det(m)) < 1e-18:
                continue
            s, lam = np.linalg.solve(m, c[[i, j]])
            if np.all(g @ np.array([s, lam]) <= c + tol) and (s > best[0] + 1e-15 or (abs(s - best[0]) <= 1e-15 and abs(lam) < abs(best[1]))):
                best = (float(s), float(lam))
        s, lam = best
        return np.clip(s * particular + lam * self.null, lo, hi), s
