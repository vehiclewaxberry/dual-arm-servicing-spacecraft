"""安全层骨架：四组约束加动量耦合，一次二次规划。

决策量  两臂关节加速度 q̈（12）。飞轮电机力矩 τ（4）由耦合关系和带零空间的分配随后给出。
耦合    星体姿态保持时整星角动量守恒：A τ = −(H(q) q̈ + Ḣ q̇ + T_att) + s_att。
        s_att 是没被飞轮吸收的部分（会变成姿态扰动）。
约束
  飞轮力矩    每只轮 lo_i(Ω) ≤ τ_i ≤ hi_i(Ω)（随转速降额）。硬约束。
  飞轮动量    每只轮的屏障 |h_i| ≤ σ·h_max：τ_i ≤ α(σ h_max − h_i)，τ_i ≥ −α(σ h_max + h_i)。
              这两组都是每只轮上的上下界，合起来在三维里是一个多面体（12 个半空间），直接对 A τ 写约束，
              不用内切球。
  关节线束域  q_min ≤ q ≤ q_max 的二阶屏障：q̈ ≤ k1 k2 (q_max − m − q) − (k1 + k2) q̇，下限同理。
  接触前速度  销相对孔的速度各向不超过 v_max = F_max / sqrt(k·m_eff)（无阻尼撞上去的峰值力不超过 F_max）。
              这是第一周的形式：只管“撞上去之前别太快”，接触之后按力传感器读数收紧的那部分还没做。

次序    两段式：先把四组约束都当硬约束解（12 个变量、36–42 行），只让跟踪让步；
        硬约束本身不相容时，用线性规划求各块最小的松弛量（s_att、关节域、接触速度；20 个变量），
        按这个量放松后再解。飞轮每只轮的力矩盒永远不放松。

求解器  本机没有装二次规划包。目标是对角正定的，化成非负最小二乘后用 scipy.optimize.nnls 求解
        （有效集法，解到机器精度）；线性规划用 scipy 的 HiGHS。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog, nnls

BLOCKS = ("wheel_momentum", "joint_domain", "contact_speed", "coupling")


@dataclass(frozen=True)
class Config:
    momentum_fraction: float = 0.8          # 屏障设在转速上限的这个比例（项目的飞轮 80 % 规矩）
    alpha_momentum: float = 5.0             # 1/s
    joint_gains: tuple = (5.0, 5.0)         # 1/s，二阶屏障的两个极点
    joint_margin: float = 0.0               # rad，线束范围往里再收的量
    alpha_contact: float = 20.0             # 1/s，接触前限速屏障的增益
    weight_track: float = 1.0
    tolerance: float = 1.0e-7               # 松弛量小于它算“约束都满足”


@dataclass
class Inputs:
    q: np.ndarray
    qd: np.ndarray
    wheel_speed: np.ndarray
    H: np.ndarray                           # 3×12，机体系
    bias: np.ndarray                        # Ḣ q̇，3
    qdd_des: np.ndarray
    attitude_torque: np.ndarray = field(default_factory=lambda: np.zeros(3))
    contact_G: np.ndarray | None = None     # 行：G q̈ ≤ h
    contact_h: np.ndarray | None = None


@dataclass
class Solution:
    qdd: np.ndarray
    tau: np.ndarray
    slack: dict
    active: set
    feasible: bool


@dataclass
class Report:
    slack: dict
    feasible: bool


def approach_speed_limit(force_max: float, stiffness: float, effective_mass: float) -> float:
    """无阻尼撞上刚度 k 的接触，峰值力 = v·sqrt(k·m)。"""
    return force_max / np.sqrt(stiffness * effective_mass)


def contact_speed_rows(jac, qd, eta, v_max, alpha: float):
    """相对速度 v = J q̇ 各分量限在 ±v_max 以内的一阶屏障：J q̈ ≤ α(v_max − v) − η，−J q̈ ≤ α(v_max + v) + η。
    η = J̇ q̇。返回 (G, h)。"""
    jac, v = np.asarray(jac, float), np.asarray(jac, float) @ np.asarray(qd, float)
    v_max, eta = np.asarray(v_max, float), np.asarray(eta, float)
    return np.vstack([jac, -jac]), np.concatenate([alpha * (v_max - v) - eta, alpha * (v_max + v) + eta])


def solve_qp(p_diag, c, G, h):
    """min ½ Σ p_i x_i² + cᵀx，s.t. Gx ≤ h（p_i > 0）。返回 (x, 乘子 z)；约束组不相容时返回 None。

    目标是对角正定的，换元 y = √p·x + c/√p 后就是“到原点最近的可行点”问题，按 Lawson–Hanson 的办法
    化成一个非负最小二乘（有效集法，有限步结束，解到机器精度）：
        u = argmin ‖E u − f‖，u ≥ 0，E = [−Ĝᵀ; −ĥᵀ]，f = (0,…,0,1)；r = E u − f；y = −r[:n] / r[n]。
    """
    root = np.sqrt(np.asarray(p_diag, float))
    shift = -np.asarray(c, float) / root                 # 无约束最优点在 y 坐标里的位置的相反数
    g_hat = G / root
    h_hat = h - g_hat @ shift
    n = len(c)
    E = np.vstack([-g_hat.T, -h_hat[None, :]])
    f = np.zeros(n + 1)
    f[n] = 1.0
    u, _ = nnls(E, f, maxiter=50 * E.shape[1])
    r = E @ u - f
    if np.linalg.norm(r) < 1e-10:                        # f 落在 E 的列锥里 ⇔ 约束组不相容
        return None
    y = -r[:n] / r[n]
    return (y + shift) / root, u / (-r[n])


class SafetyLayer:
    def __init__(self, q_min, q_max, wheel_array, config: Config | None = None):
        self.q_min, self.q_max = np.asarray(q_min, float), np.asarray(q_max, float)
        self.wheels = wheel_array
        self.cfg = config or Config()

    # ------------------------------------------------------------------ 约束的各块
    def wheel_bounds(self, wheel_speed):
        """每只轮此刻允许的电机力矩区间（力矩盒与动量屏障取交），以及屏障要求超出力矩盒的量。"""
        cfg, w = self.cfg, self.wheels
        lo, hi = w.torque_limits(wheel_speed)
        h = w.momentum(wheel_speed)
        cap = cfg.momentum_fraction * w.h_max
        bar_hi, bar_lo = cfg.alpha_momentum * (cap - h), -cfg.alpha_momentum * (cap + h)
        short = max(0.0, float(np.max(lo - bar_hi)), float(np.max(bar_lo - hi)))   # 屏障要的制动力矩比盒里有的还大
        upper = np.clip(bar_hi, lo, hi)
        lower = np.clip(bar_lo, lo, hi)
        return lower, upper, lo, hi, short

    def joint_bounds(self, q, qd):
        k1, k2 = self.cfg.joint_gains
        m = self.cfg.joint_margin
        upper = k1 * k2 * (self.q_max - m - q) - (k1 + k2) * qd
        lower = -k1 * k2 * (q - self.q_min - m) - (k1 + k2) * qd
        return lower, upper

    def _rows(self, inp: Inputs):
        """变量 x = [q̈(12), s_att⁺(3), s_att⁻(3), s_joint, s_contact]，s_att = s_att⁺ − s_att⁻。
        返回 (G, h, 各块的行号, 飞轮区间)。最后 8 行是各松弛量非负。"""
        lower, upper, lo, hi, short = self.wheel_bounds(inp.wheel_speed)
        normals, face_lo, face_hi = self.wheels.rate_polytope(lower, upper)
        offset = normals @ (inp.bias + inp.attitude_torque)
        nh = normals @ inp.H
        k = len(normals)
        jl, ju = self.joint_bounds(inp.q, inp.qd)
        eye = np.eye(12)
        blocks = [
            # A τ = −(H q̈ + bias + T_att) + s_att 落在多面体里
            np.hstack([-nh, normals, -normals, np.zeros((k, 2))]), face_hi + offset,
            np.hstack([nh, -normals, normals, np.zeros((k, 2))]), -face_lo - offset,
            np.hstack([eye, np.zeros((12, 6)), -np.ones((12, 1)), np.zeros((12, 1))]), ju,
            np.hstack([-eye, np.zeros((12, 6)), -np.ones((12, 1)), np.zeros((12, 1))]), -jl,
        ]
        index = {"wheels": np.arange(0, 2 * k), "joint_domain": np.arange(2 * k, 2 * k + 24)}
        rows = 2 * k + 24
        if inp.contact_G is not None:
            g = np.asarray(inp.contact_G, float)
            blocks += [np.hstack([g, np.zeros((len(g), 7)), -np.ones((len(g), 1))]),
                       np.asarray(inp.contact_h, float)]
            index["contact_speed"] = np.arange(rows, rows + len(g))
            rows += len(g)
        blocks += [np.hstack([np.zeros((8, 12)), -np.eye(8)]), np.zeros(8)]         # 松弛量非负
        return np.vstack(blocks[0::2]), np.concatenate(blocks[1::2]), index, (lower, upper, lo, hi, short)

    # ------------------------------------------------------------------ 求解
    def solve(self, inp: Inputs) -> Solution:
        """先按硬约束解（跟踪误差最小）。硬约束不相容时，用线性规划求各块最小的松弛量，
        把约束放松这么多之后再解一次：先保约束违反最小，再谈跟踪。"""
        cfg, w = self.cfg, self.wheels
        G, h, index, (lower, upper, lo, hi, short) = self._rows(inp)
        hard_g, hard_h = G[:-8, :12], h[:-8].copy()
        norm = np.maximum(np.max(np.abs(hard_g), axis=1), 1e-12)                     # 各行换成量级相近的
        weight = np.full(12, cfg.weight_track)
        relaxed = np.zeros(8)
        found = solve_qp(weight, -weight * inp.qdd_des, hard_g / norm[:, None], hard_h / norm)
        if found is None:
            relaxed = self._least_slack(G, h)
            hard_h = hard_h - G[:-8, 12:] @ relaxed + 1e-9 * (1.0 + np.abs(hard_h))
            found = solve_qp(weight, -weight * inp.qdd_des, hard_g / norm[:, None], hard_h / norm)
            if found is None:
                raise RuntimeError("放松到线性规划给的松弛量之后仍不相容")
        qdd, z = found
        s_att = relaxed[:3] - relaxed[3:6]
        rate = -(inp.H @ qdd + inp.bias + inp.attitude_torque) + s_att              # 要飞轮给出的 A τ
        tau, _ = w.allocate(-rate, lower, upper)
        residual = w.A @ tau + inp.H @ qdd + inp.bias + inp.attitude_torque
        slack = {"wheel_momentum": short, "joint_domain": float(relaxed[6]), "contact_speed": float(relaxed[7]),
                 "coupling": float(np.max(np.abs(residual)))}
        active = set()
        edge = 1e-9 * w.tau_max + 1e-12
        for bound, box in ((upper, hi), (lower, lo)):
            at = np.abs(tau - bound) < edge
            if np.any(at & (np.abs(bound - box) < edge)):
                active.add("wheel_torque")
            if np.any(at & (np.abs(bound - box) >= edge)):
                active.add("wheel_momentum")
        gap = (hard_h - hard_g @ qdd) / norm
        for name in ("joint_domain", "contact_speed"):
            if name in index and np.any((gap[index[name]] < 1e-9) & (z[index[name]] > 1e-9)):
                active.add(name)
        return Solution(qdd, tau, slack, active, max(slack.values()) < cfg.tolerance)

    def _least_slack(self, G, h) -> np.ndarray:
        """各块松弛量（按量级归一后）之和最小。返回 [s_att⁺(3), s_att⁻(3), s_joint, s_contact]。"""
        cost = np.r_[np.zeros(12), np.full(6, 1.0 / self.wheels.tau_max), 1.0, 1.0]
        bounds = [(None, None)] * 12 + [(0.0, None)] * 8
        res = linprog(cost, A_ub=G[:-8], b_ub=h[:-8], bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError("可行性线性规划失败：%s" % res.message)
        return res.x[12:]

    def feasibility(self, inp: Inputs) -> Report:
        """四组约束此刻能不能同时满足（不看要跟踪什么）。线性规划：各块的松弛量之和最小。"""
        G, h, _, (_, _, _, _, short) = self._rows(inp)
        relaxed = self._least_slack(G, h)
        slack = {"wheel_momentum": short, "joint_domain": float(relaxed[6]), "contact_speed": float(relaxed[7]),
                 "coupling": float(np.max(np.abs(relaxed[:3] - relaxed[3:6])))}
        return Report(slack, max(slack.values()) < self.cfg.tolerance)
