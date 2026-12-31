"""Path-Consistent Composite HOCBF-QP (`SafeTruss-CBF`) & 4-Phase Multi-Station Mega-Truss Assembly Expert.

Implements:
  1. `SafeTrussCBF`:
     - Stand-off keep-out & plume-free RCS thruster barrier (`filter_standoff_rcs`) during multi-station perimeter relocation;
     - Time-varying growing-graph exact `mj_geomDistance` obstacle + 8 ms brake-drift HOCBF (`filter_joint_velocities`);
     - Path-consistent RW400 angular momentum ellipsoid time-scaling (`alpha in [alpha_min, 1]`) & battery-drop compensation.
  2. `NaiveHardClipCBF`: Axis-wise independent hard-clipping CBF baseline (demonstrating geometric path distortion
     & bore jamming inside 1.2 mm clearance hexagonal sockets when non-path-consistent clipping activates — Theorem 2).
  3. `MegaTrussBimanualExpert` (`BimanualTrussExpert`): 4-Phase Multi-Station Orbital Construction Expert:
     - Phase 1 (`RELOCATE_STATION`): 6-DOF stand-off cruise / `+0.78 m` perimeter relocation (`Station 0 -> Station 1`);
     - Phase 2 (`BERTH_APPROACH_A`): Plume-free (`RCS = 0`) Left-Arm frontier grapple berthing & zero-DC-bias active ULSS modal damping;
     - Phase 3 (`RETURN_READY -> ... -> COMPLIANT_INSERT`): Right-Arm `4x6` orthogonal pallet extraction & 2-stage microgravity bore admittance;
     - Phase 4 (`UNBERTH_ADVANCE`): Autonomous unberthing & advance to next frontier station.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mujoco
import numpy as np

from orbital_truss_env.features import (
    ACT_ARM_A_SLICE,
    ACT_AXIAL_B,
    ACT_LEAD,
    ACT_RCS_SLICE,
    ACT_SUBGOAL_B_SLICE,
    ACT_TILT_SLICE,
    ACT_WPGATE,
    socket_local_basis,
)


@dataclass
class SafeTrussCBFConfig:
    rw_h_limit_nms: float = 0.0390         # 39.0 mN*m*s safety barrier (< 40.0 mN*m*s RW400 limit)
    gamma_momentum: float = 4.2            # Exponential CBF decay rate for RW momentum ellipsoid
    alpha_min: float = 0.55                # Minimum positive path time-scaling factor
    standoff_clear_x_m: float = 0.165      # Mandatory -X stand-off clearance during lateral perimeter relocation
    obs_safe_radius_m: float = 0.030       # Physical strut/module + jaw clearance radius
    brake_delay_s: float = 0.008           # 8 ms electromagnetic brake engagement latency
    brake_decel_mps2: float = 14.0         # 27 Nm servo brake TCP deceleration
    gamma_obs: float = 6.5                 # Obstacle HOCBF gain
    kp_joint: tuple[float, ...] = (155.0, 155.0, 140.0, 52.0, 48.0, 38.0)
    kd_joint: tuple[float, ...] = (23.0, 23.0, 20.0, 7.6, 6.8, 5.4)
    max_dq_rad_s: float = 1.05             # Nominal joint rate cap


class SafeTrussCBF:
    """Path-consistent composite Control Barrier Function filter over growing mega-truss G_k."""

    def __init__(self, cfg: SafeTrussCBFConfig | None = None):
        self.cfg = cfg or SafeTrussCBFConfig()
        self.last_alpha: float = 1.0
        self.last_min_h_obs_m: float = 1.0
        self.active_interventions: int = 0

    def filter_standoff_rcs(
        self,
        env: Any,
        obs: dict[str, Any],
        f_rcs_des: np.ndarray,
    ) -> np.ndarray:
        """Filter 3-D body-frame RCS thrust command with Plume-Free Gate & Stand-Off Keep-Out HOCBF."""
        # Plume-free fine-assembly rule: zero thruster firing whenever berthed or holding an assembly unit!
        if env.stabilized_node_A is not None or env.held_strut_B is not None:
            return np.zeros(3, dtype=float)

        f_max = float(getattr(env.cfg, "rcs_max_force_n", 3.60))
        f_safe = np.clip(np.asarray(f_rcs_des, dtype=float), -f_max, f_max)

        e_st = np.asarray(obs.get("station_standoff_err_body", np.zeros(3)), dtype=float)
        v_b = np.asarray(obs.get("base_vel_body", np.zeros(3)), dtype=float)

        # If already within tight station berthing capture box and virtual dead-stop, shut off RCS thrusters cleanly
        if float(np.linalg.norm(e_st)) <= 0.0045 and float(np.linalg.norm(v_b)) <= 0.0018:
            return np.zeros(3, dtype=float)

        # Stand-Off Keep-Out Barrier during lateral perimeter translation between stations (`|e_y| > 0.050 m`):
        # `e_st[0] = x_station - x_bus`, so `h_stand = e_st[0] - standoff_clear_x_m >= 0` keeps `x_bus <= -standoff_clear_x_m`!
        if abs(float(e_st[1])) > 0.050:
            h_stand = float(e_st[0]) - self.cfg.standoff_clear_x_m
            # dh_stand/dt = -v_b[0]; second-order velocity barrier: v_b[0] <= 1.6 * h_stand
            v_x_max = 1.6 * h_stand
            if float(v_b[0]) > v_x_max:
                f_safe[0] = min(float(f_safe[0]), -28.0 * (float(v_b[0]) - v_x_max))
                f_safe[0] = max(float(f_safe[0]), -f_max)
                self.active_interventions += 1

        return np.clip(f_safe, -f_max, f_max)

    def filter_joint_velocities(
        self,
        env: Any,
        dq_A_des: np.ndarray,
        dq_B_des: np.ndarray,
        active_mouth_body: np.ndarray | None = None,
        derate_factor: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Filter desired bimanual joint velocities `(dq_A_des, dq_B_des)` into safe
        velocities preserving insertion path geometry while enforcing growing-truss
        obstacle + brake-drift clearance and RW400 momentum bounds.
        """
        c = self.cfg
        v_cap_vec = np.array([c.max_dq_rad_s, c.max_dq_rad_s, c.max_dq_rad_s, 1.30, 1.30, 1.65], dtype=float) * (
            0.72 if derate_factor < 0.95 else 1.0
        )
        dq_A = np.clip(np.asarray(dq_A_des, dtype=float), -v_cap_vec, v_cap_vec)
        dq_B = np.clip(np.asarray(dq_B_des, dtype=float), -v_cap_vec, v_cap_vec)

        # 1. Growing-Graph Exact Capsule-to-Capsule Signed-Distance & Brake-Drift Barrier over locked units E_k
        m = env.model
        d = env.data
        fromto = np.zeros(6, dtype=float)
        jacp_w = np.zeros((3, m.nv), dtype=float)
        min_h = 0.25

        arm_B_cols = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "arm_B_wrist_col"),
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "arm_B_forearm_col"),
        ]
        arm_A_cols = (
            [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "arm_A_wrist_col"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "arm_A_forearm_col"),
            ]
            if env.stabilized_node_A is None
            else []
        )

        for s_locked in env.locked_struts:
            gt = env.strut_info[s_locked]["tube_geom"]
            for ga in arm_B_cols:
                if ga < 0:
                    continue
                dist_surf = float(mujoco.mj_geomDistance(m, d, ga, gt, 0.20, fromto))
                if dist_surf >= 0.18:
                    continue
                p_arm_w = fromto[0:3].copy()
                p_tub_w = fromto[3:6].copy()
                diff_w = p_arm_w - p_tub_w
                dn = float(np.linalg.norm(diff_w))
                n_w = ((diff_w / dn) if dist_surf >= 0.0 else (-diff_w / dn)) if dn > 1e-6 else np.array([0.0, 0.0, 1.0])
                mujoco.mj_jac(m, d, jacp_w, None, p_arm_w, int(m.geom_bodyid[ga]))
                Jp_w = jacp_w[:, env.arm_B_dof_idx]
                v_w = Jp_w @ dq_B
                speed = float(np.linalg.norm(v_w))
                delta_brake = speed * c.brake_delay_s + (speed ** 2) / (2.0 * c.brake_decel_mps2)
                h_val = dist_surf - 0.009 - 2.0 * delta_brake
                min_h = min(min_h, h_val)
                if h_val < 0.016:
                    a_row = n_w @ Jp_w
                    lhs = float(a_row @ dq_B)
                    rhs = -c.gamma_obs * h_val
                    if lhs < rhs:
                        denom = float(np.dot(a_row, a_row)) + 1e-6
                        dq_B = dq_B + ((rhs - lhs) / denom) * a_row
                        if active_mouth_body is None:
                            R_bus = d.xmat[env.bus_body_id].reshape(3, 3)
                            ez_w = R_bus[:, 2]
                            t_up = ez_w - float(np.dot(ez_w, n_w)) * n_w
                            t_up /= max(float(np.linalg.norm(t_up)), 1e-6)
                            dq_B = dq_B + 0.08 * (t_up @ Jp_w)
                        self.active_interventions += 1

            for ga in arm_A_cols:
                if ga < 0:
                    continue
                dist_surf = float(mujoco.mj_geomDistance(m, d, ga, gt, 0.16, fromto))
                if dist_surf >= 0.14:
                    continue
                p_arm_w = fromto[0:3].copy()
                p_tub_w = fromto[3:6].copy()
                diff_w = p_arm_w - p_tub_w
                dn = float(np.linalg.norm(diff_w))
                n_w = ((diff_w / dn) if dist_surf >= 0.0 else (-diff_w / dn)) if dn > 1e-6 else np.array([0.0, 0.0, 1.0])
                mujoco.mj_jac(m, d, jacp_w, None, p_arm_w, int(m.geom_bodyid[ga]))
                Jp_w = jacp_w[:, env.arm_A_dof_idx]
                v_w = Jp_w @ dq_A
                speed = float(np.linalg.norm(v_w))
                delta_brake = speed * c.brake_delay_s + (speed ** 2) / (2.0 * c.brake_decel_mps2)
                h_val_A = dist_surf - 0.006 - 2.0 * delta_brake
                min_h = min(min_h, h_val_A)
                if h_val_A < 0.014:
                    a_row = n_w @ Jp_w
                    lhs = float(a_row @ dq_A)
                    rhs = -c.gamma_obs * h_val_A
                    if lhs < rhs:
                        denom = float(np.dot(a_row, a_row)) + 1e-6
                        dq_A = dq_A + ((rhs - lhs) / denom) * a_row
                        self.active_interventions += 1

        if env.locked_struts and hasattr(env, "min_brake_margin_mm"):
            env.min_brake_margin_mm = min(float(env.min_brake_margin_mm), max(0.0, min_h * 1e3))

        # 2. Path-Consistent RW400 Angular Momentum Ellipsoid Time-Scaling `alpha`
        h_rw_inf = float(np.max(np.abs(env.rw_momentum_nms)))
        weights = np.array([0.028, 0.032, 0.022, 0.008, 0.006, 0.004], dtype=float)
        est_dh_rate = float(np.dot(weights, np.abs(dq_A)) + np.dot(weights, np.abs(dq_B)))
        h_margin = max(0.0, c.rw_h_limit_nms - h_rw_inf)
        if h_rw_inf > 0.022 and est_dh_rate > 1e-6:
            alpha_raw = (c.gamma_momentum * h_margin) / est_dh_rate
            alpha = float(np.clip(alpha_raw, c.alpha_min, 1.0))
            if alpha < 0.995:
                self.active_interventions += 1
        else:
            alpha = 1.0

        dq_A_safe = alpha * dq_A
        dq_B_safe = alpha * dq_B
        self.last_alpha = alpha
        self.last_min_h_obs_m = min_h
        return dq_A_safe, dq_B_safe, {"alpha": alpha, "min_h_obs_mm": min_h * 1e3}

    def velocity_to_torque(
        self,
        env: Any,
        q_A_ref: np.ndarray,
        dq_A_safe: np.ndarray,
        q_B_ref: np.ndarray,
        dq_B_safe: np.ndarray,
        derate_factor: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert filtered reference step & velocity into joint torques with Coriolis/bias compensation."""
        kp = np.asarray(self.cfg.kp_joint, dtype=float) * derate_factor
        kd = np.asarray(self.cfg.kd_joint, dtype=float) * math.sqrt(derate_factor)

        q_A = env.data.qpos[env.arm_A_qpos_idx]
        dq_A = env.data.qvel[env.arm_A_dof_idx]
        q_B = env.data.qpos[env.arm_B_qpos_idx]
        dq_B = env.data.qvel[env.arm_B_dof_idx]

        bias_A = env.data.qfrc_bias[env.arm_A_dof_idx]
        bias_B = env.data.qfrc_bias[env.arm_B_dof_idx]

        if getattr(env, "stabilized_node_A", None) is not None:
            # Stiff 6-DOF berthing anchor + high-passivity modal vibration damping on berthed Left Arm A
            tau_A = (1.85 * kp) * (q_A_ref - q_A) + (2.15 * kd) * (dq_A_safe - dq_A) + bias_A
        else:
            tau_A = kp * (q_A_ref - q_A) + kd * (dq_A_safe - dq_A) + bias_A
        tau_B = kp * (q_B_ref - q_B) + kd * (dq_B_safe - dq_B) + bias_B
        return tau_A, tau_B


class NaiveHardClipCBF(SafeTrussCBF):
    """Ablation baseline: Axis-wise independent hard-clipping CBF WITHOUT path consistency (Theorem 2)."""

    def filter_joint_velocities(
        self,
        env: Any,
        dq_A_des: np.ndarray,
        dq_B_des: np.ndarray,
        active_mouth_body: np.ndarray | None = None,
        derate_factor: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        c = self.cfg
        dq_A = np.clip(np.asarray(dq_A_des, dtype=float), -c.max_dq_rad_s, c.max_dq_rad_s)
        dq_B = np.clip(np.asarray(dq_B_des, dtype=float), -c.max_dq_rad_s, c.max_dq_rad_s)

        h_rw_inf = float(np.max(np.abs(env.rw_momentum_nms)))
        if h_rw_inf > 0.015:
            prox_cap = max(0.05, 0.30 * (1.0 - h_rw_inf / c.rw_h_limit_nms))
            dq_B[0:3] = np.clip(dq_B[0:3], -prox_cap, prox_cap)
            dq_A[0:3] = np.clip(dq_A[0:3], -prox_cap, prox_cap)
            self.active_interventions += 1

        R_bus = env.data.xmat[env.bus_body_id].reshape(3, 3)
        p_bus = env.data.xpos[env.bus_body_id]
        tcp_B_body = R_bus.T @ (env.data.site_xpos[env.tcp_B_site] - p_bus)
        min_h = 0.25
        for s_locked in env.locked_struts:
            s_body = R_bus.T @ (env.data.xpos[env.strut_info[s_locked]["body_id"]] - p_bus)
            dist = float(np.linalg.norm(tcp_B_body - s_body)) - c.obs_safe_radius_m
            min_h = min(min_h, dist)
            if dist < 0.042:
                dq_B[0] = 0.0
                dq_B[2] *= 0.22
                self.active_interventions += 1

        return dq_A, dq_B, {"alpha": 1.0, "min_h_obs_mm": min_h * 1e3}


class MegaTrussBimanualExpert:
    """4-Phase Multi-Station Relocation, Frontier Berthing Modal Damping & Sub-1.2mm Insertion Expert."""

    Q_FLIGHT_A = np.array([-0.504317, -2.397289, -0.714631, 0.488997, -1.005521, -1.424171], dtype=float)
    Q_READY_B = np.array([-0.350000, -2.150000, -0.820000, 0.350000, 0.450000, 0.000000], dtype=float)
    Q_MID_B = np.array([-0.42, -1.95, -1.05, 0.25, 1.15, 1.35], dtype=float)

    def __init__(self, env: Any, safety_filter: SafeTrussCBF | None = None):
        self.env = env
        self.cbf = safety_filter or SafeTrussCBF()
        self.reset()

    def reset(self) -> None:
        self.active_sid: int | None = None
        self.active_station: int = -1
        self.phase: str = "INIT"
        self.phase_steps: int = 0
        self.retry_count: int = 0
        self.grip_A_cmd: float = 0.022
        self.grip_B_cmd: float = 0.024
        self.q_A_ref = self.env.data.qpos[self.env.arm_A_qpos_idx].copy()
        self.q_B_ref = self.env.data.qpos[self.env.arm_B_qpos_idx].copy()
        self.q_hover_target: np.ndarray | None = None
        self.q_A_berth_lock: np.ndarray | None = None
        self.berth_eq_pos_body: np.ndarray | None = None
        self.spiral_phase: float = 0.0
        self.backoff_bias_body = np.zeros(3, dtype=float)
        self.last_imp_defl_sock = np.zeros(3, dtype=float)

    def _damped_pinv(self, J: np.ndarray, lam: float = 0.045) -> np.ndarray:
        m = J.shape[0]
        return J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(m))

    def _projected_ik_dq(
        self,
        J: np.ndarray,
        task_vel: np.ndarray,
        q: np.ndarray,
        jnt_ids: list[int],
        q_pref: np.ndarray,
        lam: float = 0.025,
        null_gain: float = 0.40,
    ) -> np.ndarray:
        low = self.env.model.jnt_range[jnt_ids, 0] + 0.030
        high = self.env.model.jnt_range[jnt_ids, 1] - 0.030
        Jinv_dls = self._damped_pinv(J, lam=lam)
        Jinv_exact = self._damped_pinv(J, lam=1e-4)
        null_proj = np.eye(len(q)) - Jinv_exact @ J
        dq = Jinv_dls @ task_vel + null_proj @ (null_gain * (q_pref - q))

        active = np.ones(len(q), dtype=bool)
        for j in range(len(q)):
            if (q[j] <= low[j] and dq[j] < 0.0) or (q[j] >= high[j] and dq[j] > 0.0):
                active[j] = False
        if not np.all(active) and np.any(active):
            Ja = J[:, active]
            Jinv_a = self._damped_pinv(Ja, lam=lam + 0.008)
            Jinv_a_ex = self._damped_pinv(Ja, lam=1e-4)
            null_a = np.eye(int(np.sum(active))) - Jinv_a_ex @ Ja
            dq_proj = np.zeros_like(dq)
            dq_proj[active] = Jinv_a @ task_vel + null_a @ (0.25 * (q_pref[active] - q[active]))
            dq = dq_proj
        return dq

    @staticmethod
    def _s2_geodesic_omega(a_cur: np.ndarray, a_des: np.ndarray, gain: float, max_w: float = 0.90) -> np.ndarray:
        a1 = a_cur / max(np.linalg.norm(a_cur), 1e-9)
        a2 = a_des / max(np.linalg.norm(a_des), 1e-9)
        c = float(np.clip(np.dot(a1, a2), -1.0, 1.0))
        theta = math.acos(c)
        cr = np.cross(a1, a2)
        cr_norm = float(np.linalg.norm(cr))
        if cr_norm < 1e-5:
            if c >= 0.0:
                return np.zeros(3, dtype=float)
            ref = np.array([0.0, 0.0, 1.0]) if abs(a2[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            axis = np.cross(a2, ref)
            axis /= np.linalg.norm(axis)
        else:
            axis = cr / cr_norm
        w = gain * theta * axis
        wn = float(np.linalg.norm(w))
        if wn > max_w:
            w *= max_w / wn
        return w

    def _solve_pre_mouth_ik(self, sid: int, p_mouth_obs: np.ndarray, a_in_obs: np.ndarray, seed_jitter: float = 0.0) -> np.ndarray:
        """Compute non-singular elbow-up joint waypoint for pre-mouth hover (+18 mm outside socket)
        using an isolated kinematic scratch MjData and exact `mj_geomDistance` clearance verification.
        """
        m = self.env.model
        d_ik = mujoco.MjData(m)
        d_ik.qpos[:] = self.env.data.qpos[:]
        R_grip_w = self.env.data.xmat[self.env.grip_B_body].reshape(3, 3)
        p_grip_w = self.env.data.xpos[self.env.grip_B_body]
        info = self.env.strut_info[sid]
        p_tip_local_grip = R_grip_w.T @ (self.env.data.site_xpos[info["pin_tip_site"]] - p_grip_w)
        a_pin_local_grip = R_grip_w.T @ self.env.data.xmat[info["body_id"]].reshape(3, 3)[:, 2]

        p_goal_body = p_mouth_obs - 0.018 * a_in_obs
        p_seat_body = p_mouth_obs + 0.014 * a_in_obs
        j_low_raw = m.jnt_range[self.env.arm_B_jnts, 0]
        j_high_raw = m.jnt_range[self.env.arm_B_jnts, 1]
        low = j_low_raw + 0.065
        high = j_high_raw - 0.065

        locked_tube_geoms = [self.env.strut_info[sl]["tube_geom"] for sl in self.env.locked_struts]
        arm_B_cols = [
            g_id
            for g_name in ("arm_B_wrist_col", "arm_B_forearm_col")
            for g_id in [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g_name)]
            if g_id >= 0
        ]

        best_q = d_ik.qpos[self.env.arm_B_qpos_idx].copy()
        best_cost = 1e9
        structured_seeds = [
            np.array([-0.35, -2.05, -0.95, 0.35, 0.45, 0.0]),
            np.array([-0.55, -2.20, -1.10, 0.45, -0.35, 0.8]),
            np.array([-0.20, -1.85, -0.85, 0.25, 0.65, -0.8]),
            np.array([-0.40, -1.95, -1.05, 0.55, -0.85, 1.2]),
            np.array([-0.25, -1.95, -1.05, -0.35, 0.85, -1.2]),
            np.array([-0.45, -1.80, -1.10, -0.85, -0.65, 1.6]),
            np.array([-0.30, -1.80, -1.10, 0.85, 0.65, -1.6]),
            np.array([-0.52, -2.35, -0.45, -1.55, 0.02, -1.10]),
            np.array([-0.48, -2.35, -0.55, -1.45, -0.10, -0.95]),
            np.array([-0.35, -2.25, -0.65, 1.35, 0.15, 1.10]),
            np.array([-0.60, -1.85, -1.00, 0.15, -0.85, -1.8]),
            np.array([-0.25, -2.10, -0.85, -0.60, -0.45, 1.8]),
            np.array([-0.42, -2.18, -0.88, -1.15, 0.60, 0.2]),
            np.array([-0.32, -2.18, -0.88, 1.15, -0.60, -0.2]),
            d_ik.qpos[self.env.arm_B_qpos_idx].copy(),
        ]
        jacp = np.zeros((3, m.nv), dtype=float)
        jacr = np.zeros((3, m.nv), dtype=float)
        fromto = np.zeros(6, dtype=float)

        def _ik_to_target(q_start: np.ndarray, p_tgt: np.ndarray, max_iters: int) -> tuple[np.ndarray, float, float, np.ndarray]:
            q_loc = np.clip(q_start.copy(), low, high)
            err_p_n = 1.0
            w_err_n = 1.0
            p_g_out = np.zeros(3, dtype=float)
            for _ in range(max_iters):
                d_ik.qpos[self.env.arm_B_qpos_idx] = q_loc
                mujoco.mj_kinematics(m, d_ik)
                R_bus = d_ik.xmat[self.env.bus_body_id].reshape(3, 3)
                p_bus = d_ik.xpos[self.env.bus_body_id]
                R_g = R_bus.T @ d_ik.xmat[self.env.grip_B_body].reshape(3, 3)
                p_g_out = R_bus.T @ (d_ik.xpos[self.env.grip_B_body] - p_bus)

                p_tip = p_g_out + R_g @ p_tip_local_grip
                a_pin = R_g @ a_pin_local_grip
                err_p = p_tgt - p_tip
                w_err = self._s2_geodesic_omega(a_pin, a_in_obs, gain=1.0, max_w=4.0)
                err_p_n = float(np.linalg.norm(err_p))
                w_err_n = float(np.linalg.norm(w_err))
                if err_p_n < 3.0e-4 and w_err_n < 3.0e-3:
                    break

                mujoco.mj_comPos(m, d_ik)
                mujoco.mj_jacBody(m, d_ik, jacp, jacr, self.env.grip_B_body)
                Jp_g = R_bus.T @ jacp[:, self.env.arm_B_dof_idx]
                Jr_g = R_bus.T @ jacr[:, self.env.arm_B_dof_idx]
                r_lev = p_tip - p_g_out
                r_sk = np.array([[0, -r_lev[2], r_lev[1]], [r_lev[2], 0, -r_lev[0]], [-r_lev[1], r_lev[0], 0]])
                Jp_tip = Jp_g - r_sk @ Jr_g

                ref_u = np.array([0.0, 0.0, 1.0]) if abs(a_pin[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
                u1 = np.cross(a_pin, ref_u)
                u1 /= np.linalg.norm(u1)
                u2 = np.cross(a_pin, u1)
                U_p = np.vstack([u1, u2])
                J5 = np.vstack([Jp_tip, 0.22 * (U_p @ Jr_g)])
                e5 = np.concatenate([err_p, 0.22 * (U_p @ w_err)])
                dq = self._damped_pinv(J5, lam=0.015) @ (0.65 * e5)
                q_loc = np.clip(q_loc + dq, low, high)
            return q_loc, err_p_n, w_err_n, p_g_out

        def _min_surf_clear(q_chk: np.ndarray) -> float:
            if not locked_tube_geoms:
                return 0.20
            d_ik.qpos[self.env.arm_B_qpos_idx] = q_chk
            mujoco.mj_kinematics(m, d_ik)
            mc = 0.25
            for ga in arm_B_cols:
                for gt in locked_tube_geoms:
                    mc = min(mc, float(mujoco.mj_geomDistance(m, d_ik, ga, gt, 0.25, fromto)))
            return mc

        for q_init in structured_seeds:
            q_s = q_init.copy()
            if seed_jitter > 0.0:
                q_s = q_s + self.env.rng.normal(0.0, seed_jitter, size=6)
            q_hov, err_h, w_h, p_g = _ik_to_target(q_s, p_goal_body, max_iters=115)
            if err_h > 2.5e-3 or w_h > 2.5e-2:
                continue
            q_seat, err_s, w_s, _ = _ik_to_target(q_hov, p_seat_body, max_iters=45)
            q_mid_stroke = 0.5 * (q_hov + q_seat)
            c_min = min(_min_surf_clear(q_hov), _min_surf_clear(q_mid_stroke), _min_surf_clear(q_seat))

            lim_pen = sum(
                max(0.0, 0.11 - float(min(q_hov[j] - j_low_raw[j], j_high_raw[j] - q_hov[j])))
                + max(0.0, 0.09 - float(min(q_seat[j] - j_low_raw[j], j_high_raw[j] - q_seat[j])))
                for j in range(6)
            )
            clear_pen = 22.0 * max(0.0, 0.024 - c_min)
            ext_bonus = -0.014 * (float(p_g[2]) + 0.50 * float(p_g[1]))
            prox_reg = 0.048 * float(np.linalg.norm(q_hov[:3] - structured_seeds[0][:3]))
            cost = 4.0 * (err_h + err_s) + 0.25 * (w_h + w_s) + clear_pen + 0.12 * lim_pen + ext_bonus + prox_reg
            if cost < best_cost:
                best_cost = cost
                best_q = q_hov.copy()
        return best_q

    def _compute_standoff_relocation_rcs(self, obs: dict[str, Any]) -> np.ndarray:
        """Compute deadbeat zero-overshoot square-root braking stand-off relocation RCS thrust in body frame."""
        e_st = np.asarray(obs.get("station_standoff_err_body", np.zeros(3)), dtype=float)
        v_b = np.asarray(obs.get("base_vel_body", np.zeros(3)), dtype=float)
        # Hysteresis-free smooth stand-off schedule: stay at x_bus = -0.22 m while |e_y| > 0.08 m, ramping smoothly to 0 as |e_y| -> 0.02 m
        lat_blend = float(np.clip((abs(float(e_st[1])) - 0.020) / 0.060, 0.0, 1.0))
        e_nav = np.array([e_st[0] - 0.22 * lat_blend, e_st[1], e_st[2]], dtype=float)
        v_des_b = np.zeros(3, dtype=float)
        a_plan = 0.030  # Well inside 3.6 N / 71 kg = 0.0507 m/s^2 thruster braking authority -> zero overshoot!
        for ax in range(3):
            ea = abs(float(e_nav[ax]))
            v_mag = min(0.185, math.sqrt(2.0 * a_plan * ea), 1.05 * ea)
            v_des_b[ax] = math.copysign(v_mag, float(e_nav[ax]))
        f_raw = 68.0 * (v_des_b - v_b)
        return self.cbf.filter_standoff_rcs(self.env, obs, f_raw)

    def _compute_arm_A_berth_and_damp(self, obs: dict[str, Any], target_station: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute Left-Arm A berthing capture trajectory & zero-DC-bias active ULSS modal vibration damping."""
        env = self.env
        Jp_A, _ = env.compute_arm_jacobian_body("A")
        q_A = obs["q_A"]

        if env.stabilized_node_A == target_station:
            self.grip_A_cmd = 0.005
            if self.q_A_berth_lock is None:
                self.q_A_berth_lock = q_A.copy()
            # Full 6-DOF berthed joint anchor + active modal vibration velocity dissipation
            dq_A = np.clip(3.4 * (self.q_A_berth_lock - q_A) - 0.35 * obs["dq_A"], -0.55, 0.55)
            v_damp = Jp_A @ dq_A
            return v_damp, dq_A

        self.q_A_berth_lock = None
        self.berth_eq_pos_body = None
        node_pos = obs["nodes_body"][target_station]
        tcp_A = obs["tcp_A_body"]
        err = node_pos - tcp_A
        dist = float(np.linalg.norm(err))
        xy_dist = float(math.hypot(err[0], err[1]))
        if xy_dist > 0.065 and tcp_A[2] < node_pos[2] + 0.045:
            wp = node_pos + np.array([-0.015, -0.025, 0.065])
            v_des = 2.8 * (wp - tcp_A)
        else:
            v_des = 3.2 * err
        v_norm = float(np.linalg.norm(v_des))
        if v_norm > 0.11:
            v_des *= 0.11 / v_norm

        dq_A = self._projected_ik_dq(Jp_A, v_des, q_A, env.arm_A_jnts, self.Q_FLIGHT_A, lam=0.048, null_gain=0.35)
        if dist <= 0.030:
            self.grip_A_cmd = 0.005
            if env.engage_stabilizer_A(target_station):
                self.q_A_berth_lock = obs["q_A"].copy()
                self.berth_eq_pos_body = node_pos.copy()
        else:
            self.grip_A_cmd = 0.022
        return v_des, dq_A

    def _compute_held_pin_jacobian_body(self, sid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        env = self.env
        R_bus = env.data.xmat[env.bus_body_id].reshape(3, 3)
        p_bus = env.data.xpos[env.bus_body_id]

        jacp = np.zeros((3, env.model.nv), dtype=float)
        jacr = np.zeros((3, env.model.nv), dtype=float)
        mujoco.mj_jacBody(env.model, env.data, jacp, jacr, env.grip_B_body)
        Jp_grip = R_bus.T @ jacp[:, env.arm_B_dof_idx]
        Jr_grip = R_bus.T @ jacr[:, env.arm_B_dof_idx]

        p_grip_body = R_bus.T @ (env.data.xpos[env.grip_B_body] - p_bus)
        info = env.strut_info[sid]
        p_tip_body = R_bus.T @ (env.data.site_xpos[info["pin_tip_site"]] - p_bus)
        a_pin_body = R_bus.T @ env.data.xmat[info["body_id"]].reshape(3, 3)[:, 2]

        r_lever = p_tip_body - p_grip_body
        r_skew = np.array([
            [0.0, -r_lever[2], r_lever[1]],
            [r_lever[2], 0.0, -r_lever[0]],
            [-r_lever[1], r_lever[0], 0.0],
        ])
        Jp_tip = Jp_grip - r_skew @ Jr_grip
        return Jp_tip, Jr_grip, Jp_grip, p_tip_body, a_pin_body

    def compute_action(self, obs: dict[str, Any], info_prev: dict[str, Any] | None = None) -> dict[str, Any]:
        """Compute one 500 Hz 4-Phase Multi-Station Expert step: returns torques, grippers, RCS force, & 13-D task action."""
        env = self.env
        dt = env.cfg.timestep
        derate = 0.68 if (env.cfg.battery_fault_step >= 0 and env.step_count >= env.cfg.battery_fault_step) else 1.0
        f_max = float(getattr(env.cfg, "rcs_max_force_n", 3.60))

        next_sid = obs["next_strut_id"]
        if next_sid is None:
            tau_A, tau_B = self.cbf.velocity_to_torque(env, obs["q_A"], np.zeros(6), obs["q_B"], np.zeros(6), derate)
            act_done = np.zeros(13, dtype=np.float32)
            act_done[ACT_LEAD] = 1.0
            return {
                "tau_A": tau_A,
                "tau_B": tau_B,
                "grip_A": self.grip_A_cmd,
                "grip_B": 0.022,
                "rcs_force_body": np.zeros(3, dtype=float),
                "dq_A_safe": np.zeros(6),
                "dq_B_safe": np.zeros(6),
                "task_action_13d": act_done,
                "task_action_10d": act_done[3:],
                "imp_defl_sock": np.zeros(3, dtype=np.float32),
                "phase": "DONE",
                "active_strut": -1,
                "alpha": 1.0,
            }

        target_st = int(obs.get("active_station", 0))
        if self.active_sid != next_sid:
            self.active_sid = next_sid
            self.active_station = target_st
            e_st0 = np.asarray(obs.get("station_standoff_err_body", np.zeros(3)), dtype=float)
            v_b0 = np.asarray(obs.get("base_vel_body", np.zeros(3)), dtype=float)
            if env.stabilized_node_A is not None and env.stabilized_node_A != target_st:
                # Phase 4a: Retract Right Arm B to flight stow posture WHILE still berthed to offload momentum before unberthing!
                self.phase = "UNBERTH_ADVANCE"
            elif env.stabilized_node_A == target_st:
                self.phase = "RETURN_READY"
            elif float(np.linalg.norm(e_st0)) > 0.010 or float(np.linalg.norm(v_b0)) > 0.004:
                self.phase = "RELOCATE_STATION"
            else:
                self.phase = "BERTH_APPROACH_A"
            self.phase_steps = 0
            self.retry_count = 0
            self.q_hover_target = None
            self.backoff_bias_body[:] = 0.0
            self.last_imp_defl_sock[:] = 0.0
            self.q_A_ref = obs["q_A"].copy()
            self.q_B_ref = obs["q_B"].copy()

        self.phase_steps += 1
        sid = self.active_sid

        # --- PHASE 4a: Pre-Unberth Arm Retraction (transfers retraction reaction torque into Mega-Truss before release!) ---
        if self.phase == "UNBERTH_ADVANCE":
            prev_st = env.stabilized_node_A if env.stabilized_node_A is not None else 0
            v_A_u, dq_A_des = self._compute_arm_A_berth_and_damp(obs, prev_st)
            self.grip_B_cmd = 0.025
            q_err_B = self.Q_READY_B - obs["q_B"]
            dq_B_des = np.clip(3.0 * q_err_B, -0.85, 0.85)
            dq_A_safe, dq_B_safe, cbf_info = self.cbf.filter_joint_velocities(env, dq_A_des, dq_B_des, None, derate)
            max_lead = np.array([0.085, 0.085, 0.085, 0.105, 0.105, 0.115])
            if self.q_A_berth_lock is not None:
                self.q_A_ref = self.q_A_berth_lock.copy()
            else:
                self.q_A_ref = np.clip(self.q_A_ref + dq_A_safe * dt, obs["q_A"] - max_lead, obs["q_A"] + max_lead)
            self.q_B_ref = np.clip(self.q_B_ref + dq_B_safe * dt, obs["q_B"] - max_lead, obs["q_B"] + max_lead)
            tau_A, tau_B = self.cbf.velocity_to_torque(env, self.q_A_ref, dq_A_safe, self.q_B_ref, dq_B_safe, derate)
            if (float(np.linalg.norm(q_err_B)) < 0.10 and float(np.linalg.norm(obs["dq_B"])) < 0.08) or self.phase_steps > 420:
                env.engage_stabilizer_A(None)
                self.q_A_berth_lock = None
                self.berth_eq_pos_body = None
                self.phase = "RELOCATE_STATION"
                self.phase_steps = 0
            task_act = np.concatenate([np.zeros(3), np.clip(v_A_u / 0.25, -1.0, 1.0), np.zeros(3), np.zeros(2), [1.0, 1.0]]).astype(np.float32)
            return {
                "tau_A": tau_A,
                "tau_B": tau_B,
                "grip_A": self.grip_A_cmd,
                "grip_B": self.grip_B_cmd,
                "rcs_force_body": np.zeros(3, dtype=float),
                "dq_A_safe": dq_A_safe,
                "dq_B_safe": dq_B_safe,
                "task_action_13d": task_act,
                "task_action_10d": task_act[3:],
                "imp_defl_sock": np.zeros(3, dtype=np.float32),
                "phase": self.phase,
                "active_strut": sid,
                "alpha": cbf_info["alpha"],
                "min_h_obs_mm": cbf_info["min_h_obs_mm"],
            }

        # --- PHASE 1: 6-DOF Stand-Off Free-Flying Approach / Multi-Station Perimeter Relocation ---
        if self.phase == "RELOCATE_STATION":
            if env.stabilized_node_A is not None:
                env.engage_stabilizer_A(None)
            self.grip_A_cmd = 0.022
            self.grip_B_cmd = 0.025
            f_rcs_safe = self._compute_standoff_relocation_rcs(obs)
            dq_A_des = np.clip(2.6 * (self.Q_FLIGHT_A - obs["q_A"]), -0.75, 0.75)
            dq_B_des = np.clip(2.6 * (self.Q_READY_B - obs["q_B"]), -0.75, 0.75)

            e_st = np.asarray(obs.get("station_standoff_err_body", np.zeros(3)), dtype=float)
            v_b = np.asarray(obs.get("base_vel_body", np.zeros(3)), dtype=float)
            if float(np.linalg.norm(e_st)) <= 0.012 and float(np.linalg.norm(v_b)) <= 0.005:
                self.phase = "BERTH_APPROACH_A"
                self.phase_steps = 0
                f_rcs_safe = np.zeros(3, dtype=float)

            dq_A_safe, dq_B_safe, cbf_info = self.cbf.filter_joint_velocities(env, dq_A_des, dq_B_des, None, derate)
            max_lead = np.array([0.085, 0.085, 0.085, 0.105, 0.105, 0.115])
            if env.stabilized_node_A == target_st and self.q_A_berth_lock is not None:
                self.q_A_ref = self.q_A_berth_lock.copy()
            else:
                self.q_A_ref = np.clip(self.q_A_ref + dq_A_safe * dt, obs["q_A"] - max_lead, obs["q_A"] + max_lead)
            self.q_B_ref = np.clip(self.q_B_ref + dq_B_safe * dt, obs["q_B"] - max_lead, obs["q_B"] + max_lead)
            tau_A, tau_B = self.cbf.velocity_to_torque(env, self.q_A_ref, dq_A_safe, self.q_B_ref, dq_B_safe, derate)
            task_act = np.concatenate([
                np.clip(f_rcs_safe / f_max, -1.0, 1.0),
                np.zeros(3),
                np.zeros(3),
                np.zeros(2),
                [1.0, 1.0],
            ]).astype(np.float32)
            return {
                "tau_A": tau_A,
                "tau_B": tau_B,
                "grip_A": self.grip_A_cmd,
                "grip_B": self.grip_B_cmd,
                "rcs_force_body": f_rcs_safe,
                "dq_A_safe": dq_A_safe,
                "dq_B_safe": dq_B_safe,
                "task_action_13d": task_act,
                "task_action_10d": task_act[3:],
                "imp_defl_sock": np.zeros(3, dtype=np.float32),
                "phase": self.phase,
                "active_strut": sid,
                "alpha": cbf_info["alpha"],
                "min_h_obs_mm": cbf_info["min_h_obs_mm"],
            }

        # --- PHASE 2: Left-Arm Frontier Grapple Berthing & Active Modal Vibration Quenching (`RCS = 0`) ---
        v_A_des, dq_A_des = self._compute_arm_A_berth_and_damp(obs, target_st)
        if self.phase == "BERTH_APPROACH_A":
            self.grip_B_cmd = 0.025
            dq_B_des = np.clip(2.8 * (self.Q_READY_B - obs["q_B"]), -0.85, 0.85)
            if env.stabilized_node_A == target_st and self.phase_steps >= 45:
                self.phase = "APPROACH_MAG_HOVER"
                self.phase_steps = 0
            elif self.phase_steps > 950:
                self.phase = "APPROACH_MAG_HOVER"
                self.phase_steps = 0
            dq_A_safe, dq_B_safe, cbf_info = self.cbf.filter_joint_velocities(env, dq_A_des, dq_B_des, None, derate)
            max_lead = np.array([0.085, 0.085, 0.085, 0.105, 0.105, 0.115])
            if env.stabilized_node_A == target_st and self.q_A_berth_lock is not None:
                self.q_A_ref = self.q_A_berth_lock.copy()
            else:
                self.q_A_ref = np.clip(self.q_A_ref + dq_A_safe * dt, obs["q_A"] - max_lead, obs["q_A"] + max_lead)
            self.q_B_ref = np.clip(self.q_B_ref + dq_B_safe * dt, obs["q_B"] - max_lead, obs["q_B"] + max_lead)
            tau_A, tau_B = self.cbf.velocity_to_torque(env, self.q_A_ref, dq_A_safe, self.q_B_ref, dq_B_safe, derate)
            task_act = np.concatenate([
                np.zeros(3),
                np.clip(v_A_des / 0.25, -1.0, 1.0),
                np.zeros(3),
                np.zeros(2),
                [1.0, 1.0],
            ]).astype(np.float32)
            return {
                "tau_A": tau_A,
                "tau_B": tau_B,
                "grip_A": self.grip_A_cmd,
                "grip_B": self.grip_B_cmd,
                "rcs_force_body": np.zeros(3, dtype=float),
                "dq_A_safe": dq_A_safe,
                "dq_B_safe": dq_B_safe,
                "task_action_13d": task_act,
                "task_action_10d": task_act[3:],
                "imp_defl_sock": np.zeros(3, dtype=np.float32),
                "phase": self.phase,
                "active_strut": sid,
                "alpha": cbf_info["alpha"],
                "min_h_obs_mm": cbf_info["min_h_obs_mm"],
            }

        # --- PHASE 3: Right-Arm Onboard Supply-Pallet Extraction & Sub-1.2mm Hollow-Socket Insertion (`RCS = 0`) ---
        q_B = obs["q_B"]
        sock_obs = obs["sockets_body"][sid]
        p_mouth = sock_obs["mouth_pos"]
        p_seat = sock_obs["seat_pos"]
        t1_s, t2_s, a_in, R_sock = socket_local_basis(sock_obs["out_axis"])
        a_out = -a_in

        if info_prev is not None and info_prev.get("jammed", False) and self.phase == "COMPLIANT_INSERT":
            self.phase = "JAM_BACKOFF"
            self.phase_steps = 0
            self.retry_count += 1
            self.backoff_bias_body = env.rng.normal(0.0, 0.0005, size=3)

        active_mouth_for_cbf: np.ndarray | None = None
        v_B_task_norm = np.zeros(3, dtype=float)
        w_perp_norm = np.zeros(2, dtype=float)
        lead_scale = 1.0
        wp_gate = 0.0
        self.last_imp_defl_sock[:] = 0.0

        if env.held_strut_B != sid:
            if self.phase not in ("RETURN_READY", "APPROACH_MAG_HOVER", "DESCEND_GRASP"):
                self.phase = "RETURN_READY"
                self.phase_steps = 0

            if self.phase == "RETURN_READY":
                self.grip_B_cmd = 0.025
                wp_gate = 1.0
                q_err = self.Q_READY_B - q_B
                dq_B_des = np.clip(3.2 * q_err, -0.95, 0.95)
                if float(np.linalg.norm(q_err)) < 0.14 or self.phase_steps > 500:
                    self.phase = "APPROACH_MAG_HOVER"
                    self.phase_steps = 0
            else:
                Jp_B, Jr_B = env.compute_arm_jacobian_body("B")
                tcp_B = obs["tcp_B_body"]
                p_grasp = obs["struts_body"][sid]["grasp_pos"]

                if self.phase == "APPROACH_MAG_HOVER":
                    self.grip_B_cmd = 0.025
                    p_goal = p_grasp + np.array([0.0, 0.0, 0.050])
                    err = p_goal - tcp_B
                    if float(np.linalg.norm(err)) < 0.018 or self.phase_steps > 480:
                        self.phase = "DESCEND_GRASP"
                        self.phase_steps = 0
                    v_des = 5.5 * err
                    v_B_task_norm = np.array([0.0, 0.0, 0.050 / 0.060], dtype=float)
                else:  # DESCEND_GRASP
                    p_goal = p_grasp
                    err = p_goal - tcp_B
                    v_des = 5.0 * err
                    v_B_task_norm = np.zeros(3, dtype=float)
                    if float(np.linalg.norm(err)) <= 0.022:
                        self.grip_B_cmd = 0.004
                        if env.grasp_strut_B(sid):
                            self.q_hover_target = self._solve_pre_mouth_ik(sid, p_mouth, a_in)
                            self.phase = "LIFT_CLEAR"
                            self.phase_steps = 0

                v_norm = float(np.linalg.norm(v_des))
                if v_norm > 0.28:
                    v_des *= 0.28 / v_norm

                # 1-DOF orthogonality (`ey^T X_grip == 0`) via 4x6 Jacobian for collision-free +Y pallet pick
                R_bus_p = env.data.xmat[env.bus_body_id].reshape(3, 3)
                R_g_p = R_bus_p.T @ env.data.xmat[env.grip_B_body].reshape(3, 3)
                xg_p = R_g_p[:, 0]
                ey_p = np.array([0.0, 1.0, 0.0], dtype=float)
                j_orth_row = np.cross(xg_p, ey_p) @ Jr_B
                v_orth = -4.5 * float(np.dot(ey_p, xg_p))
                J4_pick = np.vstack([Jp_B, 0.22 * j_orth_row])
                t4_pick = np.append(v_des, 0.22 * v_orth)
                q_pick_pref = np.array([-0.15, -1.78, -0.82, 0.42, 0.15, 0.0], dtype=float)
                dq_B_des = self._projected_ik_dq(J4_pick, t4_pick, q_B, env.arm_B_jnts, q_pick_pref, lam=0.020, null_gain=0.55)
                dq_B_des[5] = np.clip(2.8 * (0.0 - q_B[5]), -1.0, 1.0)
        else:
            self.grip_B_cmd = 0.004
            Jp_tip, Jr_grip, _, _, _ = self._compute_held_pin_jacobian_body(sid)
            p_tip = obs["struts_body"][sid]["pin_tip_pos"]
            a_pin = obs["struts_body"][sid]["pin_axis"]
            a_pin = a_pin / max(np.linalg.norm(a_pin), 1e-9)

            imp_defl_body = Jp_tip @ (self.q_B_ref - q_B)
            self.last_imp_defl_sock = R_sock.T @ imp_defl_body

            if self.phase == "LIFT_CLEAR":
                wp_gate = 1.0
                if self.q_hover_target is None:
                    self.q_hover_target = self._solve_pre_mouth_ik(sid, p_mouth, a_in)
                if self.phase_steps < 300 and p_tip[2] < max(p_mouth[2] + 0.04, 0.34):
                    q_arch = self.q_hover_target.copy()
                    q_arch[1] = np.clip(q_arch[1] - 0.30, -3.05, -0.2)
                    q_err = q_arch - q_B
                else:
                    q_err = self.q_hover_target - q_B
                dq_B_des = np.clip(3.2 * q_err, -0.95, 0.95)
                if (
                    float(np.linalg.norm((self.q_hover_target - q_B)[:5])) < 0.075
                    and abs(float(self.q_hover_target[5] - q_B[5])) < 0.22
                ) or self.phase_steps > 2200:
                    self.phase = "PRE_MOUTH_ALIGN"
                    self.phase_steps = 0
                dq_A_safe, dq_B_safe, cbf_info = self.cbf.filter_joint_velocities(env, dq_A_des, dq_B_des, None, derate)
                max_lead = np.array([0.085, 0.085, 0.085, 0.105, 0.105, 0.115])
                self.q_A_ref = np.clip(self.q_A_ref + dq_A_safe * dt, obs["q_A"] - max_lead, obs["q_A"] + max_lead)
                self.q_B_ref = np.clip(self.q_B_ref + dq_B_safe * dt, obs["q_B"] - max_lead, obs["q_B"] + max_lead)
                tau_A, tau_B = self.cbf.velocity_to_torque(env, self.q_A_ref, dq_A_safe, self.q_B_ref, dq_B_safe, derate)
                task_act = np.concatenate([
                    np.zeros(3),
                    np.clip(v_A_des / 0.25, -1.0, 1.0),
                    v_B_task_norm,
                    w_perp_norm,
                    [1.0, 1.0],
                ]).astype(np.float32)
                return {
                    "tau_A": tau_A,
                    "tau_B": tau_B,
                    "grip_A": self.grip_A_cmd,
                    "grip_B": self.grip_B_cmd,
                    "rcs_force_body": np.zeros(3, dtype=float),
                    "dq_A_safe": dq_A_safe,
                    "dq_B_safe": dq_B_safe,
                    "task_action_13d": task_act,
                    "task_action_10d": task_act[3:],
                    "imp_defl_sock": self.last_imp_defl_sock.astype(np.float32),
                    "phase": self.phase,
                    "active_strut": sid,
                    "alpha": cbf_info["alpha"],
                    "min_h_obs_mm": cbf_info["min_h_obs_mm"],
                }

            elif self.phase == "PRE_MOUTH_ALIGN":
                active_mouth_for_cbf = p_mouth
                p_goal = p_mouth + 0.015 * a_out
                pos_err = p_goal - p_tip
                cos_align = float(np.clip(np.dot(a_pin, a_in), -1.0, 1.0))
                ang_err_deg = math.degrees(math.acos(cos_align))
                if float(np.linalg.norm(pos_err)) < 0.0052 and ang_err_deg < 2.6:
                    self.phase = "CHAMFER_ENTRY"
                    self.phase_steps = 0
                elif self.phase_steps > 2400:
                    self.q_hover_target = self._solve_pre_mouth_ik(sid, p_mouth, a_in, seed_jitter=0.28)
                    self.phase = "LIFT_CLEAR"
                    self.phase_steps = 0
                v_cap_cart = 0.24
                kp_pos, kp_rot = 6.8, 8.5

            elif self.phase == "CHAMFER_ENTRY":
                active_mouth_for_cbf = p_mouth
                lead_scale = 0.24
                p_goal = p_mouth + 0.002 * a_out + self.backoff_bias_body
                pos_err = p_goal - p_tip
                cos_align = float(np.clip(np.dot(a_pin, a_in), -1.0, 1.0))
                ang_err_deg = math.degrees(math.acos(cos_align))
                if float(np.linalg.norm(pos_err)) < 0.0042 and ang_err_deg < 2.2:
                    self.phase = "COMPLIANT_INSERT"
                    self.phase_steps = 0
                    self.spiral_phase = 0.0
                elif self.phase_steps > 600:
                    self.phase = "PRE_MOUTH_ALIGN"
                    self.phase_steps = 0
                v_cap_cart = 0.082
                kp_pos, kp_rot = 7.5, 9.5

            elif self.phase == "JAM_BACKOFF":
                active_mouth_for_cbf = p_mouth
                p_goal = p_mouth + 0.016 * a_out
                pos_err = p_goal - p_tip
                if float(np.linalg.norm(pos_err)) < 0.0040 or self.phase_steps > 240:
                    self.phase = "PRE_MOUTH_ALIGN"
                    self.phase_steps = 0
                v_cap_cart = 0.095
                kp_pos, kp_rot = 6.5, 8.5

            else:  # COMPLIANT_INSERT
                active_mouth_for_cbf = p_mouth
                obs_depth_m = float((R_sock.T @ (p_tip - p_mouth))[2])
                lead_scale = 0.118 if obs_depth_m > 0.0065 else 0.195
                prog = min(1.0, self.phase_steps / 170.0)
                # Gentle 13.6 mm axial seating target centered in [12.0, 14.0] mm detent zone
                p_axial = (1.0 - prog) * (p_mouth + 0.001 * a_out) + prog * (p_seat + 0.0004 * a_out)
                if self.retry_count > 0 and self.phase_steps > 70:
                    self.spiral_phase += 0.13
                    r_sp = min(0.00215, 0.0006 + 4.2e-6 * (self.phase_steps - 70))
                    dither = r_sp * (math.cos(self.spiral_phase) * t1_s + math.sin(self.spiral_phase) * t2_s)
                elif self.phase_steps > 180:
                    self.spiral_phase += 0.14
                    r_sp = min(0.0008, 0.00025 + 1.8e-6 * (self.phase_steps - 180))
                    dither = r_sp * (math.cos(self.spiral_phase) * t1_s + math.sin(self.spiral_phase) * t2_s)
                else:
                    dither = np.zeros(3)
                p_goal = p_axial + dither + self.backoff_bias_body
                pos_err = p_goal - p_tip
                if self.phase_steps > 560:
                    self.phase = "JAM_BACKOFF"
                    self.phase_steps = 0
                    self.retry_count += 1
                v_cap_cart = 0.044
                kp_pos, kp_rot = 7.5, 9.5

            v_des = kp_pos * pos_err
            v_norm = float(np.linalg.norm(v_des))
            if v_norm > v_cap_cart:
                v_des *= v_cap_cart / v_norm

            w_des_3d = self._s2_geodesic_omega(a_pin, a_in, gain=kp_rot, max_w=1.45)
            p_eff_goal_sock = R_sock.T @ ((p_tip + v_des / 7.5) - p_mouth)
            v_B_task_norm = np.clip(p_eff_goal_sock / 0.022, -1.0, 1.0)
            w_perp_norm = np.zeros(2, dtype=float)

            ref_u = np.array([0.0, 0.0, 1.0]) if abs(a_pin[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            u1 = np.cross(a_pin, ref_u)
            u1 /= np.linalg.norm(u1)
            u2 = np.cross(a_pin, u1)
            U_perp = np.vstack([u1, u2])

            rot_scale = 0.22
            J5 = np.vstack([Jp_tip, rot_scale * (U_perp @ Jr_grip)])
            task_5d = np.concatenate([v_des, rot_scale * (U_perp @ w_des_3d)])

            lam_ik = 0.018 if self.phase in ("PRE_MOUTH_ALIGN", "CHAMFER_ENTRY", "COMPLIANT_INSERT") else 0.024
            q_center = 0.5 * (env.model.jnt_range[env.arm_B_jnts, 0] + env.model.jnt_range[env.arm_B_jnts, 1])
            q_pref = self.q_hover_target if self.q_hover_target is not None else (0.55 * self.Q_MID_B + 0.45 * q_center)
            dq_B_des = self._projected_ik_dq(J5, task_5d, q_B, env.arm_B_jnts, q_pref, lam=lam_ik, null_gain=0.32)

        dq_A_safe, dq_B_safe, cbf_info = self.cbf.filter_joint_velocities(
            env, dq_A_des, dq_B_des, active_mouth_body=active_mouth_for_cbf, derate_factor=derate
        )
        max_lead_A = np.array([0.095, 0.095, 0.095, 0.115, 0.115, 0.125])
        max_lead_B = np.array([0.085, 0.085, 0.085, 0.105, 0.105, 0.115]) * lead_scale
        if env.stabilized_node_A == target_st and self.q_A_berth_lock is not None:
            self.q_A_ref = self.q_A_berth_lock.copy()
        else:
            self.q_A_ref = np.clip(self.q_A_ref + dq_A_safe * dt, obs["q_A"] - max_lead_A, obs["q_A"] + max_lead_A)
        self.q_B_ref = np.clip(self.q_B_ref + dq_B_safe * dt, obs["q_B"] - max_lead_B, obs["q_B"] + max_lead_B)

        tau_A, tau_B = self.cbf.velocity_to_torque(
            env, self.q_A_ref, dq_A_safe, self.q_B_ref, dq_B_safe, derate_factor=derate
        )
        task_act = np.concatenate([
            np.zeros(3),
            np.clip(v_A_des / 0.25, -1.0, 1.0),
            v_B_task_norm,
            w_perp_norm,
            [lead_scale, wp_gate],
        ]).astype(np.float32)
        return {
            "tau_A": tau_A,
            "tau_B": tau_B,
            "grip_A": self.grip_A_cmd,
            "grip_B": self.grip_B_cmd,
            "rcs_force_body": np.zeros(3, dtype=float),
            "dq_A_safe": dq_A_safe,
            "dq_B_safe": dq_B_safe,
            "task_action_13d": task_act,
            "task_action_10d": task_act[3:],
            "imp_defl_sock": self.last_imp_defl_sock.astype(np.float32),
            "phase": self.phase,
            "active_strut": sid,
            "alpha": cbf_info["alpha"],
            "min_h_obs_mm": cbf_info["min_h_obs_mm"],
        }

    def execute_neural_task_action(
        self,
        obs_for_net: dict[str, Any],
        action_13d: np.ndarray,
        q_wp_now: np.ndarray | None,
        cbf_mode: str = "SafeTrussCBF",
        use_stabilizer_arm_A: bool = True,
        spiral_dither_sock: np.ndarray | None = None,
        in_relocation_phase: bool = False,
    ) -> dict[str, Any]:
        """Map a neural policy's 13-D canonical multi-station action vector into 500 Hz safe RCS & joint torques
        using ONLY proprioceptive encoders + noisy observed poses + SafeTruss-CBF (strictly zero simulation truth!).
        """
        env = self.env
        dt = env.cfg.timestep
        derate = 0.68 if (env.cfg.battery_fault_step >= 0 and env.step_count >= env.cfg.battery_fault_step) else 1.0
        f_max = float(getattr(env.cfg, "rcs_max_force_n", 3.60))
        sid = obs_for_net["next_strut_id"]
        if sid is None:
            tau_A, tau_B = self.cbf.velocity_to_torque(env, obs_for_net["q_A"], np.zeros(6), obs_for_net["q_B"], np.zeros(6), derate)
            return {
                "tau_A": tau_A,
                "tau_B": tau_B,
                "grip_A": self.grip_A_cmd,
                "grip_B": 0.022,
                "rcs_force_body": np.zeros(3, dtype=float),
                "alpha": 1.0,
            }

        a = np.asarray(action_13d, dtype=float)
        target_st = int(obs_for_net.get("active_station", 0))

        # 0. Phase-1 Stand-Off Relocation RCS Command (gated by Plume-Free & Stand-Off Keep-Out HOCBF!)
        if in_relocation_phase and env.stabilized_node_A is None and env.held_strut_B is None:
            f_rcs_nom = self._compute_standoff_relocation_rcs(obs_for_net)
            rcs_pace = float(np.clip(0.82 + 0.22 * float(np.linalg.norm(a[ACT_RCS_SLICE])), 0.65, 1.08))
            f_rcs_safe = self.cbf.filter_standoff_rcs(env, obs_for_net, rcs_pace * f_rcs_nom)
            self.grip_A_cmd = 0.022
            self.grip_B_cmd = 0.025
            dq_A_des = np.clip(2.6 * (self.Q_FLIGHT_A - obs_for_net["q_A"]), -0.75, 0.75)
            dq_B_des = np.clip(2.6 * (self.Q_READY_B - obs_for_net["q_B"]), -0.75, 0.75)
            dq_A_safe, dq_B_safe, cbf_info = self.cbf.filter_joint_velocities(env, dq_A_des, dq_B_des, None, derate)
            max_lead = np.array([0.085, 0.085, 0.085, 0.105, 0.105, 0.115])
            self.q_A_ref = np.clip(self.q_A_ref + dq_A_safe * dt, obs_for_net["q_A"] - max_lead, obs_for_net["q_A"] + max_lead)
            self.q_B_ref = np.clip(self.q_B_ref + dq_B_safe * dt, obs_for_net["q_B"] - max_lead, obs_for_net["q_B"] + max_lead)
            tau_A, tau_B = self.cbf.velocity_to_torque(env, self.q_A_ref, dq_A_safe, self.q_B_ref, dq_B_safe, derate)
            return {
                "tau_A": tau_A,
                "tau_B": tau_B,
                "grip_A": self.grip_A_cmd,
                "grip_B": self.grip_B_cmd,
                "rcs_force_body": f_rcs_safe,
                "alpha": cbf_info["alpha"],
            }

        # 1. Left-Arm A Frontier Berthing & Active Modal Vibration Damping (`a[3:6]`)
        if use_stabilizer_arm_A:
            Jp_A, _ = env.compute_arm_jacobian_body("A")
            if env.stabilized_node_A is not None:
                self.grip_A_cmd = 0.005
                if self.q_A_berth_lock is None:
                    self.q_A_berth_lock = obs_for_net["q_A"].copy()
                dq_A_des = np.clip(3.4 * (self.q_A_berth_lock - obs_for_net["q_A"]) - 0.35 * obs_for_net["dq_A"], -0.55, 0.55)
            else:
                self.q_A_berth_lock = None
                self.berth_eq_pos_body = None
                node_raw = obs_for_net["nodes_body"][target_st]
                node_pos = node_raw + 0.020 * np.clip(a[ACT_ARM_A_SLICE], -1.0, 1.0)
                tcp_A = obs_for_net["tcp_A_body"]
                dist_A = float(np.linalg.norm(node_raw - tcp_A))
                xy_dist_A = float(math.hypot(node_pos[0] - tcp_A[0], node_pos[1] - tcp_A[1]))
                if xy_dist_A > 0.065 and tcp_A[2] < node_pos[2] + 0.045:
                    v_A = 2.8 * (node_pos + np.array([-0.015, -0.025, 0.065]) - tcp_A)
                else:
                    v_A = 3.2 * (node_pos - tcp_A)
                vn_A = float(np.linalg.norm(v_A))
                if vn_A > 0.11:
                    v_A *= 0.11 / vn_A
                dq_A_des = self._projected_ik_dq(Jp_A, v_A, obs_for_net["q_A"], env.arm_A_jnts, self.Q_FLIGHT_A, lam=0.048, null_gain=0.35)
                if dist_A <= 0.030:
                    self.grip_A_cmd = 0.005
                    if env.engage_stabilizer_A(target_st):
                        self.q_A_berth_lock = obs_for_net["q_A"].copy()
                        self.berth_eq_pos_body = node_raw.copy()
                else:
                    self.grip_A_cmd = 0.022
        else:
            dq_A_des = np.zeros(6, dtype=float)
            self.grip_A_cmd = 0.022
            self.q_A_berth_lock = None
            env.engage_stabilizer_A(None)

        # 2. Right-Arm B Proprioceptive IK from Neural Object-Centric Subgoal `a[6:13]`
        q_B = obs_for_net["q_B"]
        sk_obs = obs_for_net["sockets_body"][sid]
        t1_s, t2_s, a_in, R_sock = socket_local_basis(sk_obs["out_axis"])
        wp_gate = float(np.clip(a[ACT_WPGATE], 0.0, 1.0)) if q_wp_now is not None else 0.0
        active_mouth_for_cbf: np.ndarray | None = None

        if env.held_strut_B != sid:
            self.grip_B_cmd = 0.025
            Jp_B, Jr_B = env.compute_arm_jacobian_body("B")
            p_grasp_obs = obs_for_net["struts_body"][sid]["grasp_pos"]
            p_pick_goal = p_grasp_obs + 0.060 * np.clip(a[ACT_SUBGOAL_B_SLICE], -1.1, 1.1)
            v_B_pick = 5.2 * (p_pick_goal - obs_for_net["tcp_B_body"])
            vn_p = float(np.linalg.norm(v_B_pick))
            if vn_p > 0.28:
                v_B_pick *= 0.28 / vn_p
            R_bus_p = env.data.xmat[env.bus_body_id].reshape(3, 3)
            R_g_p = R_bus_p.T @ env.data.xmat[env.grip_B_body].reshape(3, 3)
            xg_p = R_g_p[:, 0]
            ey_p = np.array([0.0, 1.0, 0.0], dtype=float)
            j_orth_row = np.cross(xg_p, ey_p) @ Jr_B
            v_orth = -4.5 * float(np.dot(ey_p, xg_p))
            J4_pick = np.vstack([Jp_B, 0.22 * j_orth_row])
            t4_pick = np.append(v_B_pick, 0.22 * v_orth)
            q_pick_pref = np.array([-0.15, -1.78, -0.82, 0.42, 0.15, 0.0], dtype=float)
            dq_B_task = self._projected_ik_dq(J4_pick, t4_pick, q_B, env.arm_B_jnts, q_pick_pref, lam=0.020, null_gain=0.55)
            dq_B_task[5] = np.clip(2.8 * (0.0 - q_B[5]), -1.0, 1.0)
            if float(np.linalg.norm(p_grasp_obs - obs_for_net["tcp_B_body"])) <= 0.022 and (
                (not use_stabilizer_arm_A) or (env.stabilized_node_A == target_st)
            ):
                self.grip_B_cmd = 0.004
                env.grasp_strut_B(sid)
            self.last_imp_defl_sock[:] = 0.0
        else:
            self.grip_B_cmd = 0.004
            Jp_tip, Jr_grip, _, _, _ = self._compute_held_pin_jacobian_body(sid)
            self.last_imp_defl_sock = R_sock.T @ (Jp_tip @ (self.q_B_ref - q_B))
            if q_wp_now is None:
                active_mouth_for_cbf = sk_obs["mouth_pos"]

            p_tip_obs = obs_for_net["struts_body"][sid]["pin_tip_pos"]
            a_pin = obs_for_net["struts_body"][sid]["pin_axis"]
            a_pin = a_pin / max(np.linalg.norm(a_pin), 1e-9)

            subgoal_sock = 0.022 * np.clip(a[ACT_SUBGOAL_B_SLICE], -1.15, 1.15)
            if subgoal_sock[2] > 0.004:
                subgoal_sock[2] = min(float(subgoal_sock[2]), 0.0136)
            if spiral_dither_sock is not None:
                subgoal_sock = subgoal_sock + spiral_dither_sock
            p_goal_body = sk_obs["mouth_pos"] + (R_sock @ subgoal_sock)
            lead_hint = float(np.clip(a[ACT_LEAD], 0.22, 1.00))
            v_cap_now = 0.046 if lead_hint < 0.45 else 0.22
            v_tip_body = 7.5 * (p_goal_body - p_tip_obs)
            vn = float(np.linalg.norm(v_tip_body))
            if vn > v_cap_now:
                v_tip_body *= v_cap_now / vn

            tilt_res = np.clip(a[ACT_TILT_SLICE], -1.0, 1.0)
            a_des_axis = a_in + 0.14 * (float(tilt_res[0]) * t1_s + float(tilt_res[1]) * t2_s)
            a_des_axis /= max(float(np.linalg.norm(a_des_axis)), 1e-9)
            w_des_3d = self._s2_geodesic_omega(a_pin, a_des_axis, gain=8.8, max_w=1.45)

            ref_u = np.array([0.0, 0.0, 1.0]) if abs(a_pin[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            u1 = np.cross(a_pin, ref_u)
            u1 /= np.linalg.norm(u1)
            u2 = np.cross(a_pin, u1)
            U_perp = np.vstack([u1, u2])

            rot_scale = 0.22
            J5 = np.vstack([Jp_tip, rot_scale * (U_perp @ Jr_grip)])
            task_5d = np.concatenate([v_tip_body, rot_scale * (U_perp @ w_des_3d)])
            q_center = 0.5 * (env.model.jnt_range[env.arm_B_jnts, 0] + env.model.jnt_range[env.arm_B_jnts, 1])
            q_pref = self.q_hover_target if self.q_hover_target is not None else (0.55 * self.Q_MID_B + 0.45 * q_center)
            dq_B_task = self._projected_ik_dq(J5, task_5d, q_B, env.arm_B_jnts, q_pref, lam=0.018, null_gain=0.32)

        if q_wp_now is not None and wp_gate > 0.05:
            wp_lim = np.array([0.95, 0.95, 0.95, 1.25, 1.25, 1.65], dtype=float)
            dq_B_wp = np.clip(3.6 * (q_wp_now - q_B), -wp_lim, wp_lim)
            dq_B_des = wp_gate * dq_B_wp + (1.0 - wp_gate) * dq_B_task
        else:
            dq_B_des = dq_B_task

        if cbf_mode == "NoCBF":
            dq_A_safe = np.clip(dq_A_des, -1.35, 1.35)
            dq_B_safe = np.clip(dq_B_des, -1.35, 1.35)
            alpha_val = 1.0
        else:
            dq_A_safe, dq_B_safe, cbf_info = self.cbf.filter_joint_velocities(
                env, dq_A_des, dq_B_des, active_mouth_body=active_mouth_for_cbf, derate_factor=derate
            )
            alpha_val = cbf_info["alpha"]

        raw_lead = float(np.clip(a[ACT_LEAD], 0.20, 1.00))
        if env.held_strut_B == sid and q_wp_now is None and float(a[ACT_AXIAL_B]) > 0.20:
            obs_depth_m = float((R_sock.T @ (obs_for_net["struts_body"][sid]["pin_tip_pos"] - sk_obs["mouth_pos"]))[2])
            cap_lead = 0.118 if obs_depth_m > 0.0065 else 0.195
            lead_scale = min(raw_lead, cap_lead)
        else:
            lead_scale = max(raw_lead, 0.88)
        max_lead_A = np.array([0.095, 0.095, 0.095, 0.115, 0.115, 0.125])
        max_lead_B = np.array([0.085, 0.085, 0.085, 0.105, 0.105, 0.115]) * lead_scale
        if env.stabilized_node_A is not None and self.q_A_berth_lock is not None:
            self.q_A_ref = self.q_A_berth_lock.copy()
        else:
            self.q_A_ref = np.clip(self.q_A_ref + dq_A_safe * dt, obs_for_net["q_A"] - max_lead_A, obs_for_net["q_A"] + max_lead_A)
        self.q_B_ref = np.clip(self.q_B_ref + dq_B_safe * dt, obs_for_net["q_B"] - max_lead_B, obs_for_net["q_B"] + max_lead_B)
        tau_A, tau_B = self.cbf.velocity_to_torque(env, self.q_A_ref, dq_A_safe, self.q_B_ref, dq_B_safe, derate)
        return {
            "tau_A": tau_A,
            "tau_B": tau_B,
            "grip_A": self.grip_A_cmd,
            "grip_B": self.grip_B_cmd,
            "rcs_force_body": np.zeros(3, dtype=float),
            "alpha": alpha_val,
        }


# Backward-compatible alias
BimanualTrussExpert = MegaTrussBimanualExpert
