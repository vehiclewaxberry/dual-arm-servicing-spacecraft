"""Pure-NumPy Observation Feature Extractor & Canonical Socket-Frame Task-Space Basis for MegaTruss-VLW Bench.

Zero Torch Dependency for Fast Windows Multiprocessing.
Strictly zero stage-index / locked-count leakage in `state_vec` or `lang_vec`:
progressive mega-truss topology growth & spatial stiffness/inertia mutations G_k
enter exclusively via `(node_feats, adj, graph_phys)` so `Static-WorldVLA` genuinely
evaluates stationary G_0 conditioning (Theorem 1).
"""
from __future__ import annotations

from typing import Any
import numpy as np

STATE_DIM = 73
LANG_DIM = 6
ACTION_DIM = 13
CHUNK_HORIZON = 8
NODE_DIM = 6
NUM_GRAPH_NODES = 8
GRAPH_PHYS_DIM = 5

# Named indices into `state_vec` (eliminates magic literals across policy & world-model guidance)
IDX_IMP_XY_START = 52
IDX_HELD_B = 55
IDX_BERTHED_A = 56

# Named slices/indices into `action_13d`
ACT_RCS_SLICE = slice(0, 3)
ACT_ARM_A_SLICE = slice(3, 6)
ACT_SUBGOAL_B_SLICE = slice(6, 9)
ACT_AXIAL_B = 8
ACT_TILT_SLICE = slice(9, 11)
ACT_LEAD = 11
ACT_WPGATE = 12


def socket_local_basis(a_out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct right-handed orthonormal socket basis `R_sock = [t1, t2, a_in]` from outward normal `a_out`."""
    ao = np.asarray(a_out, dtype=float)
    a_in = -ao / max(float(np.linalg.norm(ao)), 1e-9)
    ref_u = np.array([0.0, 0.0, 1.0], dtype=float) if abs(float(a_in[2])) < 0.85 else np.array([1.0, 0.0, 0.0], dtype=float)
    t1 = np.cross(a_in, ref_u)
    t1 /= max(float(np.linalg.norm(t1)), 1e-9)
    t2 = np.cross(a_in, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-9)
    R_sock = np.column_stack([t1, t2, a_in])
    return t1, t2, a_in, R_sock


def extract_policy_inputs(
    obs: dict[str, Any],
    render_views: dict[str, np.ndarray] | None = None,
    phase_name: str = "PRE_MOUTH_ALIGN",
    q_waypoint_target: np.ndarray | None = None,
    imp_defl_sock: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Convert a `MegaTrussEnv` observation dict (using ONLY noisy observed poses & encoders,
    zero simulation truth) into standardized canonical socket-frame numpy arrays.
    """
    sid = obs["next_strut_id"]
    held_B = obs["held_strut_B"]
    stab_A = obs["stabilized_node_A"]
    active_st = int(obs.get("active_station", 0))

    if sid is not None:
        err_A = obs["nodes_body"][active_st] - obs["tcp_A_body"]
        st_obs = obs["struts_body"][sid]
        sk_obs = obs["sockets_body"][sid]
        _, _, _, R_sock = socket_local_basis(sk_obs["out_axis"])
        if held_B == sid:
            rel_target_B = R_sock.T @ (sk_obs["mouth_pos"] - st_obs["pin_tip_pos"])
            rel_seat_B = R_sock.T @ (sk_obs["seat_pos"] - st_obs["pin_tip_pos"])
            a_pin_b = st_obs["pin_axis"] / max(float(np.linalg.norm(st_obs["pin_axis"])), 1e-9)
            a_pin_sock = R_sock.T @ a_pin_b
        else:
            rel_target_B = st_obs["grasp_pos"] - obs["tcp_B_body"]
            rel_seat_B = (st_obs["grasp_pos"] + np.array([0.0, 0.0, 0.050])) - obs["tcp_B_body"]
            a_pin_sock = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        err_A = np.zeros(3, dtype=np.float32)
        rel_target_B = np.zeros(3, dtype=np.float32)
        rel_seat_B = np.zeros(3, dtype=np.float32)
        a_pin_sock = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    imp_vec = (
        np.zeros(3, dtype=np.float32)
        if imp_defl_sock is None
        else np.clip(np.asarray(imp_defl_sock, dtype=np.float32) * 50.0, -2.5, 2.5)
    )

    # Strictly binary grasp/berth proprioceptive flags (zero `num_locked` or `active_station` index leak!)
    flags = np.array([
        1.0 if (sid is not None and held_B == sid) else 0.0,
        1.0 if (stab_A is not None and stab_A == active_st) else 0.0,
    ], dtype=np.float32)

    phase_map = {
        "RELOCATE_STATION": 0,
        "BERTH_APPROACH_A": 1,
        "RETURN_READY": 2,
        "APPROACH_MAG_HOVER": 3,
        "DESCEND_GRASP": 4,
        "LIFT_CLEAR": 5,
        "PRE_MOUTH_ALIGN": 6,
        "CHAMFER_ENTRY": 7,
        "COMPLIANT_INSERT": 8,
        "JAM_BACKOFF": 9,
        "UNBERTH_ADVANCE": 9,
    }
    phase_onehot = np.zeros(10, dtype=np.float32)
    phase_onehot[phase_map.get(phase_name, 6)] = 1.0

    if q_waypoint_target is not None:
        q_wp_delta = np.asarray(q_waypoint_target, dtype=np.float32) - obs["q_B"].astype(np.float32)
    else:
        q_wp_delta = np.zeros(6, dtype=np.float32)

    standoff_err = np.clip(obs.get("station_standoff_err_body", np.zeros(3)).astype(np.float32) * 3.0, -3.5, 3.5)
    base_vel_b = np.clip(obs.get("base_vel_body", np.zeros(3)).astype(np.float32) * 8.0, -3.0, 3.0)

    state_vec = np.concatenate([
        obs["q_A"].astype(np.float32),                    # 0..6 (6)
        obs["dq_A"].astype(np.float32),                   # 6..12 (6)
        obs["q_B"].astype(np.float32),                    # 12..18 (6)
        obs["dq_B"].astype(np.float32),                   # 18..24 (6)
        obs["base_quat"].astype(np.float32),              # 24..28 (4)
        obs["base_omega"].astype(np.float32) * 6.0,       # 28..31 (3)
        standoff_err,                                     # 31..34 (3)
        base_vel_b,                                       # 34..37 (3)
        obs["rw_momentum_nms"].astype(np.float32) * 25.0, # 37..40 (3)
        err_A.astype(np.float32) * 4.0,                   # 40..43 (3)
        rel_target_B.astype(np.float32) * 8.0,            # 43..46 (3)
        rel_seat_B.astype(np.float32) * 8.0,              # 46..49 (3)
        a_pin_sock.astype(np.float32),                    # 49..52 (3)
        imp_vec,                                          # 52..55 (3) -> IDX_IMP_XY_START = 52
        flags,                                            # 55..57 (2) -> IDX_HELD_B = 55, IDX_BERTHED_A = 56
        phase_onehot,                                     # 57..67 (10)
        q_wp_delta,                                       # 67..73 (6) -> total = 73
    ])
    assert state_vec.shape == (STATE_DIM,), f"Expected {STATE_DIM}, got {state_vec.shape}"

    # Stage-agnostic semantic instruction vector: [3-way ULSS archetype one-hot, 3-way unit granularity one-hot]
    lang_vec = np.zeros(LANG_DIM, dtype=np.float32)
    arch = obs.get("archetype", "APERTURE_BACKPLANE")
    gran = obs.get("granularity", "HYBRID")
    arch_idx = {"APERTURE_BACKPLANE": 0, "SSPS_BEAM": 1, "ORBITAL_HUB": 2}.get(arch, 0)
    gran_idx = {"HYBRID": 0, "SUBMODULE": 1, "PIECE_PART": 2}.get(gran, 0)
    lang_vec[arch_idx] = 1.0
    lang_vec[3 + gran_idx] = 1.0

    g = obs["graph"]
    target_n = float(max(1, int(obs.get("num_target_units", 4))))
    graph_phys = np.array([
        float(g["num_locked"]) / target_n,
        float(g["coupled_added_mass_kg"]) / 4.5,
        float(g["est_first_eigenfreq_hz"]) / 0.80,
        float(g.get("local_stiffness_ratio", 1.0)) / 3.5,
        float(g.get("is_submodule_unit", 0.0)),
    ], dtype=np.float32)
    assert graph_phys.shape == (GRAPH_PHYS_DIM,)

    if render_views is not None:
        imgs = []
        for cam in ("cam_bus_overview", "cam_wrist_A", "cam_wrist_B"):
            im = render_views[cam].astype(np.float32) / 255.0
            imgs.append(np.transpose(im, (2, 0, 1)))
        rgb_stack = np.stack(imgs, axis=0)
    else:
        rgb_stack = np.zeros((3, 3, 48, 64), dtype=np.float32)

    return {
        "rgb": rgb_stack,
        "state": state_vec,
        "lang": lang_vec,
        "node_feats": g["node_features"].astype(np.float32),
        "adj": g["adjacency"].astype(np.float32),
        "graph_phys": graph_phys,
        "sys_angmom": obs["system_angmom_nms"].astype(np.float32),
        "rw_mom": obs["rw_momentum_nms"].astype(np.float32),
    }
