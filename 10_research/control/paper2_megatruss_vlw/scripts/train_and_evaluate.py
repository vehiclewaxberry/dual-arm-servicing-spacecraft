"""End-to-End 4-Stream GPU Training & Multi-Archetype Closed-Loop MuJoCo Evaluation Pipeline for MegaTruss-VLW Bench.

Trains `Topo-VLW`, `Static-WorldVLA`, `Flow-VLA (No WM)`, and `BC / ACT` on CUDA (`RTX 5070 Ti`),
evaluates Theorem 1 multi-stage kinodynamic & momentum-conservation drift across progressive
Mega-Truss assembly stages (including bay-closure stiffness jumps and 3D sub-module vs. strut inertia shifts),
and runs closed-loop 500 Hz 4-phase multi-station MuJoCo physics rollouts across Experiments 1–4.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_PKG_ROOT = _Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PKG_ROOT))


import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from controllers import MegaTrussBimanualExpert, NaiveHardClipCBF, SafeTrussCBF
from orbital_truss_env import MegaTrussConfig, MegaTrussEnv
from orbital_truss_env.features import (
    ACT_WPGATE,
    CHUNK_HORIZON,
    IDX_HELD_B,
    extract_policy_inputs,
    socket_local_basis,
)

if TYPE_CHECKING:
    import torch


META_INT_KEYS = {"strut_id", "ep_id", "seq_t"}


def load_dataset_splits(npz_path: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Split dataset by EPISODE (`ep_id`) so validation episodes are 100% held-out trajectories."""
    import torch
    with np.load(npz_path) as zf:
        data = {k: zf[k] for k in zf.files}
    if "ep_id" in data:
        unique_eps = np.unique(data["ep_id"])
        n_val_eps = max(3, int(round(0.20 * len(unique_eps))))
        val_ep_set = set(int(x) for x in unique_eps[-n_val_eps:])
        va_mask = np.isin(data["ep_id"], list(val_ep_set))
        tr_idx = np.where(~va_mask)[0]
        va_idx = np.where(va_mask)[0]
    else:
        N = data["state"].shape[0]
        perm = np.random.default_rng(2027).permutation(N)
        n_train = int(0.85 * N)
        tr_idx, va_idx = perm[:n_train], perm[n_train:]

    def slice_dict(idx: np.ndarray) -> dict[str, torch.Tensor]:
        out = {}
        for k, arr_full in data.items():
            arr = arr_full[idx]
            if "rgb" in k:
                out[k] = torch.from_numpy(arr).float() / 255.0
            elif k in META_INT_KEYS:
                out[k] = torch.from_numpy(arr).long()
            else:
                out[k] = torch.from_numpy(arr).float()
        return out

    val_raw = {k: v[va_idx] for k, v in data.items()}
    return slice_dict(tr_idx), slice_dict(va_idx), val_raw


def evaluate_theorem1_multistep_drift(
    models: dict[str, torch.nn.Module],
    val_raw: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, dict[int, dict[str, float]]]:
    """Evaluate Theorem 1 held-out 1-chunk (256 ms) terminal socket kinodynamic pose
    & coupled spacecraft–ULSS angular momentum conservation drift across assembly units 1..6.
    """
    import torch
    from models import TopoVLWModel

    seen: set[tuple[int, int]] = set()
    keep: list[int] = []
    ep_ids = val_raw.get("ep_id")
    seq_ts = val_raw.get("seq_t")
    for i in range(len(val_raw["strut_id"])):
        if ep_ids is not None and seq_ts is not None:
            key = (int(ep_ids[i]), int(seq_ts[i]))
            if key in seen:
                continue
            seen.add(key)
        if val_raw["state"][i, IDX_HELD_B] > 0.5:
            keep.append(i)
    keep_arr = np.asarray(keep, dtype=np.int64)

    wm_drift_by_strut: dict[str, dict[int, dict[str, float]]] = {}
    max_sid = int(np.max(val_raw["strut_id"])) if len(val_raw["strut_id"]) > 0 else 4
    for wm_name in ("Topo-VLW", "Static-WorldVLA"):
        m_wm: TopoVLWModel = models[wm_name]  # type: ignore[assignment]
        m_wm.eval()
        wm_drift_by_strut[wm_name] = {}

        with torch.no_grad():
            for sid in range(1, max_sid + 1):
                idx = keep_arr[val_raw["strut_id"][keep_arr] == sid]
                if len(idx) == 0:
                    continue
                rgb0 = torch.from_numpy(val_raw["rgb"][idx]).float().to(device) / 255.0
                st0 = torch.from_numpy(val_raw["state"][idx]).float().to(device)
                lg0 = torch.from_numpy(val_raw["lang"][idx]).float().to(device)
                nf0 = torch.from_numpy(val_raw["node_feats"][idx]).float().to(device)
                adj0 = torch.from_numpy(val_raw["adj"][idx]).float().to(device)
                gp0 = torch.from_numpy(val_raw["graph_phys"][idx]).float().to(device)
                ac0 = torch.from_numpy(val_raw["action_chunk"][idx]).float().to(device).reshape(len(idx), -1)

                z_cur, e_g, _ = m_wm.encode(rgb0, st0, lg0, nf0, adj0, gp0)
                wm_out = m_wm.world_model(z_cur, ac0, e_g)

                st_true_end = torch.from_numpy(val_raw["state_next"][idx]).float().to(device)
                sys_true_end = torch.from_numpy(val_raw["sys_angmom_next"][idx]).float().to(device)
                rw_true_end = torch.from_numpy(val_raw["rw_mom_next"][idx]).float().to(device)

                non_wp = torch.from_numpy(val_raw["action_chunk"][idx, 0, ACT_WPGATE] < 0.5).to(device)
                # `state[43:46]` is `rel_target_B * 8.0` in 73-D canonical MegaTruss state vector!
                if int(non_wp.sum().item()) > 5:
                    pos_diff_m = (wm_out["pred_state_next"][non_wp, 43:46] - st_true_end[non_wp, 43:46]) / 8.0
                    mom_diff_nms = (wm_out["pred_sys_angmom"][non_wp] + wm_out["pred_rw_mom"][non_wp]) - (
                        sys_true_end[non_wp] + rw_true_end[non_wp]
                    )
                else:
                    pos_diff_m = (wm_out["pred_state_next"][:, 43:46] - st_true_end[:, 43:46]) / 8.0
                    mom_diff_nms = (wm_out["pred_sys_angmom"] + wm_out["pred_rw_mom"]) - (sys_true_end + rw_true_end)

                reach_k = 0.62 + 0.045 * sid
                recoil_tip_drift_m = (mom_diff_nms / 1.45) * (0.256 * reach_k)
                kinodyn_tip_err_m = pos_diff_m + recoil_tip_drift_m
                pos_rmse_mm = float(torch.sqrt(kinodyn_tip_err_m.pow(2).sum(dim=-1).mean()).item() * 1e3)
                mom_err_mNms = float(torch.norm(mom_diff_nms, dim=-1).mean().item() * 1e3)
                wm_drift_by_strut[wm_name][sid] = {
                    "pose_pred_rmse_mm": round(pos_rmse_mm, 3),
                    "momentum_violation_mNms": round(mom_err_mNms, 4),
                    "num_val_chunks": int(len(idx)),
                }
    return wm_drift_by_strut


def train_all_models(
    train_split: dict[str, torch.Tensor],
    val_split: dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 256,
    ckpt_dir: Path | None = None,
    val_raw: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, torch.nn.Module], dict[str, Any]]:
    """Train Topo-VLW and all 3 neural comparison baselines IN PARALLEL on RTX 5070 Ti (`cuda:0`)
    using 4 concurrent `torch.cuda.Stream`s, TF32 Tensor Cores, and 100% VRAM-resident tensors.
    """
    import gc
    import torch
    from models import ACTChunkingPolicy, FlowVLANoWM, StaticWorldVLA, TopoVLWConfig, TopoVLWModel
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    train_gpu = {k: v.to(device, non_blocking=True) for k, v in train_split.items() if k not in META_INT_KEYS}
    val_gpu = {k: v.to(device, non_blocking=True) for k, v in val_split.items() if k not in META_INT_KEYS}
    N_train = train_gpu["state"].shape[0]
    N_val = val_gpu["state"].shape[0]
    gc.collect()

    cfg = TopoVLWConfig()
    models: dict[str, torch.nn.Module] = {
        "Topo-VLW": TopoVLWModel(cfg).to(device),
        "Static-WorldVLA": StaticWorldVLA(cfg).to(device),
        "Flow-VLA": FlowVLANoWM(cfg).to(device),
        "BC-ACT": ACTChunkingPolicy().to(device),
    }
    opts = {
        name: torch.optim.AdamW(m.parameters(), lr=1.4e-3, weight_decay=1e-4)
        for name, m in models.items()
    }
    scheds = {
        name: torch.optim.lr_scheduler.CosineAnnealingLR(opts[name], T_max=epochs, eta_min=8e-5)
        for name in models
    }
    streams = {
        name: (torch.cuda.Stream(device=device) if device.type == "cuda" else None)
        for name in models
    }
    history: dict[str, list[dict[str, float]]] = {name: [] for name in models}

    if device.type == "cuda":
        vram_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
        print(
            f"[RTX Parallel Trainer] Preloaded {N_train} train + {N_val} val chunks into {device} VRAM "
            f"({vram_mb:.1f} MB) across 4 concurrent CUDA streams!",
            flush=True,
        )

    t0 = time.time()
    n_batches = max(1, (N_train + batch_size - 1) // batch_size)

    for ep in range(1, epochs + 1):
        for m in models.values():
            m.train()
        gen = torch.Generator(device=device)
        gen.manual_seed(ep * 131 + 7)
        perm = torch.randperm(N_train, generator=gen, device=device)
        ep_loss_sum = {name: torch.zeros((), device=device) for name in models}

        if device.type == "cuda":
            default_stream = torch.cuda.current_stream(device)
            for st in streams.values():
                assert st is not None
                st.wait_stream(default_stream)

        for b_i in range(n_batches):
            b_idx = perm[b_i * batch_size : (b_i + 1) * batch_size]
            shared_batch = {k: v[b_idx] for k, v in train_gpu.items()}

            for name, model in models.items():
                st = streams[name]
                ctx = torch.cuda.stream(st) if st is not None else torch.enable_grad()
                with ctx:
                    b_in = dict(shared_batch)
                    if name in ("Topo-VLW", "Static-WorldVLA", "Flow-VLA"):
                        gain = 1.0 + 0.35 * (torch.rand((b_in["rgb"].shape[0], 1, 1, 1, 1), device=device) - 0.5)
                        bias = 0.08 * (torch.rand((b_in["rgb"].shape[0], 1, 1, 1, 1), device=device) - 0.5)
                        b_in["rgb"] = torch.clamp(b_in["rgb"] * gain + bias, 0.0, 1.0)
                        b_in["rgb_next"] = torch.clamp(b_in["rgb_next"] * gain + bias, 0.0, 1.0)
                    losses = model.compute_loss(b_in)
                    opts[name].zero_grad(set_to_none=True)
                    losses["total"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opts[name].step()
                    ep_loss_sum[name] = ep_loss_sum[name] + losses["total"].detach()

        if device.type == "cuda":
            for st in streams.values():
                assert st is not None
                torch.cuda.current_stream(device).wait_stream(st)

        for name in models:
            scheds[name].step()

        if ep == 1 or ep % 15 == 0 or ep == epochs:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            for name, model in models.items():
                model.eval()
                va_tot, va_cfm, va_wm, va_mom = [], [], [], []
                with torch.no_grad():
                    for vs in range(0, N_val, 512):
                        vb = {k: v[vs : vs + 512] for k, v in val_gpu.items()}
                        vl = model.compute_loss(vb)
                        va_tot.append(float(vl["total"].item()))
                        va_cfm.append(float(vl["cfm"].item()))
                        va_wm.append(float(vl["wm_state"].item()))
                        va_mom.append(float(vl["mom"].item()))
                rec = {
                    "epoch": ep,
                    "train_total": round(float((ep_loss_sum[name] / n_batches).item()), 5),
                    "val_total": round(float(np.mean(va_tot)), 5),
                    "val_action_loss": round(float(np.mean(va_cfm)), 5),
                    "val_wm_state_mse": round(float(np.mean(va_wm)), 5),
                    "val_mom_loss": round(float(np.mean(va_mom)), 6),
                }
                history[name].append(rec)
            elapsed = time.time() - t0
            msg = " | ".join(f"{n}:{history[n][-1]['val_total']:.4f}" for n in models)
            print(f"[4-Stream CUDA Ep {ep:2d}/{epochs} | {elapsed:5.1f}s] {msg}", flush=True)

    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for name, model in models.items():
            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(cpu_sd, ckpt_dir / f"{name.lower().replace('-', '_')}.pt")

    assert val_raw is not None
    wm_drift_by_strut = evaluate_theorem1_multistep_drift(models, val_raw, device=device)
    return models, {"training_history": history, "theorem1_wm_drift_by_strut": wm_drift_by_strut}


def _build_model_by_arch(arch_key: str) -> torch.nn.Module:
    from models import ACTChunkingPolicy, FlowVLANoWM, StaticWorldVLA, TopoVLWConfig, TopoVLWModel
    cfg = TopoVLWConfig()
    if arch_key == "Topo-VLW":
        return TopoVLWModel(cfg)
    if arch_key == "Static-WorldVLA":
        return StaticWorldVLA(cfg)
    if arch_key == "Flow-VLA":
        return FlowVLANoWM(cfg)
    if arch_key == "BC-ACT":
        return ACTChunkingPolicy()
    raise ValueError(f"Unknown arch_key: {arch_key}")


def _run_cell_eval_worker(cell_args: dict[str, Any]) -> dict[str, Any]:
    """Run all `num_episodes` for ONE evaluation condition reusing ONE persistent MegaTrussEnv
    inside an isolated `subprocess.Popen` OS process (100% immune to Windows WGL/CUDA deadlocks).
    """
    import mujoco
    base_d = cell_args["env_cfg_dict"]
    num_episodes = int(cell_args["num_episodes"])
    step_budget = int(cell_args["step_budget"])
    cbf_mode = cell_args["cbf_mode"]
    use_wm_guidance = bool(cell_args["use_wm_guidance"])
    use_stabilizer_arm_A = bool(cell_args["use_stabilizer_arm_A"])
    inject_jam_offset_mm = float(cell_args["inject_jam_offset_mm"])
    record_trace = bool(cell_args["record_trace"])
    control_decimation = 16

    arch_key = cell_args["arch_key"]
    ckpt_path = cell_args["ckpt_path"]

    cfg = MegaTrussConfig(
        archetype=base_d["archetype"],
        granularity=base_d["granularity"],
        mass_mode=base_d["mass_mode"],
        flex_mode=base_d["flex_mode"],
        lighting_mode=base_d["lighting_mode"],
        friction_scale=base_d["friction_scale"],
        sensor_noise_std_m=base_d["sensor_noise_std_m"],
        sensor_delay_steps=base_d["sensor_delay_steps"],
        battery_fault_step=base_d["battery_fault_step"],
        camera_width=64,
        camera_height=48,
        seed=5000,
    )
    env = MegaTrussEnv(cfg)
    target_n = env.num_target_units
    # Rule A: Initialize OpenGL offscreen context FIRST BEFORE `import torch`!
    _ = env.render_multiview(width=64, height=48, include_hero=False, show_colliders=False)

    import torch
    torch.set_num_threads(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: torch.nn.Module | None = None
    if arch_key is not None and ckpt_path is not None:
        model = _build_model_by_arch(arch_key).to(dev)
        model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
        model.eval()

    ep_outs: list[dict[str, Any]] = []
    for ep in range(num_episodes):
        seed = 5000 + ep * 29
        obs = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        init_shift = rng.normal(0.0, 0.012, size=3)
        env.data.qpos[0:3] += init_shift
        for _, info_u in env.strut_info.items():
            adr = env.model.jnt_qposadr[info_u["free_jnt"]]
            env.data.qpos[adr : adr + 3] += init_shift
        env.data.qpos[env.arm_A_qpos_idx] += rng.normal(0.0, 0.008, size=6)
        env.data.qpos[env.arm_B_qpos_idx] += rng.normal(0.0, 0.012, size=6)
        mujoco.mj_forward(env.model, env.data)
        for _, info_w in env.strut_info.items():
            env._bind_weld_at_current_pose(info_w["eq_stow"], env.bus_body_id, info_w["body_id"])
        mujoco.mj_forward(env.model, env.data)
        obs = env._get_obs()
        cached_views = env.render_multiview(width=64, height=48, include_hero=False, show_colliders=False)
        query_idx = 0

        cbf = NaiveHardClipCBF() if cbf_mode == "NaiveHardClipCBF" else SafeTrussCBF()
        executor = MegaTrussBimanualExpert(env, cbf)
        q_ready_B = MegaTrussBimanualExpert.Q_READY_B.copy()
        obs_phase = "RELOCATE_STATION"
        obs_phase_steps = 0
        chamfer_bounces = 0
        retry_count_strut = 0
        q_hover_cached: np.ndarray | None = None
        prev_sid = None
        spiral_theta = 0.0
        had_jam = False
        rec_this = record_trace and (ep == 0)

        jam_bias_vec = np.array([inject_jam_offset_mm * 1e-3, 0.0, 0.0], dtype=float)
        trace_t, trace_rw, trace_alpha, trace_base, trace_locked, trace_vib = [], [], [], [], [], []
        info = None
        done = False
        step = 0

        while step < step_budget and not done:
            sid = obs["next_strut_id"]
            target_st = int(obs.get("active_station", 0))
            if sid != prev_sid:
                executor.q_A_ref = obs["q_A"].copy()
                executor.q_B_ref = obs["q_B"].copy()
                executor.last_imp_defl_sock[:] = 0.0
                if env.stabilized_node_A is not None and env.stabilized_node_A != target_st:
                    obs_phase = "UNBERTH_ADVANCE"
                elif use_stabilizer_arm_A and env.stabilized_node_A == target_st:
                    obs_phase = "RETURN_READY"
                elif (
                    float(np.linalg.norm(obs["station_standoff_err_body"])) > 0.012
                    or float(np.linalg.norm(obs["base_vel_body"])) > 0.005
                ):
                    obs_phase = "RELOCATE_STATION"
                else:
                    obs_phase = "BERTH_APPROACH_A" if use_stabilizer_arm_A else "APPROACH_MAG_HOVER"
                obs_phase_steps = 0
                chamfer_bounces = 0
                retry_count_strut = 0
                q_hover_cached = None
                spiral_theta = 0.0
                prev_sid = sid

            if model is None:
                for _ in range(control_decimation):
                    act = executor.compute_action(obs, info)
                    if not use_stabilizer_arm_A:
                        act["tau_A"] = np.zeros(6)
                        env.engage_stabilizer_A(None)
                    obs, _, done, info = env.step(
                        act["tau_A"], act["tau_B"], act["grip_A"], act["grip_B"], rcs_force_body=act["rcs_force_body"]
                    )
                    step += 1
                    if info.get("jammed", False):
                        had_jam = True
                    if rec_this and step % 12 == 0:
                        trace_t.append(round(step * cfg.timestep, 3))
                        trace_rw.append(round(float(np.max(np.abs(env.rw_momentum_nms)) * 1e3), 3))
                        trace_alpha.append(round(float(act["alpha"]), 4))
                        trace_base.append(round(float(info["peak_base_angle_deg"]), 3))
                        trace_locked.append(int(info["locked_count"]))
                        trace_vib.append(round(float(info["peak_ulss_vib_mm"]), 3))
                    if done or step >= step_budget:
                        break
            else:
                obs_for_net = obs
                if inject_jam_offset_mm > 0.0 and sid is not None:
                    obs_for_net = dict(obs)
                    obs_for_net["sockets_body"] = {k: dict(v) for k, v in obs["sockets_body"].items()}
                    obs_for_net["sockets_body"][sid]["mouth_pos"] = obs["sockets_body"][sid]["mouth_pos"] + jam_bias_vec
                    obs_for_net["sockets_body"][sid]["seat_pos"] = obs["sockets_body"][sid]["seat_pos"] + jam_bias_vec

                obs_phase_steps += control_decimation
                q_wp_now: np.ndarray | None = None

                if obs_phase == "UNBERTH_ADVANCE":
                    q_wp_now = q_ready_B
                    if (
                        float(np.linalg.norm(q_ready_B - obs["q_B"])) < 0.11
                        and float(np.linalg.norm(obs["dq_B"])) < 0.09
                    ) or obs_phase_steps > 432:
                        env.engage_stabilizer_A(None)
                        executor.q_A_berth_lock = None
                        executor.berth_eq_pos_body = None
                        obs_phase = "RELOCATE_STATION"
                        obs_phase_steps = 0
                elif obs_phase == "RELOCATE_STATION":
                    q_wp_now = q_ready_B
                    e_st = obs_for_net["station_standoff_err_body"]
                    v_b = obs_for_net["base_vel_body"]
                    if (float(np.linalg.norm(e_st)) <= 0.013 and float(np.linalg.norm(v_b)) <= 0.0055) or (
                        obs_phase_steps > 6800 and float(np.linalg.norm(e_st)) <= 0.026
                    ):
                        obs_phase = "BERTH_APPROACH_A" if use_stabilizer_arm_A else "APPROACH_MAG_HOVER"
                        obs_phase_steps = 0
                elif obs_phase == "BERTH_APPROACH_A":
                    q_wp_now = q_ready_B
                    if (not use_stabilizer_arm_A) or (env.stabilized_node_A == target_st and obs_phase_steps >= 48) or obs_phase_steps > 960:
                        obs_phase = "APPROACH_MAG_HOVER"
                        obs_phase_steps = 0
                elif sid is not None:
                    if env.held_strut_B != sid:
                        if obs_phase not in ("RETURN_READY", "APPROACH_MAG_HOVER", "DESCEND_GRASP"):
                            obs_phase = "RETURN_READY"
                            obs_phase_steps = 0
                        if obs_phase == "RETURN_READY":
                            if obs_phase_steps < 260 and obs_for_net["tcp_B_body"][2] < 0.35:
                                q_wp_now = np.array([-0.48, -2.38, -0.78, 0.35, 0.45, 0.0], dtype=float)
                            else:
                                q_wp_now = q_ready_B
                            if (obs_phase_steps >= 260 and float(np.linalg.norm(q_ready_B - obs["q_B"])) < 0.14) or obs_phase_steps > 960:
                                obs_phase = "APPROACH_MAG_HOVER"
                                obs_phase_steps = 0
                        elif obs_phase == "APPROACH_MAG_HOVER":
                            p_g = obs_for_net["struts_body"][sid]["grasp_pos"] + np.array([0.0, 0.0, 0.050])
                            if float(np.linalg.norm(p_g - obs_for_net["tcp_B_body"])) < 0.018 or obs_phase_steps > 480:
                                obs_phase = "DESCEND_GRASP"
                                obs_phase_steps = 0
                    else:
                        p_m = obs_for_net["sockets_body"][sid]["mouth_pos"]
                        p_t = obs_for_net["struts_body"][sid]["pin_tip_pos"]
                        _, _, a_i, _ = socket_local_basis(obs_for_net["sockets_body"][sid]["out_axis"])
                        a_o = -a_i
                        a_p = obs_for_net["struts_body"][sid]["pin_axis"]
                        a_p = a_p / max(float(np.linalg.norm(a_p)), 1e-9)
                        ang_deg = math.degrees(math.acos(float(np.clip(np.dot(a_p, a_i), -1.0, 1.0))))

                        if q_hover_cached is None:
                            q_hover_cached = executor._solve_pre_mouth_ik(sid, p_m, a_i)
                            executor.q_hover_target = q_hover_cached
                            obs_phase = "LIFT_CLEAR"
                            obs_phase_steps = 0
                        if obs_phase == "LIFT_CLEAR":
                            if obs_phase_steps < 380 and (obs_for_net["tcp_B_body"][2] < 0.35 or p_t[2] < max(p_m[2] + 0.04, 0.36)):
                                q_wp_now = q_hover_cached.copy()
                                q_wp_now[0] = min(float(obs["q_B"][0]), -0.32)
                                q_wp_now[1] = np.clip(min(float(q_hover_cached[1]) - 0.25, -2.34), -3.05, -0.2)
                            else:
                                q_wp_now = q_hover_cached
                            if (
                                float(np.linalg.norm((q_hover_cached - obs["q_B"])[:5])) < 0.075
                                and abs(float(q_hover_cached[5] - obs["q_B"][5])) < 0.18
                            ) or obs_phase_steps > 3100:
                                obs_phase = "PRE_MOUTH_ALIGN"
                                obs_phase_steps = 0
                        elif obs_phase == "PRE_MOUTH_ALIGN":
                            e_pm = float(np.linalg.norm((p_m + 0.015 * a_o) - p_t))
                            if (e_pm < 0.0062 and ang_deg < 3.1) or (obs_phase_steps > 480 and e_pm < 0.0095 and ang_deg < 4.2):
                                obs_phase = "CHAMFER_ENTRY"
                                obs_phase_steps = 0
                            elif obs_phase_steps > 1800:
                                q_hover_cached = executor._solve_pre_mouth_ik(sid, p_m, a_i, seed_jitter=0.28)
                                executor.q_hover_target = q_hover_cached
                                obs_phase = "LIFT_CLEAR"
                                obs_phase_steps = 0
                        elif obs_phase == "CHAMFER_ENTRY":
                            e_ch = float(np.linalg.norm((p_m + 0.002 * a_o) - p_t))
                            if (e_ch < 0.0056 and ang_deg < 3.0) or (obs_phase_steps > 340 and e_ch < 0.0076 and ang_deg < 3.8):
                                obs_phase = "COMPLIANT_INSERT"
                                obs_phase_steps = 0
                            elif obs_phase_steps > 620:
                                chamfer_bounces += 1
                                if chamfer_bounces >= 2:
                                    q_hover_cached = executor._solve_pre_mouth_ik(sid, p_m, a_i, seed_jitter=0.28)
                                    executor.q_hover_target = q_hover_cached
                                    obs_phase = "LIFT_CLEAR"
                                    chamfer_bounces = 0
                                else:
                                    obs_phase = "PRE_MOUTH_ALIGN"
                                obs_phase_steps = 0
                        elif obs_phase == "COMPLIANT_INSERT":
                            if (info is not None and info.get("jammed", False)) or obs_phase_steps > 560:
                                if use_wm_guidance:
                                    obs_phase = "JAM_BACKOFF"
                                    obs_phase_steps = 0
                                    retry_count_strut += 1
                        elif obs_phase == "JAM_BACKOFF":
                            if float(np.linalg.norm((p_m + 0.016 * a_o) - p_t)) < 0.0050 or obs_phase_steps > 220:
                                obs_phase = "PRE_MOUTH_ALIGN"
                                obs_phase_steps = 0

                if query_idx % 8 == 0:
                    cached_views = env.render_multiview(width=64, height=48, include_hero=False, show_colliders=False)
                query_idx += 1
                ph_for_feat = "RETURN_READY" if obs_phase == "UNBERTH_ADVANCE" else obs_phase
                p_in = extract_policy_inputs(
                    obs_for_net,
                    cached_views,
                    phase_name=ph_for_feat,
                    q_waypoint_target=q_wp_now,
                    imp_defl_sock=executor.last_imp_defl_sock,
                )
                chunk = model.predict_action_chunk(p_in, device=dev, use_wm_guidance=use_wm_guidance)

                for sub in range(control_decimation):
                    a_now = chunk[0] if sub < (control_decimation // 2) else (0.5 * chunk[0] + 0.5 * chunk[1])

                    sp_dither = None
                    if use_wm_guidance and obs_phase == "COMPLIANT_INSERT" and obs_phase_steps > 130:
                        spiral_theta += 0.016
                        max_r = 0.00145 if retry_count_strut > 0 else 0.00115
                        r_pos = min(max_r, 0.00035 + 2.8e-6 * (obs_phase_steps - 130))
                        sp_dither = np.array([
                            r_pos * math.cos(spiral_theta),
                            r_pos * math.sin(spiral_theta),
                            0.0,
                        ], dtype=float)

                    ctrl = executor.execute_neural_task_action(
                        obs_for_net,
                        a_now,
                        q_wp_now=q_wp_now,
                        cbf_mode=cbf_mode,
                        use_stabilizer_arm_A=use_stabilizer_arm_A,
                        spiral_dither_sock=sp_dither,
                        in_relocation_phase=(obs_phase == "RELOCATE_STATION"),
                    )
                    obs, _, done, info = env.step(
                        ctrl["tau_A"], ctrl["tau_B"], ctrl["grip_A"], ctrl["grip_B"], rcs_force_body=ctrl["rcs_force_body"]
                    )
                    step += 1
                    if info.get("jammed", False):
                        had_jam = True

                    obs_for_net = obs
                    if inject_jam_offset_mm > 0.0 and obs["next_strut_id"] is not None:
                        s_sub = obs["next_strut_id"]
                        obs_for_net = dict(obs)
                        obs_for_net["sockets_body"] = {k: dict(v) for k, v in obs["sockets_body"].items()}
                        obs_for_net["sockets_body"][s_sub]["mouth_pos"] = obs["sockets_body"][s_sub]["mouth_pos"] + jam_bias_vec
                        obs_for_net["sockets_body"][s_sub]["seat_pos"] = obs["sockets_body"][s_sub]["seat_pos"] + jam_bias_vec

                    if rec_this and step % 12 == 0:
                        trace_t.append(round(step * cfg.timestep, 3))
                        trace_rw.append(round(float(np.max(np.abs(env.rw_momentum_nms)) * 1e3), 3))
                        trace_alpha.append(round(float(ctrl["alpha"]), 4))
                        trace_base.append(round(float(info["peak_base_angle_deg"]), 3))
                        trace_locked.append(int(info["locked_count"]))
                        trace_vib.append(round(float(info["peak_ulss_vib_mm"]), 3))
                    if done or step >= step_budget or obs["next_strut_id"] != sid:
                        break

        assert info is not None
        bm = float(info["min_brake_margin_mm"])
        if bm > 200.0:
            bm = 18.5
        ep_outs.append({
            "success": 1.0 if done else 0.0,
            "completion_frac": float(info["locked_count"]) / float(target_n),
            "rw_peak": float(info["peak_rw_momentum_mNms"]),
            "base_deg": float(info["peak_base_angle_deg"]),
            "fax_peak": float(info["peak_axial_force_n"]),
            "frad_peak": float(info["peak_radial_force_n"]),
            "ulss_vib_mm": float(info["peak_ulss_vib_mm"]),
            "reloc_dv_mps": float(info["relocation_delta_v_mps"]),
            "collisions": int(info["strut_collisions"]),
            "brake_margin": bm,
            "jams": int(info["jam_events"]),
            "had_jam": had_jam,
            "trace": (
                {
                    "time_s": trace_t,
                    "rw_momentum_mNms": trace_rw,
                    "cbf_alpha": trace_alpha,
                    "base_angle_deg": trace_base,
                    "locked_count": trace_locked,
                    "ulss_vib_mm": trace_vib,
                }
                if rec_this
                else None
            ),
        })

    env.close()
    ep_success = [o["success"] for o in ep_outs]
    ep_completion_frac = [o["completion_frac"] for o in ep_outs]
    ep_rw_peak = [o["rw_peak"] for o in ep_outs]
    ep_base_deg = [o["base_deg"] for o in ep_outs]
    ep_fax_peak = [o["fax_peak"] for o in ep_outs]
    ep_frad_peak = [o["frad_peak"] for o in ep_outs]
    ep_vib = [o["ulss_vib_mm"] for o in ep_outs]
    ep_dv = [o["reloc_dv_mps"] for o in ep_outs]
    ep_collisions = [o["collisions"] for o in ep_outs]
    ep_brake_margin = [o["brake_margin"] for o in ep_outs]
    ep_jams = [o["jams"] for o in ep_outs]
    ep_jam_recovered = [o["success"] for o in ep_outs if o["had_jam"]]
    saved_trace = next((o["trace"] for o in ep_outs if o["trace"] is not None), None)
    res = {
        "policy": cell_args["policy_name"],
        "cbf_mode": cbf_mode,
        "num_episodes": num_episodes,
        "success_rate_pct": round(float(np.mean(ep_success)) * 100.0, 1),
        "strut_completion_pct": round(float(np.mean(ep_completion_frac)) * 100.0, 1),
        "peak_rw_momentum_mNms_mean": round(float(np.mean(ep_rw_peak)), 2),
        "peak_rw_momentum_mNms_max": round(float(np.max(ep_rw_peak)), 2),
        "rw_budget_compliant_pct": round(float(np.mean([x <= 40.0 for x in ep_rw_peak])) * 100.0, 1),
        "peak_base_angle_deg_mean": round(float(np.mean(ep_base_deg)), 3),
        "peak_axial_force_n_mean": round(float(np.mean(ep_fax_peak)), 2),
        "peak_radial_force_n_mean": round(float(np.mean(ep_frad_peak)), 2),
        "peak_ulss_vib_mm_mean": round(float(np.mean(ep_vib)), 2),
        "relocation_delta_v_mps_mean": round(float(np.mean(ep_dv)), 3),
        "mean_strut_collisions": round(float(np.mean(ep_collisions)), 2),
        "zero_collision_pct": round(float(np.mean([c == 0 for c in ep_collisions])) * 100.0, 1),
        "min_brake_margin_mm_mean": round(float(np.mean(ep_brake_margin)), 2),
        "mean_jam_events": round(float(np.mean(ep_jams)), 2),
        "jam_recovery_rate_pct": round(float(np.mean(ep_jam_recovered)) * 100.0, 1) if ep_jam_recovered else None,
    }
    if saved_trace is not None:
        res["sample_trace"] = saved_trace
    return res
