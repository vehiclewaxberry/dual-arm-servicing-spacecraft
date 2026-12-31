"""Parallel Subprocess-Sharded Multi-Archetype & Multi-Granularity Mega-Truss Dataset Collector.

Collects 24 closed-loop 500 Hz episodes across all 3 Half-Built 10m+ Ultra-Large Space Truss
Archetypes (`APERTURE_BACKPLANE 9.8m`, `SSPS_BEAM 12.6m`, `ORBITAL_HUB 10.4m`) and all 3 Assembly
Granularities (`HYBRID`, `SUBMODULE`, `PIECE_PART`), recording:
  - 3 onboard RGB views (`cam_bus_overview`, `cam_wrist_A`, `cam_wrist_B`, `64x48`);
  - 73-D canonical socket-frame & relative-navigation proprioception (`STATE_DIM=73`, zero stage-index leak);
  - 8-node dual-scale mega-truss graph `(node_feats 8x6, adj 8x8, graph_phys 5)`;
  - 13-D canonical multi-station action chunks (`ACTION_DIM=13`, `CHUNK_HORIZON=8`);
  - Coupled spacecraft + ULSS angular momentum & RW400 momentum for Theorem 1 supervision.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_PKG_ROOT = _Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PKG_ROOT))


import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import mujoco
import numpy as np

from controllers import MegaTrussBimanualExpert, SafeTrussCBF
from orbital_truss_env import MegaTrussConfig, MegaTrussEnv
from orbital_truss_env.features import ACTION_DIM, CHUNK_HORIZON, extract_policy_inputs


EPISODE_CURRICULUM: list[tuple[str, str]] = [
    ("APERTURE_BACKPLANE", "HYBRID"),
    ("SSPS_BEAM", "HYBRID"),
    ("ORBITAL_HUB", "HYBRID"),
    ("APERTURE_BACKPLANE", "SUBMODULE"),
    ("APERTURE_BACKPLANE", "PIECE_PART"),
    ("SSPS_BEAM", "SUBMODULE"),
]


def _bias_socket_obs(obs: dict[str, Any], sid: int | None, bias_vec: np.ndarray) -> dict[str, Any]:
    if sid is None or float(np.linalg.norm(bias_vec)) < 1e-7:
        return obs
    out = dict(obs)
    out["sockets_body"] = {k: dict(v) for k, v in obs["sockets_body"].items()}
    out["sockets_body"][sid]["mouth_pos"] = obs["sockets_body"][sid]["mouth_pos"] + bias_vec
    out["sockets_body"][sid]["seat_pos"] = obs["sockets_body"][sid]["seat_pos"] + bias_vec
    return out


def run_shard(
    ep_indices: list[int],
    out_shard_npz: Path,
    control_decimation: int = 16,
    max_steps_default: int = 34000,
) -> None:
    buf: dict[str, list[np.ndarray | float | int]] = {
        "rgb": [], "state": [], "lang": [], "node_feats": [], "adj": [],
        "graph_phys": [], "sys_angmom": [], "rw_mom": [], "action_chunk": [],
        "rgb_next": [], "state_next": [], "node_feats_next": [], "adj_next": [],
        "graph_phys_next": [], "sys_angmom_next": [], "rw_mom_next": [],
        "jam_label": [], "progress_target": [], "strut_id": [],
        "ep_id": [], "seq_t": [],
    }
    succ = 0
    locked_counts: list[int] = []
    q_ready_B = MegaTrussBimanualExpert.Q_READY_B.astype(np.float32)

    # Cache persistent environments per `(archetype, granularity)` inside worker so only 1 WGL context is active at a time
    for ep in ep_indices:
        arch, gran = EPISODE_CURRICULUM[ep % len(EPISODE_CURRICULUM)]
        seed = 1000 + ep * 23
        rng = np.random.default_rng(seed)
        f_scale = float(rng.uniform(0.86, 1.18))
        flex_m = "SEVERE_WHIP" if (ep % 6 == 5) else "NOMINAL_FLEX"

        cfg = MegaTrussConfig(
            archetype=arch,
            granularity=gran,
            flex_mode=flex_m,
            friction_scale=f_scale,
            camera_width=64,
            camera_height=48,
            seed=seed,
        )
        env = MegaTrussEnv(cfg)
        obs = env.reset(seed=seed)
        # Randomize orbital stand-off start & initial joint angles slightly
        init_shift = rng.normal(0.0, 0.015, size=3)
        env.data.qpos[0:3] += init_shift
        for idx_u, (_, info_u) in enumerate(env.strut_info.items()):
            adr = env.model.jnt_qposadr[info_u["free_jnt"]]
            env.data.qpos[adr : adr + 3] += init_shift
        env.data.qpos[env.arm_A_qpos_idx] += rng.normal(0.0, 0.008, size=6)
        env.data.qpos[env.arm_B_qpos_idx] += rng.normal(0.0, 0.012, size=6)
        mujoco.mj_forward(env.model, env.data)
        for uid_w, info_w in env.strut_info.items():
            env._bind_weld_at_current_pose(info_w["eq_stow"], env.bus_body_id, info_w["body_id"])
        mujoco.mj_forward(env.model, env.data)
        obs = env._get_obs()

        expert = MegaTrussBimanualExpert(env, SafeTrussCBF())
        use_bias_ep = (ep % 2 == 1)
        strut_biases = {
            s: (rng.normal(0.0, 0.00075, size=3) if use_bias_ep else np.zeros(3))
            for s in range(1, env.num_target_units + 1)
        }

        ep_frames: list[dict[str, Any]] = []
        ep_actions: list[np.ndarray] = []
        ep_jam_flags: list[float] = []
        ep_prog: list[float] = []
        ep_sids: list[int] = []
        ep_is_terminal: list[bool] = []

        info = None
        done = False
        cached_views = env.render_multiview(width=64, height=48, include_hero=False, show_colliders=False)
        frame_idx = 0
        step = 0
        max_steps = 38000 if gran == "PIECE_PART" else max_steps_default

        while step < max_steps and not done:
            sid_now = obs["next_strut_id"]
            b_vec = strut_biases.get(int(sid_now or 1), np.zeros(3))
            obs_b = _bias_socket_obs(obs, sid_now, b_vec)

            act = expert.compute_action(obs_b, info)
            ph_now = act["phase"]
            if ph_now in ("RELOCATE_STATION", "BERTH_APPROACH_A", "RETURN_READY", "UNBERTH_ADVANCE"):
                q_wp = q_ready_B
            elif ph_now == "LIFT_CLEAR" and expert.q_hover_target is not None:
                sid_c = int(sid_now or 1)
                p_m = obs_b["sockets_body"][sid_c]["mouth_pos"]
                p_t = obs_b["struts_body"][sid_c]["pin_tip_pos"]
                if expert.phase_steps < 300 and p_t[2] < max(p_m[2] + 0.04, 0.34):
                    q_wp = expert.q_hover_target.copy().astype(np.float32)
                    q_wp[1] = np.clip(q_wp[1] - 0.30, -3.05, -0.2)
                else:
                    q_wp = expert.q_hover_target.astype(np.float32)
            else:
                q_wp = None

            if frame_idx % 4 == 0:
                cached_views = env.render_multiview(width=64, height=48, include_hero=False, show_colliders=False)
            frame_idx += 1
            p_in = extract_policy_inputs(
                obs_b, cached_views, phase_name=ph_now, q_waypoint_target=q_wp, imp_defl_sock=act["imp_defl_sock"]
            )
            p_in["rgb_u8"] = np.clip(p_in["rgb"] * 255.0, 0, 255).astype(np.uint8)
            a_vec = act["task_action_13d"].astype(np.float32)
            assert a_vec.shape == (ACTION_DIM,)

            ep_frames.append(p_in)
            ep_actions.append(a_vec)
            ep_sids.append(int(sid_now or env.num_target_units))
            ep_is_terminal.append(
                ph_now in ("BERTH_APPROACH_A", "DESCEND_GRASP", "PRE_MOUTH_ALIGN", "CHAMFER_ENTRY", "COMPLIANT_INSERT", "JAM_BACKOFF")
            )

            jam_any = 0.0
            for sub in range(control_decimation):
                if sub > 0:
                    obs_b = _bias_socket_obs(obs, obs["next_strut_id"], strut_biases.get(int(obs["next_strut_id"] or 1), np.zeros(3)))
                    act = expert.compute_action(obs_b, info)
                obs, _, done, info = env.step(
                    act["tau_A"], act["tau_B"], act["grip_A"], act["grip_B"], rcs_force_body=act["rcs_force_body"]
                )
                step += 1
                ins = info.get("insertion", {})
                if (
                    info.get("jammed", False)
                    or float(ins.get("radial_force_n", 0.0)) > 3.8
                    or float(np.linalg.norm(act["imp_defl_sock"][:2])) > 0.0020
                ):
                    jam_any = 1.0
                if done:
                    break

            ins = info.get("insertion", {}) if info else {}
            d_bonus = min(1.0, float(ins.get("depth_mm", 0.0)) / 13.0) * 0.85
            ep_jam_flags.append(jam_any)
            ep_prog.append((float(len(env.locked_struts)) + d_bonus) / float(env.num_target_units))

        locked_n = len(env.locked_struts)
        target_n = env.num_target_units
        locked_counts.append(locked_n)
        if done:
            succ += 1
        print(f"  [Shard Ep {ep:2d} | {arch:18s} | {gran:10s}] done={done} locked={locked_n}/{target_n} steps={step}", flush=True)

        if locked_n >= target_n - 1:
            T = len(ep_frames)
            for t in range(0, max(1, T - CHUNK_HORIZON - 1), 1):
                if (not ep_is_terminal[t]) and (t % 2 == 1):
                    continue
                t_next = min(T - 1, t + CHUNK_HORIZON)
                chunk_acts = np.stack(ep_actions[t : t + CHUNK_HORIZON], axis=0)
                if chunk_acts.shape[0] < CHUNK_HORIZON:
                    pad = np.repeat(chunk_acts[-1:], CHUNK_HORIZON - chunk_acts.shape[0], axis=0)
                    chunk_acts = np.concatenate([chunk_acts, pad], axis=0)
                f0 = ep_frames[t]
                f1 = ep_frames[t_next]
                buf["rgb"].append(f0["rgb_u8"])
                buf["state"].append(f0["state"])
                buf["lang"].append(f0["lang"])
                buf["node_feats"].append(f0["node_feats"])
                buf["adj"].append(f0["adj"])
                buf["graph_phys"].append(f0["graph_phys"])
                buf["sys_angmom"].append(f0["sys_angmom"])
                buf["rw_mom"].append(f0["rw_mom"])
                buf["action_chunk"].append(chunk_acts)
                buf["rgb_next"].append(f1["rgb_u8"])
                buf["state_next"].append(f1["state"])
                buf["node_feats_next"].append(f1["node_feats"])
                buf["adj_next"].append(f1["adj"])
                buf["graph_phys_next"].append(f1["graph_phys"])
                buf["sys_angmom_next"].append(f1["sys_angmom"])
                buf["rw_mom_next"].append(f1["rw_mom"])
                buf["jam_label"].append(float(max(ep_jam_flags[t : t_next + 1])))
                buf["progress_target"].append(float(ep_prog[t_next]))
                buf["strut_id"].append(int(ep_sids[t]))
                buf["ep_id"].append(int(ep))
                buf["seq_t"].append(int(t))

        env.close()

    int_keys = {"strut_id", "ep_id", "seq_t"}
    packed = {
        k: np.asarray(v, dtype=(np.uint8 if "rgb" in k else (np.int32 if k in int_keys else np.float32)))
        for k, v in buf.items()
    }
    packed["meta_succ"] = np.array([succ], dtype=np.int32)
    packed["meta_locked"] = np.asarray(locked_counts, dtype=np.int32)
    out_shard_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_shard_npz, **packed)


def collect_megatruss_dataset(
    out_path: Path | str,
    num_episodes: int = 24,
    control_decimation: int = 16,
    max_steps: int = 34000,
    num_workers: int = 5,
) -> dict[str, Any]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent.parent
    shard_dir = out_path.parent / "_megatruss_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    shards = [list(range(w, num_episodes, num_workers)) for w in range(num_workers)]
    shards = [s for s in shards if s]

    env_vars = os.environ.copy()
    env_vars["PYTHONPATH"] = str(root)
    env_vars.pop("CUDA_VISIBLE_DEVICES", None)

    procs = []
    shard_files = []
    for idx, ep_list in enumerate(shards):
        sf = shard_dir / f"shard_{idx}.npz"
        shard_files.append(sf)
        ep_arg = ",".join(str(x) for x in ep_list)
        cmd = [
            sys.executable, "-u", "-B", str(Path(__file__).resolve()),
            "--worker-eps", ep_arg,
            "--worker-out", str(sf),
            "--decim", str(control_decimation),
            "--max-steps", str(max_steps),
        ]
        procs.append(subprocess.Popen(cmd, env=env_vars))

    for p in procs:
        rc = p.wait()
        assert rc == 0, f"Dataset shard worker failed with exit code {rc}"

    merged: dict[str, list[np.ndarray]] = {}
    total_succ = 0
    all_locked: list[int] = []
    for sf in shard_files:
        with np.load(sf) as d:
            total_succ += int(d["meta_succ"][0])
            all_locked.extend(int(x) for x in d["meta_locked"])
            if d["state"].shape[0] > 0:
                for k in d.files:
                    if not k.startswith("meta_"):
                        merged.setdefault(k, []).append(d[k])

    arrays = {k: np.concatenate(v, axis=0) for k, v in merged.items()}
    np.savez_compressed(out_path, **arrays)
    summary = {
        "out_path": str(out_path),
        "num_episodes": num_episodes,
        "successful_episodes": total_succ,
        "locked_counts": all_locked,
        "num_samples": int(arrays["state"].shape[0]),
        "elapsed_s": round(time.time() - t_start, 2),
    }
    print("Saved multi-archetype MegaTruss dataset:", summary, flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-eps", type=str, default="")
    ap.add_argument("--worker-out", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--num-episodes", type=int, default=24)
    ap.add_argument("--num-workers", type=int, default=5)
    ap.add_argument("--decim", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=34000)
    args = ap.parse_args()

    if args.worker_eps:
        eps = [int(x) for x in args.worker_eps.split(",") if x.strip()]
        run_shard(eps, Path(args.worker_out), control_decimation=args.decim, max_steps_default=args.max_steps)
    else:
        default_out = Path(__file__).resolve().parent / "data" / "megatruss_episodes.npz"
        collect_megatruss_dataset(
            Path(args.out) if args.out else default_out,
            num_episodes=args.num_episodes,
            control_decimation=args.decim,
            max_steps=args.max_steps,
            num_workers=args.num_workers,
        )
