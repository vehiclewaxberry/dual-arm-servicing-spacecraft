"""Step 2 Verification: Closed-Loop Multi-Station Expert across All 3 ULSS Archetypes & All 3 Granularities."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_PKG_ROOT = _Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PKG_ROOT))


from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from controllers import MegaTrussBimanualExpert, SafeTrussCBF
from orbital_truss_env import MegaTrussConfig, MegaTrussEnv


def run_case(archetype: str, granularity: str, flex_mode: str = "NOMINAL_FLEX") -> None:
    t0 = time.time()
    cfg = MegaTrussConfig(archetype=archetype, granularity=granularity, flex_mode=flex_mode, seed=101)
    env = MegaTrussEnv(cfg)
    obs = env.reset()
    expert = MegaTrussBimanualExpert(env, SafeTrussCBF())
    info = None
    max_steps = 38000 if granularity == "PIECE_PART" else 28000
    for step_i in range(max_steps):
        act = expert.compute_action(obs, info)
        obs, _, done, info = env.step(
            act["tau_A"], act["tau_B"], act["grip_A"], act["grip_B"], rcs_force_body=act["rcs_force_body"]
        )
        if step_i > 0 and step_i % 6000 == 0:
            print(
                f"    .. [{archetype}/{granularity}] step={step_i} phase={act['phase']} sid={obs['next_strut_id']} "
                f"st={obs['active_station']} berthA={env.stabilized_node_A} heldB={env.held_strut_B} "
                f"e_st={np.linalg.norm(obs['station_standoff_err_body']):.3f}m RW={info['peak_rw_momentum_mNms']:.2f}mNms",
                flush=True,
            )
        if info.get("newly_locked") is not None:
            uid = info["newly_locked"]
            print(
                f"  [{archetype}/{granularity}] step={step_i:5d} LOCKED unit {uid}/{env.num_target_units} "
                f"(st={env.strut_info[uid]['station']}, closed_st={info['closed_stations']}, "
                f"RW={info['peak_rw_momentum_mNms']:.2f}mNms, Fax={info['peak_axial_force_n']:.2f}N, "
                f"Frad={info['peak_radial_force_n']:.2f}N, Vib={info['peak_ulss_vib_mm']:.2f}mm, dV={info['relocation_delta_v_mps']:.3f}m/s)",
                flush=True,
            )
        if done:
            break
    dt_wall = time.time() - t0
    print(
        f"[RESULT] {archetype:18s} | {granularity:10s} | {flex_mode:12s} => "
        f"locked={info['locked_count']}/{info['target_count']} in {env.step_count} steps ({dt_wall:.1f}s), "
        f"collisions={info['strut_collisions']}, RW_peak={info['peak_rw_momentum_mNms']:.2f}/40 mNms, "
        f"att_peak={info['peak_base_angle_deg']:.2f} deg, vib_peak={info['peak_ulss_vib_mm']:.2f} mm, "
        f"dV={info['relocation_delta_v_mps']:.3f} m/s",
        flush=True,
    )
    assert info["locked_count"] == info["target_count"], f"Expert did not complete {archetype}/{granularity}!"
    assert info["strut_collisions"] == 0, f"Collision detected in {archetype}/{granularity}!"
    assert info["peak_rw_momentum_mNms"] <= 40.0, f"RW exceeded 40 mNms in {archetype}/{granularity}!"
    env.close()


def main() -> None:
    cases = [
        ("APERTURE_BACKPLANE", "HYBRID", "NOMINAL_FLEX"),
        ("SSPS_BEAM", "HYBRID", "NOMINAL_FLEX"),
        ("ORBITAL_HUB", "HYBRID", "NOMINAL_FLEX"),
        ("APERTURE_BACKPLANE", "SUBMODULE", "NOMINAL_FLEX"),
        ("APERTURE_BACKPLANE", "PIECE_PART", "NOMINAL_FLEX"),
        ("SSPS_BEAM", "HYBRID", "SEVERE_WHIP"),
    ]
    for arch, gran, fm in cases:
        run_case(arch, gran, fm)
    print("=== ALL 6 MULTI-STATION 10m+ MEGA-TRUSS EXPERT CLOSED-LOOP TESTS PASSED 100%! ===", flush=True)


if __name__ == "__main__":
    main()
