"""Step 1 Verification & Panoramic Visual Preview of All 3 Half-Built Ultra-Large Space Trusses (9.8m-12.6m)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_PKG_ROOT = _Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PKG_ROOT))


from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orbital_truss_env import ARCHETYPE_SPECS, MegaTrussConfig, MegaTrussEnv
from orbital_truss_env.features import extract_policy_inputs


def main() -> None:
    archetypes = ["APERTURE_BACKPLANE", "SSPS_BEAM", "ORBITAL_HUB"]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=180)

    for col, arch in enumerate(archetypes):
        gran = "HYBRID" if col != 1 else "SUBMODULE"
        cfg = MegaTrussConfig(archetype=arch, granularity=gran, camera_width=800, camera_height=600, seed=42 + col)
        env = MegaTrussEnv(cfg)
        obs = env.reset()
        feat = extract_policy_inputs(obs)
        assert feat["state"].shape == (73,), feat["state"].shape
        assert feat["node_feats"].shape == (8, 6), feat["node_feats"].shape
        assert feat["graph_phys"].shape == (5,), feat["graph_phys"].shape

        # Step 40 zero-RCS free-floating steps to verify numerical stability & zero NaN/momentum drift
        h0 = obs["system_angmom_nms"] + obs["rw_momentum_nms"]
        for _ in range(40):
            obs, _, _, info = env.step(np.zeros(6), np.zeros(6))
        h1 = obs["system_angmom_nms"] + obs["rw_momentum_nms"]
        mom_drift = float(np.linalg.norm(h1 - h0))
        assert np.isfinite(mom_drift), f"Non-finite momentum in {arch}!"

        views = env.render_multiview(width=800, height=600, include_hero=True, include_wide=True)
        spec = ARCHETYPE_SPECS[arch]
        print(
            f"[OK] {arch} ({gran}): span={spec['span_m']}m, ULSS_mass={spec['core_mass_kg']}kg, "
            f"units={env.num_target_units}, f1={spec['est_f1_hz']}Hz, mom_drift_40steps={mom_drift:.3e} Nms"
        )

        axes[0, col].imshow(views["cam_mega_wide"])
        axes[0, col].set_title(
            f"25:1 Panoramic Shot — {arch}\n({spec['span_m']} m Half-Built ULSS vs. 0.40 m S29-R Servicer)",
            fontsize=10.5, fontweight="bold",
        )
        axes[0, col].axis("off")

        axes[1, col].imshow(views["cam_hero_iso"])
        axes[1, col].set_title(
            f"Frontier Work-Cell — {gran} ({env.num_target_units} Units across 2 Stations)\n"
            f"Open-Front f1 = {spec['est_f1_hz']:.2f} Hz, Closure Jump = {spec['closure_stiff_mult']:.1f}x",
            fontsize=10.0,
        )
        axes[1, col].axis("off")
        env.close()

    plt.tight_layout()
    out_path = ROOT / "experiments" / "results" / "megatruss_step1_preview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
