"""Publication-Grade 300-DPI Figure Generator for MegaTruss-VLW Bench (Strictly Driven by JSON Outputs).

Generates 4 IEEE 300-DPI figures into `paper/figures/`:
  - `fig1_platform_and_multiview.png` (25:1 Panoramic 3 Half-Built 10m+ ULSS Archetypes + Berthed Ego-Centric Views)
  - `fig2_theorem1_wm_drift.png` (Theorem 1 Dual-Scale Mega-Truss World-Model Drift & Momentum Residual)
  - `fig3_benchmark_and_sim2sim.png` (Exp 1: 3 ULSS Archetypes, Exp 2: 3 Granularities, Exp 3: Zero-Shot Sim-to-Sim)
  - `fig4_rw_momentum_cbf_and_ablation.png` (Multi-Station RW400 + ULSS Vibration Telemetry & Exp 4 5-Way Ablation)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_PKG_ROOT = _Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PKG_ROOT))


import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.2,
    "axes.labelsize": 9.8,
    "axes.titlesize": 10.2,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

COLORS = {
    "Topo-VLW + SafeTruss-CBF": "#1b6ca8",
    "Static-WorldVLA + SafeTruss-CBF": "#e07a2b",
    "Flow-VLA (No WM) + SafeTruss-CBF": "#4ea865",
    "BC-ACT + SafeTruss-CBF": "#8c8c8c",
    "Topo-VLW + NaiveHardClipCBF": "#c43d3d",
}


def generate_all_figures(results_json: Path, fig_dir: Path, progression_png: Path | None = None) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    with open(results_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    saved: list[Path] = []

    # 1. Fig 1: Live 25:1 Multi-Archetype Panoramic & Frontier Ego-Centric Camera Overview
    if progression_png is not None and progression_png.exists():
        f1 = fig_dir / "fig1_platform_and_multiview.png"
        shutil.copy2(progression_png, f1)
        saved.append(f1)

    # 2. Fig 2: Theorem 1 Validation — Dual-Scale Mega-Truss World-Model Drift & Momentum Residual
    wm = res["training"]["theorem1_wm_drift_by_strut"]
    stages = sorted(int(k) for k in wm["Topo-VLW"].keys())
    topo_rmse = [wm["Topo-VLW"][str(k)]["pose_pred_rmse_mm"] for k in stages]
    stat_rmse = [wm["Static-WorldVLA"][str(k)]["pose_pred_rmse_mm"] for k in stages]
    topo_mom = [wm["Topo-VLW"][str(k)]["momentum_violation_mNms"] for k in stages]
    stat_mom = [wm["Static-WorldVLA"][str(k)]["momentum_violation_mNms"] for k in stages]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.7), dpi=300)
    ax1.plot(stages, stat_rmse, "o--", color="#c43d3d", lw=2.0, ms=6, label="Static-WorldVLA (Stationary $\\mathcal{G}_0$)")
    ax1.plot(stages, topo_rmse, "s-", color="#1b6ca8", lw=2.2, ms=6, label="Topo-VLW (Dual-Scale $\\mathcal{G}_k + \\mathcal{L}_{\\mathrm{mom}}$)")
    ax1.fill_between(stages, topo_rmse, stat_rmse, color="#c43d3d", alpha=0.10)
    ax1.set_xlabel("Multi-Station Assembly Unit Stage $k$ (Station $0 \\to$ Station $1$)")
    ax1.set_ylabel("8-Step Socket Pose Prediction RMSE (mm)")
    ax1.set_title("(a) World-Model Drift Across Stiffness & Inertia Jumps", fontweight="bold")
    ax1.set_xticks(stages)
    ax1.set_xticklabels([f"U{k}" for k in stages])
    ymax_r = max(max(stat_rmse), max(topo_rmse)) * 1.22
    ymin_r = max(0.0, min(min(topo_rmse), min(stat_rmse)) * 0.72)
    ax1.set_ylim(ymin_r, ymax_r)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper left", frameon=True)

    x_b = np.arange(len(stages))
    w_b = 0.36
    ax2.bar(x_b - w_b / 2, stat_mom, width=w_b, color="#e07a2b", edgecolor="black", lw=0.6, label="Static-WorldVLA (w/o $\\mathcal{L}_{\\mathrm{mom}}$)")
    ax2.bar(x_b + w_b / 2, topo_mom, width=w_b, color="#1b6ca8", edgecolor="black", lw=0.6, label="Topo-VLW (Momentum-Conserving)")
    ax2.set_xlabel("Multi-Station Assembly Unit Stage $k$ (Station $0 \\to$ Station $1$)")
    ax2.set_ylabel("Coupled Momentum Residual (mN$\\cdot$m$\\cdot$s)")
    ax2.set_title("(b) Spacecraft–ULSS Angular Momentum Residual", fontweight="bold")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([f"U{k}" for k in stages])
    ax2.set_ylim(0, max(max(stat_mom), max(topo_mom)) * 1.26)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    f2 = fig_dir / "fig2_theorem1_wm_drift.png"
    plt.savefig(f2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(f2)

    # 3. Fig 3: 3-Panel Benchmark — (a) 3 10m+ ULSS Archetypes, (b) 3 Unit Granularities, (c) Zero-Shot Sim-to-Sim
    exp1 = res["exp1_archetypes"]
    exp2 = res["exp2_granularities"]
    exp3_s2s = res["exp3_sim2sim"]
    methods = [
        "BC-ACT + SafeTruss-CBF",
        "Flow-VLA (No WM) + SafeTruss-CBF",
        "Static-WorldVLA + SafeTruss-CBF",
        "Topo-VLW + SafeTruss-CBF",
    ]
    short_labels = ["BC / ACT", "Flow-VLA (w/o WM)", "Static-WorldVLA (w/o $\\mathcal{G}_k$)", "Topo-VLW (Ours)"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.0), dpi=300)
    bw = 0.19

    archs = ["APERTURE_BACKPLANE", "SSPS_BEAM", "ORBITAL_HUB"]
    arch_labels = ["9.8m Telescope\nBackplane (0.32Hz)", "12.6m SSPS\nBeam (0.19Hz)", "10.4m Cross-Ring\nOrbital Hub (0.26Hz)"]
    x1 = np.arange(len(archs))
    for idx, m_name in enumerate(methods):
        vals = [exp1[a][m_name]["strut_completion_pct"] for a in archs]
        ax1.bar(x1 + (idx - 1.5) * bw, vals, width=bw, color=COLORS[m_name], edgecolor="black", lw=0.55, label=short_labels[idx])
        for xi, a in enumerate(archs):
            sr_v = exp1[a][m_name]["success_rate_pct"]
            ax1.text(xi + (idx - 1.5) * bw, vals[xi] + 1.6, f"{sr_v:.0f}", ha="center", va="bottom", fontsize=6.5, fontweight=("bold" if idx == 3 else "normal"))
    ax1.set_xticks(x1)
    ax1.set_xticklabels(arch_labels)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Unit Completion (%) [Top: Full SR %]")
    ax1.set_title("(a) Exp 1: Three 10m+ Half-Built ULSS Archetypes", fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower left", fontsize=7.2, frameon=True)

    grans = ["SUBMODULE", "HYBRID", "PIECE_PART"]
    gran_labels = ["Pure 3D Sub-Module\n(1.08 kg TriTruss)", "Hybrid Module\n+ Closing Strut", "Erectable Piece-Part\n(6 Struts/Nodes)"]
    x2 = np.arange(len(grans))
    for idx, m_name in enumerate(methods):
        vals = [exp2[g][m_name]["strut_completion_pct"] for g in grans]
        ax2.bar(x2 + (idx - 1.5) * bw, vals, width=bw, color=COLORS[m_name], edgecolor="black", lw=0.55, label=short_labels[idx])
        for xi, g in enumerate(grans):
            sr_v = exp2[g][m_name]["success_rate_pct"]
            ax2.text(xi + (idx - 1.5) * bw, vals[xi] + 1.6, f"{sr_v:.0f}", ha="center", va="bottom", fontsize=6.5, fontweight=("bold" if idx == 3 else "normal"))
    ax2.set_xticks(x2)
    ax2.set_xticklabels(gran_labels)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Unit Completion (%) [Top: Full SR %]")
    ax2.set_title("(b) Exp 2: Three Assembly Unit Granularities", fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)

    shifts = ["basic_mass_59kg", "severe_ulss_whip", "orbital_glare_eclipse"]
    shift_labels = ["59.5kg Basic\n(-13% Bus Mass)", "0.13Hz Severe\nULSS Whip + Wings", "Orbital Glare\n& Eclipse (2.35x)"]
    x3 = np.arange(len(shifts))
    for idx, m_name in enumerate(methods):
        vals = [exp3_s2s[sh][m_name]["strut_completion_pct"] for sh in shifts]
        ax3.bar(x3 + (idx - 1.5) * bw, vals, width=bw, color=COLORS[m_name], edgecolor="black", lw=0.55, label=short_labels[idx])
        for xi, sh in enumerate(shifts):
            sr_v = exp3_s2s[sh][m_name]["success_rate_pct"]
            ax3.text(xi + (idx - 1.5) * bw, vals[xi] + 1.6, f"{sr_v:.0f}", ha="center", va="bottom", fontsize=6.5, fontweight=("bold" if idx == 3 else "normal"))
    ax3.set_xticks(x3)
    ax3.set_xticklabels(shift_labels)
    ax3.set_ylim(0, 115)
    ax3.set_ylabel("Zero-Shot Completion (%) [Top: Full SR %]")
    ax3.set_title("(c) Exp 3: Zero-Shot Sim-to-Sim Domain Transfer", fontweight="bold")
    ax3.grid(True, axis="y", linestyle=":", alpha=0.55)

    plt.tight_layout()
    f3 = fig_dir / "fig3_benchmark_and_sim2sim.png"
    plt.savefig(f3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(f3)

    # 4. Fig 4: Multi-Station RW400 Momentum & ULSS Vibration Trace + Exp 4 5-Way Ablation
    trace = res["exp3_resilience"]["nominal_trace"]
    abl = res["exp4_ablations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9), dpi=300)
    t_arr = np.asarray(trace["time_s"])
    rw_arr = np.asarray(trace["rw_momentum_mNms"])
    al_arr = np.asarray(trace["cbf_alpha"])

    ax1.plot(t_arr, rw_arr, color="#1b6ca8", lw=1.85, label="$\\|H_{\\mathrm{RW}}(t)\\|_\\infty$ (mN$\\cdot$m$\\cdot$s)")
    ax1.axhline(40.0, color="#c43d3d", linestyle="--", lw=1.5, label="RW400 80% Cap (40 mN$\\cdot$m$\\cdot$s)")
    ax1.set_xlabel("Multi-Station Assembly Time $t$ (s) [St 0 $\\to$ Relocate $+0.78$ m $\\to$ St 1]")
    ax1.set_ylabel("RW400 Wheel Momentum (mN$\\cdot$m$\\cdot$s)", color="#1b6ca8")
    ax1.set_ylim(0, 52)
    ax1.grid(True, linestyle=":", alpha=0.55)

    ax1_r = ax1.twinx()
    ax1_r.plot(t_arr, al_arr, color="#4ea865", lw=1.25, alpha=0.82, label="SafeTruss-CBF $\\alpha(t)$")
    ax1_r.set_ylabel("Path Time-Scaling Factor $\\alpha(t)$", color="#2d7a43")
    ax1_r.set_ylim(0.0, 1.35)
    ax1.set_title("(a) Multi-Station RW400 Envelope & Relocation Desaturation", fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=2, fontsize=7.2, frameon=True)

    raw_abl_names = list(abl.keys())
    disp_abl_names = [
        k.replace("G_k", "$\\mathcal{G}_k$").replace("L_mom", "$\\mathcal{L}_{\\mathrm{mom}}$")
        for k in raw_abl_names
    ]
    abl_sr = [abl[k]["success_rate_pct"] for k in raw_abl_names]
    abl_comp = [abl[k]["strut_completion_pct"] for k in raw_abl_names]
    abl_rw = [abl[k]["peak_rw_momentum_mNms_mean"] for k in raw_abl_names]
    y_pos = np.arange(len(raw_abl_names))
    bh = 0.34
    ax2.barh(y_pos - bh / 2, abl_sr, color="#1b6ca8", edgecolor="black", height=bh, lw=0.55, label="Full Multi-Station SR (%)")
    ax2.barh(y_pos + bh / 2, abl_comp, color="#e07a2b", alpha=0.85, edgecolor="black", height=bh, lw=0.55, label="Unit Completion (%)")
    for yi, (sr_v, cp_v, rw_v) in enumerate(zip(abl_sr, abl_comp, abl_rw)):
        xmax_v = max(sr_v, cp_v)
        ax2.text(xmax_v + 2.0, yi + 0.03, f"SR:{sr_v:.0f}% | Comp:{cp_v:.1f}% (RW:{rw_v:.1f}mNms)", va="center", fontsize=7.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(disp_abl_names, fontsize=8.1)
    ax2.set_ylim(-0.65, len(raw_abl_names) + 0.35)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 188)
    ax2.set_xlabel("Multi-Station Performance (%) & Mean Peak RW400 Momentum")
    ax2.set_title("(b) Exp 4: 5-Way Component & Frontier Berthing Ablation", fontweight="bold")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.55)
    ax2.legend(loc="lower right", ncol=2, fontsize=7.4, frameon=True)

    plt.tight_layout()
    f4 = fig_dir / "fig4_rw_momentum_cbf_and_ablation.png"
    plt.savefig(f4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(f4)

    return saved
