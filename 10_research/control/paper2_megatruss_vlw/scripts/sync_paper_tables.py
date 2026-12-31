"""Auto-Sync LaTeX Tables and Result Macros Strictly from `benchmark_results.json` for MegaTruss-VLW Bench.

Writes `paper/results_macros.tex` so `paper/main.tex` never hardcodes experimental numbers.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_PKG_ROOT = _Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PKG_ROOT))


import json
from pathlib import Path


def write_latex_macros_and_tables(results_json: Path, out_tex: Path) -> None:
    with open(results_json, "r", encoding="utf-8") as f:
        r = json.load(f)

    e1 = r["exp1_archetypes"]
    e2 = r["exp2_granularities"]
    e3_s2s = r["exp3_sim2sim"]
    e3_res = r["exp3_resilience"]
    e4 = r["exp4_ablations"]
    wm = r["training"]["theorem1_wm_drift_by_strut"]

    topo = "Topo-VLW + SafeTruss-CBF"
    stat = "Static-WorldVLA + SafeTruss-CBF"
    flow = "Flow-VLA (No WM) + SafeTruss-CBF"
    bc = "BC-ACT + SafeTruss-CBF"

    stage_keys = sorted(wm["Topo-VLW"].keys(), key=lambda x: int(x))
    last_sk = "4" if "4" in wm["Topo-VLW"] else stage_keys[-1]

    ap_t = e1["APERTURE_BACKPLANE"][topo]
    ss_t = e1["SSPS_BEAM"][topo]
    hb_t = e1["ORBITAL_HUB"][topo]

    mean_topo_sr = (ap_t["success_rate_pct"] + ss_t["success_rate_pct"] + hb_t["success_rate_pct"]) / 3.0
    mean_stat_sr = (
        e1["APERTURE_BACKPLANE"][stat]["success_rate_pct"]
        + e1["SSPS_BEAM"][stat]["success_rate_pct"]
        + e1["ORBITAL_HUB"][stat]["success_rate_pct"]
    ) / 3.0
    mean_flow_sr = (
        e1["APERTURE_BACKPLANE"][flow]["success_rate_pct"]
        + e1["SSPS_BEAM"][flow]["success_rate_pct"]
        + e1["ORBITAL_HUB"][flow]["success_rate_pct"]
    ) / 3.0
    mean_bc_sr = (
        e1["APERTURE_BACKPLANE"][bc]["success_rate_pct"]
        + e1["SSPS_BEAM"][bc]["success_rate_pct"]
        + e1["ORBITAL_HUB"][bc]["success_rate_pct"]
    ) / 3.0

    unberth_key = next(k for k in e4 if "Berthing" in k or "Unberthed" in k)
    naive_abl_key = next(k for k in e4 if "Naive" in k)
    noguid_abl_key = next(k for k in e4 if "Guidance" in k)

    lines: list[str] = [
        "% AUTO-GENERATED FROM experiments/results/benchmark_results.json -- DO NOT EDIT MANUALLY",
        f"\\newcommand{{\\TopoMeanArchSR}}{{{mean_topo_sr:.1f}\\%}}",
        f"\\newcommand{{\\StaticMeanArchSR}}{{{mean_stat_sr:.1f}\\%}}",
        f"\\newcommand{{\\FlowMeanArchSR}}{{{mean_flow_sr:.1f}\\%}}",
        f"\\newcommand{{\\BCMeanArchSR}}{{{mean_bc_sr:.1f}\\%}}",
        f"\\newcommand{{\\TopoApertureSR}}{{{ap_t['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoSSPSSSR}}{{{ss_t['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoHubSR}}{{{hb_t['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoSubmodSR}}{{{e2['SUBMODULE'][topo]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoHybridSR}}{{{e2['HYBRID'][topo]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoPieceSR}}{{{e2['PIECE_PART'][topo]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\BCPieceSR}}{{{e2['PIECE_PART'][bc]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\BCPieceComp}}{{{e2['PIECE_PART'][bc]['strut_completion_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlowPieceSR}}{{{e2['PIECE_PART'][flow]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\StaticPieceSR}}{{{e2['PIECE_PART'][stat]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoRWPeak}}{{{ss_t['peak_rw_momentum_mNms_mean']:.2f}}}",
        f"\\newcommand{{\\BCRWPeak}}{{{e1['SSPS_BEAM'][bc]['peak_rw_momentum_mNms_mean']:.2f}}}",
        f"\\newcommand{{\\TopoBaseDeg}}{{{ss_t['peak_base_angle_deg_mean']:.2f}^\\circ}}",
        f"\\newcommand{{\\TopoFaxMean}}{{{ap_t['peak_axial_force_n_mean']:.2f}}}",
        f"\\newcommand{{\\TopoFradMean}}{{{ap_t['peak_radial_force_n_mean']:.2f}}}",
        f"\\newcommand{{\\TopoVibAperture}}{{{ap_t['peak_ulss_vib_mm_mean']:.2f}}}",
        f"\\newcommand{{\\TopoVibSSPS}}{{{ss_t['peak_ulss_vib_mm_mean']:.2f}}}",
        f"\\newcommand{{\\TopoRelocDV}}{{{ap_t['relocation_delta_v_mps_mean']:.3f}}}",
        f"\\newcommand{{\\TopoBasicSR}}{{{e3_s2s['basic_mass_59kg'][topo]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoBasicComp}}{{{e3_s2s['basic_mass_59kg'][topo]['strut_completion_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoWhipSR}}{{{e3_s2s['severe_ulss_whip'][topo]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoWhipComp}}{{{e3_s2s['severe_ulss_whip'][topo]['strut_completion_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoGlareSR}}{{{e3_s2s['orbital_glare_eclipse'][topo]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoGlareComp}}{{{e3_s2s['orbital_glare_eclipse'][topo]['strut_completion_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoWMDriftLast}}{{{wm['Topo-VLW'][last_sk]['pose_pred_rmse_mm']:.2f}}}",
        f"\\newcommand{{\\StaticWMDriftLast}}{{{wm['Static-WorldVLA'][last_sk]['pose_pred_rmse_mm']:.2f}}}",
        f"\\newcommand{{\\TopoBatterySR}}{{{e3_res['battery_derating'][topo]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TopoBatteryRW}}{{{e3_res['battery_derating'][topo]['peak_rw_momentum_mNms_mean']:.2f}}}",
        f"\\newcommand{{\\NaiveBatterySR}}{{{e3_res['battery_derating']['Topo-VLW + NaiveHardClipCBF']['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\NaiveBatteryRW}}{{{e3_res['battery_derating']['Topo-VLW + NaiveHardClipCBF']['peak_rw_momentum_mNms_mean']:.2f}}}",
        f"\\newcommand{{\\TopoJamSR}}{{{e3_res['jam_recovery_2mm_offset'][topo]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\FlowJamSR}}{{{e3_res['jam_recovery_2mm_offset'][flow]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\NoGuidSR}}{{{e4[noguid_abl_key]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\NaiveAblRW}}{{{e4[naive_abl_key]['peak_rw_momentum_mNms_mean']:.2f}}}",
        f"\\newcommand{{\\UnberthedSR}}{{{e4[unberth_key]['success_rate_pct']:.1f}\\%}}",
        f"\\newcommand{{\\UnberthedComp}}{{{e4[unberth_key]['strut_completion_pct']:.1f}\\%}}",
        f"\\newcommand{{\\UnberthedRW}}{{{e4[unberth_key]['peak_rw_momentum_mNms_mean']:.2f}}}",
        f"\\newcommand{{\\UnberthedAtt}}{{{e4[unberth_key]['peak_base_angle_deg_mean']:.2f}^\\circ}}",
        "",
        "% Table I: Three Half-Built 10m+ ULSS Archetypes & Three Assembly Granularities (Exp 1 & Exp 2)",
        "\\newcommand{\\RenderTableExpOne}{%",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-Station Closed-Loop Assembly Across Three 10\\,m-Scale Half-Built ULSS Archetypes and Three Modular Granularities (Full SR / Unit Completion \\%)}",
        "\\label{tab:exp1_main}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{9.8\\,m Aperture} & \\textbf{12.6\\,m SSPS Beam} & \\textbf{10.4\\,m Orbital Hub} & \\textbf{Pure 3D Sub-Mod.} & \\textbf{Piece-Part (6)} & \\textbf{Peak $\\|H_{\\mathrm{RW}}\\|_\\infty$} & \\textbf{ULSS Vib. / $\\Delta V$} \\\\",
        "\\midrule",
    ]

    for label, disp in [
        (bc, "BC / ACT Action-Chunking + SafeTruss-CBF"),
        (flow, "Flow-VLA (w/o World Model) + SafeTruss-CBF"),
        (stat, "Static-WorldVLA (Stationary $\\mathcal{G}_0$) + SafeTruss-CBF"),
        (topo, "\\textbf{Topo-VLW + SafeTruss-CBF (Ours)}"),
    ]:
        ra, rs, rh = e1["APERTURE_BACKPLANE"][label], e1["SSPS_BEAM"][label], e1["ORBITAL_HUB"][label]
        rsub, rpp = e2["SUBMODULE"][label], e2["PIECE_PART"][label]
        c1 = f"{ra['success_rate_pct']:.1f} / {ra['strut_completion_pct']:.1f}"
        c2 = f"{rs['success_rate_pct']:.1f} / {rs['strut_completion_pct']:.1f}"
        c3 = f"{rh['success_rate_pct']:.1f} / {rh['strut_completion_pct']:.1f}"
        c4 = f"{rsub['success_rate_pct']:.1f} / {rsub['strut_completion_pct']:.1f}"
        c5 = f"{rpp['success_rate_pct']:.1f} / {rpp['strut_completion_pct']:.1f}"
        if label == topo:
            c1, c2, c3 = f"\\textbf{{{c1}}}", f"\\textbf{{{c2}}}", f"\\textbf{{{c3}}}"
        lines.append(
            f"{disp} & {c1} & {c2} & {c3} & {c4} & {c5} & "
            f"{rs['peak_rw_momentum_mNms_mean']:.2f}\\,mNms & "
            f"{rs['peak_ulss_vib_mm_mean']:.1f}\\,mm / {rs['relocation_delta_v_mps_mean']:.2f}\\,m/s \\\\"
        )

    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "}",
        "",
        "% Table II: Zero-Shot Sim-to-Sim Domain Transfer & Orbital Fault Resilience (Exp 3)",
        "\\newcommand{\\RenderTableSimToSim}{%",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Zero-Shot Sim-to-Sim Domain Transfer and Fault Resilience Across Multi-Station ULSS Construction (Full SR / Unit Completion \\%)}",
        "\\label{tab:exp2_sim2sim}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{59.50\\,kg Basic ($-13\\%$)} & \\textbf{0.13\\,Hz Severe ULSS Whip + Flex Wings} & \\textbf{Orbital Glare \\& Eclipse} & \\textbf{Battery Drop (0.68$\\times$)} & \\textbf{1.8\\,mm Offset Jam} \\\\",
        "\\midrule",
    ]

    for label, disp in [
        (bc, "BC / ACT + SafeTruss-CBF"),
        (flow, "Flow-VLA (w/o WM) + SafeTruss-CBF"),
        (stat, "Static-WorldVLA (w/o $\\mathcal{G}_k$) + SafeTruss-CBF"),
        (topo, "\\textbf{Topo-VLW + SafeTruss-CBF (Ours)}"),
    ]:
        bat_v = (
            f"{e3_res['battery_derating'][label]['success_rate_pct']:.1f} / {e3_res['battery_derating'][label]['strut_completion_pct']:.1f}"
            if label in e3_res["battery_derating"]
            else "--"
        )
        jam_v = (
            f"{e3_res['jam_recovery_2mm_offset'][label]['success_rate_pct']:.1f} / {e3_res['jam_recovery_2mm_offset'][label]['strut_completion_pct']:.1f}"
            if label in e3_res["jam_recovery_2mm_offset"]
            else "--"
        )
        lines.append(
            f"{disp} & {e3_s2s['basic_mass_59kg'][label]['success_rate_pct']:.1f} / {e3_s2s['basic_mass_59kg'][label]['strut_completion_pct']:.1f} & "
            f"{e3_s2s['severe_ulss_whip'][label]['success_rate_pct']:.1f} / {e3_s2s['severe_ulss_whip'][label]['strut_completion_pct']:.1f} & "
            f"{e3_s2s['orbital_glare_eclipse'][label]['success_rate_pct']:.1f} / {e3_s2s['orbital_glare_eclipse'][label]['strut_completion_pct']:.1f} & "
            f"{bat_v} & {jam_v} \\\\"
        )
    nb_bat = e3_res["battery_derating"]["Topo-VLW + NaiveHardClipCBF"]
    lines.append(
        f"Topo-VLW + NaiveHardClipCBF (Axis Clip) & -- & -- & -- & "
        f"{nb_bat['success_rate_pct']:.1f} / {nb_bat['strut_completion_pct']:.1f} & -- \\\\"
    )

    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "}",
        "",
        "% Table III: 5-Way Component & Frontier Berthing Ablation Study (Exp 4)",
        "\\newcommand{\\RenderTableAblation}{%",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Component-Wise and Frontier Berthing Ablation on Multi-Station ULSS Construction}",
        "\\label{tab:exp4_ablation}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Ablation Variant} & \\textbf{SR (\\%)} & \\textbf{Units (\\%)} & \\textbf{Peak $H_{\\mathrm{RW}}$} & \\textbf{Att. ($^\\circ$)} \\\\",
        "\\midrule",
    ]

    for k_abl, v_abl in e4.items():
        safe_name = k_abl.replace("&", "\\&").replace("G_k", "$\\mathcal{G}_k$").replace("L_mom", "$\\mathcal{L}_{\\mathrm{mom}}$")
        lines.append(
            f"{safe_name} & {v_abl['success_rate_pct']:.1f} & {v_abl['strut_completion_pct']:.1f} & "
            f"{v_abl['peak_rw_momentum_mNms_mean']:.2f} & {v_abl['peak_base_angle_deg_mean']:.2f} \\\\"
        )

    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "}",
    ]

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Synced MegaTruss LaTeX macros & tables ->", out_tex)
