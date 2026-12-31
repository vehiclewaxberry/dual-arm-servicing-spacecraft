"""Scan F-drive cold process-computation runs and promote qualifying summaries to the research repository.

Design Principles:
  1. Heavy intermediate/process outputs (`.npy`, `.npz`, `.pt`, `.bin`, multi-seed rollouts, video renders)
     live on the external cold-compute warehouse (`F:/OrbitalTruss_VLW_Compute` or `--compute-root` /
     `S29R_COMPUTE_ROOT`).
  2. Only runs passing explicit quantitative research gates (zero hard structural collision, nominal gate
     completion, bounded reaction-wheel momentum & contact loads) are eligible for promotion.
  3. Strict repository hygiene guard blocks oversized binaries (> 5 MiB), raw array/checkpoint extensions,
     PDFs, CAD binaries, and local machine user paths from entering Git.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from typing import Any


FORBIDDEN_EXTENSIONS = {
    ".npy", ".npz", ".pt", ".pth", ".ckpt", ".safetensors",
    ".bin", ".pkl", ".h5", ".hdf5", ".bag", ".mp4", ".avi",
    ".pdf", ".sldprt", ".sldasm", ".slddrw", ".step", ".stp", ".zip",
}
MAX_PROMOTED_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB hard ceiling for Git-tracked artifacts
FORBIDDEN_TEXT_TOKENS = (
    "C:" + "\\Users\\",
    "C:" + "/Users/",
    "China Graduate " + "Future Flight",
)


def default_compute_root() -> Path:
    env_root = os.environ.get("S29R_COMPUTE_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return Path("F:/OrbitalTruss_VLW_Compute")


def validate_artifact_for_repo(path: Path, max_bytes: int = MAX_PROMOTED_FILE_BYTES) -> tuple[bool, str]:
    """Verify that a candidate artifact obeys public repository size, type, and privacy rules."""
    if not path.is_file():
        return False, f"not_a_file:{path}"
    ext = path.suffix.lower()
    if ext in FORBIDDEN_EXTENSIONS:
        return False, f"forbidden_extension:{ext}"
    sz = path.stat().st_size
    if sz > max_bytes:
        return False, f"exceeds_size_limit:{sz}>{max_bytes}"
    if ext in {".json", ".csv", ".md", ".txt", ".tex", ".py", ".yaml", ".yml"}:
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for tok in FORBIDDEN_TEXT_TOKENS:
            if tok.lower() in txt.lower():
                return False, f"forbidden_private_path_token:{tok}"
    return True, "ok"


def evaluate_s29r_closure_candidate(summary: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Gate Set A: S29-R two-cycle free-floating assembly & 5s zero-drive relay closure."""
    nom_pass = int(summary.get("nominal_gates_passed", 0))
    nom_total = int(summary.get("nominal_gates_total", 14))
    min_depth_mm = min(
        float(summary.get("cycle1_min_hold_depth_mm", 0.0)),
        float(summary.get("cycle2_min_hold_depth_mm", 0.0)),
    )
    max_ang_mom_err = max(
        float(summary.get("cycle1_peak_ang_mom_drift_nms", 1.0)),
        float(summary.get("cycle2_peak_ang_mom_drift_nms", 1.0)),
    )
    ang_mom_allow = float(summary.get("ang_mom_allow_nms", 1.6451e-7))
    zero_drive_s = min(
        float(summary.get("cycle1_pre_poweroff_zero_drive_s", 0.0)),
        float(summary.get("cycle2_pre_poweroff_zero_drive_s", 0.0)),
    )
    wrist_overlap_mm3 = float(summary.get("sampled_wrist_edge_max_overlap_mm3", 1.0))

    passed = (
        nom_pass == nom_total == 14
        and min_depth_mm >= 12.0
        and max_ang_mom_err <= ang_mom_allow
        and zero_drive_s >= 5.0
        and wrist_overlap_mm3 == 0.0
    )
    return passed, {
        "nominal_gates": f"{nom_pass}/{nom_total}",
        "min_hold_depth_mm": round(min_depth_mm, 6),
        "peak_ang_mom_drift_nms": max_ang_mom_err,
        "zero_drive_interlock_s": zero_drive_s,
        "wrist_edge_overlap_mm3": wrist_overlap_mm3,
    }


def evaluate_megatruss_vlw_candidate(summary: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Gate Set C: MegaTruss-VLW 10m-scale ULSS multi-station closed-loop benchmark."""
    mean_arch_sr = float(summary.get("topo_vlw_mean_archetype_sr_pct", 0.0))
    piece_part_sr = float(summary.get("topo_vlw_piece_part_sr_pct", 0.0))
    hard_collisions = int(summary.get("topo_vlw_hard_collisions", 999))
    rw_peak_mnms = float(summary.get("topo_vlw_peak_rw_momentum_mnms", 999.0))
    rw_cap_mnms = float(summary.get("rw_momentum_cap_mnms", 40.0))

    passed = (
        mean_arch_sr >= 95.0
        and piece_part_sr >= 90.0
        and hard_collisions == 0
        and rw_peak_mnms < rw_cap_mnms
    )
    return passed, {
        "mean_archetype_sr_pct": mean_arch_sr,
        "piece_part_sr_pct": piece_part_sr,
        "hard_collisions": hard_collisions,
        "peak_rw_momentum_mnms": rw_peak_mnms,
    }


def scan_compute_warehouse(compute_root: Path) -> dict[str, Any]:
    """Inspect compartments inside the F-drive cold-compute warehouse."""
    report: dict[str, Any] = {
        "compute_root": compute_root.as_posix(),
        "exists": compute_root.exists(),
        "compartments": [],
    }
    if not compute_root.exists():
        return report

    for sub in sorted(compute_root.iterdir()):
        if not sub.is_dir():
            continue
        file_count = 0
        total_bytes = 0
        candidate_manifests: list[str] = []
        for rt, _, files in os.walk(sub):
            for fn in files:
                fp = Path(rt) / fn
                try:
                    total_bytes += fp.stat().st_size
                    file_count += 1
                except OSError:
                    continue
                if fn.endswith("_candidate.json") or fn in ("promotion_candidate.json", "benchmark_summary.json"):
                    candidate_manifests.append(fp.relative_to(compute_root).as_posix())
        report["compartments"].append({
            "name": sub.name,
            "files": file_count,
            "size_gb": round(total_bytes / 1e9, 3),
            "candidate_manifests": candidate_manifests,
        })
    return report


def promote_bundle(candidate_json: Path, repo_root: Path, dry_run: bool = False) -> dict[str, Any]:
    """Validate a candidate JSON manifest on F: and copy approved summary artifacts into `repo_root`."""
    spec = json.loads(candidate_json.read_text(encoding="utf-8"))
    track = spec.get("track", "")
    metrics = spec.get("metrics", {})
    if track == "s29r_closure":
        qualifies, details = evaluate_s29r_closure_candidate(metrics)
    elif track == "paper2_megatruss_vlw":
        qualifies, details = evaluate_megatruss_vlw_candidate(metrics)
    else:
        raise ValueError(f"Unsupported candidate track: {track!r}")

    promoted: list[str] = []
    rejected: list[dict[str, str]] = []
    if not qualifies:
        return {"track": track, "qualified": False, "details": details, "promoted": promoted, "rejected": rejected}

    base_dir = candidate_json.parent
    for item in spec.get("artifacts", []):
        src = base_dir / item["source"]
        dst = repo_root / item["target"]
        ok, reason = validate_artifact_for_repo(src)
        if not ok:
            rejected.append({"source": item["source"], "reason": reason})
            continue
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        promoted.append(item["target"])

    return {
        "track": track,
        "qualified": True,
        "details": details,
        "promoted": promoted,
        "rejected": rejected,
        "dry_run": dry_run,
    }


class _SelfTestSuite(unittest.TestCase):
    def test_gates_and_hygiene_guard(self) -> None:
        ok, _ = evaluate_s29r_closure_candidate({
            "nominal_gates_passed": 14,
            "nominal_gates_total": 14,
            "cycle1_min_hold_depth_mm": 12.049334,
            "cycle2_min_hold_depth_mm": 12.049559,
            "cycle1_peak_ang_mom_drift_nms": 2.4537e-8,
            "cycle2_peak_ang_mom_drift_nms": 5.0764e-8,
            "ang_mom_allow_nms": 1.6451e-7,
            "cycle1_pre_poweroff_zero_drive_s": 5.0,
            "cycle2_pre_poweroff_zero_drive_s": 5.0,
            "sampled_wrist_edge_max_overlap_mm3": 0.0,
        })
        self.assertTrue(ok)

        ok_bad, _ = evaluate_megatruss_vlw_candidate({
            "topo_vlw_mean_archetype_sr_pct": 100.0,
            "topo_vlw_piece_part_sr_pct": 100.0,
            "topo_vlw_hard_collisions": 1,
            "topo_vlw_peak_rw_momentum_mnms": 23.62,
        })
        self.assertFalse(ok_bad)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            good_json = td / "summary.json"
            good_json.write_text(json.dumps({"sr": 100.0}), encoding="utf-8")
            bad_npz = td / "raw.npz"
            bad_npz.write_bytes(b"012345")
            leak_md = td / "leak.md"
            leak_md.write_text("path C:" + "\\Users\\" + "someone\\secret", encoding="utf-8")

            self.assertEqual(validate_artifact_for_repo(good_json)[0], True)
            self.assertEqual(validate_artifact_for_repo(bad_npz)[0], False)
            self.assertEqual(validate_artifact_for_repo(leak_md)[0], False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run built-in gate and hygiene unit tests.")
    parser.add_argument("--compute-root", type=Path, default=default_compute_root(), help="F-drive cold compute root.")
    parser.add_argument("--scan", action="store_true", help="Scan cold compute compartments and candidate manifests.")
    parser.add_argument("--promote", type=Path, default=None, help="Path to a candidate JSON manifest to promote.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1], help="Target E: research repo.")
    parser.add_argument("--dry-run", action="store_true", help="Validate promotion without copying files.")
    args = parser.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTestSuite)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    if args.promote is not None:
        out = promote_bundle(args.promote, args.repo_root, dry_run=args.dry_run)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out["qualified"] and not out["rejected"] else 1

    report = scan_compute_warehouse(args.compute_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
