"""Asset and cold-drive process computation path resolution for MegaTruss-VLW Bench.

 Asset lookup order (`B2_S29.xml` / `B2_S29_BASIC.xml`):
   1. `S29R_ASSET_DIR` environment variable;
   2. Upward search for `S29/00_CURRENT/01_model/` (`s29-r-dynamics-r1` release unpacked);
   3. Upward search for `assets/s29r_base/` (standalone research workspace);
   4. Upward search for `01_project/model_inputs/parameters/` (public repository `main` branch, meshless).

 Process computation output lookup order (heavy `.npz` datasets, `.pt` weights, rollouts, renders):
   1. `S29R_COMPUTE_ROOT` environment variable;
   2. `F:/OrbitalTruss_VLW_Compute/02_paper2_megatruss_vlw_process` when the F: cold-compute drive is mounted;
   3. Local `local_process_outputs/` fallback (git-ignored) on cloud/CI hosts without F:.
"""
from __future__ import annotations

import os
from pathlib import Path


def resolve_s29r_assets_dir(anchor: Path | None = None) -> Path:
    env_dir = os.environ.get("S29R_ASSET_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if (p / "B2_S29.xml").is_file():
            return p

    start = (anchor or Path(__file__)).resolve()
    bases = [start] if start.is_dir() else [start.parent]
    bases.extend(bases[0].parents)

    rel_candidates = (
        Path("S29/00_CURRENT/01_model"),
        Path("assets/s29r_base"),
        Path("01_project/model_inputs/parameters"),
    )
    for b in bases:
        for rel in rel_candidates:
            cand = b / rel
            if (cand / "B2_S29.xml").is_file():
                return cand.resolve()

    raise FileNotFoundError(
        "Could not locate S29-R MJCF (`B2_S29.xml`). Set S29R_ASSET_DIR or run inside the S29-R repository."
    )


def resolve_process_compute_dir(anchor: Path | None = None) -> Path:
    env_root = os.environ.get("S29R_COMPUTE_ROOT", "").strip()
    if env_root:
        p = Path(env_root).expanduser().resolve() / "02_paper2_megatruss_vlw_process"
        p.mkdir(parents=True, exist_ok=True)
        return p

    f_cold = Path("F:/OrbitalTruss_VLW_Compute/02_paper2_megatruss_vlw_process")
    if Path("F:/OrbitalTruss_VLW_Compute").exists():
        f_cold.mkdir(parents=True, exist_ok=True)
        return f_cold

    base = (anchor or Path(__file__)).resolve()
    pkg_dir = base if base.is_dir() else base.parent
    fallback = pkg_dir / "local_process_outputs"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback
