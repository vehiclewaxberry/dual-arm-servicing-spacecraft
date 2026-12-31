"""MegaTruss-VLW Bench: Multi-Archetype Half-Built Ultra-Large Space Truss (10m-12.6m) On-Orbit Assembly Environment.

Models the S29-R free-flying / free-floating dual-arm servicing spacecraft (`68.414 kg` nominal /
`59.503 kg` basic dry-mass shift, `0.40 m` bus, `2.0 m` solar wingspan, `0.58 m` 6-DOF arms, RW400 `40 mN*m*s`)
operating along the unfinished construction growth front of a PARTIALLY-BUILT ULTRA-LARGE SPACE TRUSS (`9.8 m - 12.6 m`,
`340 - 420 kg`, `20:1 - 30:1` scale ratio over S29-R) across 3 canonical aerospace archetypes and 3 assembly granularities:

Archetypes (`archetype`):
  1. `APERTURE_BACKPLANE`: 9.8 m Half-Built Segmented Space Telescope / Antenna Double-Layer Hexagonal-Tetrahedral
     Backplane Truss (NASA LaRC `iSAT / TriTruss / ASAL` & ESA `PULSAR` paradigm; 22 built 3D bays + 16 gold mirror tiles;
     0.30 Hz 2D plate/saddle modes + 2.8x ring-closure stiffness jump).
  2. `SSPS_BEAM`: 12.6 m Half-Built Space Solar Power Station Ultra-Long Cantilever Backbone Truss Beam
     (`SSPS / ISS ITS / Deng 2023 / Wu 2026` paradigm; 16 built 3D triangular/box bays + 6 GaAs solar sub-arrays + root core;
     0.18 Hz Euler-Bernoulli cantilever tip whip).
  3. `ORBITAL_HUB`: 10.4 m Half-Built Orbital Servicing Depot Cross-Ring Infrastructure Truss
     (`EU H2020 MOSAR / Gateway` paradigm; central octagonal core + 3 orthogonal 5 m wings + 6/8 perimeter ring + radiator/ORU
     modules; 0.25 Hz branch-coupled torsional-bending modes + two-station bridge closure).

Assembly Unit Granularities (`granularity`):
  - `HYBRID` (Granularity B, 4 units across 2 stations): 3D Pre-Fabricated Sub-Truss Bay Module + Inter-Bay Closing Strut per station.
  - `SUBMODULE` (Granularity A, 4 units across 2 stations): Pure 3D `TriTruss`/`HOTDOCK` Sub-Truss Modules (`1.05 kg` high inertia).
  - `PIECE_PART` (Granularity C, 6 units across 2 stations): Erectable Piece-Part CFRP Struts & Nodal Hubs (`3` per station, NASA `ASAL`).

4-Phase Multi-Station Orbital Construction Loop (Mode A3):
  Phase 1: 6-DOF Stand-Off Free-Flying Approach / Perimeter Relocation (`Station 0 -> Station 1`, `+0.78 m` along growth front).
  Phase 2: Left-Arm (`Arm A`) Compliant Frontier Berthing & Active Modal Vibration Damping (`RCS = 0` plume-free fine mode).
  Phase 3: Right-Arm (`Arm B`) Onboard Pallet Extraction & Sub-1.2 mm Hollow-Socket Insertion (`Fax <= 20 N, Frad <= 6 N`).
  Phase 4: Topology/Stiffness Graph Mutation (`G_k -> G_{k+1}`), Unberthing & Advance to Next Frontier Station.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from compute_paths import resolve_s29r_assets_dir

import mujoco
import numpy as np


STATION_Y_OFFSETS = (0.00, 0.78)  # Two sequential construction stations along the 10m+ mega-truss growth front (m)

ARCHETYPE_SPECS: dict[str, dict[str, Any]] = {
    "APERTURE_BACKPLANE": {
        "id": 0,
        "span_m": 9.8,
        "core_mass_kg": 320.0,
        "base_modal_stiff": 4200.0,
        "base_modal_damp": 34.0,
        "est_f1_hz": 0.32,
        "closure_stiff_mult": 3.0,
        "description": "9.8m Half-Built Space Telescope Hexagonal-Tetrahedral Aperture Backplane (iSAT/TriTruss/PULSAR)",
    },
    "SSPS_BEAM": {
        "id": 1,
        "span_m": 12.6,
        "core_mass_kg": 380.0,
        "base_modal_stiff": 2650.0,
        "base_modal_damp": 24.0,
        "est_f1_hz": 0.19,
        "closure_stiff_mult": 2.4,
        "description": "12.6m Half-Built Space Solar Power Station Cantilever Backbone Truss Beam (SSPS/ITS)",
    },
    "ORBITAL_HUB": {
        "id": 2,
        "span_m": 10.4,
        "core_mass_kg": 355.0,
        "base_modal_stiff": 3400.0,
        "base_modal_damp": 29.0,
        "est_f1_hz": 0.26,
        "closure_stiff_mult": 3.4,
        "description": "10.4m Half-Built Orbital Depot Cross-Ring Infrastructure Frame (MOSAR/HOTDOCK)",
    },
}


@dataclass
class MegaTrussConfig:
    archetype: str = "APERTURE_BACKPLANE"   # 'APERTURE_BACKPLANE', 'SSPS_BEAM', or 'ORBITAL_HUB'
    granularity: str = "HYBRID"             # 'HYBRID' (4 units), 'SUBMODULE' (4 units), or 'PIECE_PART' (6 units)
    num_stations: int = 2                   # 2 frontier stations (with free-flying relocation Station 0 -> Station 1)
    mass_mode: str = "PREDICTED"            # 'PREDICTED' (68.414 kg) or 'BASIC' (59.503 kg, -13% shift)
    flex_mode: str = "NOMINAL_FLEX"         # 'NOMINAL_FLEX' (realistic ULSS modes) or 'SEVERE_WHIP' (0.13 Hz whip + flex solar wings)
    lighting_mode: str = "NOMINAL"          # 'NOMINAL' or 'ORBITAL_GLARE_ECLIPSE'
    friction_scale: float = 1.0
    sensor_noise_std_m: float = 0.00028
    sensor_delay_steps: int = 0
    battery_fault_step: int = -1
    rw_max_torque_nm: float = 0.040
    rw_max_momentum_nms: float = 0.040
    rcs_max_force_n: float = 3.60           # Stand-off relocation cold-gas thruster cap (strictly OFF during fine assembly!)
    kp_att: float = 0.48
    kd_att: float = 2.90
    timestep: float = 0.002                 # 500 Hz physics step
    camera_width: int = 160
    camera_height: int = 120
    seed: int = 42


def _vec_to_quat(direction: np.ndarray) -> np.ndarray:
    d = np.asarray(direction, dtype=float)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z, d), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if dot < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross(z, d)
    axis /= np.linalg.norm(axis)
    ang = math.acos(dot)
    s = math.sin(ang / 2.0)
    return np.array([math.cos(ang / 2.0), axis[0] * s, axis[1] * s, axis[2] * s])


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _camera_xyaxes(cam_pos: list[float] | np.ndarray,
                   look_at: list[float] | np.ndarray,
                   up_hint: list[float] | np.ndarray = (0.0, 0.0, 1.0)) -> str:
    p = np.asarray(cam_pos, dtype=float)
    t = np.asarray(look_at, dtype=float)
    up = np.asarray(up_hint, dtype=float)
    fwd = t - p
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)
    return f"{right[0]:.6f} {right[1]:.6f} {right[2]:.6f} {cam_up[0]:.6f} {cam_up[1]:.6f} {cam_up[2]:.6f}"


def build_unit_schedule(granularity: str, num_stations: int = 2) -> list[dict[str, Any]]:
    """Construct the ordered multi-station assembly unit schedule across Stations `0..num_stations-1`.

    All frontier positions are defined in the active station frame `(X_world, Y_world = Y_s + y_rel, Z_world)`
    so when S29-R berths at `(0.0, Y_s, 0.0)` with Left Arm A grasping `(0.610, Y_s + 0.115, 0.250)`,
    Right Arm B operates inside its highest-manipulability collision-free workspace `[0.61..0.76, 0.12..0.29, 0.25..0.39]`.
    """
    units: list[dict[str, Any]] = []
    uid = 1
    for st_idx in range(num_stations):
        ys = STATION_Y_OFFSETS[st_idx]
        p_berth = np.array([0.5950, ys + 0.1150, 0.2500], dtype=float)
        p_outer_r = np.array([0.5950, ys + 0.2850, 0.2500], dtype=float)
        p_fwd = np.array([0.7422, ys + 0.2000, 0.2500], dtype=float)
        p_upper = np.array([0.6441, ys + 0.2000, 0.3888], dtype=float)

        if granularity == "HYBRID":
            # Unit 1 at station: 3D Pre-Fabricated Sub-Truss Bay Module (`0.92 kg`, high inertia + 3D lattice frame)
            units.append({
                "uid": uid,
                "station": st_idx,
                "unit_kind": "SUBMODULE_3D",
                "mass_kg": 0.92,
                "closes_bay": False,
                "p_from": p_berth,
                "p_to": p_fwd,
                "label": f"st{st_idx}_3d_submodule",
            })
            uid += 1
            # Unit 2 at station: Inter-Bay Hyperstatic Closing Strut (`0.26 kg`, triggers 2.8x-3.4x bay stiffness jump!)
            units.append({
                "uid": uid,
                "station": st_idx,
                "unit_kind": "CLOSING_STRUT",
                "mass_kg": 0.26,
                "closes_bay": True,
                "p_from": p_outer_r,
                "p_to": p_upper,
                "label": f"st{st_idx}_closing_strut",
            })
            uid += 1
        elif granularity == "SUBMODULE":
            # Both units at station are heavy 3D `TriTruss`/`HOTDOCK` Sub-Truss Modules (`1.05 kg` each)
            units.append({
                "uid": uid,
                "station": st_idx,
                "unit_kind": "SUBMODULE_3D",
                "mass_kg": 1.05,
                "closes_bay": False,
                "p_from": p_berth,
                "p_to": p_fwd,
                "label": f"st{st_idx}_lower_tritruss_mod",
            })
            uid += 1
            units.append({
                "uid": uid,
                "station": st_idx,
                "unit_kind": "SUBMODULE_3D",
                "mass_kg": 1.08,
                "closes_bay": True,
                "p_from": p_outer_r,
                "p_to": p_upper,
                "label": f"st{st_idx}_upper_tritruss_mod",
            })
            uid += 1
        elif granularity == "PIECE_PART":
            # 3 erectable piece-part CFRP struts & nodal connectors per station (NASA ASAL paradigm, 6 units total)
            for k_sub, (pf, pt, closes, lbl) in enumerate([
                (p_berth, p_outer_r, False, f"st{st_idx}_chord_strut"),
                (p_berth, p_fwd, False, f"st{st_idx}_diag_web_strut"),
                (p_outer_r, p_upper, True, f"st{st_idx}_apex_lock_strut"),
            ]):
                units.append({
                    "uid": uid,
                    "station": st_idx,
                    "unit_kind": "PIECE_STRUT",
                    "mass_kg": 0.22 + (0.12 if closes else 0.0),
                    "closes_bay": closes,
                    "p_from": pf,
                    "p_to": pt,
                    "label": lbl,
                })
                uid += 1
        else:
            raise ValueError(f"Unknown granularity: {granularity}")
    return units


class MegaTrussEnv:
    """MuJoCo 4.x Half-Built Ultra-Large Space Truss (9.8m-12.6m) On-Orbit Assembly Environment."""

    def __init__(self, config: MegaTrussConfig | None = None, assets_dir: Path | None = None):
        self.cfg = config or MegaTrussConfig()
        assert self.cfg.archetype in ARCHETYPE_SPECS, f"Unknown archetype: {self.cfg.archetype}"
        self.arch_spec = ARCHETYPE_SPECS[self.cfg.archetype]
        self.unit_defs = build_unit_schedule(self.cfg.granularity, self.cfg.num_stations)
        self.num_target_units = len(self.unit_defs)
        self.rng = np.random.default_rng(self.cfg.seed)

        self.assets_dir = (assets_dir or resolve_s29r_assets_dir(Path(__file__))).resolve()

        self.xml_string = self._build_mjcf_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml_string)
        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None

        self._cache_ids()
        self.reset(seed=self.cfg.seed)

    @staticmethod
    def _add_visual_box_bay(
        parent_el: ET.Element,
        prefix: str,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float,
        z1: float,
        r_tube: float = 0.016,
        add_top_tile: str | None = None,
    ) -> None:
        """Add a full 3D aerospace truss bay (8 corner nodes + 12 chord longerons/battens + 6 X-diagonals) as zero-mass visual geoms."""
        corners = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
            (4, 5), (5, 6), (6, 7), (7, 4),  # top face
            (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
            (0, 6), (1, 7), (0, 5), (3, 6), (4, 6), (0, 2),  # 3D space diagonals
        ]
        for ni, (cx, cy, cz) in enumerate(corners):
            ET.SubElement(
                parent_el, "geom", name=f"{prefix}_nd_{ni}", type="sphere",
                pos=f"{cx:.4f} {cy:.4f} {cz:.4f}", size=f"{r_tube*1.55:.4f}",
                contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node",
            )
        for ei, (u, v) in enumerate(edges):
            p, q = corners[u], corners[v]
            ET.SubElement(
                parent_el, "geom", name=f"{prefix}_st_{ei}", type="cylinder",
                fromto=f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}",
                size=f"{r_tube * (0.78 if ei >= 12 else 1.0):.4f}",
                contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut",
            )
        if add_top_tile is not None:
            xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            sx, sy = 0.46 * abs(x1 - x0), 0.46 * abs(y1 - y0)
            ET.SubElement(
                parent_el, "geom", name=f"{prefix}_tile", type="cylinder",
                pos=f"{xm:.4f} {ym:.4f} {z1 + 0.018:.4f}", size=f"{min(sx, sy)*1.08:.4f} 0.008",
                contype="0", conaffinity="0", group="2", mass="0", material=add_top_tile,
            )

    def _populate_macro_ulss_geometry(self, ulss_core: ET.Element) -> None:
        """Populate the 9.8m - 12.6m partially-built Ultra-Large Space Truss macro visual architecture."""
        arch = self.cfg.archetype
        if arch == "APERTURE_BACKPLANE":
            # 9.8 m Half-Built Space Telescope Double-Layer Segmented Mirror Backplane (NASA iSAT / TriTruss / PULSAR):
            # Spans X = 0.80 .. 9.60 m (8.8 m depth) and Y = -4.50 .. +5.30 m (9.8 m width!), thickness Z = -0.22 .. +0.36 m.
            # Notice the left/inner rings are completed with gold segmented primary mirror tiles, while X = 0.62..1.45, Y = -0.1..+1.3
            # forms the stepped OPEN CONSTRUCTION FRONT right where S29-R docks!
            bay_idx = 0
            x_grid = [0.82, 1.85, 3.05, 4.35, 5.65, 6.95, 8.25]
            y_grid = [-4.40, -3.15, -1.90, -0.65, 0.55, 1.75, 3.00, 4.25]
            cx_opt, cy_opt = 4.65, 0.38
            for ix in range(len(x_grid) - 1):
                for iy in range(len(y_grid) - 1):
                    x0, x1 = x_grid[ix], x_grid[ix + 1]
                    y0, y1 = y_grid[iy], y_grid[iy + 1]
                    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    rad = math.hypot(xm - cx_opt, ym - cy_opt)
                    # Carve hexagonal-circular 9.8 m primary aperture with an unfinished stepped gap on the -X/+Y outer ring!
                    if rad > 4.75:
                        continue
                    if ix == 0 and (-0.25 <= ym <= 1.85):
                        # Unfinished outer-ring growth pocket where S29-R is actively extending Stations 0 & 1!
                        continue
                    if ix <= 1 and ym > 2.35:
                        # Partially-built half-ring cutaway showing progressive orbital construction!
                        continue
                    # Slight parabolic dish curvature z_dish
                    z_dish = 0.012 * (rad ** 2)
                    tile_mat = "mat_mirror_gold" if rad <= 3.55 else None
                    self._add_visual_box_bay(
                        ulss_core, f"ap_bay_{bay_idx}", x0, x1, y0, y1,
                        -0.20 + z_dish, 0.34 + z_dish, r_tube=0.017, add_top_tile=tile_mat,
                    )
                    bay_idx += 1
            # Central Cassegrain Secondary Mirror Metering Tripod Tower rising to Z = +2.65 m at optical center!
            ET.SubElement(ulss_core, "geom", name="ap_baffle_tube", type="cylinder", pos=f"{cx_opt:.3f} {cy_opt:.3f} 0.85", size="0.48 0.52", contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut")
            for ti, ang in enumerate((0.0, 2.094, 4.188)):
                bx = cx_opt + 1.85 * math.cos(ang)
                by = cy_opt + 1.85 * math.sin(ang)
                ET.SubElement(
                    ulss_core, "geom", name=f"ap_tripod_{ti}", type="cylinder",
                    fromto=f"{bx:.3f} {by:.3f} 0.38 {cx_opt:.3f} {cy_opt:.3f} 2.65", size="0.026",
                    contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut",
                )
            ET.SubElement(ulss_core, "geom", name="ap_sec_housing", type="cylinder", pos=f"{cx_opt:.3f} {cy_opt:.3f} 2.72", size="0.36 0.14", contype="0", conaffinity="0", group="2", mass="0", material="mat_mli_gold")

        elif arch == "SSPS_BEAM":
            # 12.6 m Half-Built Space Solar Power Station Ultra-Long Cantilever Backbone Truss Beam:
            # Extends from the open cantilever growth front at X = 0.80 m all the way to X = 12.65 m (`16` 3D bays of 0.74 m)!
            for bi in range(16):
                x0 = 0.80 + bi * 0.74
                x1 = x0 + 0.74
                self._add_visual_box_bay(
                    ulss_core, f"ssps_bay_{bi}", x0, x1, -0.05, 0.85, -0.22, 0.36, r_tube=0.018,
                )
                # Mount giant 4.6 m wingspan GaAs solar collector blankets & power bus bars on completed bays bi >= 3!
                if bi in (3, 6, 9, 12, 14):
                    xm = 0.5 * (x0 + x1)
                    for sgn, s_lbl in ((-1.0, "ny"), (1.0, "py")):
                        yc = 0.40 + sgn * 2.35
                        ET.SubElement(
                            ulss_core, "geom", name=f"ssps_wing_{bi}_{s_lbl}", type="box",
                            pos=f"{xm:.3f} {yc:.3f} 0.39", size="0.32 1.85 0.008",
                            contype="0", conaffinity="0", group="2", mass="0", material="mat_solar_gaas",
                        )
                        ET.SubElement(
                            ulss_core, "geom", name=f"ssps_mast_{bi}_{s_lbl}", type="cylinder",
                            fromto=f"{xm:.3f} 0.40 0.36 {xm:.3f} {0.40 + sgn*4.20:.3f} 0.38", size="0.015",
                            contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node",
                        )
            # Massive SSPS Root Power-Management & Microwave Rotary Core Module at X = 13.2 m
            ET.SubElement(ulss_core, "geom", name="ssps_root_core", type="cylinder", pos="13.25 0.40 0.10", size="0.95 0.85", contype="0", conaffinity="0", group="2", mass="0", material="mat_mli_gold")

        else:  # ORBITAL_HUB
            # 10.4 m x 10.4 m Half-Built Orbital Servicing Depot Cross-Ring Infrastructure Frame:
            # Central pressurized octagonal node at (5.20, 0.40, 0.10) + 4 orthogonal truss arms + 6/8 outer ring,
            # leaving the -X front bridge segment (X = 0.62..0.82, Y = -0.1..+1.1) open for two-station closure!
            cx, cy = 5.10, 0.39
            ET.SubElement(ulss_core, "geom", name="hub_core_mod", type="cylinder", pos=f"{cx:.3f} {cy:.3f} 0.10", size="0.88 1.05", contype="0", conaffinity="0", group="2", mass="0", material="mat_mli_gold")
            ET.SubElement(ulss_core, "geom", name="hub_dock_cone", type="cylinder", pos=f"{cx:.3f} {cy:.3f} 1.28", size="0.46 0.16", contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node")
            # +X, -X (partial), +Y, -Y orthogonal 3D truss wings
            for bi in range(5):
                # -X forward arm approaching the S29-R frontier (X = 0.82 .. 4.32)
                self._add_visual_box_bay(ulss_core, f"hub_nx_{bi}", 0.82 + bi * 0.70, 1.52 + bi * 0.70, -0.75, -0.08, -0.20, 0.34, r_tube=0.017)
                if bi >= 1:
                    self._add_visual_box_bay(ulss_core, f"hub_nx2_{bi}", 0.82 + bi * 0.70, 1.52 + bi * 0.70, 0.86, 1.52, -0.20, 0.34, r_tube=0.017)
                # +X aft arm (X = 5.90 .. 9.90)
                self._add_visual_box_bay(ulss_core, f"hub_px_{bi}", 5.95 + bi * 0.80, 6.75 + bi * 0.80, -0.05, 0.83, -0.20, 0.34, r_tube=0.017)
                # +Y and -Y transverse wings (Y up to +-5.2 m -> 10.4 m total wingspan!)
                self._add_visual_box_bay(ulss_core, f"hub_py_{bi}", 4.70, 5.50, 1.25 + bi * 0.80, 2.05 + bi * 0.80, -0.20, 0.34, r_tube=0.017)
                self._add_visual_box_bay(ulss_core, f"hub_ny_{bi}", 4.70, 5.50, -1.27 - bi * 0.80, -0.47 - bi * 0.80, -0.20, 0.34, r_tube=0.017)
            # Outer perimeter ring chords connecting the 4 wings + white thermal radiator panels & ORU propellant tanks
            ring_pts = [(1.52, -0.75), (4.70, -4.45), (9.15, 0.39), (4.70, 5.25), (1.52, 1.52)]
            for ri in range(len(ring_pts) - 1):
                p0, p1 = ring_pts[ri], ring_pts[ri + 1]
                for zv in (-0.18, 0.32):
                    ET.SubElement(
                        ulss_core, "geom", name=f"hub_ring_{ri}_{1 if zv>0 else 0}", type="cylinder",
                        fromto=f"{p0[0]:.3f} {p0[1]:.3f} {zv:.3f} {p1[0]:.3f} {p1[1]:.3f} {zv:.3f}", size="0.020",
                        contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut",
                    )
            for sgn, nm in ((-1.0, "ny"), (1.0, "py")):
                ET.SubElement(ulss_core, "geom", name=f"hub_rad_{nm}", type="box", pos=f"7.55 {0.39 + sgn*2.15:.3f} 0.36", size="0.85 1.55 0.010", contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node")
                ET.SubElement(ulss_core, "geom", name=f"hub_solar_{nm}", type="box", pos=f"5.10 {0.39 + sgn*3.65:.3f} 0.38", size="0.45 1.45 0.008", contype="0", conaffinity="0", group="2", mass="0", material="mat_solar_gaas")

    def _build_mjcf_xml(self) -> str:
        base_file = "B2_S29.xml" if self.cfg.mass_mode == "PREDICTED" else "B2_S29_BASIC.xml"
        xml_path = self.assets_dir / base_file
        tree = ET.parse(xml_path)
        root = tree.getroot()
        root.set("model", f"s29r_megatruss_{self.cfg.archetype.lower()}_{self.cfg.granularity.lower()}")

        kf_el = root.find("keyframe")
        if kf_el is not None:
            root.remove(kf_el)

        compiler = root.find("compiler")
        meshes_dir = self.assets_dir / "meshes"
        if meshes_dir.is_dir():
            compiler.set("meshdir", meshes_dir.as_posix())
        else:
            # Public main branch carries exact inertial parameters without optional display STLs:
            # strip visual-only mesh references while preserving 100% identical rigid-body dynamics.
            compiler.attrib.pop("meshdir", None)
            asset_tag = root.find("asset")
            if asset_tag is not None:
                for m_el in list(asset_tag.findall("mesh")):
                    asset_tag.remove(m_el)
            for parent in root.iter():
                for g_el in list(parent.findall("geom")):
                    if g_el.get("type") == "mesh" or "mesh" in g_el.attrib:
                        parent.remove(g_el)

        option = root.find("option")
        option.set("timestep", f"{self.cfg.timestep:.6f}")
        option.set("integrator", "implicitfast")
        option.set("cone", "elliptic")
        option.set("impratio", "5")

        visual = ET.SubElement(root, "visual")
        headlight = ET.SubElement(visual, "headlight")
        if self.cfg.lighting_mode == "ORBITAL_GLARE_ECLIPSE":
            headlight.set("ambient", "0.04 0.04 0.05")
            headlight.set("diffuse", "0.16 0.16 0.20")
            headlight.set("specular", "0.95 0.92 0.85")
        else:
            headlight.set("ambient", "0.24 0.26 0.30")
            headlight.set("diffuse", "0.56 0.58 0.62")
            headlight.set("specular", "0.45 0.45 0.50")
        ET.SubElement(visual, "global", offwidth="800", offheight="600")
        ET.SubElement(visual, "map", znear="0.01", zfar="60.0")

        default_el = root.find("default")
        mu_slide = float(np.clip(0.18 * self.cfg.friction_scale, 0.025, 0.65))
        ET.SubElement(default_el, "default", {"class": "truss_visual"}).append(
            ET.Element("geom", group="2", contype="0", conaffinity="0", mass="0", density="0")
        )

        asset_el = root.find("asset")
        if self.cfg.lighting_mode == "ORBITAL_GLARE_ECLIPSE":
            ET.SubElement(asset_el, "material", name="mat_mli_gold", rgba="0.88 0.66 0.16 1", specular="0.98", shininess="0.95", reflectance="0.35")
            ET.SubElement(asset_el, "material", name="mat_mirror_gold", rgba="0.94 0.76 0.22 1", specular="0.99", shininess="0.98", reflectance="0.45")
            ET.SubElement(asset_el, "material", name="mat_cfrp_strut", rgba="0.18 0.20 0.24 1", specular="0.72", shininess="0.80")
            ET.SubElement(asset_el, "material", name="mat_al_node", rgba="0.85 0.88 0.92 1", specular="0.95", shininess="0.92")
        else:
            ET.SubElement(asset_el, "material", name="mat_mli_gold", rgba="0.83 0.63 0.20 1", specular="0.55", shininess="0.60")
            ET.SubElement(asset_el, "material", name="mat_mirror_gold", rgba="0.93 0.75 0.24 1", specular="0.88", shininess="0.90", reflectance="0.25")
            ET.SubElement(asset_el, "material", name="mat_cfrp_strut", rgba="0.22 0.25 0.30 1", specular="0.38", shininess="0.48")
            ET.SubElement(asset_el, "material", name="mat_al_node", rgba="0.80 0.85 0.91 1", specular="0.58", shininess="0.68")
        ET.SubElement(asset_el, "material", name="mat_solar_gaas", rgba="0.13 0.28 0.66 1", specular="0.68", shininess="0.78")
        ET.SubElement(asset_el, "material", name="mat_module_accent", rgba="0.22 0.62 0.86 1", specular="0.55", shininess="0.65")

        worldbody = root.find("worldbody")
        if self.cfg.lighting_mode == "ORBITAL_GLARE_ECLIPSE":
            ET.SubElement(worldbody, "light", name="orbital_sun", directional="true", pos="2.5 -2.2 3.0", dir="-0.68 0.50 -0.53", diffuse="1.25 1.20 1.10", specular="1.0 0.95 0.85", castshadow="false")
        else:
            ET.SubElement(worldbody, "light", name="orbital_sun", directional="true", pos="-2.0 -1.5 4.0", dir="0.45 0.22 -0.86", diffuse="0.94 0.95 0.98", specular="0.50 0.50 0.55", castshadow="false")

        # Wide-angle orbital panorama camera showing 25:1 Mega-Truss vs. S29-R Servicing Spacecraft!
        ET.SubElement(
            worldbody, "camera", name="cam_mega_wide",
            pos="-2.65 -3.35 3.65",
            xyaxes=_camera_xyaxes([-2.65, -3.35, 3.65], [3.45, 0.35, 0.25], [0.0, 0.0, 1.0]),
            fovy="54",
        )

        # --- S29-R Servicing Spacecraft (`CUBE_WORLD`) ---
        cube_body = worldbody.find("body[@name='CUBE_WORLD']")
        for g in cube_body.findall("geom"):
            if g.get("name") == "show_BASE_1":
                g.attrib.pop("rgba", None)
                g.set("material", "mat_mli_gold")
            elif g.get("name") == "show_BASE_2":
                g.attrib.pop("rgba", None)
                g.set("material", "mat_al_node")

        ET.SubElement(
            cube_body, "geom", name="bus_main_col", group="3", type="box",
            pos="0.20 0.20 0.20", size="0.20 0.20 0.20",
            contype="2", conaffinity="2", mass="0", rgba="0.20 0.75 0.35 0.38",
        )
        # Onboard Ego-Centric Canopy Mast Camera & Relocation-Following Work-Cell Hero Camera
        ET.SubElement(
            cube_body, "camera", name="cam_bus_overview",
            pos="0.66 0.20 0.66",
            xyaxes=_camera_xyaxes([0.66, 0.20, 0.66], [0.74, 0.22, 0.24], [1.0, 0.0, 0.0]),
            fovy="64",
        )
        ET.SubElement(
            cube_body, "camera", name="cam_hero_iso",
            pos="-0.75 -0.95 1.12",
            xyaxes=_camera_xyaxes([-0.75, -0.95, 1.12], [0.95, 0.28, 0.24], [0.0, 0.0, 1.0]),
            fovy="54",
        )

        for side in ("A", "B"):
            for j_idx in range(1, 7):
                j_el = cube_body.find(f".//joint[@name='arm_{side}__joint{j_idx}']")
                if j_el is not None:
                    # Reflected harmonic-drive rotor inertia (N^2 * J_m) & implicit joint damping for unconditional implicitfast stability
                    j_el.set("armature", "0.045" if j_idx <= 3 else "0.012")
                    j_el.set("damping", "1.20" if j_idx <= 3 else "0.35")
            g_link = cube_body.find(f".//body[@name='arm_{side}__gripper_link']")
            ET.SubElement(
                g_link, "camera", name=f"cam_wrist_{side}",
                pos="0.018 0.0 0.052",
                xyaxes=_camera_xyaxes([0.018, 0.0, 0.052], [-0.115, 0.0, -0.004], [0.0, 0.0, 1.0]),
                fovy="64",
            )
            ET.SubElement(
                g_link, "geom", name=f"arm_{side}_wrist_col", group="3", type="sphere",
                pos="0.025 0.0 0.0", size="0.018", contype="2", conaffinity="2", mass="0", rgba="0.95 0.55 0.15 0.35",
            )
            l3 = cube_body.find(f".//body[@name='arm_{side}__link3']")
            ET.SubElement(
                l3, "geom", name=f"arm_{side}_forearm_col", group="3", type="capsule",
                fromto="0 0 0 0.22 -0.04 0", size="0.032", contype="2", conaffinity="2", mass="0", rgba="0.95 0.55 0.15 0.40",
            )
            for _, lr in ((1, "left"), (2, "right")):
                f_body = g_link.find(f"body[@name='arm_{side}__gripper_{lr}']")
                ET.SubElement(
                    f_body, "geom", name=f"arm_{side}_jaw_{lr}_col", group="3", type="box",
                    pos="0.005 0.0 0.0", size="0.006 0.014 0.018", contype="1", conaffinity="1", mass="0",
                    friction="0.85 0.03 0.01", rgba="0.90 0.80 0.15 0.50",
                )

        # Optional Severe Sim-to-Sim Flexible Solar Wings on S29-R (`SEVERE_WHIP`)
        if self.cfg.flex_mode == "SEVERE_WHIP":
            iner = cube_body.find("inertial")
            orig_m = float(iner.get("mass"))
            iner.set("mass", f"{orig_m - 4.40:.9f}")
            for side_name, y_pos, y_dir in (("ny", -0.02, -1.0), ("py", 0.42, 1.0)):
                w_body = ET.SubElement(cube_body, "body", name=f"flex_wing_{side_name}", pos=f"0.25 {y_pos:.3f} 0.20")
                ET.SubElement(w_body, "joint", name=f"flex_wing_{side_name}_bend", type="hinge", axis="1 0 0", range="-0.25 0.25", stiffness="12.0", damping="0.45", armature="0.025")
                ET.SubElement(w_body, "joint", name=f"flex_wing_{side_name}_torsion", type="hinge", axis="0 1 0", range="-0.25 0.25", stiffness="16.0", damping="0.50", armature="0.020")
                ET.SubElement(w_body, "inertial", pos=f"0 {0.55*y_dir:.3f} 0", mass="2.20", diaginertia="0.28 0.04 0.31")
                ET.SubElement(w_body, "geom", name=f"flex_wing_{side_name}_vis", group="2", contype="0", conaffinity="0", mass="0", type="box", pos=f"0 {0.55*y_dir:.3f} 0", size="0.16 0.48 0.004", material="mat_solar_gaas")

        # Onboard Modular Supply Pallet on S29-R's +Y Right Flank (carries 3D sub-modules & closing struts across stations!)
        ET.SubElement(cube_body, "geom", name="supply_pallet_deck", type="box", pos="0.625 0.370 0.158", size="0.075 0.068 0.006", contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node")
        ET.SubElement(cube_body, "geom", name="supply_pallet_boom", type="cylinder", fromto="0.395 0.370 0.158 0.555 0.370 0.158", size="0.011", contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut")

        # --- HALF-BUILT ULTRA-LARGE SPACE TRUSS (`ulss_core` + Flexible Frontier Sectors `ulss_front_{s}`) ---
        ulss_core = ET.SubElement(worldbody, "body", name="ulss_core", pos="0 0 0")
        ET.SubElement(ulss_core, "freejoint", name="ulss_freejoint")
        cm = float(self.arch_spec["core_mass_kg"])
        ET.SubElement(ulss_core, "inertial", pos="4.50 0.39 0.12", mass=f"{cm:.2f}", diaginertia=f"{cm*4.2:.1f} {cm*4.8:.1f} {cm*7.5:.1f}")
        self._populate_macro_ulss_geometry(ulss_core)

        equality_el = ET.SubElement(root, "equality")
        contact_el = ET.SubElement(root, "contact")

        flex_scale = 0.42 if self.cfg.flex_mode == "SEVERE_WHIP" else 1.0
        k_base = float(self.arch_spec["base_modal_stiff"]) * flex_scale
        d_base = float(self.arch_spec["base_modal_damp"]) * math.sqrt(flex_scale)

        self._station_front_xml: dict[int, ET.Element] = {}
        for st_idx in range(self.cfg.num_stations):
            ys = STATION_Y_OFFSETS[st_idx]
            # Flexible Frontier Sector at Station `st_idx` connected to `ulss_core` with low-frequency 3D modal compliance!
            # Outer/tip Station 1 is more cantilevered (0.78x stiffness) than inner Station 0 -> spatially varying structural impedance!
            st_mult = 1.0 if st_idx == 0 else 0.76
            ks = k_base * st_mult
            ds = d_base * math.sqrt(st_mult)
            front_b = ET.SubElement(ulss_core, "body", name=f"ulss_front_{st_idx}", pos=f"0.5950 {ys + 0.1150:.4f} 0.2500")
            ET.SubElement(front_b, "joint", name=f"front_{st_idx}_modal_x", type="slide", axis="1 0 0", range="-0.022 0.022", stiffness=f"{ks:.1f}", damping=f"{ds:.2f}", armature="0.065")
            ET.SubElement(front_b, "joint", name=f"front_{st_idx}_modal_y", type="slide", axis="0 1 0", range="-0.028 0.028", stiffness=f"{ks*0.85:.1f}", damping=f"{ds*0.90:.2f}", armature="0.065")
            ET.SubElement(front_b, "joint", name=f"front_{st_idx}_modal_z", type="slide", axis="0 0 1", range="-0.030 0.030", stiffness=f"{ks*0.75:.1f}", damping=f"{ds*0.85:.2f}", armature="0.065")
            ET.SubElement(front_b, "inertial", pos="0.12 0.08 0.02", mass="4.80", diaginertia="0.18 0.18 0.22")

            # Visual structural tie-back struts connecting this frontier hub seamlessly into the 10m+ `ulss_core` lattice!
            ET.SubElement(front_b, "geom", name=f"front_{st_idx}_hub_vis", type="sphere", pos="0 0 0", size="0.024", contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node")
            ET.SubElement(front_b, "geom", name=f"front_{st_idx}_tie1", type="cylinder", fromto="0 0 0 0.21 -0.10 -0.45", size="0.016", contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut")
            ET.SubElement(front_b, "geom", name=f"front_{st_idx}_tie2", type="cylinder", fromto="0 0 0 0.21 0.08 0.09", size="0.016", contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut")
            ET.SubElement(front_b, "geom", name=f"front_{st_idx}_tie3", type="cylinder", fromto="0 0.17 0 0.21 0.22 -0.45", size="0.015", contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut")
            ET.SubElement(front_b, "geom", name=f"front_{st_idx}_tie4", type="cylinder", fromto="0 0.17 0 0.21 0.22 0.09", size="0.015", contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut")

            # Gold HOTDOCK / Grapple Fixture Handle on Frontier Node for Left Arm A Berthing & Active Modal Damping!
            ET.SubElement(front_b, "geom", name=f"front_{st_idx}_grapple_vis", type="cylinder", fromto="0 0 0 -0.016 -0.026 0.010", size="0.006", contype="0", conaffinity="0", group="2", mass="0", material="mat_mli_gold")
            ET.SubElement(front_b, "site", name=f"berth_site_{st_idx}", group="4", type="sphere", pos="-0.016 -0.026 0.010", size="0.016", rgba="0.95 0.25 0.25 0.35")

            # Secondary frontier nodal vertices on `front_b` (relative to anchor `[0.5950, ys+0.1150, 0.2500]`)
            anchor_w = np.array([0.5950, ys + 0.1150, 0.2500])
            for v_lbl, pw in (
                ("outer", np.array([0.5950, ys + 0.2850, 0.2500])),
                ("fwd", np.array([0.7422, ys + 0.2000, 0.2500])),
                ("upper", np.array([0.6441, ys + 0.2000, 0.3888])),
            ):
                pr = pw - anchor_w
                ET.SubElement(front_b, "geom", name=f"front_{st_idx}_{v_lbl}_vis", type="sphere", pos=f"{pr[0]:.4f} {pr[1]:.4f} {pr[2]:.4f}", size="0.021", contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node")
                # Tie back outer/fwd/upper frontier nodes into the macro truss edge at X = 0.82 m
                ET.SubElement(front_b, "geom", name=f"front_{st_idx}_{v_lbl}_back", type="cylinder", fromto=f"{pr[0]:.4f} {pr[1]:.4f} {pr[2]:.4f} 0.2100 {pr[1]:.4f} {pr[2]:.4f}", size="0.014", contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut")

            ET.SubElement(
                equality_el, "weld", name=f"berth_A_station_{st_idx}",
                body1="arm_A__gripper_link", body2=f"ulss_front_{st_idx}",
                active="false", solref="0.012 1.0",
            )
            self._station_front_xml[st_idx] = front_b

        # --- Build Receiving Hollow Hexagonal Frontier Sockets & Onboard Stowed Modular Units 1..N ---
        for idx_u, udef in enumerate(self.unit_defs):
            uid = udef["uid"]
            st_idx = udef["station"]
            ys = STATION_Y_OFFSETS[st_idx]
            anchor_w = np.array([0.5950, ys + 0.1150, 0.2500])
            front_b = self._station_front_xml[st_idx]

            p_from = udef["p_from"]
            p_to = udef["p_to"]
            vec = p_to - p_from
            span = float(np.linalg.norm(vec))
            u_dir = vec / span

            # Clevis cradle on `p_from`
            cp0 = (p_from - anchor_w) + u_dir * 0.016
            cp1 = (p_from - anchor_w) + u_dir * 0.038
            ET.SubElement(
                front_b, "geom", name=f"clevis_{uid}_vis", type="cylinder",
                fromto=f"{cp0[0]:.5f} {cp0[1]:.5f} {cp0[2]:.5f} {cp1[0]:.5f} {cp1[1]:.5f} {cp1[2]:.5f}",
                size="0.0095", contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node",
            )

            # Receiving Hollow 6-Wall Hexagonal Chamfered Socket Cup on `p_to`
            q_sock = _vec_to_quat(-u_dir)
            sock_pos_rel = (p_to - anchor_w) - u_dir * 0.018
            sock_frame = ET.SubElement(
                front_b, "body", name=f"socket_cup_{uid}",
                pos=f"{sock_pos_rel[0]:.5f} {sock_pos_rel[1]:.5f} {sock_pos_rel[2]:.5f}",
                quat=f"{q_sock[0]:.6f} {q_sock[1]:.6f} {q_sock[2]:.6f} {q_sock[3]:.6f}",
            )
            ET.SubElement(sock_frame, "inertial", pos="0 0 0.008", mass="0.020", diaginertia="2e-6 2e-6 2e-6")
            ET.SubElement(sock_frame, "geom", name=f"sock_{uid}_vis", type="cylinder", pos="0 0 0.008", size="0.0120 0.008", contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node")
            ET.SubElement(
                sock_frame, "geom", name=f"sock_{uid}_seat_col", type="cylinder", pos="0 0 0.001", size="0.0078 0.001",
                contype="4", conaffinity="4", condim="4", group="3", mass="0",
                friction=f"{mu_slide:.4f} 0.005 0.001", solref="0.015 1.0", rgba="0.15 0.80 0.85 0.55",
            )
            r_bore = 0.0078
            for w_idx in range(6):
                ang = w_idx * (math.pi / 3.0)
                wx, wy = r_bore * math.cos(ang), r_bore * math.sin(ang)
                wz_q = np.array([math.cos(ang / 2.0), 0.0, 0.0, math.sin(ang / 2.0)])
                ET.SubElement(
                    sock_frame, "geom", name=f"sock_{uid}_wall_{w_idx}", type="box",
                    pos=f"{wx:.5f} {wy:.5f} 0.0085", quat=f"{wz_q[0]:.6f} 0 0 {wz_q[3]:.6f}",
                    size="0.0012 0.0043 0.0075", contype="4", conaffinity="4", condim="4", group="3", mass="0",
                    friction=f"{mu_slide:.4f} 0.005 0.001", solref="0.015 1.0", rgba="0.25 0.55 0.90 0.45",
                )
            ET.SubElement(sock_frame, "site", name=f"sock_{uid}_mouth_site", group="4", type="sphere", pos="0 0 0.016", size="0.004", rgba="0.15 0.80 0.85 0.40")
            ET.SubElement(sock_frame, "site", name=f"sock_{uid}_seat_site", group="4", type="sphere", pos="0 0 0.002", size="0.0035", rgba="0.20 0.90 0.40 0.45")

            # Spawn Free-Floating Construction Unit on S29-R's Onboard Supply Pallet (initial offset matches S29-R stand-off start!)
            stow_x_loc = 0.585 + 0.038 * (idx_u % 3)
            stow_y_loc = 0.365
            stow_z_loc = 0.182 + 0.036 * (idx_u // 3)
            q_unit_init = _vec_to_quat(np.array([0.0, 1.0, 0.0]))
            unit_body = ET.SubElement(
                worldbody, "body", name=f"truss_unit_{uid}",
                pos=f"{stow_x_loc:.4f} {stow_y_loc:.4f} {stow_z_loc:.4f}",
                quat=f"{q_unit_init[0]:.6f} {q_unit_init[1]:.6f} {q_unit_init[2]:.6f} {q_unit_init[3]:.6f}",
            )
            ET.SubElement(unit_body, "freejoint", name=f"unit_{uid}_freejoint")
            strut_len = span - 0.076
            half_l = strut_len / 2.0
            m_u = float(udef["mass_kg"])
            inertia_scale = 3.2 if udef["unit_kind"] == "SUBMODULE_3D" else 1.0
            ET.SubElement(
                unit_body, "inertial", pos="0 0 0", mass=f"{m_u:.4f}",
                diaginertia=f"{m_u*(strut_len**2)/12.0*inertia_scale:.6e} {m_u*(strut_len**2)/12.0*inertia_scale:.6e} {m_u*1.8e-4*inertia_scale:.6e}",
            )

            # Visual Geometry: 3D Triangular-Prism `TriTruss`/Box Sub-Module vs. Closing/Piece-Part Strut!
            ET.SubElement(unit_body, "geom", name=f"unit_{uid}_spine_vis", type="cylinder", pos="0 0 -0.003", size=f"0.0085 {half_l + 0.003:.5f}", contype="0", conaffinity="0", group="2", mass="0", material="mat_cfrp_strut")
            ET.SubElement(unit_body, "geom", name=f"unit_{uid}_collar_vis", type="cylinder", pos="0 0 0", size="0.0110 0.015", contype="0", conaffinity="0", group="2", mass="0", material="mat_mli_gold")

            if udef["unit_kind"] == "SUBMODULE_3D":
                # Full 3D Triangular-Prism Sub-Truss Bay Frame (`TriTruss` / `Box-Bay` outrigger lattice + modular sub-panel!)
                p_a = (0.112, -0.062, -half_l * 0.82)
                p_b = (0.112, +0.062, -half_l * 0.82)
                p_c = (0.112, -0.062, +half_l * 0.82)
                p_d = (0.112, +0.062, +half_l * 0.82)
                sub_edges = [
                    ((0, 0, -half_l * 0.85), p_a), ((0, 0, -half_l * 0.85), p_b),
                    ((0, 0, +half_l * 0.85), p_c), ((0, 0, +half_l * 0.85), p_d),
                    (p_a, p_b), (p_c, p_d), (p_a, p_c), (p_b, p_d), (p_a, p_d),
                ]
                for sei, (sp0, sp1) in enumerate(sub_edges):
                    ET.SubElement(
                        unit_body, "geom", name=f"unit_{uid}_subframe_{sei}", type="cylinder",
                        fromto=f"{sp0[0]:.4f} {sp0[1]:.4f} {sp0[2]:.4f} {sp1[0]:.4f} {sp1[1]:.4f} {sp1[2]:.4f}",
                        size="0.0062", contype="0", conaffinity="0", group="2", mass="0", material="mat_module_accent",
                    )
                tile_m = "mat_mirror_gold" if self.cfg.archetype == "APERTURE_BACKPLANE" else "mat_solar_gaas"
                ET.SubElement(
                    unit_body, "geom", name=f"unit_{uid}_subpanel", type="box",
                    pos="0.118 0.0 0.0", size=f"0.004 0.060 {half_l*0.80:.4f}",
                    contype="0", conaffinity="0", group="2", mass="0", material=tile_m,
                )

            # Physical Obstacle Body Collider (`contype=2` activates upon locking into mega-truss!)
            ET.SubElement(
                unit_body, "geom", name=f"unit_{uid}_tube_col", type="capsule",
                pos="0 0 -0.002", size=f"0.0085 {max(0.018, half_l - 0.010):.5f}",
                contype="2", conaffinity="2", group="3", mass="0", rgba="0.20 0.75 0.35 0.45",
            )
            # Tapered Male Docking Pin (`5.4 mm` radius inside `6.6 mm` hexagonal bore = `1.2 mm` radial clearance!)
            ET.SubElement(
                unit_body, "geom", name=f"unit_{uid}_pin_vis", type="cylinder",
                pos=f"0 0 {half_l + 0.0075:.5f}", size="0.0055 0.0075",
                contype="0", conaffinity="0", group="2", mass="0", material="mat_al_node",
            )
            ET.SubElement(
                unit_body, "geom", name=f"unit_{uid}_pin_col", type="capsule",
                fromto=f"0 0 {half_l + 0.0020:.5f} 0 0 {half_l + 0.0096:.5f}", size="0.0054",
                contype="4", conaffinity="4", condim="4", group="3", mass="0",
                friction=f"{mu_slide:.4f} 0.005 0.001", solref="0.015 1.0", rgba="0.95 0.55 0.15 0.55",
            )
            ET.SubElement(unit_body, "site", name=f"unit_{uid}_pin_tip_site", group="4", type="sphere", pos=f"0 0 {half_l + 0.015:.5f}", size="0.0035", rgba="0.95 0.25 0.25 0.45")
            ET.SubElement(unit_body, "site", name=f"unit_{uid}_grasp_site", group="4", type="box", pos="0 0 0", size="0.012 0.012 0.015", rgba="0.90 0.80 0.15 0.40")

            ET.SubElement(equality_el, "weld", name=f"detent_lock_unit_{uid}", body1=f"socket_cup_{uid}", body2=f"truss_unit_{uid}", active="false", solref="0.012 1.0", solimp="0.95 0.99 0.0005")
            ET.SubElement(equality_el, "weld", name=f"stow_hold_unit_{uid}", body1="CUBE_WORLD", body2=f"truss_unit_{uid}", active="true", solref="0.012 1.0")
            ET.SubElement(equality_el, "weld", name=f"grasp_B_unit_{uid}", body1="arm_B__gripper_link", body2=f"truss_unit_{uid}", active="false", solref="0.010 1.0")

        return ET.tostring(root, encoding="unicode")

    def _cache_ids(self) -> None:
        m = self.model
        self.bus_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "CUBE_WORLD")
        self.ulss_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ulss_core")
        self.ulss_free_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ulss_freejoint")
        self.ulss_qpos_adr = int(m.jnt_qposadr[self.ulss_free_jnt])
        self.ulss_dof_adr = int(m.jnt_dofadr[self.ulss_free_jnt])
        self.tcp_A_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "arm_A__PAD_TCP_HOLD")
        self.tcp_B_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "arm_B__PAD_TCP_HOLD")
        self.grip_A_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "arm_A__gripper_link")
        self.grip_B_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "arm_B__gripper_link")

        self.arm_A_jnts = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm_A__joint{i}") for i in range(1, 7)]
        self.arm_B_jnts = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm_B__joint{i}") for i in range(1, 7)]
        self.arm_A_qpos_idx = np.array([m.jnt_qposadr[j] for j in self.arm_A_jnts], dtype=int)
        self.arm_B_qpos_idx = np.array([m.jnt_qposadr[j] for j in self.arm_B_jnts], dtype=int)
        self.arm_A_dof_idx = np.array([m.jnt_dofadr[j] for j in self.arm_A_jnts], dtype=int)
        self.arm_B_dof_idx = np.array([m.jnt_dofadr[j] for j in self.arm_B_jnts], dtype=int)

        self.grip_A_jnts = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm_A__gripper_joint{i}") for i in (1, 2)]
        self.grip_B_jnts = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm_B__gripper_joint{i}") for i in (1, 2)]
        self.grip_A_qpos_idx = np.array([m.jnt_qposadr[j] for j in self.grip_A_jnts], dtype=int)
        self.grip_B_qpos_idx = np.array([m.jnt_qposadr[j] for j in self.grip_B_jnts], dtype=int)
        self.grip_A_dof_idx = np.array([m.jnt_dofadr[j] for j in self.grip_A_jnts], dtype=int)
        self.grip_B_dof_idx = np.array([m.jnt_dofadr[j] for j in self.grip_B_jnts], dtype=int)
        self.base_spacecraft_mass_kg = 68.413695 if self.cfg.mass_mode == "PREDICTED" else 59.502783

        self.berth_sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"berth_site_{s}") for s in range(self.cfg.num_stations)]
        self.front_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"ulss_front_{s}") for s in range(self.cfg.num_stations)]
        self.eq_berth_A = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"berth_A_station_{s}") for s in range(self.cfg.num_stations)]
        self.front_modal_jnts = {
            s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"front_{s}_modal_{ax}") for ax in ("x", "y", "z")]
            for s in range(self.cfg.num_stations)
        }
        self._base_front_stiff = {
            s: np.array([m.jnt_stiffness[j] for j in self.front_modal_jnts[s]], dtype=float)
            for s in range(self.cfg.num_stations)
        }

        self.strut_info: dict[int, dict[str, Any]] = {}
        for udef in self.unit_defs:
            uid = udef["uid"]
            self.strut_info[uid] = {
                **udef,
                "body_id": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"truss_unit_{uid}"),
                "free_jnt": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"unit_{uid}_freejoint"),
                "sock_body_id": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"socket_cup_{uid}"),
                "pin_tip_site": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"unit_{uid}_pin_tip_site"),
                "grasp_site": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"unit_{uid}_grasp_site"),
                "mouth_site": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"sock_{uid}_mouth_site"),
                "seat_site": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"sock_{uid}_seat_site"),
                "seat_geom": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"sock_{uid}_seat_col"),
                "pin_geom": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"unit_{uid}_pin_col"),
                "tube_geom": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"unit_{uid}_tube_col"),
                "eq_detent": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"detent_lock_unit_{uid}"),
                "eq_stow": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"stow_hold_unit_{uid}"),
                "eq_grasp_B": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_B_unit_{uid}"),
            }

    def _bind_weld_at_current_pose(self, eq_id: int, body1_id: int, body2_id: int) -> None:
        p1, q1 = self.data.xpos[body1_id], self.data.xquat[body1_id]
        p2, q2 = self.data.xpos[body2_id], self.data.xquat[body2_id]
        R1 = _quat_to_mat(q1)
        rel_pos = R1.T @ (p2 - p1)
        rel_quat = _quat_mul(_quat_conj(q1), q2)
        rel_quat /= max(float(np.linalg.norm(rel_quat)), 1e-12)
        self.model.eq_data[eq_id, 0:3] = 0.0
        self.model.eq_data[eq_id, 3:6] = rel_pos
        self.model.eq_data[eq_id, 6:10] = rel_quat
        self.model.eq_data[eq_id, 10] = 1.0
        self.data.eq_active[eq_id] = 1

    def set_domain_params(
        self,
        friction_scale: float | None = None,
        sensor_noise_std_m: float | None = None,
        sensor_delay_steps: int | None = None,
        battery_fault_step: int | None = None,
    ) -> None:
        if friction_scale is not None:
            self.cfg.friction_scale = friction_scale
            mu_slide = float(np.clip(0.18 * friction_scale, 0.025, 0.65))
            for gid in range(self.model.ngeom):
                gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                if gname.startswith("sock_") or gname.endswith("_pin_col"):
                    self.model.geom_friction[gid, 0] = mu_slide
        if sensor_noise_std_m is not None:
            self.cfg.sensor_noise_std_m = sensor_noise_std_m
        if sensor_delay_steps is not None:
            self.cfg.sensor_delay_steps = sensor_delay_steps
        if battery_fault_step is not None:
            self.cfg.battery_fault_step = battery_fault_step

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        # Restore initial open-front modal stiffnesses on all frontier sectors
        for s_idx, j_list in self.front_modal_jnts.items():
            for j_id, k_v in zip(j_list, self._base_front_stiff[s_idx]):
                self.model.jnt_stiffness[j_id] = k_v

        # S29-R starts in orbital stand-off (-0.22 m -X stand-off, -0.18 m -Y offset) before cruising to Station 0!
        init_bus_pos = np.array([-0.22, -0.18, 0.015], dtype=float)
        self.data.qpos[0:3] = init_bus_pos
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.arm_A_qpos_idx] = [-0.504317, -2.397289, -0.714631, 0.488997, -1.005521, -1.424171]
        self.data.qpos[self.arm_B_qpos_idx] = [-0.350000, -2.150000, -0.820000, 0.350000, 0.450000, 0.000000]
        self.data.qpos[self.grip_A_qpos_idx] = [0.017028, 0.017028]
        self.data.qpos[self.grip_B_qpos_idx] = [0.017028, 0.017028]

        # Co-locate stowed units with S29-R's onboard supply pallet at `init_bus_pos` before binding stow welds
        q_u0 = _vec_to_quat(np.array([0.0, 1.0, 0.0]))
        for idx_u, (uid, info) in enumerate(self.strut_info.items()):
            adr = self.model.jnt_qposadr[info["free_jnt"]]
            sx = 0.585 + 0.038 * (idx_u % 3)
            sy = 0.365
            sz = 0.182 + 0.036 * (idx_u // 3)
            self.data.qpos[adr : adr + 3] = init_bus_pos + np.array([sx, sy, sz])
            self.data.qpos[adr + 3 : adr + 7] = q_u0

        mujoco.mj_forward(self.model, self.data)

        for uid, info in self.strut_info.items():
            self.data.eq_active[info["eq_detent"]] = 0
            self.data.eq_active[info["eq_grasp_B"]] = 0
            self.model.geom_contype[info["tube_geom"]] = 0
            self.model.geom_conaffinity[info["tube_geom"]] = 0
            self._bind_weld_at_current_pose(info["eq_stow"], self.bus_body_id, info["body_id"])
        for eq_a in self.eq_berth_A:
            self.data.eq_active[eq_a] = 0

        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.rw_momentum_nms = np.zeros(3, dtype=float)
        self.peak_rw_momentum_nms = 0.0
        self.peak_base_angle_deg = 0.0
        self.peak_axial_force_n = 0.0
        self.peak_radial_force_n = 0.0
        self.peak_ulss_vib_mm = 0.0
        self.relocation_delta_v_mps = 0.0
        self.strut_collision_count = 0
        self.min_brake_margin_mm = 999.0
        self.locked_struts: list[int] = []
        self.closed_stations: set[int] = set()
        self.held_strut_B: int | None = None
        self.stabilized_node_A: int | None = None  # Index of currently berthed frontier station (0 or 1), or None
        self._detent_hold_counter: dict[int, int] = {uid: 0 for uid in self.strut_info}
        self._jam_counter: dict[int, int] = {uid: 0 for uid in self.strut_info}
        self.jam_events = 0
        self.obs_history: list[dict[str, Any]] = []

        obs = self._get_obs()
        self.obs_history = [obs] * max(1, self.cfg.sensor_delay_steps + 1)
        return obs

    def engage_stabilizer_A(self, station_id: int | None) -> bool:
        """Left Arm A physically berths onto / detaches from Mega-Truss Frontier Station `station_id`."""
        for eq_a in self.eq_berth_A:
            self.data.eq_active[eq_a] = 0
        self.stabilized_node_A = None
        if station_id is None:
            return True
        tcp_pos = self.data.site_xpos[self.tcp_A_site]
        b_pos = self.data.site_xpos[self.berth_sites[station_id]]
        if float(np.linalg.norm(tcp_pos - b_pos)) <= 0.034:
            self._bind_weld_at_current_pose(self.eq_berth_A[station_id], self.grip_A_body, self.front_bodies[station_id])
            self.stabilized_node_A = station_id
            return True
        return False

    def grasp_strut_B(self, unit_id: int | None) -> bool:
        """Right Arm B extracts modular unit `unit_id` from S29-R's onboard supply pallet."""
        if unit_id is None:
            if self.held_strut_B is not None:
                self.data.eq_active[self.strut_info[self.held_strut_B]["eq_grasp_B"]] = 0
                self.held_strut_B = None
            return True
        info = self.strut_info[unit_id]
        tcp_pos = self.data.site_xpos[self.tcp_B_site]
        grasp_pos = self.data.site_xpos[info["grasp_site"]]
        if float(np.linalg.norm(tcp_pos - grasp_pos)) <= 0.028:
            self.data.eq_active[info["eq_stow"]] = 0
            self._bind_weld_at_current_pose(info["eq_grasp_B"], self.grip_B_body, info["body_id"])
            self.held_strut_B = unit_id
            return True
        return False

    def get_assembly_graph(self) -> dict[str, Any]:
        """Return 8-Node Dual-Scale Mega-Truss Graph G_k = (V_k, E_k) encoding BOTH macro ULSS backbone
        and frontier stations (0, 1) with spatially-varying modal stiffness, berthing state, and unit inertia!

        8 Nodes:
          0: ULSS Macro Root Core (`[4.8, 0.4, 0.1]`, built=1)
          1: ULSS Macro Sector -Y (`[2.2, -1.8, 0.2]`, built=1)
          2: ULSS Macro Sector +Y (`[2.2, +2.4, 0.2]`, built=1)
          3: Frontier Station 0 Anchor (`[0.61, 0.12, 0.25]`, built=1)
          4: Frontier Station 0 Expansion Bay (`[0.72, 0.22, 0.32]`, built when Station 0 units lock)
          5: Frontier Station 1 Anchor (`[0.61, 0.90, 0.25]`, built=1, more cantilevered!)
          6: Frontier Station 1 Expansion Bay (`[0.72, 1.00, 0.32]`, built when Station 1 units lock)
          7: Inter-Station Perimeter Ring Chord (closes when BOTH Station 0 & Station 1 lock!)
        """
        next_uid = next((u["uid"] for u in self.unit_defs if u["uid"] not in self.locked_struts), None)
        active_st = self.strut_info[next_uid]["station"] if next_uid is not None else (self.cfg.num_stations - 1)
        active_mass = self.strut_info[next_uid]["mass_kg"] if next_uid is not None else 0.0
        is_submod = 1.0 if (next_uid is not None and self.strut_info[next_uid]["unit_kind"] == "SUBMODULE_3D") else 0.0

        coords = np.array([
            [0.95, 0.08, 0.10],
            [0.55, -0.42, 0.20],
            [0.55, +0.52, 0.20],
            [0.12, 0.02, 0.25],
            [0.16, 0.05, 0.34],
            [0.12, 0.18, 0.25],
            [0.16, 0.21, 0.34],
            [0.15, 0.12, 0.36],
        ], dtype=np.float32)

        adj = np.zeros((8, 8), dtype=np.float32)
        base_edges = [(0, 1), (0, 2), (1, 3), (2, 5), (0, 3), (0, 5)]
        for u, v in base_edges:
            adj[u, v] = adj[v, u] = 1.0

        st0_locked = [u for u in self.locked_struts if self.strut_info[u]["station"] == 0]
        st1_locked = [u for u in self.locked_struts if self.strut_info[u]["station"] == 1]
        if st0_locked:
            adj[3, 4] = adj[4, 3] = 1.0
        if 0 in self.closed_stations:
            adj[1, 4] = adj[4, 1] = 1.0
        if st1_locked:
            adj[5, 6] = adj[6, 5] = 1.0
        if 1 in self.closed_stations:
            adj[2, 6] = adj[6, 2] = 1.0
        if (0 in self.closed_stations) and (1 in self.closed_stations):
            adj[4, 7] = adj[7, 4] = adj[6, 7] = adj[7, 6] = 1.0

        deg = adj.sum(axis=1)
        # Node features (8 x 6): [x_norm, y_norm, z_norm, is_built, norm_degree, local_stiffness_or_berth]
        node_feats = np.zeros((8, 6), dtype=np.float32)
        node_feats[:, 0:3] = coords
        built_flags = [1.0, 1.0, 1.0, 1.0, 1.0 if st0_locked else 0.0, 1.0, 1.0 if st1_locked else 0.0, 1.0 if len(self.closed_stations) >= 2 else 0.0]
        node_feats[:, 3] = built_flags
        node_feats[:, 4] = deg / 4.0
        st0_k = (float(self.arch_spec["closure_stiff_mult"]) if 0 in self.closed_stations else 1.0)
        st1_k = 0.76 * (float(self.arch_spec["closure_stiff_mult"]) if 1 in self.closed_stations else 1.0)
        node_feats[:, 5] = [1.0, 0.9, 0.9, st0_k / 3.5, st0_k / 3.5, st1_k / 3.5, st1_k / 3.5, 1.0 if len(self.closed_stations) >= 2 else 0.2]
        if self.stabilized_node_A == 0:
            node_feats[3, 5] += 0.35
        elif self.stabilized_node_A == 1:
            node_feats[5, 5] += 0.35

        local_k_ratio = st0_k if active_st == 0 else st1_k
        est_f1 = float(self.arch_spec["est_f1_hz"]) * math.sqrt(local_k_ratio) * (0.65 if self.cfg.flex_mode == "SEVERE_WHIP" else 1.0)
        added_mass = sum(float(self.strut_info[u]["mass_kg"]) for u in self.locked_struts) + active_mass

        return {
            "num_locked": len(self.locked_struts),
            "locked_struts": list(self.locked_struts),
            "active_station": int(active_st),
            "is_submodule_unit": float(is_submod),
            "active_unit_mass_kg": round(float(active_mass), 4),
            "local_stiffness_ratio": round(float(local_k_ratio), 4),
            "archetype_id": int(self.arch_spec["id"]),
            "adjacency": adj,
            "node_features": node_feats,
            "coupled_added_mass_kg": round(added_mass, 4),
            "est_first_eigenfreq_hz": round(est_f1, 3),
        }

    def measure_socket_insertion(self, unit_id: int) -> dict[str, float]:
        info = self.strut_info[unit_id]
        sock_pos = self.data.xpos[info["sock_body_id"]]
        sock_R = self.data.xmat[info["sock_body_id"]].reshape(3, 3)
        tip_pos = self.data.site_xpos[info["pin_tip_site"]]
        unit_R = self.data.xmat[info["body_id"]].reshape(3, 3)

        tip_local = sock_R.T @ (tip_pos - sock_pos)
        radial_err_m = float(math.hypot(tip_local[0], tip_local[1]))
        if radial_err_m <= 0.0105 and float(tip_local[2]) >= -0.004:
            depth_m = max(0.0, 0.016 - float(tip_local[2]))
        else:
            depth_m = 0.0

        cos_ang = float(np.clip(np.dot(unit_R[:, 2], -sock_R[:, 2]), -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(cos_ang))

        f_axial, f_radial, f_seat = 0.0, 0.0, 0.0
        cf = np.zeros(6, dtype=float)
        pin_g, seat_g = info["pin_geom"], info["seat_geom"]
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            if con.geom1 == pin_g or con.geom2 == pin_g:
                other_g = con.geom2 if con.geom1 == pin_g else con.geom1
                other_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other_g) or ""
                if other_name.startswith(f"sock_{unit_id}_"):
                    mujoco.mj_contactForce(self.model, self.data, c_idx, cf)
                    c_R = con.frame.reshape(3, 3).T
                    f_world = c_R @ cf[:3]
                    if con.geom2 == pin_g:
                        f_world = -f_world
                    f_sock = sock_R.T @ f_world
                    f_axial += abs(float(f_sock[2]))
                    f_radial += float(math.hypot(f_sock[0], f_sock[1]))
                    if other_g == seat_g:
                        f_seat += abs(float(f_sock[2]))

        return {
            "depth_mm": depth_m * 1e3,
            "radial_err_mm": radial_err_m * 1e3,
            "tilt_deg": tilt_deg,
            "axial_force_n": f_axial,
            "radial_force_n": f_radial,
            "seat_force_n": f_seat,
        }

    def compute_arm_jacobian_body(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        site_id = self.tcp_A_site if side == "A" else self.tcp_B_site
        dof_idx = self.arm_A_dof_idx if side == "A" else self.arm_B_dof_idx
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site_id)
        R_bus = self.data.xmat[self.bus_body_id].reshape(3, 3)
        return R_bus.T @ jacp[:, dof_idx], R_bus.T @ jacr[:, dof_idx]

    def step(
        self,
        tau_arm_A: np.ndarray,
        tau_arm_B: np.ndarray,
        grip_A: float = 0.017,
        grip_B: float = 0.017,
        rcs_force_body: np.ndarray | None = None,
        rw_enable: bool = True,
    ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Advance one 500 Hz coupled spacecraft–manipulator–flexible-ULSS physics step."""
        self.step_count += 1
        dt = self.cfg.timestep
        derate = 0.68 if (self.cfg.battery_fault_step >= 0 and self.step_count >= self.cfg.battery_fault_step) else 1.0

        lim_A = np.array([27, 27, 27, 7, 7, 7], dtype=float) * derate
        lim_B = np.array([27, 27, 27, 7, 7, 7], dtype=float) * derate
        self.data.ctrl[0:6] = np.clip(np.asarray(tau_arm_A, dtype=float), -lim_A, lim_A)
        self.data.ctrl[8:14] = np.clip(np.asarray(tau_arm_B, dtype=float), -lim_B, lim_B)

        f_A1, f_A2 = self.data.qpos[self.grip_A_qpos_idx]
        df_A1, df_A2 = self.data.qvel[self.grip_A_dof_idx]
        f_B1, f_B2 = self.data.qpos[self.grip_B_qpos_idx]
        df_B1, df_B2 = self.data.qvel[self.grip_B_dof_idx]
        self.data.ctrl[6:8] = np.clip([220 * (grip_A - f_A1) - 14 * df_A1, 220 * (grip_A - f_A2) - 14 * df_A2], -120, 120)
        self.data.ctrl[14:16] = np.clip([220 * (grip_B - f_B1) - 14 * df_B1, 220 * (grip_B - f_B2) - 14 * df_B2], -120, 120)

        R_bus = self.data.xmat[self.bus_body_id].reshape(3, 3)

        # Plume-free RCS enforcement: CoM-balanced cold-gas RCS ONLY permitted when unberthed & ungrasped during stand-off relocation!
        f_rcs_world = np.zeros(3, dtype=float)
        rcs_active = False
        if rcs_force_body is not None and self.stabilized_node_A is None and self.held_strut_B is None:
            f_rcs_b = np.clip(np.asarray(rcs_force_body, dtype=float), -self.cfg.rcs_max_force_n, self.cfg.rcs_max_force_n)
            if float(np.linalg.norm(f_rcs_b)) > 1e-4:
                rcs_active = True
                f_rcs_world = R_bus @ f_rcs_b
                self.data.xfrc_applied[self.bus_body_id, 0:3] = f_rcs_world
                self.relocation_delta_v_mps += (float(np.linalg.norm(f_rcs_b)) / self.base_spacecraft_mass_kg) * dt
            else:
                self.data.xfrc_applied[self.bus_body_id, 0:3] = 0.0
        else:
            self.data.xfrc_applied[self.bus_body_id, 0:3] = 0.0
        # Moment compensation from `xipos[bus]` to composite `(S29-R + stowed pallet cargo)` CoM for CoM-balanced RCS
        m_tot_sc = float(self.model.body_subtreemass[self.bus_body_id])
        com_num = m_tot_sc * self.data.subtree_com[self.bus_body_id].copy()
        for uid_c, info_c in self.strut_info.items():
            if self.data.eq_active[info_c["eq_stow"]]:
                mu_c = float(self.model.body_mass[info_c["body_id"]])
                com_num += mu_c * self.data.xipos[info_c["body_id"]]
                m_tot_sc += mu_c
        p_coupled_com = com_num / max(m_tot_sc, 1e-6)
        r_com_shift = p_coupled_com - self.data.xipos[self.bus_body_id]
        tau_rcs_comp_world = np.cross(r_com_shift, f_rcs_world)

        # RW400 Attitude Control relative to Mega-Truss Frame with STRICT 40 mN*m & 40 mN*m*s saturation!
        q_bus = self.data.qpos[3:7]
        q_ulss = self.data.qpos[self.ulss_qpos_adr + 3 : self.ulss_qpos_adr + 7]
        q_rel_body = _quat_mul(_quat_conj(q_bus), q_ulss)
        sign = -1.0 if q_rel_body[0] < 0.0 else 1.0
        att_err_body = -2.0 * sign * q_rel_body[1:4]
        R_ulss = self.data.xmat[self.ulss_body_id].reshape(3, 3)
        omega_ulss_world = R_ulss @ self.data.qvel[self.ulss_dof_adr + 3 : self.ulss_dof_adr + 6]
        omega_body = self.data.qvel[3:6] - (R_bus.T @ omega_ulss_world)
        tau_rcs_att_body = np.zeros(3, dtype=float)
        if rcs_active:
            # Stand-off RCS attitude hold & RW400 reaction-wheel momentum desaturation during inter-station cruise
            tau_dump = np.clip(1.85 * self.rw_momentum_nms, -0.10, 0.10)
            self.rw_momentum_nms -= tau_dump * dt
            tau_rcs_att_body = np.clip(-1.35 * att_err_body - 3.40 * omega_body, -0.18, 0.18)
            self.relocation_delta_v_mps += (
                (float(np.linalg.norm(tau_dump)) + float(np.linalg.norm(tau_rcs_att_body)))
                / (0.20 * self.base_spacecraft_mass_kg)
            ) * dt

        if rw_enable:
            tau_rw_des = -self.cfg.kp_att * att_err_body - self.cfg.kd_att * omega_body + 0.22 * self.rw_momentum_nms
            tau_rw = np.clip(tau_rw_des, -self.cfg.rw_max_torque_nm, self.cfg.rw_max_torque_nm)
            h_lim = self.cfg.rw_max_momentum_nms * 0.985
            for ax in range(3):
                dh_ax = -tau_rw[ax] * dt
                if abs(self.rw_momentum_nms[ax] + dh_ax) > h_lim and abs(self.rw_momentum_nms[ax] + dh_ax) > abs(self.rw_momentum_nms[ax]):
                    avail = max(0.0, h_lim - abs(self.rw_momentum_nms[ax]))
                    tau_rw[ax] = math.copysign(min(abs(tau_rw[ax]), avail / dt), tau_rw[ax])
            self.rw_momentum_nms += (-tau_rw) * dt
            self.data.xfrc_applied[self.bus_body_id, 3:6] = (R_bus @ (tau_rw + tau_rcs_att_body)) + tau_rcs_comp_world
        else:
            self.data.xfrc_applied[self.bus_body_id, 3:6] = (R_bus @ tau_rcs_att_body) + tau_rcs_comp_world

        mujoco.mj_step(self.model, self.data)

        q_b = self.data.qpos[3:7]
        q_u = self.data.qpos[self.ulss_qpos_adr + 3 : self.ulss_qpos_adr + 7]
        q_rel_chk = _quat_mul(_quat_conj(q_u), q_b)
        a_norm = math.sqrt(sum((q_rel_chk[i] - (1.0 if i == 0 else 0.0)) ** 2 for i in range(4)))
        b_norm = math.sqrt(sum((q_rel_chk[i] + (1.0 if i == 0 else 0.0)) ** 2 for i in range(4)))
        self.peak_base_angle_deg = max(self.peak_base_angle_deg, math.degrees(4.0 * math.atan2(min(a_norm, b_norm), max(a_norm, b_norm))))
        self.peak_rw_momentum_nms = max(self.peak_rw_momentum_nms, float(np.max(np.abs(self.rw_momentum_nms))))

        # Track Mega-Truss Frontier Modal Vibration Amplitude (mm)
        for s_idx, j_list in self.front_modal_jnts.items():
            defl_m = math.sqrt(sum(float(self.data.qpos[self.model.jnt_qposadr[j]]) ** 2 for j in j_list))
            self.peak_ulss_vib_mm = max(self.peak_ulss_vib_mm, defl_m * 1e3)

        locked_tube_geoms = {self.strut_info[u]["tube_geom"] for u in self.locked_struts}
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            if (con.geom1 in locked_tube_geoms) ^ (con.geom2 in locked_tube_geoms):
                self.strut_collision_count += 1

        newly_locked = None
        jammed_now = False
        active_ins_metrics: dict[str, float] = {}
        if self.held_strut_B is not None and self.held_strut_B not in self.locked_struts:
            uid = self.held_strut_B
            m_ins = self.measure_socket_insertion(uid)
            active_ins_metrics = m_ins
            self.peak_axial_force_n = max(self.peak_axial_force_n, float(m_ins["axial_force_n"]))
            self.peak_radial_force_n = max(self.peak_radial_force_n, float(m_ins["radial_force_n"]))

            # Unrelaxed mechanical detent lock gate: >= 12.0 mm depth, <= 1.8 mm radial, <= 3.5 deg tilt, <= 20 N axial, <= 6 N radial for 12 steps!
            if (
                m_ins["depth_mm"] >= 12.0
                and m_ins["radial_err_mm"] <= 1.8
                and m_ins["tilt_deg"] <= 3.5
                and m_ins["axial_force_n"] <= 20.0
                and m_ins["radial_force_n"] <= 6.0
            ):
                self._detent_hold_counter[uid] += 1
                if self._detent_hold_counter[uid] >= 12:
                    info = self.strut_info[uid]
                    self._bind_weld_at_current_pose(info["eq_detent"], info["sock_body_id"], info["body_id"])
                    self.data.eq_active[info["eq_grasp_B"]] = 0
                    self.model.geom_contype[info["tube_geom"]] = 2
                    self.model.geom_conaffinity[info["tube_geom"]] = 2
                    self.held_strut_B = None
                    self.locked_struts.append(uid)
                    newly_locked = uid

                    # Physical Bay/Ring-Closure Stiffness Jump on Mega-Truss Frontier Sector!
                    if info["closes_bay"]:
                        st_c = info["station"]
                        self.closed_stations.add(st_c)
                        mult = float(self.arch_spec["closure_stiff_mult"])
                        for j_id, k_v in zip(self.front_modal_jnts[st_c], self._base_front_stiff[st_c]):
                            self.model.jnt_stiffness[j_id] = k_v * mult
            else:
                self._detent_hold_counter[uid] = 0

            if 1.5 <= m_ins["depth_mm"] < 11.8 and (m_ins["radial_force_n"] > 5.5 or m_ins["tilt_deg"] > 4.2):
                self._jam_counter[uid] += 1
                if self._jam_counter[uid] >= 40:
                    jammed_now = True
                    self.jam_events += 1
                    self._jam_counter[uid] = 0
            else:
                self._jam_counter[uid] = max(0, self._jam_counter[uid] - 1)

        raw_obs = self._get_obs()
        self.obs_history.append(raw_obs)
        if len(self.obs_history) > self.cfg.sensor_delay_steps + 1:
            self.obs_history.pop(0)
        delayed_obs = self.obs_history[0]

        done = len(self.locked_struts) == self.num_target_units
        reward = (10.0 if newly_locked is not None else 0.0) - (0.5 if jammed_now else 0.0)
        info_out = {
            "newly_locked": newly_locked,
            "locked_count": len(self.locked_struts),
            "target_count": self.num_target_units,
            "closed_stations": sorted(self.closed_stations),
            "jammed": jammed_now,
            "jam_events": self.jam_events,
            "insertion": active_ins_metrics,
            "peak_rw_momentum_mNms": self.peak_rw_momentum_nms * 1e3,
            "peak_base_angle_deg": self.peak_base_angle_deg,
            "peak_axial_force_n": self.peak_axial_force_n,
            "peak_radial_force_n": self.peak_radial_force_n,
            "peak_ulss_vib_mm": self.peak_ulss_vib_mm,
            "relocation_delta_v_mps": round(self.relocation_delta_v_mps, 4),
            "strut_collisions": self.strut_collision_count,
            "min_brake_margin_mm": self.min_brake_margin_mm,
        }
        return delayed_obs, reward, done, info_out

    def _compute_total_angular_momentum_world(self) -> np.ndarray:
        mujoco.mj_subtreeVel(self.model, self.data)
        return self.data.subtree_angmom[0].copy()

    def _get_obs(self) -> dict[str, Any]:
        R_bus = self.data.xmat[self.bus_body_id].reshape(3, 3)
        p_bus = self.data.xpos[self.bus_body_id].copy()
        R_ulss = self.data.xmat[self.ulss_body_id].reshape(3, 3)
        p_ulss = self.data.xpos[self.ulss_body_id].copy()

        glare_mult = 2.35 if self.cfg.lighting_mode == "ORBITAL_GLARE_ECLIPSE" else 1.0
        noise_std = self.cfg.sensor_noise_std_m * glare_mult

        def to_body_noisy(world_pt: np.ndarray) -> np.ndarray:
            rel = R_bus.T @ (world_pt - p_bus)
            if noise_std > 0:
                rel = rel + self.rng.normal(0.0, noise_std, size=3)
            return rel

        berth_nodes_body = {
            s: to_body_noisy(self.data.site_xpos[self.berth_sites[s]])
            for s in range(self.cfg.num_stations)
        }

        sockets_body = {}
        struts_body = {}
        for uid, info in self.strut_info.items():
            s_R = R_bus.T @ self.data.xmat[info["sock_body_id"]].reshape(3, 3)
            u_R = R_bus.T @ self.data.xmat[info["body_id"]].reshape(3, 3)
            sockets_body[uid] = {
                "mouth_pos": to_body_noisy(self.data.site_xpos[info["mouth_site"]]),
                "seat_pos": to_body_noisy(self.data.site_xpos[info["seat_site"]]),
                "out_axis": s_R[:, 2].copy(),
                "station": info["station"],
            }
            struts_body[uid] = {
                "grasp_pos": to_body_noisy(self.data.site_xpos[info["grasp_site"]]),
                "pin_tip_pos": to_body_noisy(self.data.site_xpos[info["pin_tip_site"]]),
                "pin_axis": u_R[:, 2].copy(),
                "is_locked": uid in self.locked_struts,
                "unit_kind": info["unit_kind"],
                "station": info["station"],
            }

        next_uid = next((u["uid"] for u in self.unit_defs if u["uid"] not in self.locked_struts), None)
        active_st = self.strut_info[next_uid]["station"] if next_uid is not None else (self.cfg.num_stations - 1)
        # Desired station berthing stand-off in ULSS frame: `(0.0, STATION_Y_OFFSETS[active_st], 0.0)`
        target_bus_ulss = np.array([0.0, STATION_Y_OFFSETS[active_st], 0.0], dtype=float)
        target_bus_world = p_ulss + R_ulss @ target_bus_ulss
        station_standoff_err_body = R_bus.T @ (target_bus_world - p_bus)
        v_ulss_world = self.data.qvel[self.ulss_dof_adr : self.ulss_dof_adr + 3]
        w_ulss_world = R_ulss @ self.data.qvel[self.ulss_dof_adr + 3 : self.ulss_dof_adr + 6]
        v_target_world = v_ulss_world + np.cross(w_ulss_world, target_bus_world - p_ulss)
        bus_vel_body = R_bus.T @ (self.data.qvel[0:3] - v_target_world)

        instr = (
            f"Extend {self.arch_spec['description']} ({self.cfg.granularity}): "
            f"relocate to Station {active_st}, berth Arm A to damp ULSS vibration, and lock unit {next_uid}/{self.num_target_units}."
            if next_uid is not None
            else f"Completed multi-station expansion of {self.cfg.archetype}."
        )

        q_ulss = self.data.qpos[self.ulss_qpos_adr + 3 : self.ulss_qpos_adr + 7]
        q_rel_obs = _quat_mul(_quat_conj(q_ulss), self.data.qpos[3:7])
        if q_rel_obs[0] < 0.0:
            q_rel_obs = -q_rel_obs

        return {
            "q_A": self.data.qpos[self.arm_A_qpos_idx].copy(),
            "dq_A": self.data.qvel[self.arm_A_dof_idx].copy(),
            "q_B": self.data.qpos[self.arm_B_qpos_idx].copy(),
            "dq_B": self.data.qvel[self.arm_B_dof_idx].copy(),
            "grip_A": float(np.mean(self.data.qpos[self.grip_A_qpos_idx])),
            "grip_B": float(np.mean(self.data.qpos[self.grip_B_qpos_idx])),
            "base_pos": p_bus,
            "base_quat": q_rel_obs,
            "base_vel_body": bus_vel_body,
            "base_omega": self.data.qvel[3:6].copy(),
            "station_standoff_err_body": station_standoff_err_body,
            "active_station": active_st,
            "archetype": self.cfg.archetype,
            "granularity": self.cfg.granularity,
            "num_target_units": self.num_target_units,
            "rw_momentum_nms": self.rw_momentum_nms.copy(),
            "system_angmom_nms": self._compute_total_angular_momentum_world(),
            "tcp_A_body": R_bus.T @ (self.data.site_xpos[self.tcp_A_site] - p_bus),
            "tcp_B_body": R_bus.T @ (self.data.site_xpos[self.tcp_B_site] - p_bus),
            "nodes_body": berth_nodes_body,
            "sockets_body": sockets_body,
            "struts_body": struts_body,
            "held_strut_B": self.held_strut_B,
            "stabilized_node_A": self.stabilized_node_A,
            "next_strut_id": next_uid,
            "graph": self.get_assembly_graph(),
            "language_instruction": instr,
        }

    def render_multiview(
        self,
        width: int | None = None,
        height: int | None = None,
        include_hero: bool = False,
        include_wide: bool = False,
        show_colliders: bool = False,
    ) -> dict[str, np.ndarray]:
        w = width or self.cfg.camera_width
        h = height or self.cfg.camera_height
        if self._renderer is None or self._renderer.width != w or self._renderer.height != h:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)

        scene_opt = mujoco.MjvOption()
        scene_opt.geomgroup[:] = 0
        scene_opt.geomgroup[0] = 1
        scene_opt.geomgroup[1] = 1
        scene_opt.geomgroup[2] = 1
        if show_colliders:
            scene_opt.geomgroup[3] = 1
            scene_opt.sitegroup[4] = 1

        cams = ["cam_bus_overview", "cam_wrist_A", "cam_wrist_B"]
        if include_hero:
            cams.append("cam_hero_iso")
        if include_wide:
            cams.append("cam_mega_wide")

        views: dict[str, np.ndarray] = {}
        for cam in cams:
            self._renderer.update_scene(self.data, camera=cam, scene_option=scene_opt)
            views[cam] = self._renderer.render().copy()
        return views

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
