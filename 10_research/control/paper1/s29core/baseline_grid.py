"""九格基线表：三档初始误差 × 三档间隙，每格八个误差方向。只管“算例怎么定、结果怎么判”，不含控制器。

初始误差   参考线整条带着误差走（等价于控制器以为对准了、实际没对准）：
           offset      销尖端面中心偏离孔轴的距离
           tilt        销轴与孔轴的夹角
           offset_dir  销尖偏的方向，孔口平面内从 +x 转向 +z 的角
           lean_dir    销尖相对销根歪向的方向，同一约定
           参考线仍平行于孔轴，所以这两个量全程不变。
到位判据   照项目 S29 的 insert.json：销端面最浅的一点插到 criterion_mm = 12.000 mm 以深（full_face），
           这里要求记录的最后 window 秒里每一拍都满足；接触力不超过 limits（轴向 20 N、径向 6 N，含等号）；
           安全层没有让过步。三条分开记，都满足才算 success。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import insertion_scan, params, peg_hole

DEG = np.pi / 180.0
CLEARANCES = (0.20e-3, 0.10e-3, 0.05e-3)                                  # 径向间隙，m（owner 2026-12-30 定的三档）
ERROR_LEVELS = ((0.1e-3, 0.25 * DEG), (0.3e-3, 0.5 * DEG), (0.5e-3, 1.0 * DEG))   # (销尖偏移, 倾斜)，同上
OFFSET_DIRS_DEG = (0.0, 90.0, 180.0, 270.0)                               # 自取：孔坐标系的 ±x、±z
LEAN_RELATIVE_DEG = (0.0, 180.0)                                          # 自取：销尖歪向与偏移同向、反向
SEAT_DEPTH = 12.0e-3                                                      # S29 insert.json#criterion_mm
JUDGE_WINDOW = 1.0                                                        # s，自取（S29 的保持段是 60 s）
SETTLE_DEPTH_TOL = 5.0e-6                                                 # m，自取：评判窗口里深度变化不超过它才算停住
SETTLE_TILT_TOL = 0.01 * DEG                                              # 自取，同上


@dataclass(frozen=True)
class ErrorCase:
    offset: float
    tilt: float
    offset_dir: float
    lean_dir: float

    def root_offset(self, geom: peg_hole.Geometry):
        """销根要偏多少，销尖端面中心才正好偏 offset。"""
        reach = geom.pin_length * np.sin(self.tilt)
        return (self.offset * np.cos(self.offset_dir) - reach * np.cos(self.lean_dir),
                self.offset * np.sin(self.offset_dir) - reach * np.sin(self.lean_dir))

    def tilt_vector(self):
        """轴角向量在孔坐标系 x、z 上的分量：绕它转 tilt，销轴（+y）就歪向 lean_dir。"""
        return (self.tilt * np.sin(self.lean_dir), -self.tilt * np.cos(self.lean_dir))


@dataclass(frozen=True)
class Job:
    clearance: float
    level: int                  # 误差档，1…3
    case: ErrorCase

    @property
    def name(self) -> str:
        return "c%03d_e%d_o%03d_l%03d" % (round(self.clearance * 1e6), self.level, round(self.case.offset_dir / DEG),
                                          round(self.case.lean_dir / DEG))

    @property
    def cell(self) -> str:
        return "c%03d_e%d" % (round(self.clearance * 1e6), self.level)


def grid() -> list:
    jobs = []
    for clearance in CLEARANCES:
        for level, (offset, tilt) in enumerate(ERROR_LEVELS, start=1):
            for direction in OFFSET_DIRS_DEG:
                for relative in LEAN_RELATIVE_DEG:
                    case = ErrorCase(offset, tilt, direction * DEG, ((direction + relative) % 360.0) * DEG)
                    jobs.append(Job(clearance, level, case))
    return jobs


def reference(plant, geom: peg_hole.Geometry, case: ErrorCase, duration: float, dt: float, start: float | None = None,
              stop: float = 0.0, hold: float = 0.0) -> insertion_scan.Reference:
    return insertion_scan.straight_insertion(plant, geom, duration=duration, dt=dt, start=start, stop=stop, hold=hold,
                                             lateral=case.root_offset(geom), tilt=case.tilt_vector())


def settle(t, depth, tilt, window: float = JUDGE_WINDOW, depth_tol: float = SETTLE_DEPTH_TOL, tilt_tol: float = SETTLE_TILT_TOL) -> dict:
    """最后 window 秒里销还动不动。depth（m）、tilt（rad）随 t 的记录；变化量取窗口内的最大减最小。"""
    t, depth, tilt = np.asarray(t, float), np.asarray(depth, float), np.asarray(tilt, float)
    tail = t >= t[-1] - window - 1e-9
    d_depth, d_tilt = float(np.ptp(depth[tail])), float(np.ptp(tilt[tail]))
    return {"depth_change_mm": d_depth * 1e3, "tilt_change_deg": d_tilt / DEG,
            "settled": bool(d_depth <= depth_tol and d_tilt <= tilt_tol)}


def judge(record, geom: peg_hole.Geometry, window: float = JUDGE_WINDOW, depth: float = SEAT_DEPTH) -> dict:
    """record：closed_loop.Record（只用 t、period、rel_pos、tilt、axial_peak、radial_peak、feasible、features）。"""
    center = record.rel_pos[:, 1] + geom.pin_length * np.cos(record.tilt)             # 销尖端面中心在孔口平面以下多深
    low = center - (geom.pin_radius - geom.pin_chamfer_radial) * np.sin(record.tilt)   # 端面上最浅的一点
    tail = slice(-max(1, int(round(window / record.period))), None)
    seated = bool(np.all(low[tail] >= depth))
    short = np.flatnonzero(low < depth)
    inside = np.flatnonzero(center > 0.0)
    axial, radial = float(np.max(record.axial_peak)), float(np.max(record.radial_peak))
    force_ok = axial <= params.CONTACT_FORCE_LIMIT_AXIAL_N and radial <= params.CONTACT_FORCE_LIMIT_RADIAL_N
    constraints_ok = bool(np.all(record.feasible))
    if seated:
        outcome = "seated"
    elif float(np.min(center[tail])) > 0.0:
        outcome = "inserted_short"
    else:
        outcome = "outside"
    return {
        "outcome": outcome,
        "success": seated and force_ok and constraints_ok,
        "seated": seated,
        "seat_time_s": None if not seated else float(record.t[short[-1] + 1]) if len(short) else float(record.t[0]),
        "entered_s": float(record.t[inside[0]]) if len(inside) else None,
        "face_low_end_mm": float(np.min(low[tail]) * 1e3),
        "center_depth_end_mm": float(np.min(center[tail]) * 1e3),
        "tilt_end_deg": float(np.max(record.tilt[tail]) / DEG),
        "shoulder_contact_end_fraction": float(np.mean(["shoulder" in f for f in record.features[tail]])),
        "force_ok": force_ok,
        "constraints_ok": constraints_ok,
        "axial_max_N": axial,
        "radial_max_N": radial,
    }
