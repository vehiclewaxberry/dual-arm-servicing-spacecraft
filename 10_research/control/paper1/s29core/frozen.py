"""冻结资产的只读入口。

资产是 S29-R 现行目录 01_model/ 里的文件（2026-12-30 核对过哈希）。这里只读、只校验，不写任何东西进去；
哈希对不上就拒绝给路径。

同一份代码放在两个地方用，资产目录按下面的次序找（find_asset_dir）：
  1. 环境变量 S29R_ASSET_DIR 指的目录；
  2. 从本文件往上逐级找：S29/00_CURRENT/01_model/（公开仓库的发布包 s29-r-dynamics-r1 解压后的位置，齐全）、
     assets/s29r_base/（本机工作区里的逐字节副本，齐全）、01_project/model_inputs/parameters/（公开仓库主分支，
     只有模型和参数表，没有显示网格和两条名义轨迹）。
只有模型和参数表时：模型不带显示网格建（动力学不变），用到名义轨迹的测试跳过。
"""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

ASSET_DIR_ENV = "S29R_ASSET_DIR"
_LAYOUTS = (("S29", "00_CURRENT", "01_model"), ("assets", "s29r_base"), ("01_project", "model_inputs", "parameters"))
_MARKER = "B2_S29.xml"


def find_asset_dir(start: Path) -> Path:
    """start 是代码文件的路径。返回放着冻结模型的目录；找不到就报错。"""
    env = os.environ.get(ASSET_DIR_ENV)
    if env:
        folder = Path(env)
        if not (folder / _MARKER).is_file():
            raise FileNotFoundError("环境变量 %s 指的 %s 里没有 %s" % (ASSET_DIR_ENV, folder, _MARKER))
        return folder
    for up in Path(start).resolve().parents:
        for parts in _LAYOUTS:
            folder = up.joinpath(*parts)
            if (folder / _MARKER).is_file():
                return folder
    raise FileNotFoundError("从 %s 往上没找到冻结资产目录（%s），也没设环境变量 %s" % (
        start, "、".join("/".join(p) for p in _LAYOUTS), ASSET_DIR_ENV))


ASSET_DIR = find_asset_dir(Path(__file__))

PINNED_SHA256 = {
    "B2_S29.xml": "fc36ccf09b3d0aabd9a5fde12ecc1669c9276134743eadb874670f2cbd7086e9",
    "B2_S29_props.json": "c9ecc55fad5d89f8f6484c2792c33beffab471adac9c12bd41ff549a727ca015",
    "REFERENCE_29.json": "d5884645a6343cfafb75a9318425a8e6bb04265f02014051f3e19cec69dcd8a9",
    "JOINT_RANGES.csv": "7bcb3b56abb82a5fe2327ff8c252c6f600d62fe1492cb43151d9d9fce37ad773",
    "POSES.csv": "54f678f2cab00e5e162a0c7baa62f08c670fe937455e57787deaf344e9c608a9",
    "ACTUATOR_LIMITS.csv": "a974475b71663c4ab9f37e9cbf289aa3d3b4e14c7ef37154ac8d6d1813a27309",
    "TRAJ_CYCLE1.csv": "bbfd731dd042813a1050cb8674a23b25fffc26133bf4b6ddf23f18d701ff5d17",
    "TRAJ_CYCLE2.csv": "fad627d507439c7407c39acbc52abe91ba387aaeb81aeda003140336403cdf95",
}

# POSES.csv 第一列的三行名字
POSE_SEAT = "存放座锁定点"
POSE_S00 = "轨迹里的作业起始点 S00"
POSE_ST16 = "插到底 ST16"

_verified: dict[Path, str] = {}


class FrozenAssetChanged(RuntimeError):
    """文件内容与登记的哈希不同。"""


class FrozenAssetUnknown(KeyError):
    """文件名不在登记表里。"""


def available(name: str) -> bool:
    """登记过的这个文件在不在资产目录里（公开仓库主分支里没有两条名义轨迹）。"""
    if name not in PINNED_SHA256:
        raise FrozenAssetUnknown(name)
    return (ASSET_DIR / name).is_file()


def meshes_available() -> bool:
    """资产目录里有没有显示网格（冻结模型的 meshdir 是 meshes/）。"""
    return any((ASSET_DIR / "meshes").glob("*.stl"))


def verified(name: str, asset_dir: Path | None = None) -> Path:
    """返回已核对哈希的冻结文件路径。"""
    if name not in PINNED_SHA256:
        raise FrozenAssetUnknown(name)
    path = (Path(asset_dir) if asset_dir is not None else ASSET_DIR) / name
    key = path.resolve()
    stamp = "%d:%d" % (path.stat().st_size, path.stat().st_mtime_ns)
    if _verified.get(key) != stamp:
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != PINNED_SHA256[name]:
            raise FrozenAssetChanged("%s: sha256 %s，登记的是 %s" % (path, digest, PINNED_SHA256[name]))
        _verified[key] = stamp
    return path


def load_trajectory(cycle: int) -> dict:
    """TRAJ_CYCLE<n>.csv → 各列数组。q_deg、qd_deg_s 各 12 列（A1…A6、B1…B6）。"""
    import numpy as np

    with open(verified("TRAJ_CYCLE%d.csv" % cycle), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    data = np.array(rows[1:], dtype=float)
    q0, v0, f0, b0 = head.index("A1 °"), head.index("A1 速度 °/s"), head.index("A 指1 mm"), head.index("星体姿态四元数 w")
    return {
        "t": data[:, head.index("时间 s")],
        "segment": data[:, head.index("段号")].astype(int),
        "q_deg": data[:, q0:q0 + 12],
        "qd_deg_s": data[:, v0:v0 + 12],
        "fingers_mm": data[:, f0:f0 + 4],
        "base_quat": data[:, b0:b0 + 4],
        "base_angle_deg": data[:, head.index("星体转角 °")],
    }


def load_joint_ranges() -> dict:
    """JOINT_RANGES.csv → 各 12 个关节（A1…A6、B1…B6）的范围，rad。
    wire_min/wire_max：线束查过的范围；hard_min/hard_max：硬限位。"""
    import numpy as np

    with open(verified("JOINT_RANGES.csv"), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    order = [(arm, "J%d" % k) for arm in "AB" for k in range(1, 7)]
    if [(r["臂"], r["关节"]) for r in rows] != order:
        raise FrozenAssetChanged("JOINT_RANGES.csv 的行序不是 A1…A6、B1…B6")
    deg = np.pi / 180.0
    cols = {"hard_min": "硬限位下 °", "hard_max": "硬限位上 °", "wire_min": "线束查过的下 °", "wire_max": "线束查过的上 °"}
    return {key: np.array([float(r[col]) for r in rows]) * deg for key, col in cols.items()}


def load_poses() -> dict[str, tuple[list[float], list[float]]]:
    """POSES.csv → {姿态名: (A 臂六个关节角 °, B 臂六个关节角 °)}。"""
    out = {}
    with open(verified("POSES.csv"), encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            qa = [float(row["A%d °" % i]) for i in range(1, 7)]
            qb = [float(row["B%d °" % i]) for i in range(1, 7)]
            out[row["姿态"]] = (qa, qb)
    return out
