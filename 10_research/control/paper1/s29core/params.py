"""有出处的参数表。数值抄自项目文件，出处写在 SOURCES；tests/test_params_provenance.py 在项目目录可读时逐项对照。

B2/ = 项目仓库的 20_engineering/DM/80_b2_onorbit/
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------- 飞轮（4 × RW400-50，3 正交 + 1 斜装）
WHEEL_NAMES = ("RW1", "RW2", "RW3", "RW4")
_S = 1.0 / math.sqrt(3.0)
# 自转轴在机体系的方向。注意三只正交轮是 −X、−Y、−Z，不是 +X、+Y、+Z。
WHEEL_AXES_BODY = {
    "RW1": (-1.0, 0.0, 0.0),
    "RW2": (0.0, -1.0, 0.0),
    "RW3": (0.0, 0.0, -1.0),
    "RW4": (-_S, -_S, -_S),
}
# 安装面中心（m）。AB3i 研究体的位置；S29 现行位置没有核。转子从星体同一位置扣出，位置不影响整星动力学。
WHEEL_BASE_CENTER_M = {
    "RW1": (0.131, 0.241, 0.138),
    "RW2": (0.287, 0.35275, 0.043),
    "RW3": (0.164, 0.241, 0.140),
    "RW4": (0.352794, 0.342794, 0.155423),
}
ROTOR_COM_OFFSET_M = 0.01575            # 转子质心 = 安装面中心 + 偏移 × 轴向
ROTOR_INERTIA_KGM2 = {"nominal": 9.55e-5, "lower": 7.84e-5, "upper": 1.05e-4}
ROTOR_MASS_KG = 0.265                   # 假设：数据单不给转子质量，沿用项目系统闭环的取值
ROTOR_TRANSVERSE_RATIO = 0.5            # 假设：薄盘，横向惯量 = 轴向的一半
WHEEL_TORQUE_MAX_NM = 0.008
WHEEL_SPEED_MAX_RAD_S = 5000.0 * 2.0 * math.pi / 60.0
WHEEL_MOMENTUM_MAX_NMS = 0.050
WHEEL_COULOMB_NM = 1.8e-4               # 类比轮换算，候选
WHEEL_VISCOUS_NMS_PER_RAD = 8.256e-7    # 类比轮换算，候选
WHEEL_FULLSPEED_TORQUE_RATIO_RANGE = (0.5, 1.0)   # 数据单没有力矩—转速曲线，探索范围

# ---------------------------------------------------------------- 两件工件（单销单孔插装）
# 质量属性取 keys.json 的 properties.pred：质心是放在存放座时的机体系坐标，惯量对质心、机体系轴向。
# S29 成员清单里两件的含增长质量是 0.360115 / 0.355076 kg，比这里各多约 6.6 g，差额留在星体里，没有追到来源。
PARTS = {
    "A": {
        "member_id": 1269,
        "name": "TMP-R1D-Q09-01",
        "mass_kg": 0.3535106330227631,
        "com_seat_m": (0.5759323189382044, 0.17874197479609413, 0.5416317743992362),
        "I_com_kgm2": (
            (0.0004496027786754115, -2.8304830409786082e-05, 4.880217809870218e-06),
            (-2.8304830409786082e-05, 9.229960671711288e-05, 2.804492550442136e-05),
            (4.880217809870218e-06, 2.804492550442136e-05, 0.00045689838949251855),
        ),
        "mated_pose": "S00",
    },
    "B": {
        "member_id": 1270,
        "name": "TMP-R1D-Q09-02",
        "mass_kg": 0.3484798763508063,
        "com_seat_m": (0.5759024692970672, 0.2778193814129038, 0.5416553311658641),
        "I_com_kgm2": (
            (0.0004415288805880881, 2.789450859770465e-05, 4.862999058803559e-06),
            (2.789450859770465e-05, 9.222139523630333e-05, -2.7721107359737878e-05),
            (4.862999058803559e-06, -2.7721107359737878e-05, 0.0004488162616073227),
        ),
        "mated_pose": "ST16",
    },
}

# ---------------------------------------------------------------- 夹持时两指的开度
# 冻结周期轨迹持件插装到保持结束（199–346 s）两指位置的值，m。这一段里变化不到 1 µm。
FINGER_GRASP_M = {"A": 16.9635e-3, "B": 16.9683e-3}

# ---------------------------------------------------------------- 销孔插装的接触力上限
# 项目 R1-E4.c 的插装上限（owner 2026-11-29 定）：轴向 20 N、径向 6 N。
CONTACT_FORCE_LIMIT_AXIAL_N = 20.0
CONTACT_FORCE_LIMIT_RADIAL_N = 6.0

SOURCES = {
    "finger_grasp": "冻结资产 TRAJ_CYCLE1.csv 的“A 指1 mm … B 指2 mm”四列，199–346 s",
    "contact_force_limits": "S29/00_CURRENT/checks/current/insert.json#limits.axial_N、#limits.radial_N",
    "peg_hole": "B2/baseline_r1/06_component_design_20261212/grasp22_audit2.py（DATUM_MM、PIN_R_MM、FACE_R_MM）；"
                "S29/00_CURRENT/checks/current/insert.json#physical_pin_mm、#cycles.1.alignment.bore_radius_mm、"
                "#cycles.1.hold.bore_bottom_margin_mm_ref（孔深 16 mm）；joint/keys.json#A.radial_mm、#A.angle_deg；"
                "S29/00_CURRENT/mass/wet29_run.json 的 shoulder_half_mm",
    "wheel_axes, wheel_base_center, rotor_com_offset, rotor_inertia nominal/lower":
        "B2/research_body/AB3i/SIM_PARAMS_B2_AB3i.json#wheels "
        "(sha256 01d40da7877fba9266b7f20afe69c688ae1e838151181300b5154389151e10a1)",
    "rotor_inertia upper, rotor_mass, transverse ratio, coulomb, viscous, torque ratio range":
        "B2/system_loop/sl/act/wheels.py 文件头与 B2/system_loop/sl/mb/augment.py WheelRotorLayer 的说明",
    "wheel torque / speed / momentum limits":
        "B2/adcs_completion/MOMENTUM_BUDGET.json#capability.wheels "
        "(sha256 69e50b4f728c4831880ee1ced525eab5fed663967d938af523b3a8d20cacf967)",
    "parts":
        "B2/baseline_r1/06_component_design_20261212/joint/keys.json#A.properties.pred, #B.properties.pred "
        "(sha256 5c317b520666b09c6f514149a08b77edbfa4c5b8d6d9d98c8cb4443b20a60283)",
}
