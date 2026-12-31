"""参数表逐项对照项目原件。原件不在公开仓库里：环境变量 S29_PROJECT_B2 指到项目的 80_b2_onorbit 目录时才跑，否则跳过。"""
import hashlib
import json
import os
import unittest
from pathlib import Path

import numpy as np

from s29core import params

B2 = Path(os.environ.get("S29_PROJECT_B2", "S29_PROJECT_B2 没设"))
SIM = B2 / "research_body/AB3i/SIM_PARAMS_B2_AB3i.json"
KEYS = B2 / "baseline_r1/06_component_design_20261212/joint/keys.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@unittest.skipUnless(SIM.is_file() and KEYS.is_file(), "项目原件读不到（环境变量 S29_PROJECT_B2 没设或指错）")
class Provenance(unittest.TestCase):
    def test_wheel_table_equals_project_simparams(self):
        self.assertEqual(sha(SIM), "01d40da7877fba9266b7f20afe69c688ae1e838151181300b5154389151e10a1")
        w = json.loads(SIM.read_text(encoding="utf8"))["wheels"]
        for name in params.WHEEL_NAMES:
            self.assertLess(np.max(np.abs(np.array(w["spin_axis_body"][name]) - params.WHEEL_AXES_BODY[name])), 1e-15, name)
            self.assertLess(np.max(np.abs(np.array(w["base_center_mm"][name]) * 1e-3 - params.WHEEL_BASE_CENTER_M[name])), 1e-12, name)
        self.assertEqual(w["rotor_com_offset_from_base_mm"] * 1e-3, params.ROTOR_COM_OFFSET_M)
        self.assertEqual(w["rotor_inertia_kg_m2"]["nominal"], params.ROTOR_INERTIA_KGM2["nominal"])
        self.assertEqual(w["rotor_inertia_kg_m2"]["lower"], params.ROTOR_INERTIA_KGM2["lower"])
        self.assertEqual(w["torque_max_mNm"] * 1e-3, params.WHEEL_TORQUE_MAX_NM)
        self.assertEqual(w["momentum_max_mNms"] * 1e-3, params.WHEEL_MOMENTUM_MAX_NMS)
        self.assertAlmostEqual(w["speed_at_max_rpm"] * 2 * np.pi / 60, params.WHEEL_SPEED_MAX_RAD_S, delta=1e-12)
        self.assertLess(params.ROTOR_MASS_KG, w["mass_kg_each"])

    def test_part_table_equals_project_keys(self):
        self.assertEqual(sha(KEYS), "5c317b520666b09c6f514149a08b77edbfa4c5b8d6d9d98c8cb4443b20a60283")
        k = json.loads(KEYS.read_text(encoding="utf8"))
        for arm in "AB":
            src, mine = k[arm]["properties"]["pred"], params.PARTS[arm]
            self.assertEqual(k[arm]["id"], mine["member_id"])
            self.assertEqual(src["mass_kg"], mine["mass_kg"])
            self.assertLess(np.max(np.abs(np.array(src["com_seat_mm"]) * 1e-3 - mine["com_seat_m"])), 1e-15)
            self.assertLess(np.max(np.abs(np.array(src["I_com_kgm2"]) - np.array(mine["I_com_kgm2"]))), 1e-18)


if __name__ == "__main__":
    unittest.main()
