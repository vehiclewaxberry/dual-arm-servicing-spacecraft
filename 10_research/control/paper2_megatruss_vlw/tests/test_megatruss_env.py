"""Unit tests for MegaTruss-VLW Bench on S29-R (works with or without optional display STLs)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from controllers import MegaTrussBimanualExpert, SafeTrussCBF
from orbital_truss_env import ARCHETYPE_SPECS, MegaTrussConfig, MegaTrussEnv
from orbital_truss_env.features import LANG_DIM, STATE_DIM, extract_policy_inputs


class TestMegaTrussEnvAndCBF(unittest.TestCase):
    def test_all_three_archetypes_and_mass_modes_build(self) -> None:
        for arch in ARCHETYPE_SPECS:
            env = MegaTrussEnv(MegaTrussConfig(archetype=arch, granularity="HYBRID", mass_mode="PREDICTED"))
            obs = env.reset()
            self.assertAlmostEqual(env.base_spacecraft_mass_kg, 68.413695, places=5)
            self.assertEqual(len(env.unit_defs), 4)
            feat = extract_policy_inputs(obs)
            self.assertEqual(feat["state"].shape, (STATE_DIM,))
            self.assertEqual(feat["lang"].shape, (LANG_DIM,))
            self.assertEqual(feat["node_feats"].shape, (8, 6))
            self.assertEqual(feat["adj"].shape, (8, 8))
            self.assertEqual(feat["graph_phys"].shape, (5,))
            env.close()

        env_basic = MegaTrussEnv(
            MegaTrussConfig(archetype="APERTURE_BACKPLANE", granularity="PIECE_PART", mass_mode="BASIC")
        )
        env_basic.reset()
        self.assertAlmostEqual(env_basic.base_spacecraft_mass_kg, 59.502783, places=5)
        self.assertEqual(len(env_basic.unit_defs), 6)
        env_basic.close()

    def test_closed_loop_cbf_and_expert_steps(self) -> None:
        env = MegaTrussEnv(MegaTrussConfig(archetype="SSPS_BEAM", granularity="SUBMODULE"))
        expert = MegaTrussBimanualExpert(env, SafeTrussCBF())
        obs = env.reset()
        info = None
        for _ in range(25):
            act = expert.compute_action(obs, info)
            obs, _, _, info = env.step(
                act["tau_A"], act["tau_B"], act["grip_A"], act["grip_B"], rcs_force_body=act["rcs_force_body"]
            )
            self.assertLessEqual(float(info["peak_rw_momentum_mNms"]), 40.0)
            self.assertEqual(int(info["strut_collisions"]), 0)
        env.close()


if __name__ == "__main__":
    unittest.main()
