"""冻结资产只读守卫：哈希对不上、名字没登记的文件一律不给用。"""
import hashlib
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from s29core import frozen

XML_SHA = "fc36ccf09b3d0aabd9a5fde12ecc1669c9276134743eadb874670f2cbd7086e9"


class FrozenGuard(unittest.TestCase):
    def test_verified_returns_the_pinned_frozen_xml(self):
        p = frozen.verified("B2_S29.xml")
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), XML_SHA)

    def test_changed_copy_is_rejected(self):
        src = frozen.ASSET_DIR / "B2_S29.xml"
        with tempfile.TemporaryDirectory() as t:
            raw = bytearray(src.read_bytes())
            raw[-2] ^= 0x01
            (Path(t) / "B2_S29.xml").write_bytes(bytes(raw))
            with self.assertRaises(frozen.FrozenAssetChanged):
                frozen.verified("B2_S29.xml", asset_dir=Path(t))

    def test_unregistered_name_is_rejected(self):
        with self.assertRaises(frozen.FrozenAssetUnknown):
            frozen.verified("B2_S29.urdf")

    def test_poses_table_has_seat_start_and_mated_rows(self):
        poses = frozen.load_poses()
        for name in (frozen.POSE_SEAT, frozen.POSE_S00, frozen.POSE_ST16):
            qa, qb = poses[name]
            self.assertEqual((len(qa), len(qb)), (6, 6))
        self.assertAlmostEqual(poses[frozen.POSE_S00][0][0], 26.343396, places=9)
        self.assertAlmostEqual(poses[frozen.POSE_ST16][1][2], -50.486129, places=9)


LIGHT = ("B2_S29.xml", "B2_S29_props.json", "REFERENCE_29.json", "JOINT_RANGES.csv", "POSES.csv", "ACTUATOR_LIMITS.csv")


def light_copy(folder: Path) -> Path:
    """只有模型和参数表、没有网格和轨迹的资产目录（公开仓库主分支里就是这样）。"""
    folder.mkdir(parents=True)
    for name in LIGHT:
        shutil.copyfile(frozen.ASSET_DIR / name, folder / name)
    return folder


class WhereTheAssetsAre(unittest.TestCase):
    """同一份代码放在两个地方用：本机工作区（旁边有 assets/s29r_base/），公开仓库（10_research/control/paper1/）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.addCleanup(self._tmp.cleanup)
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.env_before = os.environ.pop(frozen.ASSET_DIR_ENV, None)

    def code(self, *parts) -> Path:
        here = self.root.joinpath(*parts, "s29core")
        here.mkdir(parents=True)
        return here / "frozen.py"

    def test_workspace_layout(self):
        assets = light_copy(self.root / "ws" / "assets" / "s29r_base")
        self.assertEqual(frozen.find_asset_dir(self.code("ws", "paper1")), assets)

    def test_public_repo_layout_uses_the_parameter_files_on_main(self):
        params = light_copy(self.root / "repo" / "01_project" / "model_inputs" / "parameters")
        self.assertEqual(frozen.find_asset_dir(self.code("repo", "10_research", "control", "paper1")), params)

    def test_an_unpacked_release_package_wins_over_the_light_files(self):
        light_copy(self.root / "repo" / "01_project" / "model_inputs" / "parameters")
        package = light_copy(self.root / "repo" / "S29" / "00_CURRENT" / "01_model")
        self.assertEqual(frozen.find_asset_dir(self.code("repo", "10_research", "control", "paper1")), package)

    def test_environment_variable_wins(self):
        light_copy(self.root / "ws" / "assets" / "s29r_base")
        elsewhere = light_copy(self.root / "elsewhere")
        os.environ[frozen.ASSET_DIR_ENV] = str(elsewhere)
        self.assertEqual(frozen.find_asset_dir(self.code("ws", "paper1")), elsewhere)

    def test_environment_variable_pointing_at_nothing_is_an_error(self):
        light_copy(self.root / "ws" / "assets" / "s29r_base")
        os.environ[frozen.ASSET_DIR_ENV] = str(self.root / "missing")
        with self.assertRaises(FileNotFoundError):
            frozen.find_asset_dir(self.code("ws", "paper1"))

    def test_nothing_found_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            frozen.find_asset_dir(self.code("lonely", "paper1"))

    def test_this_checkout_resolves_to_a_directory_with_the_model(self):
        if self.env_before is not None:                 # 这次运行本来就设了环境变量
            os.environ[frozen.ASSET_DIR_ENV] = self.env_before
        self.assertEqual(frozen.find_asset_dir(Path(frozen.__file__)), frozen.ASSET_DIR)
        self.assertTrue((frozen.ASSET_DIR / "B2_S29.xml").is_file())


class WhatIsThere(unittest.TestCase):
    """网格和两条名义轨迹不在公开仓库主分支里（在发布包里）。代码要能问“有没有”。"""

    def test_light_directory_has_the_model_but_no_meshes_or_trajectories(self):
        with tempfile.TemporaryDirectory() as t:
            light = light_copy(Path(t) / "parameters")
            with mock.patch.object(frozen, "ASSET_DIR", light):
                self.assertTrue(frozen.available("B2_S29.xml"))
                self.assertFalse(frozen.available("TRAJ_CYCLE1.csv"))
                self.assertFalse(frozen.meshes_available())

    def test_a_directory_with_stl_files_has_meshes(self):
        with tempfile.TemporaryDirectory() as t:
            light = light_copy(Path(t) / "parameters")
            (light / "meshes").mkdir()
            self.assertFalse(self._meshes(light))            # 空目录不算
            (light / "meshes" / "A1.stl").write_bytes(b"solid")
            self.assertTrue(self._meshes(light))

    @staticmethod
    def _meshes(folder):
        with mock.patch.object(frozen, "ASSET_DIR", folder):
            return frozen.meshes_available()

    def test_unregistered_names_are_never_available(self):
        with self.assertRaises(frozen.FrozenAssetUnknown):
            frozen.available("B2_S29.urdf")


if __name__ == "__main__":
    unittest.main()
