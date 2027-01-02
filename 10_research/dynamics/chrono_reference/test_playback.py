"""回放接口回归检查，无需窗口、Chrono 或现成的轨迹文件。"""
import importlib.util
import io
import unittest

import numpy as np

import playback as play


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'optional MuJoCo dependency')
class TestPlayback(unittest.TestCase):
    def setUp(self):
        self.model = play.model_without_meshes()
        self.t = np.array([0., .02])
        self.y = np.zeros((2, 45))
        self.y[:, :23] = self.model.key('SERVICE_START').qpos
        self.y[1, :3] = [.1, -.2, .05]
        self.y[1, 3:7] = np.array([1, 0, 0, 1])/np.sqrt(2)
        self.y[1, 26:29] = [1, 0, 0]
        rest = np.zeros((2, 2, 17, 3))
        rest[:, :, :, 0] = -.014
        rest[:, :, :, 1] = .2 + np.array([-1., 1.])[:, None, None]*np.linspace(.215, 1.774, 17)
        rest[:, :, :, 2] = np.array([[.015], [.385]])
        self.nodes = np.stack((rest, rest @ play.rotation(self.y[1, 3:7]).T + self.y[1, :3]))

    def test_deformation_only(self):
        run = self.y, self.nodes
        np.testing.assert_allclose(play.display_nodes(run, 1, 50), self.nodes[1], atol=1e-13)
        self.nodes[1, 0, :, -1, 1] += .001
        frozen = self.nodes.copy()
        expected = self.nodes[1].copy()
        expected[0, :, -1, 1] += .049
        np.testing.assert_allclose(play.display_nodes(run, 1, 50), expected, atol=1e-13)
        np.testing.assert_array_equal(self.nodes, frozen)

    def test_arm_motion_and_rotation(self):
        import mujoco as mj
        data = mj.MjData(self.model)
        play.apply_state(self.model, data, self.y[1], self.t[1])
        np.testing.assert_allclose(data.qvel[3:6], [0, -1, 0], atol=1e-14)
        other = self.y.copy()
        other[1, 7] += .05
        summary = play.check(self.model, self.t, {'chrono': (self.y, self.nodes),
                                                'reference': (other, self.nodes)}, 20.)
        a, b = summary['tcp_max_difference_AB_m']
        self.assertGreater(a, 1e-4)
        self.assertLess(b, 1e-12)

    def test_decreasing_time_rejected(self):
        f = io.BytesIO()
        np.savez(f, time=self.t[::-1], y_chrono=self.y, y_reference=self.y,
                 nodes_chrono=self.nodes, nodes_reference=self.nodes)
        f.seek(0)
        with self.assertRaisesRegex(ValueError, 'time'):
            play.load_results(f)


if __name__ == '__main__':
    unittest.main()
