"""动量映射。

整星对系统质心的角动量对广义速度是线性的：L = M(q) q̇（世界系）。
  平移三列为零；转动三列是整星惯量；臂的各列是关节转动带出的角动量；飞轮各列是 J_w a_i。
姿态保持（星体角速度为零）时轮组要吸收的就是臂那一块：A h_w = L_0 − H(q) q̇_臂，
所以轮动量对关节速度是代数关系，轮力矩对关节加速度是代数关系。
"""
from __future__ import annotations

import mujoco
import numpy as np

DEG = np.pi / 180.0


class MomentumMap:
    def __init__(self, plant):
        self.plant = plant
        self.model = plant.model
        self._d = mujoco.MjData(self.model)
        self._arm_cols = np.r_[plant.arm_dof["A"], plant.arm_dof["B"]]

    def _momentum(self) -> np.ndarray:
        # 只要各体的速度（mj_comVel）；不用 mj_fwdVelocity，它会顺带调被动力回调（销孔接触挂在那上面）
        mujoco.mj_comVel(self.model, self._d)
        mujoco.mj_subtreeVel(self.model, self._d)
        return self._d.subtree_angmom[self.plant.root_body].copy()

    def angular_momentum_at(self, qpos, qvel) -> np.ndarray:
        self._d.qpos[:] = qpos
        self._d.qvel[:] = qvel
        mujoco.mj_fwdPosition(self.model, self._d)
        return self._momentum()

    def matrix(self, data, columns=None) -> np.ndarray:
        """M(q)，世界系。columns 缺省给全部 nv 列，否则只给点到的那些自由度的列。"""
        columns = range(self.model.nv) if columns is None else columns
        self._d.qpos[:] = data.qpos
        mujoco.mj_fwdPosition(self.model, self._d)
        out = np.zeros((3, len(columns)))
        for k, j in enumerate(columns):
            self._d.qvel[:] = 0.0
            self._d.qvel[j] = 1.0
            out[:, k] = self._momentum()
        return out

    def arm_block_body(self, data) -> np.ndarray:
        """H(q)，3×12（A 臂六列、B 臂六列），机体系。与星体姿态无关。"""
        rot = data.xmat[self.plant.root_body].reshape(3, 3)
        return rot.T @ self.matrix(data, self._arm_cols)

    def bias(self, data, eps: float = 1e-6) -> np.ndarray:
        """(dM/dt) q̇，世界系：广义速度分量不变、位形沿速度方向前后各挪 eps 秒的中心差分。"""
        out = []
        for sign in (1.0, -1.0):
            qpos = data.qpos.copy()
            mujoco.mj_integratePos(self.model, qpos, data.qvel, sign * eps)
            out.append(self.angular_momentum_at(qpos, data.qvel))
        return (out[0] - out[1]) / (2.0 * eps)

    def arm_momentum_series(self, q_deg, qd_deg_s) -> np.ndarray:
        """一串臂位形与关节速度（°、°/s，各 12 列，A 在前）对应的 H(q) q̇，N×3，机体系。
        星体不动、夹爪指取作业起始关键帧的位置。"""
        model = self.model
        mujoco.mj_resetDataKeyframe(model, self._d, model.key("SERVICE_START").id)
        qpos = self._d.qpos.copy()
        qvel = np.zeros(model.nv)
        qadr = np.r_[self.plant.arm_qpos["A"], self.plant.arm_qpos["B"]]
        out = np.zeros((len(q_deg), 3))
        for k, (q, qd) in enumerate(zip(np.asarray(q_deg, float), np.asarray(qd_deg_s, float))):
            qpos[qadr] = q * DEG
            qvel[self._arm_cols] = qd * DEG
            out[k] = self.angular_momentum_at(qpos, qvel)
        return out
