"""四铰间的被动耦合。只在新试验显式选择铰阻尼时需要本地扩展。"""
import numpy as np

from hinge_damping import check_matrix


def mount(wings, matrix):
    import pychrono as ch
    matrix = check_matrix(matrix)
    if not matrix.any():
        return
    try:
        import s29loads
    except ImportError as exc:
        raise RuntimeError('需要 native/build.py 构建的铰阻尼扩展，见 RINGDOWN.md') from exc
    for i in (0, 4):
        frames = ch.vector_ChLoadable()
        for inner, outer, _, _ in wings.hinges[i:i+4]:
            frames.append(inner)
            frames.append(outer)
        s29loads.add_hinge_load(wings.loads, frames, matrix.ravel().tolist())


def rates(wings):
    """报告坐标与 Wings.observe 一致。每翼四个铰的符号相同。"""
    return np.array([-side*(b.GetAngVelLocal().z-a.GetAngVelLocal().z)
                     for a, b, side, _ in wings.hinges]).reshape(2, 4)
