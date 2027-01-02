"""S29-R 双轨同步回放。仅读取对比 NPZ 和仓库内的 MJCF，只依赖 NumPy 与 MuJoCo。

python playback.py path/to/comparison.npz --check
python playback.py path/to/comparison.npz --view --scale 50 --speed 0.25

按 1 / 2 切换 Chrono 和原求解器，P 暂停，R 回到首帧，M 切换形变倍率。
假定首帧翼面未变形。坐标为惯性系米，顺序为 NY / PY、zm / zp、17 个展向站。
几何体只作示意。程序不会推进动力学时间步，也不修改原始数据。
"""
import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np

SOURCES = ('chrono', 'reference')
MJCF = (Path(__file__).resolve().parents[3] /
        '01_project/model_inputs/parameters/B2_S29.xml')


def load_results(path):
    with np.load(path, allow_pickle=False) as data:
        t = data['time']
        if t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError('time must be a finite, increasing vector')
        runs = {}
        for source in SOURCES:
            y = data['y_' + source]
            nodes = data['nodes_' + source]
            if y.shape != (len(t), 45) or nodes.shape != (len(t), 2, 2, 17, 3):
                raise ValueError(f'Incorrect state or node shape for {source}')
            if not np.isfinite(y).all() or not np.isfinite(nodes).all():
                raise ValueError(f'Nonfinite {source} result')
            if not np.allclose(np.linalg.norm(y[:, 3:7], axis=1), 1., rtol=0., atol=1e-8):
                raise ValueError(f'Non-unit {source} quaternion')
            runs[source] = (y, nodes)
    return t, runs


def model_without_meshes():
    """仅替换内存中用于显示的几何体，保留所有关节和工具点。"""
    import mujoco as mj
    tree = ET.fromstring(MJCF.read_text(encoding='utf-8'))
    for parent in tree.iter():
        for child in list(parent):
            if child.tag == 'mesh' or (child.tag == 'geom' and 'mesh' in child.attrib):
                parent.remove(child)

    def geom(body, kind, size, color, **attrs):
        ET.SubElement(body, 'geom', type=kind, size=size, rgba=color + ' 1',
                      contype='0', conaffinity='0', mass='0', **attrs)

    visual = ET.SubElement(tree, 'visual')
    ET.SubElement(visual, 'headlight', ambient='.44 .47 .53', diffuse='.65 .63 .60',
                  specular='.28 .28 .25')
    ET.SubElement(tree.find('asset'), 'texture', type='skybox', builtin='gradient',
                  rgb1='.09 .15 .19', rgb2='.02 .04 .075', width='256', height='256')
    shell, metal = '0.67 0.76 0.82', '0.22 0.30 0.37'
    bus = tree.find(".//body[@name='CUBE_WORLD']")
    geom(bus, 'box', '.212 .205 .19', shell, pos='.198 .2 .2')
    for base, color in zip(bus.findall('body'), ('0.08 0.67 0.79', '0.96 0.55 0.17')):
        geom(bus, 'capsule', '.04', metal, fromto='.36 .2 .29 ' + base.get('pos'))
        for body in base.iter('body'):
            geom(body, 'sphere', '.016' if body.find('body') is None else '.032', metal)
            if body.get('name').endswith('gripper_link'):
                geom(body, 'box', '.016 .08 .016', color, pos='-.042 0 0')
                for finger in body.findall('body'):
                    # The two finger frames have opposite y axes.
                    tip = '.06' if finger.get('name').endswith('right') else '-.06'
                    geom(finger, 'capsule', '.008', color, fromto=f'0 0 0 0 {tip} 0')
            else:
                for child in body.findall('body'):
                    geom(body, 'capsule', '.023', color, fromto='0 0 0 ' + child.get('pos'))
    for site in tree.iter('site'):
        site.set('rgba', '1 .3 .15 1' if site.get('name').endswith('PAD_TCP_HOLD') else '0 0 0 0')
    model = mj.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    expected = ['T_I_C']
    for hand in 'AB':
        expected += [f'arm_{hand}__joint{i}' for i in range(1, 7)]
        expected += [f'arm_{hand}__gripper_joint{i}' for i in (1, 2)]
    if model.nq != 23 or [model.joint(i).name for i in range(model.njnt)] != expected:
        raise ValueError('Expected T_I_C followed by 16 S29-R joint coordinates')
    return model


def rotation(q):
    import mujoco as mj
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, np.asarray(q, dtype=float) / np.linalg.norm(q))
    return mat.reshape(3, 3)


def display_nodes(run, i, scale):
    """只在机体系 C 中放大相对形变，不改动输入数组。"""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Wing display scale must be positive and finite')
    y, nodes = run
    rest = (nodes[0] - y[0, :3]) @ rotation(y[0, 3:7])
    R = rotation(y[i, 3:7])
    current = (nodes[i] - y[i, :3]) @ R
    return y[i, :3] + (rest + scale * (current - rest)) @ R.T


def draw_wings(scene, nodes):
    """沿输出测站绘制翼缘，板面用分段薄片近似。"""
    import mujoco as mj
    scene.ngeom = 0
    grey, gold = [.67, .76, .82, 1], [.94, .55, .16, 1]

    def add(kind, size, pos, mat, color):
        if scene.ngeom >= scene.maxgeom:
            raise ValueError('Not enough room for wing geometry')
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(g, kind, size, pos, mat.ravel(), color)
        g.category = mj.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1
        return g

    def rod(a, b, r, color):
        k = mj.mjtGeom.mjGEOM_CAPSULE
        g = add(k, np.ones(3), a, np.eye(3), color)
        mj.mjv_connector(g, k, r, a, b)

    for low, high in nodes:
        for j in (0, 4, 8, 12, 16):
            rod(low[j], high[j], .006, gold if j != 16 else grey)
        for edge in (low, high):
            for i in range(16):
                rod(edge[i], edge[i + 1], .007 if i < 4 else .0025, grey)
        # The four yoke intervals are open. Orthogonalize each plate strip.
        mid = (low + high) / 2
        tangent = np.diff(mid[4:], axis=0)
        width = (high[4:16] - low[4:16] + high[5:] - low[5:]) / 2
        normal = np.cross(tangent, width)
        lengths = np.linalg.norm(tangent, axis=1)
        areas = np.linalg.norm(normal, axis=1)
        if min(lengths.min(), areas.min()) <= 1e-12:
            raise ValueError('Degenerate wing strip')
        along = tangent / lengths[:, None]
        up = normal / areas[:, None]
        frames = np.stack([along, np.cross(up, along), up], axis=-1)
        for k, mat in enumerate(frames):
            add(mj.mjtGeom.mjGEOM_BOX,
                np.array([lengths[k]/2, areas[k]/(2*lengths[k]), .003]),
                (mid[4+k] + mid[5+k])/2, mat, [.045, .20 + .04*(k % 2), .47, 1])


def apply_state(model, data, y, t):
    import mujoco as mj
    data.time = float(t)
    data.qpos[:] = y[:23]
    data.qvel[:] = y[23:45]
    # MuJoCo free-joint angular rates are body components, unlike the archive.
    data.qvel[3:6] = rotation(y[3:7]).T @ y[26:29]
    mj.mj_forward(model, data)


def check(model, t, runs, scale):
    """无窗口检查两套求解器的回放数据，不创建 OpenGL 上下文。"""
    import mujoco as mj
    data = mj.MjData(model)
    scene = mj.MjvScene(model, maxgeom=256)
    tcp = {}
    error = 0.
    for source, run in runs.items():
        y, nodes = run
        tcp[source] = np.empty((len(t), 2, 3))
        for i, instant in enumerate(t):
            apply_state(model, data, y[i], instant)
            for hand, letter in enumerate('AB'):
                tcp[source][i, hand] = data.site(f'arm_{letter}__PAD_TCP_HOLD').xpos
            diff = display_nodes(run, i, 1.) - nodes[i]
            error = max(error, float(np.linalg.norm(diff, axis=-1).max()))
            draw_wings(scene, display_nodes(run, i, scale))
            if not np.isfinite(tcp[source][i]).all() or not all(
                    np.isfinite(g.mat).all() and np.isfinite(g.pos).all()
                    for g in scene.geoms[:scene.ngeom]):
                raise ValueError('Nonfinite playback geometry')
    if error > 1e-10:
        raise ArithmeticError('Wing coordinate round trip failed')
    delta = tcp['chrono'] - tcp['reference']
    return dict(frames_per_source=len(t), nodes_per_frame=68, scale=scale,
                world_roundtrip_max_m=error, mujoco=mj.__version__,
                tcp_max_difference_AB_m=np.linalg.norm(delta, axis=-1).max(axis=0).tolist())


def view(model, t, runs, source, scale, speed):
    import mujoco as mj
    import mujoco.viewer
    from queue import SimpleQueue
    data = mj.MjData(model)
    keys = SimpleQueue()
    switches = (t[1:] + t[:-1]) / 2
    position, paused, amplify = 0., False, True
    with mujoco.viewer.launch_passive(model, data, key_callback=keys.put,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.27, .20, .2]
            viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 150, -28, 4.15
        last = time.monotonic()
        while viewer.is_running():
            now = time.monotonic()
            if not paused and len(t) > 1:
                position = (position + speed * (now - last)) % (t[-1] - t[0])
            last = now
            while not keys.empty():
                key = keys.get()
                if key in (49, 50):
                    source = SOURCES[key - 49]
                elif key == ord('P'):
                    paused = not paused
                elif key == ord('M'):
                    amplify = not amplify
                elif key == ord('R'):
                    position = 0.
            i = np.searchsorted(switches, t[0] + position)
            factor = scale if amplify else 1.
            run = runs[source]
            with viewer.lock():
                apply_state(model, data, run[0][i], t[i])
                draw_wings(viewer.user_scn, display_nodes(run, i, factor))
            viewer.set_texts((None, None,
                              f'S29-R   {source}   {t[i]:.4f} s   wing x{factor:g}',
                              '1/2 model   P pause   M scale   R rewind'))
            viewer.sync()
            time.sleep(1/60)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('archive', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='无窗口检查两条轨迹（默认）')
    mode.add_argument('--view', action='store_true', help='打开 MuJoCo 交互回放窗口')
    parser.add_argument('--source', choices=SOURCES, default='chrono', help='首次显示的轨迹')
    parser.add_argument('--scale', type=float, default=1., help='形变倍率，默认 1')
    parser.add_argument('--speed', type=float, default=.25, help='播放速度，默认 0.25 倍速')
    args = parser.parse_args()
    if not np.isfinite([args.speed, args.scale]).all() or min(args.speed, args.scale) <= 0:
        parser.error('speed and scale must be positive and finite')
    t, runs = load_results(args.archive)
    model = model_without_meshes()
    if args.view:
        view(model, t, runs, args.source, args.scale, args.speed)
    else:
        print(json.dumps(check(model, t, runs, args.scale), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
