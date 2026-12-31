"""从 S29-R 的 13 个原始输入文件重建数值表。仅在重新提取时需要原始文件。
运行 python extract.py [参数目录]。已生成 data/ 时数值计算可完全离线进行。
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import numpy as np
from rotations import from_rpy, from_quat

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
SRC = HERE.parents[2] / '01_project' / 'model_inputs' / 'parameters'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.reader(f))[1:]


def write_table(name, header, rows):
    with (DATA / name).open('w', encoding='utf-8-sig', newline='') as f:
        out = csv.writer(f)
        out.writerow(header.split(','))
        out.writerows(rows)


def verify_source(src):
    manifest = read_pairs(src.parent / 'research_inputs.json')
    rows = []
    for item in field(manifest,'files'):
        path = Path(field(item,'path'))
        if path.parent.as_posix() == '01_model' and not path.name.startswith('TRAJ_'):
            rows.append((path.name,field(item,'bytes'),field(item,'sha256')))
    if len(rows) != 13:
        raise ValueError("输入清单不完整")
    for name, size, sha in rows:
        raw = (src / name).read_bytes()
        if len(raw) != int(size) or hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("源文件校验失败 " + name)
    print('SHA-256 13/13 OK', field(manifest,'revision'))


def read_pairs(path):
    # 外部 JSON 只作交叉检查，使用顺序键值对读取，不创建参数字典。
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=tuple)


def field(pairs, name):
    return next(value for key, value in pairs if key == name)


def values(node, key):
    return np.array(node.get(key).split(), dtype=float)


def compare(x, y, tol=2.e-13):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol)


def tensor6(A):
    return A[0, 0], A[1, 1], A[2, 2], A[0, 1], A[0, 2], A[1, 2]


def extract_version(src, tier):
    stem = 'B2_S29' if tier == 'PREDICTED' else 'B2_S29_BASIC'
    robot = ET.parse(src / (stem+'.urdf')).getroot()
    model = ET.parse(src / (stem+'.xml')).getroot()
    props = read_pairs(src / (stem+'_props.json'))
    links = field(props, 'links')
    frames = field(read_pairs(src / 'ARM_FRAMES.json'), 'transform_local_to_body')
    motors = read_rows(src / 'ACTUATOR_LIMITS.csv')
    # 工件只有标记坐标，不给它分配质量。两个工具系追加在 21 个有质量刚体之后。
    bodies = [b for b in robot.findall('link') if b.find('inertial') is not None]
    names = [b.get('name') for b in bodies]
    names += ['arm_A__PAD_TCP_HOLD', 'arm_B__PAD_TCP_HOLD']
    mj = model.findall('.//worldbody//body')
    if len(bodies) != 21 or len(mj) != 21 or names[0] != 'CUBE_R2':
        raise ValueError("刚体数或基座名称不符")

    inertia_rows, geom = [], []
    for i, body in enumerate(bodies):
        name = names[i] if i else 'CUBE_WORLD'
        if mj[i].get('name') != name:
            raise ValueError(name)
        ur = body.find('inertial')
        m = float(ur.find('mass').get('value'))
        c = values(ur.find('origin'), 'xyz')
        U = from_rpy(values(ur.find('origin'), 'rpy'))
        xx, yy, zz, xy, xz, yz = [float(ur.find('inertia').get('i'+s))
                                  for s in ('xx','yy','zz','xy','xz','yz')]
        # 非对角元已经带符号。质心不动，只转动惯量轴。
        I = U @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ U.T
        ref = field(links, name)
        compare(m, field(ref, 'm_kg'))
        compare(c, field(ref, 'com_m'))
        compare(I, field(ref, 'I_com_kgm2'))
        mi = mj[i].find('inertial')
        V = from_quat(values(mi, 'quat'))
        compare(m, float(mi.get('mass')))
        compare(c, values(mi, 'pos'))
        compare(I, V @ np.diag(values(mi, 'diaginertia')) @ V.T)
        a, b, d = np.linalg.eigvalsh(I)
        if m <= 0 or a <= 0 or a+b < d-1.e-14:
            raise ValueError("惯性参数不满足物理约束 " + name)
        inertia_rows.append([i, names[i], m, *c, *tensor6(I)])
    compare(sum(row[2] for row in inertia_rows), field(props, 'mass_kg'), 1.e-10)

    k = 0
    for i in range(1, len(names)):
        joint = next(j for j in robot.findall('joint') if j.find('child').get('link') == names[i])
        jname = joint.get('name')
        parent = names.index(joint.find('parent').get('link'))
        if parent >= i:
            raise ValueError("父刚体顺序不符")
        kind = ('fixed','revolute','prismatic').index(joint.get('type'))
        p = values(joint.find('origin'), 'xyz')
        rpy = values(joint.find('origin'), 'rpy')
        R = from_rpy(rpy)
        other = mj[i] if i < 21 else model.find(".//site[@name='" + names[i] + "']")
        compare(p, values(other, 'pos'))
        compare(R, from_quat(values(other, 'quat')))
        if i in (1, 11):
            T = np.array(field(frames, 'A' if i == 1 else 'B'))
            compare(p, T[:3, 3])
            compare(R, T[:3, :3])
        axis = np.zeros(3)
        limits = ['', '', '', '']
        column = -1
        if kind:
            column = k
            axis = values(joint.find('axis'), 'xyz')
            compare(np.linalg.norm(axis), 1.)
            limits = [float(joint.find('limit').get(s)) for s in
                      ('lower', 'upper', 'effort', 'velocity')]
            j2 = other.find('joint')
            if (motors[k][0] != jname or j2.get('name') != jname or
                    j2.get('type') != ('hinge' if kind == 1 else 'slide')):
                raise ValueError(jname)
            compare(axis, values(j2, 'axis'))
            compare(limits[:2], values(j2, 'range'))
            compare(limits[:3], np.array(motors[k][4:6]+[motors[k][3]], float))
            k += 1
        geom.append([i, names[i], jname, parent, kind, column, *p, *rpy, *axis, *limits])
    if k != 16:
        raise ValueError("关节数不符")
    keys = np.array([values(model.find(".//key[@name='"+s+"']"), 'qpos')
                     for s in ('PARK_O01', 'SERVICE_START')])
    compare(keys[:, :7], np.tile([0.,0.,0.,1.,0.,0.,0.], (2, 1)))
    return inertia_rows, geom, keys[:, 7:]


def main(src):
    verify_source(src)
    pred, geom, keys = extract_version(src, 'PREDICTED')
    basic, geom2, keys2 = extract_version(src, 'BASIC')
    if geom != geom2:
        raise ValueError("两种质量版本的几何不一致")
    compare(keys, keys2)
    poses = read_rows(src / 'POSES.csv')
    arms = np.r_[0:6, 8:14]
    q = np.tile(keys[0], (len(poses), 1))
    q[:, arms] = np.deg2rad(np.array([r[1:] for r in poses], float))
    # 原表中 SVC00 只给到小数点后 6 位（度），XML 保留了更多有效数字。
    compare(q[0], keys[0])
    compare(q[5, arms], np.deg2rad(np.round(np.rad2deg(keys[1, arms]), 6)))
    compare(q[5, [6,7,14,15]], keys[1, [6,7,14,15]])
    print('SVC00 table vs XML max |dq| (rad)', np.max(np.abs(q[5]-keys[1])))
    DATA.mkdir(exist_ok=True)
    hdr = 'id,link,m_kg,cx_m,cy_m,cz_m,Ixx,Iyy,Izz,Ixy,Ixz,Iyz'
    write_table('predicted.csv', hdr, pred)
    write_table('basic.csv', hdr, basic)
    jhdr = ('id,link,joint,parent,type,q_index,x_m,y_m,z_m,roll_rad,pitch_rad,yaw_rad,'
            'ax,ay,az,lower,upper,effort,velocity_prior')
    write_table('joints.csv', jhdr, geom)
    # 便于人工审查的合并表，基座自由关节没有固定安装角或关节限位。
    combined = []
    for mode, bodies in (('PREDICTED', pred), ('BASIC', basic)):
        for i, row in enumerate(bodies):
            joint = geom[i-1][2:] if i else ['T_I_C', '', 'free'] + ['']*14
            if i:
                joint[2] = ('fixed','revolute','prismatic')[joint[2]]
                if joint[3] == -1:
                    joint[3] = ''
            combined.append([mode, *row, *joint])
    write_table('S29_parameters.csv', 'tier,'+hdr+','+jhdr.split(',',2)[2], combined)
    qhdr = 'pose,A1,A2,A3,A4,A5,A6,Ag1,Ag2,B1,B2,B3,B4,B5,B6,Bg1,Bg2'
    write_table('poses.csv', qhdr, [[row[0], *angles] for row, angles in zip(poses, q)])
    write_table('keyframes.csv', qhdr, [['PARK_O01', *keys[0]], ['SERVICE_START', *keys[1]]])
    ref = read_pairs(src / 'REFERENCE_29.json')
    cad = []
    for tier in ('PREDICTED', 'BASIC'):
        for name in ('O01','SVC00'):
            target = field(field(ref, name), tier)
            cad.append([tier, name, field(target, 'm_kg'), *(np.array(field(target, 'com_mm'))/1000),
                        *tensor6(np.array(field(target, 'I_com_kgm2')))])
    write_table('cad_reference.csv', 'tier,pose,' + hdr.split(',', 2)[2], cad)
    print('URDF / MJCF / props, 2 x 21 bodies, 16 joints, 10 poses OK')


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else SRC)
