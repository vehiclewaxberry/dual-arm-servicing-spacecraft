"""S29-R 双翼 ANCF 3423，直接连接自由基座，不通过轨迹施加基座运动。
沿用 Lang-boo 229c3e62 的壳节点和方向约束思路，按四段和弹性铰线重新建模。
"""
import numpy as np
import pychrono as ch
import pychrono.fea as fea

from rotations import from_quat
from assembly import xyz

V = ch.ChVector3d


def parallel(r):
    return (r @ r) * np.eye(3) - np.outer(r, r)


def split_interfaces(baseline, spec, roots, frame_mass):
    """扣除边框质量及一、二阶质量矩。边框用于约束，正小惯量避免孤立零质量自由度。"""
    m, c, I = (p.copy() for p in baseline)
    first = m[0] * c[0]
    origin = I[0] + m[0] * parallel(c[0])
    for side, root in zip((-1, 1), roots):
        for s in np.repeat(np.r_[0., np.cumsum(spec['lengths'])[:-1]], [1, 2, 2, 2]):
            x = root + [0., side*s, 0.]
            m[0] -= frame_mass
            first -= frame_mass*x
            origin -= frame_mass*(parallel(x) + np.eye(3)*.01)
    c[0] = first / m[0]
    I[0] = origin - m[0]*parallel(c[0])
    eig = np.linalg.eigvalsh(I[0])
    if m[0] <= 0 or eig[0] <= 0 or eig[0]+eig[1] < eig[2]:
        raise ValueError('边框分离后平台惯量无效')
    return m, c, I


def make_panel(system, root, side, length, width, thickness, mass, EI, ns, nc, nu, gxy=None, beta=0.,
               consistent_eas=False):
    """匹配段质量与面外 EI。可指定壳面内剪切模量 gxy。两翼局部轴均为 +Y、+Z、+X。"""
    if not np.isfinite(beta) or beta < 0:
        raise ValueError('壳阻尼系数须为有限非负值')
    mesh = fea.ChMesh()
    young = 12 * EI / (width * thickness**3)
    rho = mass/(length*width*thickness)
    shear = young/(2*(1+nu))
    if gxy is None:
        material = fea.ChMaterialShellANCF(rho, young, nu)
        gxy = shear
    else:
        if not (np.isfinite(gxy) and gxy > 0):
            raise ValueError('壳面内剪切模量必须为正')
        material = fea.ChMaterialShellANCF(rho, V(young,young,young),
                                         V(nu,nu,nu), V(gxy,shear,shear))
    nodes, quads = [], []
    x, y, z = root
    for u in np.linspace(min(0,side*length), max(0,side*length), ns+1):
        for v in np.linspace(-width/2, width/2, nc+1):
            node = fea.ChNodeFEAxyzD(V(x,y+u,z+v), V(1,0,0))
            node.SetMass(0.)
            mesh.AddNode(node)
            nodes.append(node)
    for i in range(ns):
        for j in range(nc):
            a = i*(nc+1) + j
            ids = (a, a+nc+1, a+nc+2, a+1)
            quads.append(ids)
            shell = fea.ChElementShellANCF_3423()
            shell.SetNodes(*(nodes[q] for q in ids))
            shell.SetDimensions(length/ns, width/nc)
            shell.AddLayer(thickness, 0., material)
            shell.SetAlphaDamp(beta)
            if consistent_eas:
                if not hasattr(shell, 'SetConsistentEAS'):
                    raise RuntimeError('当前 PyChrono 缺少 EAS 修复，按 RINGDOWN.md 在隔离环境构建')
                shell.SetConsistentEAS(True)
            mesh.AddElement(shell)
    system.Add(mesh)
    return dict(nodes=nodes, quads=np.asarray(quads), length=length, width=width,
                thickness=thickness, mass=mass, young=young, gxy=gxy, nu=nu, ns=ns, nc=nc,
                mesh=mesh)


def rotation(body):
    q = body.GetRot()
    return from_quat(np.array([q.e0, q.e1, q.e2, q.e3]))


class Wings:
    def __init__(self, system, base, spec, roots, ns=2, nc=2, nu=.3, frame_mass=1e-7,
                 gxy=None, beta=0., yoke_nc=None, consistent_eas=False):
        if yoke_nc is not None and (type(yoke_nc) is not int or yoke_nc < 1):
            raise ValueError('连接架弦向网格数须为正整数')
        self.system, self.roots = system, roots
        self.ns, self.nc = ns, nc
        self.mass = frame_mass
        self.edges, self.panels, self.hinges = [], [], []
        self.constraints = []
        self.pivots = []
        self.loads = ch.ChLoadContainer()
        system.Add(self.loads)
        self.span = sum(spec['lengths'])
        self.chord = spec['chords'][-1]
        segment_beta = np.broadcast_to(np.asarray(beta, dtype=float), (4,))
        self.weights = np.r_[.5, np.ones(nc-1), .5]/nc
        for side, root in zip((-1, 1), roots):
            inner = base
            origin = root.copy()
            for i, length in enumerate(spec['lengths']):
                chord_cells = yoke_nc if i == 0 and yoke_nc is not None else nc
                p = make_panel(system, origin, side, length, spec['chords'][i],
                               spec['thicks'][i], spec['masses'][i], spec['EI'][i], ns,chord_cells,nu,
                               None if gxy is None else gxy[i], float(segment_beta[i]), consistent_eas)
                self.panels.append(p)
                row = np.arange((ns+1)*(chord_cells+1)).reshape(ns+1,chord_cells+1)[::side]
                p['rows'] = row
                outer = self.edge(origin, [p['nodes'][j] for j in row[0]])
                frame = ch.ChFramed(V(*origin), ch.ChQuaterniond(1,0,0,0))
                joint = ch.ChLinkLockRevolute()
                joint.Initialize(outer, inner, frame)
                self.pivots.append((inner,outer,inner.TransformPointParentToLocal(V(*origin))))
                system.Add(joint)
                k = spec['k_hinges'][i]
                self.loads.Add(ch.ChLoadBodyBodyBushingMate(
                    outer, inner, frame, V(), V(), V(0,0,k), V()))
                self.hinges.append((inner, outer, side, k))
                origin[1] += side*length
                if i < 3:
                    inner = self.edge(origin, [p['nodes'][j] for j in row[-1]])

    def edge(self, origin, nodes):
        edge = ch.ChBody()
        edge.SetPos(V(*origin))
        edge.SetMass(self.mass)
        edge.SetInertiaXX(V(*([self.mass*.01]*3)))
        edge.EnableCollision(False)
        self.system.Add(edge)
        self.edges.append(edge)
        for node in nodes:
            for link in (fea.ChLinkNodeFrame(), fea.ChLinkNodeSlopeFrame()):
                link.Initialize(node, edge)
                self.system.Add(link)
            self.constraints.append((edge, node, xyz(node.GetPos())-origin))
        return edge

    def observe(self, y, *, include_chord=False):
        """实际翼尖中线、外展轴右手扭角及各段端部铰角，NY 在前。"""
        R = from_quat(y[3:7])
        def points(p):
            return np.array([xyz(p['nodes'][j].GetPos()) for j in p['rows'][-1]])
        line = np.array([points(self.panels[i]) for i in (3,7)])
        tips = (line - y[:3]) @ R
        w = (self.weights @ tips[:,:,0].T) - self.roots[:,0]
        dz = tips[:,-1,:] - tips[:,0,:]
        phi = np.array([-1.,1.])*np.arctan2(dz[:,0], dz[:,2])
        h, energy = [], 0.
        for inner, outer, side, k in self.hinges:
            M = rotation(inner).T @ rotation(outer)
            angle = -side*np.arctan2(M[1,0],M[0,0])
            energy += .5*k*angle**2
            h.append(angle)
        result = dict(w=w, phi=phi, hinge=np.reshape(h,(2,4)), V_hinge=energy)
        if include_chord:
            result['tip_line'] = line
        return result

    def scene(self):
        """惯性系的 17 个站，使用相邻网格点线性插值，仅用于回放。"""
        result = np.empty((2,2,17,3))
        for i,p in enumerate(self.panels):
            ends = p['rows'][:,[0,-1]]
            x = np.array([[xyz(p['nodes'][j].GetPos()) for j in row] for row in ends])
            for k in range(0 if i%4==0 else 1,5):
                t = k*self.ns/4
                j = min(self.ns-1,int(t))
                result[i//4,:,4*(i%4)+k] = x[j] + (t-j)*(x[j+1]-x[j])
        return result

    def closure(self):
        """检查实际边框处的节点位置、厚向对齐和转动副闭合，不限制自由的厚向伸缩。"""
        dp, dn = 0., 0.
        for body,node,local in self.constraints:
            delta = xyz(node.GetPos()) - xyz(body.TransformPointLocalToParent(V(*local)))
            d = xyz(body.TransformDirectionParentToLocal(node.GetSlope1()))
            if d[0] <= 0:
                raise ArithmeticError('边界厚向翻转')
            dp = max(dp, float(delta @ delta))
            dn = max(dn, float(d[1:] @ d[1:] / (d @ d)))
        for inner,outer,offset in self.pivots:
            delta = xyz(inner.TransformPointLocalToParent(offset)) - xyz(outer.GetPos())
            dp = max(dp, float(delta @ delta))
            d = xyz(inner.TransformDirectionParentToLocal(
                outer.TransformDirectionLocalToParent(V(0,0,1))))
            dn = max(dn, float(d[:2] @ d[:2]))
        return np.sqrt(dp), np.sqrt(dn)
