"""Independent inertial-frame balances for rigid bodies and flat ANCF 3423 cells.

Scope: zero nodal mass, one layer with isotropic normal block and
optional independent in-plane shear modulus Gxy, rectangular uniform mesh on each
segment. Centred thickness coordinates, initially orthonormal local axes.
H is about the fixed inertial origin. V_shell excludes the separately mounted
hinge springs and recovers the *undamped* EAS equilibrium at each snapshot.
"""
from itertools import product

import numpy as np


def _xyz(v):
    return v.x, v.y, v.z


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


# Rows of each cell run (0,0), (1,0), (1,1), (0,1). The integral of
# N_i N_j includes the consistent off-diagonal terms. The director block
# is scaled by h²/12, since r(x,y,z) = sum_i N_i (p_i + z d_i).
_M = np.array([[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]]) / 36
_X, _Y, _Z = np.array(list(product((-1., 1.), repeat=3))).T / np.sqrt(3.)
_U = np.column_stack((1 - _X, 1 + _X)) / 2
_V = np.column_stack((1 - _Y, 1 + _Y)) / 2
_N = _U[:, [0, 1, 1, 0]] * _V[:, [0, 0, 1, 1]]


class _Cells:
    """Vectorized quadrature for all panels, allowing different panel meshes."""

    def __init__(self, panels):
        self.nodes = []
        cells, properties = [], []
        for panel in panels:
            ns, nc = panel['ns'], panel['nc']
            nodes = panel['nodes']
            q = np.asarray(panel['quads'], dtype=int)
            if (q.shape != (ns * nc, 4) or len(nodes) != (ns+1)*(nc+1)
                    or q.min() < 0 or q.max() >= len(nodes)):
                raise ValueError('inconsistent rectangular mesh')
            cells.append(q + len(self.nodes))
            self.nodes.extend(nodes)
            properties.extend([(panel['length']/ns, panel['width']/nc, panel['thickness'],
                                panel['mass']/(ns*nc), panel['young'], panel['nu'],
                                panel['gxy'])] * len(q))
        self.q = np.concatenate(cells)
        a, b, h, m, young, nu, gxy = np.array(properties).T
        if (not np.isfinite(properties).all() or np.min([a,b,h,m,young,gxy]) <= 0
                or np.min(nu) <= -1 or np.max(nu) >= .5):
            raise ValueError('invalid rectangular shell data')
        self.a, self.b = a[:, None, None], b[:, None, None]
        self.z = (h[:, None] * _Z / 2)[:, :, None]
        self.volume = a*b*h
        self.mu = (young/(2*(1+nu)))[:, None]
        self.gxy = gxy[:, None]
        self.lam = 2*self.mu*nu[:, None]/(1-2*nu[:, None])
        self.mass = m.sum()
        self.Mp = m[:, None, None] * _M
        self.Md = self.Mp * (h**2/12)[:, None, None]

    def strain_energy(self, p, d):
        return self.elastic_form(*self.strains(p, d))

    def strains(self, p, d):
        """Green strains at 2×2×2 Gauss points, including ANS. EAS is condensed in elastic_form.

        Formulation reference: Project Chrono 10.0.0, src/chrono/fea/
        ChElementShellANCF_3423.cpp (ShellANCF_Force, CalcStrainANSbilinearShell,
        Basis_M). The displayed section stresses alone omit EAS relaxation.
        """
        # Tangents at the two opposite edges for each in-plane direction.
        px = (p[:, [1, 2]] - p[:, [0, 3]]) / self.a
        py = (p[:, [3, 2]] - p[:, [0, 1]]) / self.b
        dx = (d[:, [1, 2]] - d[:, [0, 3]]) / self.a
        dy = (d[:, [3, 2]] - d[:, [0, 1]]) / self.b
        rx = _V @ px + self.z * (_V @ dx)
        ry = _U @ py + self.z * (_U @ dy)
        xx = (_dot(rx, rx)-1)/2
        yy = (_dot(ry, ry)-1)/2
        xy = _dot(rx, ry)
        # ANS uses normal stretch at the four corners and transverse
        # shears at edge midpoints. Chrono 10 samples corners in A,B,D,C order.
        zz = ((_dot(d, d)-1)/2)[:, [0, 1, 3, 2]] @ _N.T
        xz = _dot(px, (d[:, [0, 3]] + d[:, [1, 2]])/2) @ _V.T
        yz = _dot(py, (d[:, [0, 1]] + d[:, [3, 2]])/2) @ _U.T

        return xx, yy, zz, xy, xz, yz

    def current_strains(self):
        state = np.array([(_xyz(n.GetPos()), _xyz(n.GetSlope1())) for n in self.nodes])
        return self.strains(*state[self.q].transpose(2, 0, 1, 3))

    def elastic_form(self, xx, yy, zz, xy, xz, yz, *, weight=None):
        # Five enhanced strain amplitudes minimize the integrated energy.
        # With constant Jacobian their stationarity equations are diagonal
        # by Gauss orthogonality: xx:X, yy:Y, xy:X/Y, zz:Z.
        mu, lam = self.mu, self.lam
        pressure = lam*(xx+yy+zz)
        def relax(normal, axis):
            stress = 2*mu*normal + pressure
            return normal - (stress @ axis)[:, None]*axis/((lam+2*mu)*(axis@axis))
        xx, yy, zz = relax(xx, _X), relax(yy, _Y), relax(zz, _Z)
        xy = xy - ((xy @ _X)[:, None]*_X + (xy @ _Y)[:, None]*_Y) / (_X@_X)
        density = (lam/2*(xx+yy+zz)**2 + mu*(xx**2+yy**2+zz**2)
                   + self.gxy/2*xy**2 + mu/2*(xz**2+yz**2))
        volume = self.volume if weight is None else self.volume*weight
        return float(volume @ density.mean(axis=1))

    def measure(self):
        state = np.array([(_xyz(n.GetPos()), _xyz(n.GetSlope1()),
                           _xyz(n.GetPosDt()), _xyz(n.GetSlope1Dt())) for n in self.nodes])
        p, d, v, w = state[self.q].transpose(2, 0, 1, 3)
        mv, mw = self.Mp @ v, self.Md @ w
        first = (self.Mp @ p).sum((0, 1))
        momentum = mv.sum((0, 1))
        angular = (np.cross(p, mv) + np.cross(d, mw)).sum((0, 1))
        kinetic = ((v*mv).sum() + (w*mw).sum())/2
        return first, momentum, angular, kinetic, self.strain_energy(p, d)


class Ledger:
    """Read current Chrono state; body masses and COM inertias stay constant."""

    def __init__(self, bodies, panels):
        self.bodies = tuple(bodies)
        self.cells = _Cells(panels) if panels else None
        self.m = np.array([b.GetMass() for b in self.bodies])
        self.I = np.array([b.GetInertia().GetMatr() for b in self.bodies])
        self.mass = float(self.m.sum() + (self.cells.mass if self.cells else 0))
        if not np.isfinite(self.mass) or self.mass <= 0:
            raise ValueError('total mass must be positive')

    def measure(self):
        first, P, H = np.zeros((3, 3))
        T = V = 0.
        if self.bodies:
            p, v, omega = np.array([(_xyz(b.GetPos()), _xyz(b.GetPosDt()),
                                     _xyz(b.GetAngVelLocal())) for b in self.bodies]).transpose(1, 0, 2)
            R = np.array([b.GetRotMat().GetMatr() for b in self.bodies])
            mv = self.m[:, None]*v
            spin = np.einsum('bij,bj->bi', self.I, omega)
            first += self.m @ p
            P += mv.sum(0)
            H += np.cross(p, mv).sum(0) + np.einsum('bij,bj->i', R, spin)
            T = ((v*mv).sum() + (omega*spin).sum())/2
        if self.cells:
            f, p_shell, h_shell, t_shell, V = self.cells.measure()
            first += f
            P += p_shell
            H += h_shell
            T += t_shell
        if not np.isfinite(np.r_[first, P, H, T, V]).all():
            raise ArithmeticError('non-finite momentum or energy')
        return dict(mass=self.mass, com=first/self.mass, P=P, H=H, T=float(T), V_shell=V)
