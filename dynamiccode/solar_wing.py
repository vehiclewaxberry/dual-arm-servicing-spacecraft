"""R2 参考太阳翼。每侧三段 Rayleigh 梁及 Saint-Venant 扭转，展平锁止附近的小变形。
仅使用数组和函数。参数出处及 S29-R 安装假设详见 README.md。SI 单位。
"""
import numpy as np
from parameters import DATA
from rotations import skew


def wing_data(case='NOMINAL'):
    names = np.loadtxt(DATA/'wing_r2.csv', skiprows=1, usecols=0, delimiter=',', dtype=str)
    values = np.loadtxt(DATA/'wing_r2.csv', skiprows=1, usecols=range(1,12), delimiter=',')
    if np.count_nonzero(names == case) != 1:
        raise ValueError('工况应为 LOW、NOMINAL 或 HIGH')
    a = values[names == case][0]
    if not np.isfinite(a).all() or min(a[:9]) <= 0 or a[9] < 0 or a[10] < 0:
        raise ValueError('翼参数不完整或非物理')
    # S29-R 侧面中心；保留历史 R2 的翼根间隙与半板厚。非 S29-R 实测安装坐标。
    d = a[10] + a[2]/2
    root = np.array([[.2, -d, .2], [.2, .4+d, .2]])
    return a[:10], root


def beam_rows(n, length, element, xi):
    """三段共用节点挠度，板间转角左右独立。消去根部挠度与扭转。
    xi 是单元内无量纲坐标 [0,1]，正展向从各翼根指向梢部。
    """
    e, t = np.broadcast_arrays(np.asarray(element, int), np.asarray(xi, float))
    e, t = e.ravel(), t.ravel()
    l = length/n
    ne = 3*n
    # [w(0..3n), slope(每块 n+1), twist(0..3n)]，在返回前去掉约束列
    a = ne+1+e+e//n
    cols = np.column_stack((e, a, e+1, a+1))
    first_twist = 2*ne+4
    N = np.zeros((len(e), first_twist+ne+1))
    S, B, T, D = (np.zeros_like(N) for _ in range(4))
    i = np.arange(len(e))[:,None]
    N[i,cols] = np.column_stack((1-3*t*t+2*t**3, l*t*(1-t)**2, 3*t*t-2*t**3, l*t*t*(t-1)))
    S[i,cols] = np.column_stack((6*t*(t-1)/l, 1-4*t+3*t*t, 6*t*(1-t)/l, t*(3*t-2)))
    B[i,cols] = np.column_stack(((12*t-6)/l**2, (6*t-4)/l, (6-12*t)/l**2, (6*t-2)/l))
    tc = first_twist + np.column_stack((e,e+1))
    T[i,tc] = np.column_stack((1-t,t))
    D[i,tc] = np.array([-1/l,1/l])
    free = np.r_[1:first_twist, first_twist+1:N.shape[1]]
    return tuple(A[:,free] for A in (N,S,B,T,D))


def element_matrices(a, n=20):
    """一致质量矩阵。四点高斯积分精确到七次，多项式最高次数为六。"""
    length, chord, thick, mass, EI, GJ, kr, k12, k23, _ = a
    if not isinstance(n,int) or n < 1:
        raise ValueError('每板单元数应为正整数')
    x, w = np.polynomial.legendre.leggauss(4)
    e = np.repeat(np.arange(3*n),4)
    t = np.tile((x+1)/2,3*n)
    ds = np.tile(w*length/(2*n),3*n)
    N, S, B, T, D = beam_rows(n,length,e,t)
    starts = beam_rows(n,length,[0,n,2*n],0.)[1]
    ends = beam_rows(n,length,[n-1,2*n-1],1.)[1]
    H = starts.copy()
    H[1:] -= ends
    def gram(A):
        return A.T @ (ds[:,None]*A)
    M = (mass/length)*(gram(N) + thick**2/12*gram(S) + (chord**2+thick**2)/12*gram(T))
    K = EI*gram(B) + GJ*gram(D) + H.T @ (np.array([kr,k12,k23])[:,None]*H)
    return M, K, H, (e+t)*length/n, ds*mass/length, N, S, T


def modes(M, K, n, nb, nt):
    """弯曲与扭转分块求广义对称特征值，振型按一致质量归一化。"""
    split = M.shape[0]-3*n
    if not (1 <= nb <= split and 1 <= nt <= 3*n):
        raise ValueError('保留阶数超出可用模态数')
    V = np.zeros((len(M),nb+nt))
    for s, dest, count in ((slice(0,split),slice(0,nb),nb),
                            (slice(split,None),slice(nb,nb+nt),nt)):
        L = np.linalg.cholesky(M[s,s])
        # 用柔度矩阵的最大特征值求低阶模态，对称化消除舍入误差。
        F = np.linalg.solve(K[s,s], L)
        C = L.T @ F
        val, U = np.linalg.eigh((C+C.T)/2)
        if val[0] <= 0:
            raise ValueError('固定根参考的质量或刚度非正定')
        Phi = np.linalg.solve(L.T,U[:,::-1][:,:count])
        Phi *= np.sign(Phi[np.argmax(abs(Phi),axis=0),np.arange(count)])
        V[s,dest] = Phi
    freq = np.sqrt(np.diag(V.T@K@V))
    if not np.allclose(V.T@M@V,np.eye(nb+nt),atol=1e-10,rtol=1e-10):
        raise ValueError('模态质量正交性检查失败')
    return freq,V


def mass_points(a, root, span, dm, N, S, T, compress=True):
    """截面 2×2 积分，构造 sqrt(dm)*[1, X0, U1, ...]。X = X0+U eta。
    跨距 s 指向翼尖。局部 w 沿 +Z。扭转正轴指向各自翼尖。
    厚度方向取 Z，弯曲的截面转动与扭转一并进入质量积分。
    """
    b,h = a[1:3]
    x = np.tile([-b,-b,b,b],len(span))/np.sqrt(12)
    z = np.tile([-h,h,-h,h],len(span))/np.sqrt(12)
    y = np.repeat(span,4)
    W, slope, twist = (np.repeat(u,4,axis=0) for u in (N,S,T))
    coeff = np.sqrt(np.repeat(dm/4,4))
    basis = []
    for i,side in enumerate((-1.,1.)):
        X = np.zeros((len(x),3,N.shape[1]+1))
        X[:,:,0] = root[i]+np.column_stack((x,side*y,z))
        X[:,0,1:] = side*z[:,None]*twist
        X[:,1,1:] = -side*z[:,None]*slope
        X[:,2,1:] = W-side*x[:,None]*twist
        A = coeff[:,None]*np.column_stack((np.ones(len(x)), X.reshape(len(x),-1)))
        # 所有质量、惯量与虚功都是行内积。QR 只压缩积分行，A.T A = R.T R。
        basis.append(np.linalg.qr(A,mode='r') if compress else A)
    return np.stack(basis)


def reduce_wings(a, root, n=20, nb=3, nt=4, compress=True):
    M,K,H,s,dm,N,S,T = element_matrices(a,n)
    omega,V = modes(M,K,n,nb,nt)
    A = mass_points(a,root,s,dm,N@V,S@V,T@V,compress)
    # 交界处保留两侧的坡度。挠度和扭转共节点，根部挠度与扭转为零。
    e = np.repeat(np.arange(3*n),2)
    t = np.tile([0.,1.],3*n)
    w,d,_,p,_ = beam_rows(n,a[0],e,t)
    recovery = np.stack((w@V,d@V,p@V))
    return omega,A,recovery,H@V


def split_base(m,c,I,A):
    """从聚合平台中扣除六块参考板在未变形时的零、一、二阶质量矩。
    刚性连接件仍计在剩余平台，保持原整星刚体极限。剩余平台不等同于实物裸舱。
    """
    m,c,I = m.copy(),c.copy(),I.copy()
    S = skew(c[0])
    Ic = I[0] + m[0]*(S.T@S)
    first = m[0]*c[0]
    for wing in A:
        w = wing[:,0]
        X = wing[:,1:].reshape(len(w),3,-1)[:,:,0]
        m[0] -= w@w
        first -= w@X
        G = X.T@X
        Ic -= np.trace(G)*np.eye(3)-G
    if m[0] <= 0:
        raise ValueError('参考翼质量大于整个平台')
    c[0] = first/m[0]
    S = skew(c[0])
    I[0] = Ic-m[0]*(S.T@S)
    eig = np.linalg.eigvalsh(I[0])
    if eig[0] <= 0 or eig[0]+eig[1]<eig[2]:
        raise ValueError('分离后剩余平台惯量不满足物理条件')
    return m,c,I
