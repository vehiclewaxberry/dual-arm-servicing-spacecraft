"""单翼模态、质量分离、锁翼退化、速度偏置、能量和时程收敛验证。
python -B verify_wings.py 调用小算例，添加 --full 后执行完整扫描。
"""
import sys
import numpy as np
from parameters import load_mass, service, finger
from dynamics import mass_bias, observables, step
from solar_wing import wing_data, element_matrices, modes, reduce_wings
from wing_dynamics import prepare, initial, totals, coupled, rhs, march, recover, limits
from wing_demo import drive, save_csv, residuals, simulate


def check():
    a,root = wing_data()
    M,K,H,*_ = element_matrices(a)
    assert M.shape == (183,183)
    f,V = modes(M,K,20,3,4)
    np.testing.assert_allclose(V.T@M@V, np.eye(len(f)),atol=1e-10)
    residual = K@V-(M@V)*f**2
    scale = np.linalg.norm(K,ord='fro')*np.linalg.norm(V,axis=0)
    assert max(np.linalg.norm(residual,axis=0)/scale)<1e-10
    f40 = reduce_wings(a,root,n=40)[0]
    print('max relative frequency change 20 to 40 elements/leaf',max(abs(f/f40-1)))
    m,c,I,A,f,z,S,H = prepare()
    orig = load_mass()
    assert abs((orig[0][0]-m[0])-6*a[3])<1e-12
    # 非零姿态、速度与变形为程序单元测试输入，不作为航天器参数。
    y = initial(f)
    y[:3] = [.06,-.1,.2]
    y[3:7] = np.array([1.,.15,.1,-.2])
    y[3:7] /= np.linalg.norm(y[3:7])
    y[23:45] = np.linspace(-.1,.1,22)
    y[29+finger] = 0
    M,b = coupled(y,m,c,I,A,f,z)
    Mr,br = mass_bias(y[:3],y[3:7],service,y[23:45],*orig)
    np.testing.assert_allclose(M[:22,:22],Mr,atol=2e-13,rtol=0)
    np.testing.assert_allclose(b[:22],br,atol=2e-13,rtol=0)
    g,p,l,T,_,_=totals(y,m,c,I,A,f)
    gr,pr,lr,tr,_=observables(y[:3],y[3:7],service,y[23:45],*orig)
    np.testing.assert_allclose(np.r_[g,p,l,T],np.r_[gr,pr,lr,tr],atol=2e-13,rtol=0)
    for lock in [True,False]:
        yr = initial(f)
        t = np.linspace(0,1,201)
        Y = march(yr,t,drive,m,c,I,A,f,z,lock,True)
        rigid = [yr[:45]]
        for i,h in enumerate(np.diff(t)):
            rigid.append(step(t[i],rigid[-1],h,drive,*orig,lock))
        err = abs(Y[:,:45]-rigid).max()
        assert err<1e-11
        print('frozen comparison',18 if lock else 22,'DOF',err,flush=True)
    y[45:-1] = np.sin(np.arange(28))*1e-6
    M,b = coupled(y,m,c,I,A,f,z)
    np.linalg.cholesky(M)
    np.testing.assert_allclose(M,M.T,atol=1e-13)
    assert np.linalg.norm(M[:6,22:])>0 and not np.any(M[6:22,22:])
    full = reduce_wings(a,root,compress=False)[1]
    M2,b2 = coupled(y,m,c,I,full,f,z)
    np.testing.assert_allclose(M,M2,atol=2e-13,rtol=0)
    np.testing.assert_allclose(b,b2,atol=2e-13,rtol=0)
    # 沿方程给定的状态导数，差分核对动量守恒以及 d(T+V+D)/dt = tau·dq。
    dy = rhs(0,y,drive,m,c,I,A,f,z)
    def values(y):
        _,P,L,T,V,_ = totals(y,m,c,I,full,f)
        return np.r_[P,L,T+V+y[-1]]
    h = 1.e-6
    derivative = (values(y+h*dy)-values(y-h*dy))/(2*h)
    np.testing.assert_allclose(derivative,np.r_[np.zeros(6),drive(0,y)@y[29:45]],atol=5.e-9,rtol=0)
    for lock in [True,False]:
        times=np.linspace(0,.05,101)
        Y=march(initial(f),times,drive,m,c,I,A,f,0.,lock)
        _,err=residuals(Y,m,c,I,A,f)
        assert abs(err).max()<1.e-10 and np.all(Y[:,-1]==0)
        limits(Y,S,H)
    print('PASS: rigid limit, full integration vs QR, invariants, undamped 32/36 DOF',flush=True)


def study():
    rows = []
    base = None
    for case,steps,nb,nt in [('NOMINAL',2000,3,4),('NOMINAL',4000,3,4),
                              ('NOMINAL',6000,5,6),('LOW',2000,3,4),('HIGH',4000,3,4)]:
        t,Y,f,R,H = simulate(case,steps,nb,nt)
        w,_,phi,_ = recover(Y,R,H)
        signal = 1e6*np.column_stack((w[:,:,-1],phi[:,:,-1]))
        m,c,I,A,*_ = prepare(case,nb=nb,nt=nt)
        _,errors = residuals(Y,m,c,I,A,f)
        assert abs(errors).max()<1.e-9
        common = signal[::steps//2000]
        if base is None:
            base = common
        diff = abs(common-base).max(axis=0)
        if case=='NOMINAL' and steps==4000 and nb==3:
            assert max(diff) < .001
        row = np.r_[steps,nb,nt,f[0]/(2*np.pi),f[nb]/(2*np.pi),
                    abs(signal).max(axis=0),diff,abs(errors).max(axis=0)]
        rows.append(row)
        print(case,row,flush=True)
    header = ('case,steps,nb,nt,fB1_Hz,fT1_Hz,peak_wNY_um,peak_wPY_um,peak_phiNY_urad,'
              'peak_phiPY_urad,max_diff_wNY_um,max_diff_wPY_um,max_diff_phiNY_urad,'
              'max_diff_phiPY_urad,dG_m,dP,dL,energy_balance_J')
    save_csv('wing_verification.csv',header,np.column_stack(([1,1,1,0,2],rows)))


if __name__ == '__main__':
    check()
    if '--full' in sys.argv:
        study()
