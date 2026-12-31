"""自设无外载工况 SVC00，起始静止，A1 恒力矩 0.05 N m，1 s。
直接运行生成 results/wing_*.csv，供 MATLAB 的 s29_wings.m 读取。
"""
from pathlib import Path
import numpy as np
from parameters import load_mass, service
from dynamics import step, kinematics
from demo import drive
from rotations import from_quat
from solar_wing import wing_data
from wing_dynamics import prepare, initial, totals, march, recover, limits

OUT = Path(__file__).resolve().parent/'results'


def save_csv(name,header,data):
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT/name,data,delimiter=',',header=header,comments='',fmt='%.17g')


def simulate(case='NOMINAL', steps=2000, nb=3, nt=4, n=20, lock=True):
    m,c,I,A,f,z,R,H = prepare(case,n=n,nb=nb,nt=nt)
    t = np.linspace(0.,1.,steps+1)
    if steps < 3*f.max():
        raise ValueError('请增加步数，将最高保留模态的 ωΔt 降至 1/3 以下')
    Y = march(initial(f),t,drive,m,c,I,A,f,z,lock)
    limits(Y,R,H)
    return t,Y,f,R,H


def rigid_reference(t,lock=True):
    m,c,I = load_mass()
    Y = np.empty((len(t),45))
    Y[0] = initial([])[:45]
    for j,h in enumerate(np.diff(t)):
        Y[j+1] = step(t[j],Y[j],h,drive,m,c,I,lock)
    return Y


def residuals(Y,m,c,I,A,f):
    # 仅针对恒力矩工况。T+V+累计耗散-驱动功 相对于初始值。
    out = np.empty((len(Y),13))
    tau = drive(0.,Y[0,:45])
    for i,y in enumerate(Y):
        g,p,l,T,V,_ = totals(y,m,c,I,A,f)
        out[i] = np.r_[g,p,l,T,V,y[-1],tau@(y[7:23]-Y[0,7:23])]
    diff = out-out[0]
    errors = np.column_stack((np.linalg.norm(diff[:,:3],axis=1),
                              np.linalg.norm(diff[:,3:6],axis=1),
                              np.linalg.norm(diff[:,6:9],axis=1),
                              diff[:,9:12].sum(axis=1)-diff[:,12]))
    return out,errors


def scene(t,Y,R,H,a,root):
    """导出真实惯性系坐标。每侧 13 站，含两处板间铰。无视觉放大。"""
    c = load_mass()[1]
    n = R.shape[1]//6
    if n%4:
        raise ValueError('场景导出要求单板单元数为 4 的倍数')
    point = np.r_[0,2*np.arange(n//4,3*n+1,n//4)-1]
    w,_,phi,_ = recover(Y,R,H)
    span = np.linspace(0,3*a[0],13)
    frames = []
    names = ['C','CX','CY','CZ']
    for hand in ['A','B']:
        names.extend([hand+str(i) for i in range(7)]+[hand+'tcp'])
    for side in ['NY','PY']:
        for edge in ['xm','xp']:
            names.extend([side+'_'+edge+str(j) for j in range(13)])
    for k,y in enumerate(Y):
        p,B,*_ = kinematics(y[:3],y[3:7],y[7:23],y[23:45],c)
        points = [p[0:1], p[0]+.4*B[0].T,p[1:8],p[21:22],p[11:18],p[22:23]]
        for i,side in enumerate((-1,1)):
            for x in (-a[1]/2,a[1]/2):
                dz = w[k,i,point]-side*x*phi[k,i,point]
                loc = root[i]+np.column_stack((np.full_like(span,x),side*span,dz))
                points.append(p[0]+loc@B[0].T)
        frames.append(np.r_[t[k],np.vstack(points).ravel()])
    cols = ','.join(s+'_'+u for s in names for u in 'xyz')
    save_csv('wing_scene.csv','time_s,'+cols,np.array(frames))


def run():
    t,Y,f,R,H = simulate()
    m,c,I,A,_,z,_,_ = prepare()
    rigid = rigid_reference(t)
    w,_,phi,hinge = recover(Y,R,H)
    raw,err = residuals(Y,m,c,I,A,f)
    if np.max(abs(err)) > 1e-9:
        raise ArithmeticError('守恒检验未通过')
    # 对应同一惯性系，比较两四元数的相对转角（避开近零 arccos 的精度损失）。
    q,p = Y[:,3:7],rigid[:,3:7]
    vec = p[:,0:1]*q[:,1:]-q[:,0:1]*p[:,1:]+np.cross(p[:,1:],q[:,1:])
    delta = 2*np.arctan2(np.linalg.norm(vec,axis=1),abs((p*q).sum(axis=1)))
    dc = np.linalg.norm(Y[:,:3]-rigid[:,:3],axis=1)
    turn = np.rad2deg(2*np.arctan2(np.linalg.norm(q[:,1:],axis=1),abs(q[:,0])))
    vals = np.column_stack((t,w[:,:,-1]*1e6,phi[:,:,-1]*1e6,delta*1e6,dc*1e6,turn,
                            np.linalg.norm(Y[:,:3],axis=1)*1e3,
                            np.rad2deg(Y[:,[7,15]]-service[[0,8]]),hinge.reshape(len(t),6),
                            raw,err))
    header = ('t_s,NY_w_um,PY_w_um,NY_phi_urad,PY_phi_urad,datt_vs_rigid_urad,'
              'dC_vs_rigid_um,att_deg,C_mm,dA1_deg,dB1_deg,NY_hr_rad,NY_h12_rad,NY_h23_rad,'
              'PY_hr_rad,PY_h12_rad,PY_h23_rad,Gx_m,Gy_m,Gz_m,Px,Py,Pz,Lx,Ly,Lz,'
              'T_J,V_J,diss_J,work_J,G_drift_m,P_error,L_error,balance_J')
    save_csv('wing_response.csv',header,vals)
    states = ('Cx,Cy,Cz,qw,qx,qy,qz,A1,A2,A3,A4,A5,A6,Ag1,Ag2,B1,B2,B3,B4,B5,B6,Bg1,Bg2,'
              'vx,vy,vz,wx,wy,wz,dA1,dA2,dA3,dA4,dA5,dA6,dAg1,dAg2,dB1,dB2,dB3,dB4,dB5,dB6,dBg1,dBg2')
    modes = ','.join(v+'_'+side+'_'+j for v in ['eta','rate'] for side in ['NY','PY']
                     for j in ['B1','B2','B3','T1','T2','T3','T4'])
    save_csv('wing_states.csv','t_s,'+states+','+modes+',diss_J',np.column_stack((t,Y)))
    save_csv('wing_modes.csv','mode_id,f_Hz,zeta',np.column_stack((np.arange(1,8),f/(2*np.pi),np.full(7,z))))
    scene(t[::20],Y[::20],R,H,*wing_data())
    print('S29-R + R2 reference, 32 DOF, 1 s')
    print('frequencies (fixed interface) Hz:',f/(2*np.pi))
    print('peak NY/PY |w| um, |phi| urad, dAtt urad, dC um:',np.max(abs(vals[:,1:7]),axis=0))
    print('max dG, dP, dL, energy balance:',abs(err).max(axis=0))
    print('final attitude deg, displacement mm, dA1 and dB1 deg:',vals[-1,7:11])


if __name__ == '__main__':
    run()
