"""SVC00 双臂自由漂浮对照。两个求解器各自推进，不交换力、状态或轨迹。"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

from decay_drive import RELEASE


@dataclass(frozen=True)
class Case:
    steps: int = 2000                 # 每秒的步数
    duration: float = 1.
    ns: int = 4                      # 每段展向网格数
    nc: int = 2                      # 弦向网格数
    case: str = 'NOMINAL'
    tier: str = 'PREDICTED'
    lock: bool = True                # 只锁定四个夹指
    rigid: bool = False              # 锁翼时直接用未拆翼的 21 刚体参数
    torque: float = .05
    frame_mass: float = 1e-7
    nu: float = .3
    calibrated: bool = False         # 固定 8×4 网格按段 GJ 标定剪切模量
    tol: float = 5e-5
    stride: int = 2

    def times(self):
        return self._time_grid(1.)

    def _time_grid(self, limit):
        if any(type(x) != int or x < 1 for x in (self.steps,self.stride,self.ns,self.nc)):
            raise ValueError('网格数、每秒步数与输出间隔须为正整数')
        if not (0 < self.duration <= limit and 0 < self.frame_mass <= 1e-4
                and 0 <= self.nu < .5 and 0 < self.tol <= 1e-4 and np.isfinite(self.torque)):
            raise ValueError('试验参数不在支持范围内')
        if self.calibrated and (self.rigid or self.nu != 0.):
            raise ValueError('标定工况使用柔性翼且要求 nu=0')
        n = round(self.duration*self.steps)
        if not n or n % self.stride or abs(n/self.steps-self.duration)>1e-12:
            raise ValueError('时长须容纳整数个步长与采样间隔')
        return np.arange(n+1,dtype=float)/self.steps


def chrono_version(ch):
    for parent in Path(ch.__file__).resolve().parents:
        for path in (parent/'conda-meta').glob('pychrono-*.json'):
            p = json.loads(path.read_text(encoding='utf-8'))
            if p.get('name')=='pychrono' and Path(ch.__file__).resolve().relative_to(parent).as_posix() in [
                    f.replace(chr(92),'/') for f in p.get('files',[])]:
                return p['version']
    return str(getattr(ch,'CHRONO_VERSION',getattr(ch,'__version__','unknown')))


def start(system, bodies, panels, tol):
    """首步使用约束一致的加速度；撤销 DoAssembly 的速度扰动。"""
    import pychrono as ch
    stepper = ch.ChTimestepperHHT(system)
    stepper.SetAlpha(0.)
    stepper.SetAbsTolerances(tol)
    stepper.SetMaxIters(30)
    stepper.SetStepControl(False)
    stepper.AcceptTerminatedStep(False)
    system.SetTimestepper(stepper)
    system.Setup()
    if system.DoAssembly(ch.ACCELERATION) != ch.ExitFlag_SUCCESS:
        raise RuntimeError('初始加速度装配失败')
    for body in bodies:
        body.SetPosDt(ch.ChVector3d())
        body.SetAngVelParent(ch.ChVector3d())
    for p in panels:
        for node in p['nodes']:
            node.SetPosDt(ch.ChVector3d())
            node.SetSlope1Dt(ch.ChVector3d())
    system.Update()
    return stepper


def stations(spec, roots, states, w, phi):
    """由原求解器模态恢复得到与 wing_scene.csv 一致的站点，单位 m。"""
    from rotations import from_quat
    s = np.r_[0., np.cumsum(np.repeat(spec['lengths']/4,4))]
    z = np.r_[spec['chords'][0],np.repeat(spec['chords'],4)]
    z = np.array([-.5,.5])[:,None]*z
    sign = np.array([-1.,1.])[:,None,None]
    points = np.broadcast_to(roots[:,None,None,:],(len(states),2,2,17,3)).copy()
    points[...,0] += w[:,:,None,:] + sign*z*phi[:,:,None,:]
    points[...,1] += sign*s
    points[...,2] += z
    rot = np.array([from_quat(y[3:7]) for y in states])
    return np.einsum('nij,nabcj->nabci',rot,points)+states[:,None,None,None,:3]


def reference(config, native=False):
    from wing_dynamics import prepare, initial, march, totals, recover, limits
    from solar_wing import wing_data
    from parameters import service
    times = config.times()
    spec, roots = wing_data(config.case,config.tier)
    m,c,I,A,f,zeta,S,H = prepare(config.case, config.tier)
    if not config.rigid and max(f)/config.steps > 1/3:
        raise ValueError('参考 RK4 步长不满足最高保留模态频率限制')
    tau = np.zeros(16)
    tau[0] = config.torque
    z = zeta if native else 0.
    full = march(initial(f),times,lambda t,y:tau,m,c,I,A,f,z,config.lock,config.rigid)
    limits(full,S,H)
    Y = full[::config.stride]
    w, _, phi, h = recover(Y,S,H)
    ids = np.r_[0, np.arange(6,S.shape[1]+1,6)-1]  # 各段 12 单元，取 4 等分
    nodes = stations(spec,roots,Y,w[:,:,ids],phi[:,:,ids])
    obs = list(zip(*(totals(y,m,c,I,A,f) for y in Y)))
    center,P,L,T,V,tcp = map(np.array,obs)
    return dict(y=Y[:,:45],nodes=nodes,w=w[:,:,-1],phi=phi[:,:,-1],hinge=h,tcp=tcp,
                com=center,P=P,H=L,T=T,V=V,dissipation=Y[:,-1],
                work=config.torque*(Y[:,7]-service[0]))


def _assemble(config, decay_beta, gxy, yoke_nc, *, release=RELEASE, hinge_damping=None,
              consistent_eas=False):
    """时域和切线模态共用装配、约束及一致初始化。"""
    import pychrono as ch
    import assembly
    from wings import Wings, split_interfaces
    from solar_wing import wing_data
    from parameters import load_mass, index
    from wing_dynamics import prepare
    config.times()
    version = chrono_version(ch)
    if version not in ('10.0.0','unknown'):
        raise RuntimeError('本模块已验证的 Chrono 版本为 10.0.0，检测到 '+version)
    system = ch.ChSystemSMC()
    system.SetGravitationalAcceleration(ch.ChVector3d())
    system.SetNumThreads(1)
    system.SetSolver(ch.ChSolverSparseLU())
    spec, roots = wing_data(config.case, config.tier)
    raw = load_mass(config.tier)
    mass = raw if config.rigid else split_interfaces(
        prepare(config.case,config.tier)[:3],spec,roots,config.frame_mass)
    rig = assembly.build(system,*mass,torque=config.torque,lock=config.lock)
    motor = None
    if decay_beta is not None:
        from decay_drive import install
        coeff = np.asarray(decay_beta, dtype=float)
        if not (coeff.shape in ((), (4,)) and np.isfinite(coeff).all() and np.min(coeff) >= 0.
                and config.calibrated
                and 0 < release < config.duration
                and np.any(config.times()[::config.stride] == release)):
            raise ValueError('衰减工况要求非负阻尼、标定柔性翼及可采样的撤载时刻')
        motor = next(link for j, link in enumerate(rig.links, 1) if index[j] == 0 and
                     isinstance(link, ch.ChLinkMotorRotationTorque))
        install(motor, config, release)
    if config.calibrated and gxy is None:
        from calibration import calibrate
        gxy = calibrate(spec)
    wings = None if config.rigid else Wings(system,rig.bodies[0],spec,roots,
                                           config.ns,config.nc,config.nu,config.frame_mass,gxy,
                                           0. if decay_beta is None else decay_beta, yoke_nc,
                                           consistent_eas)
    if hinge_damping is not None:
        from hinge_load import mount
        mount(wings, hinge_damping)
    bodies = rig.bodies + (wings.edges if wings else [])
    panels = wings.panels if wings else []
    stepper = start(system,bodies,panels,config.tol)
    return system, rig, wings, stepper, motor, version, gxy, raw[0].sum()


def assemble_decay(config, beta, gxy, yoke_nc=None):
    """从与非线性算例相同的零初态导出切线矩阵所需对象。"""
    return _assemble(config, beta, gxy, yoke_nc)[:3]


def simulate(config, *, decay_beta=None, calibration_mesh=(8, 4), yoke_nc=None):
    """默认沿用恒力矩、无阻尼试验。显式传入壳阻尼系数（秒）才切换到脉冲试验。"""
    from parameters import service
    from ledger import Ledger
    times = config.times()
    gxy = None
    if decay_beta is not None:
        from decay_drive import RELEASE, pulse
        from calibration import calibrate
        from solar_wing import wing_data
        gxy = calibrate(wing_data(config.case, config.tier)[0], *calibration_mesh)
    elif calibration_mesh != (8, 4) or yoke_nc is not None:
        raise ValueError('独立标定网格和连接架细化仅用于衰减试验')
    system, rig, wings, stepper, motor, version, gxy, mass = _assemble(
        config, decay_beta, gxy, yoke_nc)
    bodies = rig.bodies + (wings.edges if wings else [])
    panels = wings.panels if wings else []
    ledger = Ledger(bodies, panels)
    # 局部加密时复用切线分解，迭代不充分时由 HHT 刷新，步长和收敛判据不变。
    reuse = yoke_nc is not None and yoke_nc != config.nc
    if reuse:
        stepper.SetJacobianUpdateMethod(stepper.JacobianUpdate_AUTOMATIC)
    step_dt = 1./config.steps
    max_iter = 0
    rows = []
    work, last_tau, last_q = 0., 0., service[0]
    for i,t in enumerate(times):
        if i:
            try:
                system.DoStepDynamics(step_dt)
            except RuntimeError as e:
                raise RuntimeError(f'Chrono 第 {i} 步失败，未生成对照结果') from e
            max_iter = max(max_iter, stepper.GetNumStepIterations())
            if stepper.GetNumTerminated() or abs(system.GetChTime()-t)>1e-10:
                raise ArithmeticError(f'第 {i} 步未收敛或时间异常')
        state = rig.state()
        if not np.isfinite(state).all():
            raise ArithmeticError('刚体状态无效')
        if decay_beta is not None:
            tau = motor.GetMotorTorque()
            if not np.isfinite(tau) or abs(tau-pulse(t, config.torque)) > 1e-12:
                raise ArithmeticError(f'第 {i} 步 A1 实测力矩与输入不一致')
            work += .5*(tau+last_tau)*(state[7]-last_q)
            last_q, last_tau = state[7], tau
        if i % config.stride:
            continue
        r = ledger.measure()
        if wings:
            r.update(wings.observe(state), nodes=wings.scene(), closure=wings.closure())
        else:
            r.update(w=np.zeros(2),phi=np.zeros(2),hinge=np.zeros((2,4)),
                     V_hinge=0.,closure=(0.,0.))
        r.update(y=state, tcp=rig.tcp(), V=r['V_shell']+r['V_hinge'])
        if decay_beta is None:
            r.update(work=config.torque*(state[7]-service[0]), dissipation=0.)
        else:
            # 壳耗散未独立积分，不能用机械能差代替。
            r.update(work=work, t=t, tau=tau)
        rows.append(r)
    data = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    if not wings:
        from solar_wing import wing_data
        spec, roots = wing_data(config.case, config.tier)
        zeros = np.zeros((len(rows),2,17))
        data['nodes'] = stations(spec,roots,data['y'],zeros,zeros)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ArithmeticError('存在无效观测值')
    np.testing.assert_allclose(data['mass'],mass,rtol=0,atol=1e-10)
    meta = dict(chrono=version, config=asdict(config), steps=len(times)-1, max_iterations=max_iter,
                shell_count=sum(len(p['quads']) for p in panels), mass_kg=ledger.mass,
                nonconverged_steps=int(stepper.GetNumTerminated()), samples=len(rows))
    if gxy is not None:
        meta.update(gxy_Pa=gxy.tolist(), calibration_mesh=list(calibration_mesh))
    if decay_beta is not None:
        meta.update(beta_s=decay_beta, release_s=RELEASE, yoke_nc=yoke_nc or config.nc,
                    jacobian='automatic' if reuse else 'every_step')
    return data,meta
