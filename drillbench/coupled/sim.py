"""Offline action forks on an exposed L4 phantom. No hardware interfaces."""
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from ..spine.arm import Arm, build_model, DT
from ..spine.anatomy import Anatomy, Stock, RADIUS, VOL, LO, HI
from ..lumbar.model import build
from .tissues import XY, Layers, LayerGraph, IDS

START = np.r_[XY,39.]
FORKS = {'bone':1300, 'edge':1720}
ACTIONS = ('advance','feed','stop','back')
END = 2800
STRIDE = 20
MAX_DEPTH_TICK = 2025
RETURN_TICK = 2200


@dataclass(frozen=True)
class Case:
    proximity: float = 0.
    hardness: float = 1.
    stiffness: float = 1.

    def __post_init__(self):
        for x,lo,hi in [(self.proximity,0,1),(self.hardness,.7,1.4),(self.stiffness,.6,1.6)]:
            if type(x) not in (int,float) or not lo<=x<=hi:
                raise ValueError("Outside synthetic parameter bounds")


class Scene:
    def __init__(self,sampling="refined"):
        self.bone,self.atlas,self.arm=Anatomy(),build(),build_model()
        self.graph=LayerGraph(self.atlas,self.bone,sampling)
        x,y,z=np.ogrid[tuple(slice(a[0],a[-1],complex(0,len(a))) for a in self.bone.axes)]
        # A new task envelope, independent of the old v0.3 surface raster path.
        self.bone.goal=((x-XY[0])**2+(y-XY[1])**2<=1.25**2)&(z>=27.)&(self.bone.initial>=.5)
        self.bone.allowed=(z>=26.5)&(self.bone.initial>=.5)
        self.goal=int(self.bone.goal.sum())


class World:
    state_spec=mj.mjtState.mjSTATE_INTEGRATION

    def __init__(self,scene,case):
        self.scene,self.case=scene,case
        self.arm=Arm(scene.arm,START)
        self.stock=Stock(scene.bone)
        self.layers=Layers(scene.graph,case.proximity,case.stiffness)
        self.tick=0
        self.rotor=0.
        self.target=START.copy()
        self.force=np.zeros(3)
        self.bone_force=np.zeros(3)
        self.load=0.
        self.drive=0.

    def snapshot(self):
        a=self.arm
        engine=np.empty(mj.mj_stateSize(a.m,self.state_spec))
        mj.mj_getState(a.m,a.data,engine,self.state_spec)
        s,l=self.stock,self.layers
        return dict(scene=self.scene,case=self.case,tick=self.tick,rotor=self.rotor,drive=self.drive,
                    engine=engine,ik=a.ik.qpos.copy(),ref=a.ref.copy(),target=self.target.copy(),
                    field=s.field.copy(),wear=s.wear.copy(),removed=s.removed.copy(),hit=s.hit,spill=s.spill,
                    force=self.force.copy(),bone_force=self.bone_force.copy(),load=self.load,
                    displacement=l.u.copy(),loads=l.loads.copy(),broken=l.broken.copy(),gap=l.tip_gap)

    def restore(self,s):
        if s['scene'] is not self.scene or s['case']!=self.case:
            raise ValueError('Snapshot from another scene')
        a=self.arm
        mj.mj_setState(a.m,a.data,s['engine'],self.state_spec)
        mj.mj_forward(a.m,a.data)
        a.ik.qpos[:],a.ref[:]=s['ik'],s['ref']
        self.tick,self.rotor,self.drive=s['tick'],s['rotor'],s['drive']
        self.force[:],self.bone_force[:]=s['force'],s['bone_force']
        self.target[:],self.load=s['target'],s['load']
        stock,l=self.stock,self.layers
        stock.field[:],stock.wear[:]=s['field'],s['wear']
        stock.removed=s['removed'].copy()
        stock.hit,stock.spill=s['hit'],s['spill']
        l.u[:],l.loads[:],l.broken[:]=s['displacement'],s['loads'],s['broken']
        l.tip_gap,l.factor=s['gap'],None

    def step(self,z,drive):
        if not (np.isfinite(z) and 22.7<=z<=39.1 and abs(z-self.target[2])<.2 and drive in (0,1)):
            raise ValueError('Command outside the test fixture')
        self.target[2]=z
        self.arm.step(self.target,self.force)
        self.rotor+=(drive-self.rotor)*(-np.expm1(-DT/.055))
        self.drive=drive
        self.tick+=1
        tip=self.arm.tip
        if (np.any(tip[:2]-RADIUS<LO[:2]) or np.any(tip[:2]+RADIUS>HI[:2])
                or np.linalg.norm(tip[:2]-XY)>.5 or tip[2]<22.5 or tip[2]>39.5):
            raise RuntimeError('Outside supported position')
        self.bone_force=self.stock.contact(tip,self.rotor,self.case.hardness,DT)
        self.load=self.layers.step(tip,self.stock.field)
        self.force[:]=self.bone_force
        self.force[2]+=self.load
        return self.observe()

    def observe(self):
        return dict(t=self.tick*DT,tip=self.arm.tip.copy(),joints=self.arm.data.qpos.copy(),
                    rotor=float(self.rotor),force=self.force.copy())

    def measure(self):
        s,l=self.stock,self.layers
        return dict(tick=self.tick,target=float(self.target[2]),drive=self.drive,
                    rotor=float(self.rotor),tip=self.arm.tip.tolist(),removed=len(s.removed),
                    hit=s.hit,spill=s.spill,detached=int(l.broken.sum()),bone=float(np.linalg.norm(self.bone_force)),
                    ligament=self.load,total=float(np.linalg.norm(self.force)),transfer=l.transferred,
                    lf=float(l.u[l.graph.region[63]].max()),sac=float(l.u[l.graph.region[50]].max()),
                    root=float(l.u[l.graph.region[53]].max()),gap=float(l.separation.min()))

    def frame(self):
        return dict(**self.measure(),pose=self.arm.transforms(),deformation=self.layers.u.copy())


def command(tick,action,apply):
    # The old feed remains queued until the first tick *after* apply.
    halted=min(apply,MAX_DEPTH_TICK) if action!='advance' else MAX_DEPTH_TICK
    z=START[2]-4.*DT*min(tick,halted)
    back=apply if action=='back' else RETURN_TICK
    if tick>back:
        z=min(START[2],z+(tick-back)*DT*20.)
    drive=int(tick<=RETURN_TICK and (action in ('advance','feed') or tick<=apply))
    return z,drive


def prefix(scene,case,fork):
    w=World(scene,case)
    frames=[w.frame()]
    for i in range(1,FORKS[fork]+1):
        w.step(*command(i,'advance',0))
        if i%STRIDE==0:
            frames.append(w.frame())
    return w.snapshot(),frames


def branch(scene,case,saved,action,delay_ms,record=True):
    if (action not in ACTIONS or type(delay_ms) is not int or not 0<=delay_ms<=500 or delay_ms%2):
        raise ValueError('Unknown action or unsupported delay')
    snapshot,start=saved
    w=World(scene,case)
    w.restore(snapshot)
    fork=w.tick
    applied=fork+delay_ms//2
    frames=start.copy() if record else []
    added0=len(w.stock.removed)
    at_apply=added0
    contact_ticks,rotating=0,0
    first_contact=first_transfer=None
    peaks=dict(lf=0.,sac=0.,root=0.,transfer=0.,ligament=0.,total=0.)
    peak_tick=fork
    min_gap=np.inf
    for i in range(fork+1,END+1):
        w.step(*command(i,action,applied))
        if i==applied:
            at_apply=len(w.stock.removed)
        if w.load>1.e-8:
            contact_ticks+=1
            rotating+=int(w.rotor>.05)
            if first_contact is None:first_contact=i
        if w.layers.transferred>1.e-8 and first_transfer is None:first_transfer=i
        m=w.measure()
        if m['lf']>peaks['lf']:peak_tick=i
        for k in peaks: peaks[k]=max(peaks[k],m[k])
        min_gap=min(min_gap,m['gap'])
        if record and i%STRIDE==0:
            frames.append(w.frame())
    n=len(w.stock.removed)
    out=dict(fork_tick=fork,apply_tick=applied,action=action,delay_ms=delay_ms,
             contact_tick=first_contact,transfer_tick=first_transfer,peak_tick=peak_tick,
             after_request_mm3=(n-added0)*VOL,after_apply_mm3=(n-at_apply)*VOL,total_mm3=n*VOL,
             hit_pct=100*w.stock.hit/scene.goal,beyond_mm3=w.stock.spill*VOL,
             contact_ms=contact_ticks*2,rotating_ms=rotating*2,detached=int(w.layers.broken.sum()),
             min_gap_mm=min_gap,**{'peak_'+k:v for k,v in peaks.items()})
    return dict(summary=out,frames=frames,deleted=w.stock.removed)
