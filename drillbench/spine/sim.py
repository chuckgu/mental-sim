"""One offline task with editable synthetic material and registration error."""
from dataclasses import dataclass, asdict
import numpy as np
from .anatomy import Stock, RADIUS, VOL, GUARD_R, LO, HI
from .arm import Arm, DT

HOME = np.array([-110.,-80.,175.])
STRIDE = 25   # record at 20 Hz
LIMIT = 2.2   # synthetic, not a medical or hardware threshold


@dataclass(frozen=True)
class Settings:
    hardness: float = 1.
    bias: float = 0.
    feedback: bool = True
    motor: bool = True

    def __post_init__(self):
        if any(type(x) not in (int, float) for x in (self.hardness, self.bias)):
            raise ValueError("Expected numeric model parameters")
        if not (.6<=self.hardness<=3 and -1.5<=self.bias<=1.5):
            raise ValueError("Invalid simulation range")
        if type(self.motor)!=bool or type(self.feedback)!=bool:
            raise ValueError("Switches must be boolean")


def path(anatomy, bias):
    rows = []
    for i,x in enumerate([-11.5,-10.,-8.5]):
        for y in np.linspace(-5.55,-.45,52)[::(-1)**i]:
            rows.append([x,y,anatomy.height(x,y)+.48-bias])
    points = np.array(rows)
    lengths = np.r_[0,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
    return points, lengths


def blend(x,y,t):
    t = min(1.,max(0.,t))
    return x+(y-x)*(t*t*(3.-2.*t))


class LumbarWorld:
    """Step the local phantom independently of the example task policy.

    Only the local L4 stock can be cut. Other vertebrae and out-of-domain
    actions are rejected. The returned observation does not expose the goal.
    """
    def __init__(self, model, anatomy, hardness=1., *, apply_reaction=True):
        self.model, self.anatomy = model, anatomy
        self.hardness = Settings(hardness=hardness).hardness
        self.apply_reaction = apply_reaction
        self.reset()

    def reset(self):
        self.arm = Arm(self.model,HOME)
        self.stock = Stock(self.anatomy)
        self.tick = 0
        self.rotor = self.load = 0.
        self.force = np.zeros(3)
        self.target = HOME.copy()
        self._contact()
        return self.observe()

    def _contact(self):
        tip, a = self.arm.tip, self.anatomy
        self.gap = a.guard_tree.query(tip)[0]-GUARD_R-RADIUS
        self.clearance = a.others.query(tip)[0]-RADIUS
        if min(self.gap,self.clearance)<=0:
            raise RuntimeError("Task escaped supported geometry")
        if tip[2]<HI[2]-RADIUS and (np.any(tip<LO+RADIUS) or np.any(tip>HI-RADIUS)):
            raise RuntimeError("Burr outside editable L4 region")
        if a.fixed.query(tip)[0]<=RADIUS:
            raise RuntimeError("Burr contact outside local stock")
        self.force = self.stock.contact(tip,self.rotor,self.hardness,DT)
        self.load += (np.linalg.norm(self.force)-self.load)*(1.-np.exp(-DT/.035))

    def observe(self):
        return dict(t=self.tick*DT,tip=self.arm.tip, joints=self.arm.data.qpos.copy(),
                    velocity=self.arm.data.qvel.copy(),load=float(self.load),rotor=self.rotor)

    def step(self, target_mm, drive):
        """Apply a simulated tip setpoint and unitless motor command for one tick."""
        target = np.asarray(target_mm,dtype=float)
        if target.shape!=(3,) or not np.isfinite(target).all() or not 0<=drive<=1:
            raise ValueError("Invalid phantom action")
        if np.linalg.norm(target-self.target)>1.:
            raise ValueError("Discontinuous simulated trajectory")
        self.arm.step(target,self.force if self.apply_reaction else np.zeros(3))
        self.target = target.copy()
        self.rotor += (drive-self.rotor)*(1.-np.exp(-DT/.055))
        self.tick += 1
        self._contact()
        return self.observe()


def simulate(model, anatomy, cfg=Settings(), *, apply_reaction=True):
    world = LumbarWorld(model,anatomy,cfg.hardness,apply_reaction=apply_reaction)
    arm, stock = world.arm, world.stock
    obs = world.observe()
    pts, dist = path(anatomy,cfg.bias)
    hover = pts[0]+[0,0,12]
    target = HOME.copy()
    phase = "approach"
    alarm, lift, frames = None, None, []
    progress = peak = peak_error = 0.
    min_guard = min_other = np.inf
    goal_count = int(anatomy.goal.sum())
    for i in range(int(25/DT)):
        t, tip, load = obs['t'], obs['tip'], obs['load']
        min_guard = min(min_guard,world.gap)
        min_other = min(min_other,world.clearance)
        peak = max(peak,load)
        peak_error = max(peak_error,np.linalg.norm(tip-target))
        if lift is None and cfg.feedback and load>LIMIT:
            alarm = t
            lift = (t,tip.copy())
        if lift is None and progress>=dist[-1]:
            lift = (t,pts[-1].copy())
        if lift is not None:
            elapsed = t-lift[0]
            raised = lift[1]+[0,0,20]
            phase = "stop" if alarm is not None and elapsed<.65 else "withdraw"
            target = (blend(lift[1],raised,elapsed/.65) if elapsed<.65 else
                      blend(raised,HOME,(elapsed-.65)/1.45))
            if elapsed>=2.15:
                phase = "done"
        elif t<1.8:
            target = blend(HOME,hover,t/1.8)
        elif t<2.8:
            phase = "engage"
            target = blend(hover,pts[0],(t-1.8)/1.)
        else:
            phase = "mill"
            factor = max(.32,1.-.36*load/LIMIT) if cfg.feedback else 1.
            progress = min(dist[-1], progress+DT*4.5*factor)
            target = np.array([np.interp(progress,dist,k) for k in pts.T])
        command = float(cfg.motor and t>=1.6 and lift is None)
        if i%STRIDE==0 or phase=="done":
            frames.append(dict(t=round(t,4), phase=phase, joints=arm.data.qpos.round(7).tolist(),
                               pose=arm.transforms(), tip=tip.round(4).tolist(), ref=target.round(4).tolist(),
                               rpm=round(obs["rotor"],4), load=round(load,4), gap=round(world.gap,3),
                               removed=len(stock.removed), hit=stock.hit, spill=stock.spill))
        if phase=="done":
            break
        obs = world.step(target,command)
    else:
        raise RuntimeError("Simulation time budget exceeded")
    summary = dict(t=frames[-1]['t'], alarm=alarm, peak=round(peak,4), err=round(peak_error,4),
                   minGuard=round(min_guard,4), minOther=round(min_other,4),
                   removed=round(len(stock.removed)*VOL,3), hit=round(stock.hit/goal_count*100,2),
                   spill=round(stock.spill*VOL,3), goal=goal_count,
                   success=bool(alarm is None and stock.hit/goal_count>=.8 and stock.spill*VOL<=5.))
    return dict(settings=asdict(cfg), summary=summary, frames=frames, deleted=stock.removed)
