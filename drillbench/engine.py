"""Small batched Warp simulator. All lengths are synthetic scene units (u)."""
from dataclasses import dataclass, asdict
from pathlib import Path
import math
import sys

import numpy as np

try:
    from .kernels import wp
except ImportError:
    packages = sorted((Path.home() / "isaacsim/extscache").glob("omni.warp.core-*"))
    if not packages:
        raise ImportError("Install warp-lang or use the local Isaac Sim Warp bundle")
    sys.path.append(str(packages[-1]))
    from .kernels import wp

RADIUS = 0.61
GUARD_R = 0.71
LENGTH = 21.0
POLICIES = ("idle", "ideal", "follow", "hold")
# History columns. Removal counts are exact integers below the FP32 exactness limit.
COLUMNS = ("x", "y", "z", "spin", "load", "clearance", "hit", "goal", "outside")
# Each episode uses one fixed pivot. Shaft and tip advance together.
PIVOT = (5.4, 4.8, 6.2)


@dataclass(frozen=True)
class Case:
    lag: float = 0.14
    resistance: float = 1.
    drift: float = 0.36
    guard_y: float = -1.53
    fog_at: float = 7.65
    fog_length: float = 5.15
    camera_delay: float = 0.08
    drift_at: float = 10.25
    offset: float = 0.
    phase: float = 0.


def track(t):
    """Synthetic task-space prescription. No commands recovered from patient video."""
    # Piecewise linear strokes. Endpoint and control limits are part of the task.
    knots = np.array([
        [0, 2.2, 2.2, 1.55], [.8, 2.35, 1.52, .23],
        [4, -2.35, 1.52, .23], [4.6, -2.35, .76, .23],
        [7.85, 2.35, .76, .23], [8.5, 2.35, 0, .23],
        [12.45, -2.35, 0, .23], [13.45, -1.85, .68, 1.65],
        [14.6, 2.8, 2.45, 1.8]
    ])
    return np.column_stack([np.interp(t, knots[:, 0], c) for c in knots.T[1:]])


def signals(case, hz):
    t = np.arange(int(LENGTH * hz)+1)/hz
    fog = np.clip(np.minimum(t-case.fog_at, case.fog_at+case.fog_length-t)/.42, 0, 1)
    drift = case.drift * np.exp(-.5*((t-case.drift_at)/.88)**2) + case.offset
    camera = fog[np.maximum(0, np.arange(t.size)-round(case.camera_delay*hz))]
    return t, fog, drift, camera


def prescribe(policy, observed_fog, hz):
    """Only the visible disturbance signal and the plan are passed to these baselines."""
    if policy not in POLICIES:
        raise ValueError(policy)
    hold = observed_fog >= .45 if policy == "hold" else np.zeros(len(observed_fog), bool)
    if policy == "idle":
        hold[:] = True
    phase = np.cumsum(~hold)/hz
    phase -= phase[0]
    motor = (~hold) & (phase >= .1) & (phase < 12.5)
    return np.column_stack((track(phase), motor, hold, phase))


def grid(case, res):
    nx, ny, nz = (int(round(res*d)) for d in (7.2, 4.2, 1.2))
    x, y, z = np.ogrid[:nx, :ny, :nz]
    x, y, z = (x+.5)/res-3.6, (y+.5)/res-.7, (z+.5)/res-.8
    top = (.05 + .048*np.sin(2*x+case.phase)*np.cos(2*y)
           + .018*np.cos(x*6+y*3+case.phase) + .012*np.sin(9*y-3*x))
    # 0 air, 1 stock outside goal, 2 stock in goal. Target is defined before motion.
    goal = (abs(x) < 2.55) & (y > -.43) & (y < 1.95) & (z >= -.30)
    return np.where(z < top, 1 + goal.astype(np.int32), 0).astype(np.int32)


@wp.kernel
def _advance(step: int, dt: float, h: float, commands: wp.array3d(dtype=float),
             settings: wp.array2d(dtype=float), state: wp.array3d(dtype=float)):
    i = wp.tid()
    k = step-1
    last = wp.vec3(state[i,k,0], state[i,k,1], state[i,k,2])
    motor = state[i,k,3]
    clearance = state[i,k,5]
    hit = state[i,k,6]
    pos = last
    load = float(0.0)
    if hit < 0.5:
        # Discrete transport delay followed by a first-order position and spindle response.
        j = wp.max(0, step-int(settings[i,0]))
        goal = wp.vec3(commands[i,j,0], commands[i,j,1], commands[i,j,2])
        drive = commands[i,j,3]
        resistance = settings[i,1]
        ideal = settings[i,3] > 0.5
        # Filter previous cut volume per simulated second. This is a proxy, not force in N.
        rate = (state[i,k,7]+state[i,k,8])*h*h*h/dt
        load = state[i,k,4]+(1.0-wp.exp(-dt/.065))*(rate*resistance-state[i,k,4])
        if ideal:
            pos = goal
            motor = drive
        else:
            goal[1] = goal[1]-commands[i,step,4]
            goal[2] = goal[2]+wp.min(.16, load*.14)
            delta = (goal-last)*(1.0-wp.exp(-dt/.068))
            pos = last+delta*wp.min(1.0, 3.5*dt/wp.max(1.e-9, wp.length(delta)))
            motor = motor+(drive-motor)*(1.0-wp.exp(-dt/.105))
        # Exact swept sphere against a protected cylinder parallel to X. The shaft
        # always recedes in +Y,+Z toward the pivot, with radius smaller than the burr.
        a = wp.vec2(last[1]-settings[i,2],last[2])
        d = wp.vec2(pos[1]-last[1],pos[2]-last[2])
        frac = wp.clamp(-wp.dot(a,d)/wp.max(1.e-12,wp.dot(d,d)),0.,1.)
        clearance = wp.length(a+frac*d)-float(RADIUS+GUARD_R)
        if clearance <= 0.:
            hit = 1.
    else:
        motor = 0.
    state[i,step,0] = pos[0]
    state[i,step,1] = pos[1]
    state[i,step,2] = pos[2]
    state[i,step,3] = motor
    state[i,step,4] = load
    state[i,step,5] = clearance
    state[i,step,6] = hit


@wp.kernel
def _cut(step: int, h: float, nz: int, state: wp.array3d(dtype=float),
         stock: wp.array4d(dtype=int), removed_at: wp.array4d(dtype=int)):
    i, ix, iy = wp.tid()
    if state[i,step,3] < .25 or state[i,step,6] > .5:
        return
    p = wp.vec3(state[i,step,0],state[i,step,1],state[i,step,2])
    q = wp.vec3(state[i,step-1,0],state[i,step-1,1],state[i,step-1,2])
    x = (float(ix)+.5)*h-3.6
    y = (float(iy)+.5)*h-.7
    if (x < wp.min(p[0],q[0])-RADIUS or x > wp.max(p[0],q[0])+RADIUS or
        y < wp.min(p[1],q[1])-RADIUS or y > wp.max(p[1],q[1])+RADIUS):
        return
    d = p-q
    dd = wp.max(wp.dot(d,d),1.e-12)
    for iz in range(nz):
        material = stock[i,ix,iy,iz]
        if material > 0 and removed_at[i,ix,iy,iz] == 0:
            a = wp.vec3(x,y,(float(iz)+.5)*h-.8)-q
            b = a-d*wp.clamp(wp.dot(a,d)/dd,0.,1.)
            if wp.dot(b,b) <= RADIUS*RADIUS:
                removed_at[i,ix,iy,iz] = step
                wp.atomic_add(state,i,step,9-material,1.0)


def run(pairs, *, res=20, hz=60, device="cuda", custom=None, margin=0.):
    """Run (Case, policy) pairs. Optional custom plans map episode index to [t,4] xyz + drive."""
    if not pairs or res < 10 or res % 5 or not 20 <= hz <= 240 or int(hz) != hz:
        raise ValueError("Non-empty batch, resolution a multiple of 5 >=10 and integer 20..240 Hz required")
    if not 0 <= margin <= .65:
        raise ValueError("Invalid task-space margin")
    settings, stocks, cmds, sensors = [], [], [], []
    for i, (c, policy) in enumerate(pairs):
        if (not np.isfinite(list(asdict(c).values())).all() or c.guard_y > -1.42
                or abs(c.offset)+abs(c.drift) > .65
                or min(c.lag,c.resistance,c.fog_length,c.camera_delay) < 0):
            raise ValueError("Case is outside the supported task envelope")
        t, fog, drift, seen = signals(c, hz)
        plan = prescribe(policy, seen, hz)
        plan[:,1] = np.maximum(plan[:,1],margin)
        if custom is not None and i in custom:
            if policy != "follow" or np.shape(custom[i]) != (len(t),4) or margin:
                raise ValueError("Use follow, zero margin and a (steps,4) array for custom commands")
            plan[:,:4] = custom[i]
            plan[:,4] = 0
            plan[:,5] = t
        if not (np.isfinite(plan).all() and (np.abs(plan[:,0]) <= 3.5).all()
                and ((plan[:,1:4] >= [-.5,-0.,0]) & (plan[:,1:4] <= [3.,2.5,1])).all()):
            raise ValueError("Invalid command or outside workspace")
        settings.append([round(c.lag*hz),c.resistance,c.guard_y, policy=="ideal"])
        stocks.append(grid(c,res))
        cmds.append(np.column_stack((plan[:,:4],drift)))
        sensors.append(np.column_stack((t,fog,seen,plan)))
    cmd = wp.array(np.array(cmds,dtype=np.float32),device=device)
    params = wp.array(np.array(settings,dtype=np.float32),device=device)
    stock = wp.array(np.stack(stocks),device=device)
    removed = wp.zeros_like(stock)
    n,nx,ny,nz = stock.shape
    init = np.zeros((n,len(t),len(COLUMNS)),dtype=np.float32)
    init[:,0,:3] = [2.2,2.2,1.55]
    init[:,0,5] = np.hypot(2.2-np.asarray(settings)[:,2],1.55)-(RADIUS+GUARD_R)
    state = wp.array(init,device=device)
    for k in range(1,len(t)):
        wp.launch(_advance,n,inputs=[k,1./hz,1./res,cmd,params,state],device=device)
        wp.launch(_cut,(n,nx,ny),inputs=[k,1./res,nz,state,stock,removed],device=device)
    hist, cuts = state.numpy(), removed.numpy()
    return [Episode(c,"custom" if custom is not None and i in custom else p,hz,res,stocks[i],cuts[i],hist[i],sensors[i])
            for i,(c,p) in enumerate(pairs)]


@dataclass
class Episode:
    case: Case
    policy: str
    hz: int
    res: int
    stock: np.ndarray
    cuts: np.ndarray
    state: np.ndarray
    inputs: np.ndarray   # time, fog, observed fog, commanded x/y/z/drive, wait, path time

    @property
    def goal(self):
        return int(np.count_nonzero(self.stock == 2))

    def end(self):
        hit = np.flatnonzero(self.state[:,6])
        return int(hit[0]) if hit.size else len(self.state)-1

    def score(self):
        k = self.end()
        s, u = self.state[:k+1], self.inputs[:k+1]
        c,x = s[:,7:9].sum(axis=0).astype(float)/self.goal
        violation = bool(s[-1,6])
        done = u[-1,8] >= 14.6
        if self.policy == "custom":
            done = k == len(self.state)-1 and s[-1,3] < .05 and s[-1,2] > 1.
        return dict(policy=self.policy, coverage=float(c), excess=float(x), violation=violation,
                    clearance=float(s[:,5].min()), end_s=k/self.hz, plan_done=bool(done),
                    blind_run_s=float(np.sum((s[:,3]>=.25)&(u[:,1]>=.45))/self.hz),
                    removed_u3=float(s[:,7:].sum())/self.res**3,
                    complete=bool(done and not violation and c>=.80 and x<=.40))

    def stops(self):
        """First sustained physical stop after each falling drive edge. Preserve censored cases."""
        k = self.end()
        u,s = self.inputs[:k+1],self.state[:k+1]
        travel = np.r_[0.,np.linalg.norm(np.diff(s[:,:3],axis=0),axis=1)]
        events=[]
        for a in np.flatnonzero(np.diff(u[:,6]) < 0)+1:
            if not u[a,7]:
                continue  # final commanded withdrawal is not a halt
            on = np.flatnonzero(u[a:,6]>0)
            b = a+int(on[0]) if len(on) else k+1
            slow = (s[a:b,3]<.05)&(travel[a:b]*self.hz<.05)
            window = math.ceil(.15*self.hz)
            settled = np.flatnonzero(np.convolve(slow.astype(int),np.ones(window),mode="valid")==window)
            coast = np.flatnonzero(s[a:b,3]<.25)
            j = int(a+settled[0]) if len(settled) else b-1
            events.append(dict(request_s=float(u[a,0]),stop_s=j/self.hz if len(settled) else None,
                               drive_off_s=(a+int(coast[0]))/self.hz if len(coast) else None,
                               travel_u=float(travel[a:j+1].sum()),
                               extra_u3=float(s[a:j+1,7:].sum())/self.res**3))
        return events
