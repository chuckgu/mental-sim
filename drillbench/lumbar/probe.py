"""Synthetic indentation of an exposed posterior muscle patch. Units: N, mm, s.

Linear tetrahedra with fixed sides and base. Quasistatic unilateral
contact on a faceted spherical support. Creep is one exponential mode in compliance form.
Only a single contact patch is supported. This is an offline numerical test.
"""
from dataclasses import dataclass
from itertools import permutations
import mujoco as mj
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse.linalg import splu
from skimage.measure import marching_cubes
from .model import LOW
from ..spine.arm import Arm, DT
from ..spine.sim import blend

XY = np.array([-22., 4.])
RADIUS = 8.
HALF = 16.
DEPTH = 16.
E = .045
NU = .39
MEMORY = .60
TAU = .40
SIGMA = .85


def top_field(model):
    m = ndi.gaussian_filter((model.labels==71).astype('f'), SIGMA)
    k = m.shape[2]-1-(m[:,:,::-1] >= .5).argmax(axis=2)
    i, j = np.indices(k.shape)
    a, b = m[i,j,k], m[i,j,np.minimum(k+1, m.shape[2]-1)]
    return LOW[2] + k + np.clip((a-.5)/np.maximum(1e-6,a-b),0,1)


def elastic_matrix(nodes, tets):
    """Constant strain elements. Voigt order xx yy zz xy xz yz, engineering shear."""
    tet = nodes[tets]
    edges = tet[:,1:]-tet[:,:1]
    gradients = np.linalg.inv(edges)
    gradients = np.concatenate([-gradients.sum(axis=2,keepdims=True), gradients],axis=2)
    B = np.zeros((len(tet),6,12))
    for i in range(3):
        B[:,i,i::3] = gradients[:,i]
    for i, (j,k) in enumerate(((0,1),(0,2),(1,2)), 3):
        B[:,i,j::3] = gradients[:,k]
        B[:,i,k::3] = gradients[:,j]
    mu, lam = E/(2*(1+NU)), E*NU/((1+NU)*(1-2*NU))
    D = np.diag([2*mu]*3+[mu]*3)
    D[:3,:3] += lam
    volumes = np.abs(np.linalg.det(edges))/6
    if volumes.min() <= 0:
        raise ValueError("Degenerate elements")
    Ke = (B.transpose(0,2,1) @ D @ B)*volumes[:,None,None]
    dofs = (tets[:,:,None]*3+np.arange(3)).reshape(-1,12)
    row,col = np.broadcast_arrays(dofs[:,:,None],dofs[:,None,:])
    K = sparse.coo_matrix((Ke.ravel(),(row.ravel(),col.ravel())),
                          shape=(nodes.size,nodes.size)).tocsr()
    return K


def compliance(nodes,tets,support,J):
    K = elastic_matrix(nodes,tets)
    free = np.repeat(~support,3)
    fixed = K[free,:][:,free]
    G = np.zeros((nodes.size,J.shape[0]))
    G[free] = splu(fixed.tocsc()).solve(J.T.tocsr()[free].toarray())
    return G.reshape(len(nodes),3,-1)


class Patch:
    def __init__(self, model, h=2):
        if h not in (1,2,4):
            raise ValueError('Invalid local resolution')
        self.h = h
        xx = np.arange(-HALF, HALF+1, h)
        zz = np.arange(-DEPTH,1,h)
        self.shape = (len(xx),len(xx),len(zz))
        x,y,d = np.meshgrid(xx,xx,zz,indexing='ij')
        self.field = top_field(model)
        z = self.height(x+XY[0],y+XY[1]) + d
        self.nodes = np.column_stack([x.ravel()+XY[0],y.ravel()+XY[1],z.ravel()])
        support = (abs(x)==HALF)|(abs(y)==HALF)|(d==-DEPTH)
        self.base = self.height(*XY).item()
        if np.max(z)>85 or np.min(z)<30:
            raise ValueError("Patch outside muscle")
        idx = np.arange(x.size).reshape(x.shape)
        start = idx[:-1,:-1,:-1].ravel()
        step = np.array(idx.strides)//idx.itemsize
        # Six consistently triangulated tetrahedra per cell (Freudenthal).
        self.tets = np.vstack([start[:,None]+np.cumsum([0,*s]) for s in permutations(step)])
        # The same isosurface and interpolation are used for contact and display.
        verts = marching_cubes(ndi.gaussian_filter((model.labels==71).astype('f'),SIGMA),
                               .5,gradient_direction='ascent',allow_degenerate=False)[0]+LOW
        self.ids = np.flatnonzero((np.linalg.norm(verts[:,:2]-XY,axis=1)<=RADIUS+1.) &
                                  (verts[:,2]>self.base-7))
        self.surface = verts[self.ids]
        horizontal = self.surface[:,:2]-XY
        horizontal /= np.maximum(RADIUS,np.linalg.norm(horizontal,axis=1,keepdims=True)/.92)
        self.normal = np.column_stack([horizontal,-np.sqrt(1-(horizontal**2).sum(1))])
        self.indices, self.map = self.mesh_map(verts)
        rows = np.searchsorted(self.indices,self.ids)
        if not np.array_equal(self.indices[rows],self.ids):
            raise ValueError("Probe samples must lie inside the deformable patch")
        self.S = self.map[rows]
        J = sum(sparse.kron(self.S.multiply(self.normal[:,j,None]),np.eye(3)[j:j+1],
                            format='csr') for j in range(3))
        self.response = compliance(self.nodes,self.tets,support.ravel(),J)
        self.C = J@self.response.reshape(self.nodes.size,-1)
        # Small series compliance regularises linearly dependent surface samples.
        self.C += np.eye(len(self.ids))*1.e-3
        self.down = -self.S@self.response[:,2,:]
        self.home = np.array([*XY,self.base+RADIUS+7.])

    def height(self,x,y):
        xy = np.stack([x-LOW[0],y-LOW[1]]).reshape(2,-1)
        return ndi.map_coordinates(self.field,xy,order=1).reshape(np.shape(x))

    def mesh_map(self, vertices):
        x,y,z = vertices.T
        d = z-self.height(x,y)
        coords = np.stack([x-XY[0]+HALF,y-XY[1]+HALF,np.minimum(d,0)+DEPTH])/self.h
        valid = np.flatnonzero(((coords>=0)&(coords < np.array(self.shape)[:,None]-1+1e-5)).all(0))
        # Barycentric interpolation in the same six tetrahedra per cell.
        q = np.clip(coords[:,valid].T,0,np.array(self.shape)-1)
        cell = np.minimum(np.floor(q).astype(int),np.array(self.shape)-2)
        frac = q-cell
        order = np.argsort(-frac,axis=1)
        delta = np.take_along_axis(frac,order,axis=1)
        weights = -np.diff(np.c_[np.ones(len(q)),delta,np.zeros(len(q))],axis=1)
        step = np.eye(3,dtype=int)[order]
        ids = cell[:,None,:]+np.concatenate([np.zeros((len(q),1,3),int),
                                              step.cumsum(axis=1)],axis=1)
        ix = np.ravel_multi_index(ids.transpose(2,0,1),self.shape)
        S = sparse.csr_matrix((weights.ravel(),ix.ravel(),np.arange(0,4*len(q)+1,4)),
                              shape=(len(q),len(self.nodes)))
        return valid, S

    def displacements(self, weights, S):
        return S@(self.response.reshape(-1,len(self.ids))@weights).reshape(-1,3)


def contact(C, demand, active):
    """Solve C p >= demand, p>=0 with complementarity on the current active set."""
    for _ in range(2*len(active)+8):
        p = np.zeros_like(demand)
        if active.any():
            p[active] = np.linalg.solve(C[np.ix_(active,active)],demand[active])
            if p.min() < -1e-10:
                active[p.argmin()] = False
                continue
        missing = demand-C@p
        if missing.max() < 1e-9:
            return np.maximum(p,0.)
        active[missing.argmax()] = True
    raise RuntimeError("Contact did not converge")


@dataclass
class State:
    integration: np.ndarray
    ik: np.ndarray
    reference: np.ndarray
    target: np.ndarray
    memory: np.ndarray
    pressure: np.ndarray
    active: np.ndarray
    tick: int
    scale: float
    pitch: int


class Indenter:
    spec = mj.mjtState.mjSTATE_INTEGRATION

    def __init__(self, model, patch, scale=1.):
        if not np.isfinite(scale) or not .5<=scale<=2:
            raise ValueError('Unsupported stiffness')
        self.patch, self.scale = patch, scale
        self.arm = Arm(model,patch.home)
        self.memory = np.zeros(len(patch.ids))
        self.pressure = np.zeros_like(self.memory)  # nodal contact loads, N
        self.active = np.zeros(len(patch.ids),bool)
        self.target = patch.home.copy()
        self.tick = 0

    def snapshot(self):
        a = self.arm
        v = np.empty(mj.mj_stateSize(a.m,self.spec))
        mj.mj_getState(a.m,a.data,v,self.spec)
        return State(v,a.ik.qpos.copy(),a.ref.copy(),self.target.copy(),self.memory.copy(),
                     self.pressure.copy(),self.active.copy(),self.tick,self.scale,self.patch.h)

    def restore(self,s):
        a = self.arm
        if s.scale != self.scale or s.pitch != self.patch.h or s.pressure.shape != self.pressure.shape:
            raise ValueError('Incompatible snapshot')
        mj.mj_setState(a.m,a.data,s.integration,self.spec)
        mj.mj_forward(a.m,a.data)
        a.ik.qpos[:],a.ref[:] = s.ik,s.reference
        self.target[:],self.memory[:],self.pressure[:],self.active[:] = s.target,s.memory,s.pressure,s.active
        self.tick=s.tick

    @property
    def weights(self):
        return (self.pressure+MEMORY*self.memory)/self.scale

    @property
    def load(self):
        return float(self.reaction[2])

    @property
    def reaction(self):
        return -(self.pressure @ self.patch.normal)

    def step(self,target):
        pt = np.array(target,dtype=float)
        p = self.patch
        if (pt.shape!=(3,) or not np.isfinite(pt).all() or
            np.linalg.norm(pt[:2]-XY)>.2 or np.linalg.norm(pt-self.target)>.25 or
            not -3.6 <= pt[2]-p.base-RADIUS <= 8.0):
            raise ValueError('Command outside local indentation test')
        self.arm.step(pt,self.reaction)
        self.target[:] = pt
        tip = self.arm.tip
        if np.linalg.norm(tip[:2]-XY)>.95:
            raise RuntimeError('Tip outside supported footprint')
        self.tick += 1
        # Vertical constraint in reference coordinates. Delayed creep from the
        # preceding force interval is included before testing for separation.
        self.memory += (-np.expm1(-DT/TAU))*(self.pressure-self.memory)
        # For each sample, project onto its fixed supporting plane of the sphere.
        depth = RADIUS - np.sum((p.surface-tip)*p.normal,axis=1)
        demand = depth*self.scale - MEMORY*(p.C@self.memory)
        self.pressure = contact(p.C,demand,self.active)
        return self.load


def simulate(model, patch, scale=1., release=False):
    w = Indenter(model,patch,scale)
    down = patch.home-[0.,0.,10.]
    data=[]
    start = 1.6 if release else 3.2
    for i in range(2501):
        t = i*DT
        if i:
            if t<1.6:
                target = blend(patch.home,down,t/1.6)
            elif t<start:
                target = down
            else:
                target = blend(down,patch.home,(t-start)/.8)
            w.step(target)
        if i%20==0:
            data.append(dict(time=t,load=w.load,force=w.reaction.tolist(),delta=float((patch.down@w.weights).max()),
                             tip=w.arm.tip.tolist(),command=w.target.tolist(),
                             pose=w.arm.transforms(),weights=w.weights.copy()))
    return data
