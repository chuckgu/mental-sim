"""Forward-facing camera on the v0.5 phantom. Coordinates in RSP millimetres."""
from dataclasses import dataclass
import numpy as np
import trimesh
from ..coupled.sim import DT, END, FORKS, World, command
from ..lumbar.export import surface
from ..spine.anatomy import RADIUS, STEP, LO, HI, mesh
from scipy.spatial import cKDTree

WIDTH, HEIGHT, FPS, FRAMES = 832, 480, 16, 93
CUT, BURR, SHAFT = 25, 91, 92
SOFT = (31,32,41,42,50,51,52,53,54,61,62,63,64)
# Tick of the latest completed physics step at each presentation timestamp.
# 5.6 s of simulation, then hold the last available geometry.
TICKS = np.minimum(END,np.arange(FRAMES)*500//FPS)
RUNS = {
    'advance': ('edge','advance',0),
    'halt': ('edge','stop',0),
    'spin': ('bone','feed',200),
    'stop': ('bone','stop',200),
}


@dataclass(frozen=True)
class Camera:
    origin: tuple = (-15.,-15.,56.)
    target: tuple = (-4.8,-7.65,32.)
    horizontal_deg: float = 35.

    @property
    def focal(self):
        return WIDTH*.5/np.tan(np.radians(self.horizontal_deg)*.5)

    @property
    def axes(self):
        # Optical x right, y down, z forward.
        def unit(a):
            return a/np.linalg.norm(a)
        front=unit(np.subtract(self.target,self.origin))
        right=unit(np.cross(front,[0,1,0]))
        return np.array([right,np.cross(front,right),front])

    def project(self,xyz):
        p=(np.asarray(xyz)-self.origin)@self.axes.T
        return p[...,:2]*self.focal/p[...,2:]+[WIDTH/2-.5,HEIGHT/2-.5]

    def metadata(self):
        f=self.focal
        return dict(width=WIDTH,height=HEIGHT,origin_rsp_mm=self.origin,
            world_to_camera_rotation=self.axes.tolist(),
            K=[[f,0,WIDTH/2-.5],[0,f,HEIGHT/2-.5],[0,0,1]],
            lens="pinhole; pixel centres indexed from zero; y down, z forward",
            depth="axial z in units of 0.005 mm uint16; zero is no hit")


def unit_normals(v,f):
    # Area-weighted normals for shading, independent of visibility.
    a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]]
    face=np.cross(b-a,c-a)
    n=np.array([sum(np.bincount(col,weights=d,minlength=len(v)) for col in f.T) for d in face.T]).T
    return n/np.maximum(1.e-9,np.linalg.norm(n,axis=1,keepdims=True))


def part(v,f,k,n=None):
    if n is None:n=unit_normals(v,f)
    return np.asarray(v),f,n,np.broadcast_to(k,(len(f),))


def combine(parts):
    vs,fs,ns,ids=zip(*parts)
    start=np.cumsum([0]+[len(v) for v in vs[:-1]])
    return (np.concatenate(vs).astype('f'),np.concatenate([x+i for x,i in zip(fs,start)]).astype('i'),
            np.concatenate(ns).astype('f'),np.concatenate(ids).astype('i'))


class Geometry:
    def __init__(self,s):
        self.scene=s
        self.moving=[]
        fixed=[part(v,f,k) for k,(v,f) in enumerate(s.bone.meshes(),20) if k>=22]
        for k in SOFT:
            m=surface(s.atlas,k)
            v,f=np.asarray(m.vertices),np.asarray(m.faces)
            if k in s.graph.region:
                self.moving.append((k,v,f,*s.graph.mapping(v,k)))
            else:
                fixed.append(part(v,f,k))
        self.fixed=combine(fixed)
        self.boundary=cKDTree(self.fixed[0])
        ball=trimesh.creation.icosphere(4,RADIUS)
        shaft=trimesh.creation.cylinder(1.08,37.,sections=96)
        shaft.apply_translation((0,0,-18.5))
        self.tool=[part(ball.vertices,ball.faces,BURR),part(shaft.vertices,shaft.faces,SHAFT)]

    def compose(self,w,*,surface_filter=None):
        v,f=mesh(w.stock.field,self.scene.bone.axes)
        # Freshly cut faces touch a cell with a removed corner. This is a
        # surface attribute, not access to the underlying tissue through bone.
        a=self.scene.bone
        grid=(v[f].mean(1)-LO)/STEP
        base=np.clip(np.floor(grid).astype(int),0,np.array(w.stock.field.shape)-2)
        changed=w.stock.field!=a.initial
        cut=np.zeros(len(f),bool)
        for offset in np.ndindex(2,2,2):
            cut |= changed[tuple((base+offset).T)]
        if surface_filter is not None:
            v=surface_filter(v,f,cut)
        patch=part(v,f,np.where(cut,CUT,23))
        # Average duplicate normals where the stationary and editable surfaces join.
        ii=np.flatnonzero(((v<=LO+1e-5)|(v>=HI-1e-5)).any(1))
        dist,jj=self.boundary.query(v[ii])
        ii,jj=ii[dist<1e-4],jj[dist<1e-4]
        mixed=patch[2][ii]+self.fixed[2][jj]
        mixed/=np.maximum(1.e-9,np.linalg.norm(mixed,axis=1,keepdims=True))
        norm=self.fixed[2].copy()
        norm[jj]=mixed
        patch[2][ii]=mixed
        parts=[(self.fixed[0],self.fixed[1],norm,self.fixed[3]),patch]
        dz=w.layers.rise-w.layers.u
        for k,orig,faces,idx,weights in self.moving:
            verts=orig.copy()
            verts[:,2]+=(dz[idx]*weights).sum(1)
            parts.append(part(verts,faces,k))
        rot=w.arm.data.xmat[w.arm.tool].reshape(3,3)
        for v,f,n,k in self.tool:
            parts.append(part(v@rot.T+w.arm.tip,f,k,n@rot.T))
        return combine(parts)


def playback(scene,case,run):
    fork,action,delay=RUNS[run]
    apply=FORKS[fork]+delay//2
    w=World(scene,case)
    phase=0.
    for i,t in enumerate(TICKS):
        while w.tick<t:
            w.step(*command(w.tick+1,action,apply))
            phase+=w.rotor*DT*10.5  # display grooves only, not a calibrated RPM
        yield i,w,phase
