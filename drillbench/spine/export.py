"""Build a local, offline-capable viewer from the exact physical state history."""
import base64
import json
from pathlib import Path
import shutil
import numpy as np
from scipy import ndimage as ndi
import mujoco as mj
from .arm import build_model, TCP
from .anatomy import Anatomy, ASSETS, RADIUS, STEP, VOL, LO, SHAPE, GOAL, GUARD_R
from .sim import simulate, Settings, LIMIT

ROOT = ASSETS.parents[1]
OUT = ROOT / 'runs/v3'
PRESETS = {
    'base': Settings(), 'hard': Settings(2.5), 'open': Settings(2.5, feedback=False),
    'offset': Settings(bias=1.5), 'off': Settings(motor=False)
}


def b64(a,dtype):
    return base64.b64encode(np.asarray(a,dtype).tobytes()).decode('ascii')


def packed(v,f):
    if len(v)>65535 or abs(v).max()>327:
        raise ValueError("mesh outside quantized display range")
    return dict(v=b64(np.rint(v*100),'<i2'), f=b64(f,'<u2'))


def arm_meshes(m):
    parts = []
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.type[0]!=mj.mjtGeom.mjGEOM_MESH:
            continue
        k = g.dataid[0]
        start, n = m.mesh_vertadr[k], m.mesh_vertnum[k]
        r = np.empty(9)
        mj.mju_quat2Mat(r,g.quat)
        v = 1000*(m.mesh_vert[start:start+n] @ r.reshape(3,3).T + g.pos)
        start, n = m.mesh_faceadr[k], m.mesh_facenum[k]
        f = m.mesh_face[start:start+n]
        # Merge duplicate OBJ vertices for smooth normals in the viewer.
        v, idx = np.unique(v.round(4), axis=0, return_inverse=True)
        parts.append(dict(**packed(v*.5,idx.ravel()[f]), mat=int(g.matid[0]), link=int(g.bodyid[0])-1))
    return parts


def scene(m,a):
    parts = arm_meshes(m)
    x0,x1,y0,y1 = GOAL
    corners = [(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)]
    outline = []
    for p,q in zip(corners,corners[1:]):
        for x,y in np.linspace(p,q,20,endpoint=False):
            outline.append([x,y,round(a.height(x,y)+.22,4)])
    # Bake an ambient occlusion estimate from the undrilled label volume.
    filled = (a.labels>0).astype('f')
    shade = 1.22-.88*ndi.gaussian_filter(filled,4.)-.38*ndi.gaussian_filter(filled,10.)
    shade = np.clip(shade,.31,1.)
    def occlusion(vertices):
        return b64(np.rint(255*ndi.map_coordinates(shade,(vertices+a.center).T,order=1)),'u1')
    bones=[]
    for i,(v,f) in enumerate(a.meshes()):
        scalar=ndi.gaussian_filter((a.labels==i+20).astype('f'),1.)
        normal = -np.stack([ndi.map_coordinates(g,(v+a.center).T,order=1) for g in np.gradient(scalar)],1)
        normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-6)
        bones.append(dict(**packed(v,f),ao=occlusion(v),normal=b64((127*normal).round(),'i1')))
    grid = np.stack(np.meshgrid(*a.axes,indexing="ij"),axis=-1).reshape(-1,3)
    return dict(bones=bones,arm=parts,ao=occlusion(grid),
                outline=outline, guard=a.guard[::4].round(4).tolist(), guardR=GUARD_R,
                radius=RADIUS, tcp=TCP*1000, field=b64(a.initial,'<f4'),
                shape=list(map(int,SHAPE)), step=STEP, vol=VOL, lo=LO.tolist(),
                limit=LIMIT, goal=b64(a.goal,'u1'))


def write_data(name,obj):
    (OUT/f"{name}.js").write_text("const "+name+"="+json.dumps(obj,allow_nan=False,separators=(',',':'))+";\n")


def sync_ui():
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copytree(ROOT/'web/v3',OUT,dirs_exist_ok=True)
    shutil.copyfile(ASSETS/'ur5e/LICENSE',OUT/'UR5e-LICENSE')


def build():
    sync_ui()
    m, a = build_model(), Anatomy()
    write_data("world",scene(m,a))
    runs = {k:simulate(m,a,s) for k,s in PRESETS.items()}
    write_data("cases", runs)
    report = {k:v['summary'] for k,v in runs.items()}
    # Open-loop ablation. Nominal target history remains identical.
    free = simulate(m,a,PRESETS['open'],apply_reaction=False)
    delta = np.array([f['tip'] for f in runs['open']['frames']])-np.array([f['tip'] for f in free['frames']])
    report['noReaction'] = dict(**free['summary'],maxTipDelta=float(np.linalg.norm(delta,axis=1).max()))
    (OUT/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print(OUT,report)


if __name__=="__main__":
    build()
