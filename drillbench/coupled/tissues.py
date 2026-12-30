"""Reduced posterior tissue mechanics for the VerSe005 numerical phantom.

A node describes the normal motion of one 1 mm XY column. The ligament
translates, the sac moves most at the posterior wall, and the root translates
with its sleeve. These are synthetic elastic/viscous parameters in N, mm, s.
"""
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from ..lumbar.model import LOW
from ..lumbar.export import surface
from ..spine.anatomy import LO, STEP, RADIUS, SHAPE
from ..spine.arm import DT

XY = np.array([-4.8,-7.65])
IDS = (63,50,53)
# Neighbour coupling, elastic foundation, viscous resistance per column.
COEFF = {63:(.086,.011,.006), 50:(.12,.008,.0035), 53:(.026,.004,.0018)}


def limits(mask,xy,sigma):
    a = ndi.gaussian_filter(mask.astype('f'),sigma)
    rows = a[tuple((xy-LOW[:2]).T)]
    def side(r):
        k = (r>=.5).argmax(1)
        idx = np.arange(len(r))
        outside,inside = r[idx,k-1],r[idx,k]
        return k-(inside-.5)/np.maximum(1.e-8,inside-outside)
    if not np.all((rows>=.5).any(1)):
        raise ValueError('Missing column on the smooth surface')
    return side(rows)+LOW[2],rows.shape[1]-1-side(rows[:,::-1])+LOW[2]


class LayerGraph:
    """Immutable geometry, links, and linear operator shared by independent runs."""
    def __init__(self,atlas,bone,sampling="refined"):
        columns, index, low, high, ids = [], {}, [], [], []
        self.region = {}
        for k in IDS:
            flag = atlas.labels==k
            xy = np.argwhere((ndi.gaussian_filter(flag.astype('f'),.55)>=.5).any(2))+LOW[:2]
            z0,z1 = limits(flag,xy,.55)
            n = len(columns)
            self.region[k]=slice(n,n+len(xy))
            index[k] = {tuple(pt):i+n for i,pt in enumerate(xy)}
            low.extend(z0); high.extend(z1); columns.extend(xy); ids.extend([k]*len(xy))
        self.ids = np.array(ids)
        self.xy = np.array(columns)
        self.low, self.high = np.array(low),np.array(high)
        self.size = len(columns)
        self.lig = self.region[63]
        self.elastic = np.array([COEFF[k][1] for k in ids])
        self.drag = np.array([COEFF[k][2] for k in ids])/DT
        links = []
        for k in IDS:
            for (x,y),i in index[k].items():
                for dx,dy in ((0,1),(1,0),(1,1),(1,-1)):
                    j = index[k].get((x+dx,y+dy))
                    if j is not None:
                        links.append((i,j,COEFF[k][0]*(.35 if dx and dy else 1.)))
        # Connect root to sac only where their atlas voxels share faces.
        pairs=set()
        anchors=[]
        def near(k,xy):
            if tuple(xy) in index[k]:
                return index[k][tuple(xy)]
            return self.region[k].start+np.argmin(np.linalg.norm(self.xy[self.region[k]]-xy,axis=1))
        for k in (53,63):
            for pt in atlas.points(k):
                i = near(k,pt[:2])
                for shift in np.r_[np.eye(3,dtype=int),-np.eye(3,dtype=int)]:
                    adj = pt+shift
                    label = atlas.labels[tuple(adj-LOW)]
                    if k==53 and label==50:
                        pairs.add((i,near(50,adj[:2])))
                    if k==63 and label in (23,24):
                        ref = -1
                        ijk = np.rint((adj-LO)/STEP).astype(int)
                        if label==23 and np.all(ijk>=0) and np.all(ijk<SHAPE):
                            if bone.initial[tuple(ijk)]>=.5:
                                ref = int(np.ravel_multi_index(ijk,SHAPE))
                        anchors.append((i,ref))
        links.extend((i,j,.16) for i,j in sorted(pairs))
        if not pairs:
            raise ValueError('Root is not connected to the sac')
        self.sleeve_links = len(pairs)
        self.anchor_nodes,self.stock_ids = np.array(anchors).T
        self.anchor_nodes.setflags(write=False)
        i,j,stiff = np.array(links).T
        i,j = i.astype(int),j.astype(int)
        self.K = sparse.coo_matrix((np.r_[stiff,stiff,-stiff,-stiff],
                    (np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(self.size,self.size)).tocsc()
        self.K += sparse.diags(self.elastic)
        # Lower face of the ligament and posterior wall of the sac.
        both = sorted((i,index[50][p]) for p,i in index[63].items() if p in index[50])
        self.lf,self.sac = np.array(both).T
        self.free_gap = self.low[self.lf]-self.high[self.sac]
        if self.free_gap.min()<=0:
            raise ValueError("Interpenetrating layers in reference geometry")
        # A counterfactual local expansion beneath the tool. Limit the rise by
        # the initial gap and taper continuously to zero outside the test patch.
        dist = np.linalg.norm(self.xy[self.lf]-XY,axis=1)
        self.lift = np.zeros(self.size)
        self.lift[self.sac] = np.maximum(0,self.free_gap-.6)*np.exp(-(dist/3.3)**4)
        # Distribute sphere constraints over the rendered ligament. Include
        # edge midpoints and face centres to limit inter-sample penetration.
        shape=surface(atlas,63)
        verts=np.asarray(shape.vertices)
        ids,weights=self.mapping(verts,63)
        interp=np.zeros((len(verts),self.lig.stop))
        np.put_along_axis(interp,ids,weights,axis=1)
        pts,rows=[verts],[interp]
        for facets in (shape.edges_unique,shape.faces):
            pts.append(verts[facets].mean(1))
            rows.append(interp[facets].mean(1))
        if sampling=="refined":
            # Two extra edge points and three interior points per triangle.
            # This nests the default quadrature for a resolution check.
            for i in range(2):
                edges=shape.edges_unique
                pts.append(.75*verts[edges[:,i]]+.25*verts[edges[:,1-i]])
                rows.append(.75*interp[edges[:,i]]+.25*interp[edges[:,1-i]])
            for i in range(3):
                pts.append(.75*pts[2]+.25*verts[shape.faces[:,i]])
                rows.append(.75*rows[2]+.25*interp[shape.faces[:,i]])
        elif sampling=="columns":
            pts=[np.column_stack((self.xy[self.lig],self.high[self.lig]))]
            rows=[np.eye(self.lig.stop)]
        elif sampling!="surface":
            raise ValueError("Unknown sampling rule")
        pts=np.vstack(pts)
        near=(np.linalg.norm(pts[:,:2]-XY,axis=1)<=RADIUS+.55)
        self.samples=pts[near]
        self.S=sparse.csr_matrix(np.vstack(rows)[near])
        self.B=np.zeros((len(self.samples)+len(both),self.size))
        self.B[:len(self.samples),self.lig]=self.S.toarray()
        rows = np.arange(len(both))+len(self.samples)
        self.B[rows,self.sac]=1
        self.B[rows,self.lf]=-1

    def mapping(self,vertices,k):
        """Weights that turn column state into displacement of a display vertex."""
        rg=self.region[k]
        distance,i=cKDTree(self.xy[rg]).query(vertices[:,:2],k=4)
        i+=rg.start
        weights=1/np.maximum(distance,.00001)**2
        weights/=weights.sum(1,keepdims=True)
        if k==50:
            # Only the posterior wall moves by the full prescribed distance.
            ratio=(vertices[:,2,None]-self.low[i])/np.maximum(.01,self.high[i]-self.low[i])
            weights*=np.clip(ratio,0,1)
        return i,weights


class Layers:
    """Stateful implicit Kelvin-Voigt update and unilateral contact solver."""
    def __init__(self,graph,proximity=0.,scale=1.):
        self.graph=graph
        self.scale=scale
        self.rise=graph.lift*proximity
        self.gaps=graph.free_gap-self.rise[graph.sac]
        self.u=np.zeros(graph.size)
        self.loads=np.zeros(len(graph.B))
        self.broken=np.zeros(len(graph.anchor_nodes),bool)
        self.factor=None
        self.tip_gap=np.inf

    def refactor(self):
        g=self.graph
        attach=np.bincount(g.anchor_nodes[~self.broken],minlength=g.size)*.24
        self.factor=splu(g.K*self.scale+sparse.diags(g.drag+attach*self.scale,format='csc'))
        self.responses={}

    def project(self,free,demand):
        # Solve the small active set in contact space. No attractive contact.
        g=self.graph
        n=len(g.samples)
        def project_u(u):
            return np.r_[g.S@u[g.lig],u[g.sac]-u[g.lf]]
        active=self.loads>1.e-11
        self.loads.fill(0.)
        u=free
        rhs=demand-project_u(free)
        for _ in range(80):
            idx=np.flatnonzero(active)
            if idx.size:
                for j in idx:
                    if j not in self.responses:
                        self.responses[j]=self.factor.solve(g.B[j])
                W=np.column_stack([self.responses[j] for j in idx])
                # Small compliance on tool constraints only, in mm/N.
                regularizer=1.e-4*(idx<n)
                load=np.linalg.solve(g.B[idx]@W+np.diag(regularizer),rhs[idx])
                if load.min() < -1.e-11:
                    active[idx[load.argmin()]]=False
                    continue
                u=free+W@load
            else:
                u=free
            error=demand-project_u(u)
            if idx.size:
                error[idx]-=regularizer*load
            if error.max()<1.e-9:
                if idx.size:
                    self.loads[idx]=np.maximum(0,load)
                self.u=u
                self.tip_gap=float(-error[:n].max())
                return
            active[error.argmax()]=True
        raise RuntimeError('Layer contact did not converge')

    def step(self,tip,field):
        g=self.graph
        changed=(g.stock_ids>=0)&(field.ravel()[g.stock_ids]<.5)
        if not np.array_equal(changed,self.broken):
            self.factor=None
            self.broken=changed
        xy=g.samples[:,:2]-tip[:2]
        d2=np.sum(xy**2,axis=1)
        profile=np.sqrt(np.maximum(RADIUS**2-d2,0.))
        # Only constrain XY columns under the projected sphere.
        required=g.samples[:,2]-tip[2]+profile
        required[d2>RADIUS**2]=-1.e4
        if required.max()<0. and not self.u.any():
            self.tip_gap=float(-required.max())
            return 0.
        if self.factor is None:
            self.refactor()
        self.project(self.factor.solve(g.drag*self.u),np.r_[required,-self.gaps])
        return float(self.loads[:len(g.samples)].sum())

    @property
    def transferred(self):
        return float(self.loads[len(self.graph.samples):].sum())

    @property
    def separation(self):
        g=self.graph
        return self.gaps+self.u[g.sac]-self.u[g.lf]
