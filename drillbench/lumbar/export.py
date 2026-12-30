"""Rebuild the offline atlas, surface exchange file and simulated trajectories."""
import csv
import json
import shutil
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import trimesh

from .model import build, BASE, PARTS, LOW, DIGEST
from .probe import Patch, simulate, SIGMA, RADIUS, E, NU, TAU, MEMORY
from ..spine.arm import build_model, TCP
from ..spine.export import arm_meshes, packed, b64

OUT = BASE/'runs/v4'
EXPERIMENTS = {'hold':(1.,False),'early':(1.,True),'stiff':(1.8,False)}


def dumps(obj, indent=None):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=indent,
                      separators=None if indent else (',',':'))


def surface(m,k):
    sigma = .55 if 50 <= k <= 64 else SIGMA
    scalar = ndi.gaussian_filter((m.labels==k).astype('f'),sigma)
    vertices, faces, _, _ = marching_cubes(scalar, .5, gradient_direction='ascent',
                                          allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices+LOW, faces, process=False)
    if not mesh.is_volume or mesh.body_count!=1:
        raise ValueError(f'Invalid surface for {k}')
    return mesh


def geometry(m):
    desc = dict(model='DrillBench 0.4 · VerSe 005',license='CC BY-SA 4.0',
                source_sha256={str(f.relative_to(BASE)):s for f,s in DIGEST.items()},
                spacing_mm=[1,1,1], axes=['right','superior','posterior'],
                low=LOW.tolist(),shape=list(m.labels.shape),
                world_mm_to_RAS=m.to_ras.tolist(),
                parts=[],interfaces=m.anchors)
    glb = trimesh.Scene()
    # The original mask and any simulated part share a single 1 mm lattice.
    affine = m.to_ras.copy()
    affine[:3,3] += m.to_ras[:3,:3]@LOW
    nii = nib.Nifti1Image(m.labels,affine)
    nii.header.set_xyzt_units('mm')
    nib.save(nii,OUT/'labels.nii.gz')
    bones = np.isin(m.labels,[22,23,24]).astype('f')
    shade = np.clip(1.20-.96*ndi.gaussian_filter(bones,3.)-.35*ndi.gaussian_filter(bones,8.),.28,1)
    hu = ndi.gaussian_filter(m.hu.astype('f'),.9)
    parts = {}
    for k,(title,group,source,color) in PARTS.items():
        mesh = surface(m,k)
        v = mesh.vertices.copy()
        loc = (v-LOW).T
        ao = ndi.map_coordinates(shade,loc,order=1)
        if group=='bone':
            ao *= .86+.14*np.clip(ndi.map_coordinates(hu,loc,order=1)/580,0,1)
        else:
            ao = .45+.55*ao
        parts[k] = dict(**packed(v,mesh.faces), ao=b64(np.rint(255*ao),'u1'))
        if k==71:
            muscle = (v, mesh.faces.copy())
        p = m.points(k)
        center = p.mean(0)
        focus = p[np.argmin(np.linalg.norm(p-center, axis=1))]
        desc['parts'].append(dict(id=k,title=title,group=group,source=source,color=color,
                                volume_mm3=len(p),center=center.round(2).tolist(),focus=focus.tolist(),
                                bounds=[p.min(0).tolist(),p.max(0).tolist()],
                                vertices=len(v),faces=len(mesh.faces),watertight=bool(mesh.is_watertight),
                                euler=int(mesh.euler_number)))
        mesh.apply_scale(.001)  # glTF units are metres
        mesh.visual.vertex_colors = np.array([*bytes.fromhex(color[1:]),255],dtype=np.uint8)
        mesh.metadata.update(label=k,evidence=source,license=desc['license'])
        glb.add_geometry(mesh,node_name=f'{k}_{title}',geom_name=f'{group}_{k}')
    (OUT/'lumbar.glb').write_bytes(glb.export(file_type='glb'))
    (OUT/'atlas.json').write_text(dumps(desc,2))
    scene = dict(info=desc,parts=parts,hu=b64(m.hu,'<i2'),labels=b64(m.labels,'u1'))
    (OUT/'atlas.js').write_text('const atlas='+dumps(scene)+';\n')
    return muscle


def indentation(m,geometry):
    vertices, faces = geometry
    arm, patch = build_model(), Patch(m)
    ids, coords = patch.mesh_map(vertices)
    trials, summary, records = {}, {}, []
    local = np.zeros(len(vertices),bool)
    local[ids] = True
    near = faces[local[faces].any(axis=1)]
    positions = vertices.copy()
    for name,(scale,early) in EXPERIMENTS.items():
        rows = simulate(arm,patch,scale,early)
        displacements = []
        vertex_gap, triangle_gap = np.inf, np.inf
        for r in rows:
            delta = patch.displacements(r.pop('weights'),coords)
            displacements.append(delta)
            positions[ids] = vertices[ids]+delta
            vertex_gap = min(vertex_gap, np.linalg.norm(positions[ids]-r['tip'],axis=1).min()-RADIUS)
            tri = positions[near]
            closest = trimesh.triangles.closest_point(tri, np.broadcast_to(r['tip'],(len(tri),3)))
            triangle_gap = min(triangle_gap,np.linalg.norm(closest-r['tip'],axis=1).min()-RADIUS)
            for key in ['time','load','delta']:
                r[key] = round(r[key],6)
            records.append(dict(scenario=name,time_s=r['time'],command_z_mm=r['command'][2],
                              actual_z_mm=r['tip'][2],load_z_N=r['load'],load_x_N=r['force'][0],
                              load_y_N=r['force'][1],max_surface_shift_mm=r['delta']))
        trials[name] = dict(frames=rows, displacement=b64(np.rint(np.array(displacements)*1000),'<i2'))
        summary[name] = dict(stiffness_scale=scale,release_s=1.6 if early else 3.2,
                             vertex_overlap_mm=round(max(0.,float(-vertex_gap)),6),
                             triangle_overlap_mm=round(max(0.,float(-triangle_gap)),6),
                             max_recorded_load_N=max(r['load'] for r in rows),
                             max_recorded_indent_mm=max(r['delta'] for r in rows),
                             residual_at_4s_mm=rows[100]['delta'])
    config = dict(test='synthetic, uncalibrated',arm_hz=500,record_hz=25,
                  fem_nodes=len(patch.nodes),tetrahedra=len(patch.tets),pitch_mm=patch.h,
                  probe_radius_mm=RADIUS,E_N_mm2=E,nu=NU,creep_ratio=MEMORY,
                  creep_time_s=TAU,surface_samples=len(patch.ids),summary=summary)
    with (OUT/'trial.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    data = dict(config=config,trials=trials,indices=b64(ids,'<u2'),arm=arm_meshes(arm),tcp=TCP*1000)
    (OUT/'probe.js').write_text('const probe='+dumps(data)+';\n')
    (OUT/'trial.json').write_text(dumps(config,2))
    print(dumps(config,2))


def ui():
    OUT.mkdir(parents=True,exist_ok=True)
    for f in ['three.min.js','THREE-LICENSE']:
        shutil.copyfile(BASE/'web/v3'/f,OUT/f)
    shutil.copyfile(BASE/'assets/v3/ur5e/LICENSE',OUT/'UR5e-LICENSE')
    shutil.copytree(BASE/'web/v4',OUT,dirs_exist_ok=True)


if __name__=='__main__':
    ui()
    model = build()
    indentation(model,geometry(model))
