"""Build a private-state-free camera stream and single-control Transfer records."""
import argparse
from contextlib import ExitStack,contextmanager
from pathlib import Path
import csv
import json
import subprocess

import numpy as np

from ..coupled.sim import Scene, Case, DT, END, FORKS
from ..lumbar.model import BASE, PARTS
from .camera import Renderer
from .scene import Camera,Geometry,playback,WIDTH,HEIGHT,FRAMES,FPS,CUT,BURR,SHAFT,SOFT,RUNS

OUT=BASE/'runs/v6'
REPO='60b9b314be68038746975123f8e1464596ab9203'
WEIGHTS='3a5ebc9efb1434216730c8a8e30184b0b761d9a0'
CONTROL=('depth','seg','edge')
PALETTE=np.zeros((256,3),np.uint8)
PALETTE[31:43]=[53,100,97]
PALETTE[50]=[73,161,179]
PALETTE[51:55]=[244,183,72]
PALETTE[61:65]=[134,78,87]
PALETTE[CUT]=[181,118,58]
PALETTE[BURR]=[240,219,105]
PALETTE[SHAFT]=[143,213,99]


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


@contextmanager
def video(path,fps=FPS,size=(WIDTH,HEIGHT),qp=12,display=False):
    # Intra-only constant QP prevents post-fork frames from influencing the prefix.
    stage=path.with_suffix('.partial.mp4')
    with subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo',
            '-pixel_format','rgb24','-video_size','%dx%d'%size,'-framerate',str(fps),'-i','pipe:0',
            '-an','-c:v','libx264','-threads','3',
            *(['-crf',str(qp)] if display else ['-g','1','-qp',str(qp)]),
            '-pix_fmt','yuvj420p' if path.name=='depth.mp4' else 'yuv420p',
            '-preset','fast','-movflags','+faststart',str(stage)],stdin=subprocess.PIPE) as ff:
        def push(x):
            assert x.shape==(size[1],size[0],3) and x.dtype==np.uint8
            ff.stdin.write(x.tobytes())
        try:
            yield push
        finally:
            ff.stdin.close()
        if ff.wait()!=0:raise RuntimeError('Video encoder failed')
    stage.replace(path)


def relative_depth(z):
    # One fixed inverse depth scale shared by every frame and every action.
    mm=z.astype('f')*.005
    t=(1/np.maximum(mm,10.)-1/42.)/(1/10.-1/42.)
    return np.where(z==0,0,np.rint(255*np.clip(t,0,1))).astype('u1')


def prompt():
    # Identical text across branches. No case names, scores or hidden anatomy.
    desc='A single slender polished silver rotary surgical instrument with a spherical fluted metal burr.'
    background='Macro view of an exposed ivory vertebral bone surface with a narrow strip of amber soft tissue below it. Moist fine porous bone with irregular natural contours.'
    action='The single steel instrument enters from the upper right, contacts the bone surface near the centre, then withdraws along its own axis, revealing the small circular recess.'
    return dict(subjects=[dict(description=desc,appearance_details='Thin cylindrical silver shaft and rounded reflective silver cutting head',
       relationship='Located over bone',location='Upper right to center',relative_size='Medium',
       orientation='Diagonal from upper right towards lower left',pose='Slender rigid straight shaft',
       action=action,state_changes='Partially occluded during contact',clothing='',expression='',
       gender='Unknown',age='',skin_tone_and_texture='',facial_features='',number_of_subjects=1,
       number_of_arms=0,number_of_legs=0)],background_setting=background,
       lighting=dict(conditions='Bright surgical illumination',direction='From camera',shadows='Soft contact shadows',
            illumination_effect='Specular highlights on the metal and moist bone'),
       aesthetics=dict(composition='Tight close-up on one instrument',color_scheme='Warm bone ivory, peach, amber and silver',
            mood_atmosphere='Clinical',patterns='Fine cancellous texture'),
       cinematography=dict(camera_motion='Static',framing='Close-up',camera_angle='Oblique posterior view',
            depth_of_field='Deep',focus='Bone and instrument in sharp focus',lens_focal_length='Macro surgical scope'),
       style_medium='Surgical simulation video',artistic_style='Realistic surgical documentation',
       context='Simulated lumbar spine bone milling on a research phantom',
       actions=[dict(time='0:00-0:06',description=action)],text_and_signage_elements=[],
       segments=[dict(segment_index=0,time_range='0:00-0:06',description=action,key_changes='Contact and retraction',camera='Static')],
       transitions=[],temporal_caption=action,audio_description='')


def spec(run,mode):
    if mode not in CONTROL or run not in RUNS:raise ValueError('Unknown experiment')
    rec=dict(model_mode='video2video',resolution='480',aspect_ratio='16,9',num_frames=FRAMES,
       fps=FPS,shift=5.,num_steps=50,seed=0,num_video_frames_per_chunk=FRAMES,
       num_conditional_frames=1,num_first_chunk_conditional_frames=0,share_vision_temporal_positions=True,
       resize_mode='stretch',negative_metadata_mode='none',negative_prompt_keep_metadata=False,guidance=1.,
       control_guidance=1.,name=run+'_'+mode,prompt_path='../prompt.json')
    # As in NVIDIA's single-GPU example, the student supplies its own 4-step sampler.
    if mode=='edge':
        rec['vision_path']=f'../{run}/rgb.mp4'
        rec['edge']=dict(preset_edge_threshold='medium')
    else:
        rec[mode]=dict(control_path=f'../{run}/{mode}.mp4')
    return rec


def export_run(out,scene,geo,renderer,cam,case,run):
    folder=out/run
    folder.mkdir(exist_ok=True)
    rows=[]
    zs=np.empty((FRAMES,HEIGHT,WIDTH),'<u2')
    ks=np.empty(zs.shape,'u1')
    fork,action,delay=RUNS[run]
    with ExitStack() as stack:
        rgb_video,depth_video,seg_video=[stack.enter_context(video(folder/(k+'.mp4'))) for k in ('rgb','depth','seg')]
        for i,w,phase in playback(scene,case,run):
            rgb,z,ids=renderer.render(geo.compose(w),cam,w.arm.tip,phase)
            zs[i],ks[i]=z,ids
            rgb_video(rgb)
            depth_video(np.repeat(relative_depth(z)[:,:,None],3,axis=2))
            seg_video(PALETTE[ids])
            x,y=cam.project(w.arm.tip)
            m=w.measure()
            rows.append(dict(frame=i,video_s=i/FPS,tick=w.tick,sim_s=round(w.tick*DT,6),held=int(i/FPS>END*DT),
                center_x=round(x,5),center_y=round(y,5),burr_px=int(np.sum(ids==BURR)),
                shaft_px=int(np.sum(ids==SHAFT)),cut_px=int(np.sum(ids==CUT)),visible_lf_px=int(np.sum(ids==63)),
                **{k:m[k] for k in ('target','drive','rotor','removed','spill','total','transfer','lf','sac','root')},
                tip_x=m['tip'][0],tip_y=m['tip'][1],tip_z=m['tip'][2]))
    # Score-only files are never referenced from a Transfer input specification.
    np.savez_compressed(folder/'visible.npz',depth_5um=zs,label=ks)
    with (folder/'reference.csv').open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=rows[0])
        c.writeheader()
        c.writerows(rows)
    for mode in CONTROL:
        write_json(out/'specs'/(run+'_'+mode+'.json'),spec(run,mode))
    print(run, 'frames',len(rows),'fully hidden burr',sum(r['burr_px']==0 for r in rows),
          'deleted cells',rows[-1]['removed'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='*',default=list(RUNS))
    args=parser.parse_args()
    if set(args.runs)-set(RUNS):parser.error('unknown run')
    out=OUT
    (out/'specs').mkdir(parents=True,exist_ok=True)
    scene=Scene()
    geo=Geometry(scene)
    renderer=Renderer()
    cam=Camera()
    case=Case(proximity=1.)
    names={k:PARTS[k][0] for k in (22,23,24,*SOFT)}
    names.update({0:'배경',CUT:'L4 절삭면',BURR:'구형 공구 끝',SHAFT:'공구 축'})
    write_json(out/'camera.json',dict(camera=cam.metadata(),fps=FPS,frames=FRAMES,labels=names,
          rgb_palette={k:PALETTE[k].tolist() for k in names},normalization='inverse axial depth, 10 to 42 mm, white near',
          case=vars(case),runs={r:dict(fork_tick=FORKS[f],action=a,delay_ms=d) for r,(f,a,d) in RUNS.items()},
          source_revision=REPO,weights_revision=WEIGHTS))
    write_json(out/'prompt.json',prompt())
    for run in args.runs: export_run(out,scene,geo,renderer,cam,case,run)


if __name__=='__main__':
    main()
