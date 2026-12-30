"""A single first intersection supplies RGB, axial depth and the visible label."""
import numpy as np
from ..engine import wp
from .scene import HEIGHT, WIDTH


@wp.func
def mottling(st:wp.vec3):
    seed=wp.rand_init(347)
    return wp.noise(seed,st)


@wp.kernel
def trace(mesh:wp.uint64, indices:wp.array(dtype=int), normals:wp.array(dtype=wp.vec3),
          labels:wp.array(dtype=int), org:wp.vec3, right:wp.vec3, down:wp.vec3, front:wp.vec3,
          focal:float, tip:wp.vec3, phase:float, w:int, h:int,
          colors:wp.array(dtype=wp.vec3), depth:wp.array(dtype=float), tags:wp.array(dtype=int)):
    i=wp.tid()
    u=(float(i%w)+0.5-0.5*float(w))/focal
    v=(float(i//w)+0.5-0.5*float(h))/focal
    direction=wp.normalize(front+right*u+down*v)
    ray=wp.mesh_query_ray(mesh,org,direction,160.0)
    if ray.result:
        face=ray.face
        tag=labels[face]
        n=wp.normalize(normals[indices[3*face]]*ray.u+normals[indices[3*face+1]]*ray.v+
                       normals[indices[3*face+2]]*(1.0-ray.u-ray.v))
        if wp.dot(n,direction)>0.0:
            n=-n
        p=org+direction*ray.t
        depth[i]=wp.dot(direction,front)*ray.t
        tags[i]=tag
        # Two finite, offset lamps. Visible surface only, no sectional lighting.
        diffuse=float(0.)
        shine=float(0.)
        st=p+wp.vec3(mottling(p*0.6),mottling(p*0.77),mottling(p))
        pores=mottling(st*6.4)
        grain=mottling(p*31.0)
        gloss=float(42.)
        specular=float(0.21)
        tint=wp.vec3(0.80,0.605,0.446)
        if tag==25:
            tint=wp.vec3(0.76,0.42,0.268)
        if tag>30:
            tint=wp.vec3(0.61,0.265,0.194)
            specular=0.40
        if tag>=50:
            tint=wp.vec3(0.90,0.602,0.357)
        if tag>=61:
            tint=wp.vec3(0.80,0.509,0.268)
        if tag>=91:
            tint=wp.vec3(0.39,0.422,0.466)
            gloss=90.
            specular=1.1
            a=p-tip
            rings=wp.sin(wp.atan2(a[1],a[0])*10.0+4.3*a[2]+phase*10.0)
            if tag==91:
                tint=tint*(1.0+0.42*rings)
                n=wp.normalize(n+0.16*rings*wp.vec3(-a[1],a[0],0.0))
            else:
                line=wp.dot(n,right)
                tint=tint*(0.72+0.7*wp.pow(1.0-wp.abs(line),4.)+0.55*wp.pow(wp.abs(line),5.0))
        else:
            n=wp.normalize(n+wp.vec3(mottling(st*4.1),pores,mottling(st*5.5))*0.063)
            tint=tint*(1.0+0.057*pores+0.042*grain+0.093*mottling(st*0.82))
        for j in range(2):
            s=2.*float(j)-1.
            to_light=org-p+(right*3.+down*1.5)*s
            ls=wp.normalize(to_light)
            shadow=wp.mesh_query_ray(mesh,p-0.012*direction,ls,wp.length(to_light))
            if not shadow.result:
                diffuse+=wp.max(0.,wp.dot(n,ls))*.5
                half=wp.normalize(ls-direction)
                shine+=wp.pow(wp.max(0.,wp.dot(n,half)),gloss)*.5
        vignette=wp.exp(-(u*u+v*v)*2.9)
        illum=wp.clamp(33.0/ray.t,0.34,1.28)
        c=(tint*(0.28+0.76*diffuse)+wp.vec3(1.,0.99,0.96)*(shine*specular))*illum*vignette
        colors[i]=c


class Renderer:
    def __init__(self,device=None):
        wp.init()
        self.device=wp.get_device(device or ('cuda' if wp.is_cuda_available() else 'cpu'))

    def render(self,buffers,cam,tip,phase):
        vertices,faces,normals,ids=buffers
        with wp.ScopedDevice(self.device):
            verts=wp.array(vertices,dtype=wp.vec3)
            tri=wp.array(faces.ravel(),dtype=int)
            model=wp.Mesh(points=verts,indices=tri)
            size=WIDTH*HEIGHT
            color=wp.zeros(size,dtype=wp.vec3)
            depth=wp.zeros(size,dtype=float)
            tag=wp.zeros(size,dtype=int)
            wp.launch(trace,dim=size,inputs=[model.id,tri,wp.array(normals,dtype=wp.vec3),wp.array(ids,dtype=int),
                      wp.vec3(*cam.origin),*(wp.vec3(*x) for x in cam.axes),float(cam.focal),wp.vec3(*tip),
                      float(phase),WIDTH,HEIGHT,color,depth,tag])
            rgb=(color.numpy().reshape(HEIGHT,WIDTH,3)*255).clip(0,255).astype('u1')
            z=depth.numpy().reshape(HEIGHT,WIDTH)
            if np.any(z>=327.675):
                raise ValueError("Axial depth exceeded 16 bit storage")
            return rgb,np.rint(z*200).astype('<u2'),tag.numpy().reshape(HEIGHT,WIDTH).astype('u1')
