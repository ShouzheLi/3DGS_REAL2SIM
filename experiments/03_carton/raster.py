"""Finite-support elliptical Gaussian splats with exact alpha-compositing gradients."""
import math
import numpy as np
from numba import njit

BG=np.array([.075,.11,.15],np.float64)

@njit
def pass_image(splats, order, w, h, final, grad_image, backward):
    accum=np.zeros((h,w,3))
    trans=np.ones((h,w))
    grads=np.zeros_like(splats)
    for i in order:
        u,v,xx,xy,yy,opacity,r,g,b=splats[i]
        det=xx*yy-xy*xy
        rx,ry=3.5*math.sqrt(xx),3.5*math.sqrt(yy)
        for y in range(max(0,math.ceil(v-ry)), min(h,math.floor(v+ry)+1)):
            for x in range(max(0,math.ceil(u-rx)), min(w,math.floor(u+rx)+1)):
                dx,dy=x-u,y-v
                vx,vy=(yy*dx-xy*dy)/det,(xx*dy-xy*dx)/det
                d2=dx*vx+dy*vy
                if d2>12.25 or trans[y,x]<1e-5:
                    continue
                kernel=math.exp(-.5*d2)
                alpha=opacity*kernel
                t=trans[y,x]
                weight=t*alpha
                da=0.
                for k,c in enumerate((r,g,b)):
                    accum[y,x,k]+=weight*c
                    if backward:
                        gi=grad_image[y,x,k]
                        behind=(final[y,x,k]-accum[y,x,k])/(1-alpha)
                        da+=gi*(t*c-behind)
                        grads[i,6+k]+=gi*weight
                if backward:
                    gk=da*alpha
                    grads[i,0]+=gk*vx
                    grads[i,1]+=gk*vy
                    grads[i,2]+=.5*gk*vx*vx
                    grads[i,3]+=gk*vx*vy
                    grads[i,4]+=.5*gk*vy*vy
                    grads[i,5]+=da*kernel
                trans[y,x]=t*(1-alpha)
    for k in range(3):
        accum[:,:,k]+=trans*BG[k]
    return accum,grads
