"""Fit a box prior to training silhouettes and learn surface-aligned 3D Gaussians."""
import json
from itertools import product
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
import torch
from train import ROOT, SEED, read_data, raster, pass_image, psnr

OUT=ROOT/'runs'/'surface'
KEYS=('xyz','log_scale','quaternion_wxyz','opacity_logit','rgb_logit')
SPACING=.012
STEPS=850

def project_points(points,camera,meta):
    xyz=points@camera[:3,:3].T+camera[:3,3]
    return xyz[:,:2]/xyz[:,2:]*meta['focal']+meta['principal']

def fit_bounds(cams,masks,meta):
    rectangles=[]
    for mask in masks:
        y,x=np.where(mask>.5)
        rectangles.append([x.min()-.5,y.min()-.5,x.max()+.5,y.max()+.5])
    signs=np.array(list(product([-1,1],repeat=3)))
    def residual(parameters):
        corners=parameters[:3]+parameters[3:]*signs
        rectangles_pred=[]
        for cam in cams:
            uv=project_points(corners,cam,meta)
            rectangles_pred.append([*uv.min(0),*uv.max(0)])
        return (np.array(rectangles_pred)-rectangles).ravel()
    fit=least_squares(residual,[0,0,0,.5,.5,.5],loss='soft_l1')
    return fit.x[:3],fit.x[3:]

def surface_seed(meta,cams,obs,masks):
    center,radii=fit_bounds(cams,masks,meta)
    eyes=np.linalg.inv(cams)[:,:3,3]
    parts=[[] for _ in KEYS]
    for axis,sign in product(range(3),[-1,1]):
        tangent=[k for k in range(3) if k!=axis]
        normal=np.eye(3)[axis]*sign
        counts=np.ceil(2*radii[tangent]/SPACING).astype(int)
        pitch=2*radii[tangent]/counts
        grid=[(np.arange(n)+.5)*d-radii[k] for k,n,d in zip(tangent,counts,pitch)]
        ab=np.stack(np.meshgrid(*grid,indexing='ij'),axis=-1).reshape(-1,2)
        pts=np.broadcast_to(center,(len(ab),3)).copy()
        pts[:,tangent]+=ab
        pts[:,axis]+=sign*radii[axis]
        # Use the five most face-on training images, suppress silhouette-edge pixels.
        look=eyes-pts.mean(0)
        cos=(look@normal)/np.linalg.norm(look,axis=1)
        views=np.argsort(cos)[::-1][:5]
        samples=[]
        for j in views:
            if cos[j]<.2: continue
            uv=project_points(pts,cams[j],meta)[:,::-1].T
            alpha=map_coordinates(masks[j],uv,order=1)
            rgb=np.stack([map_coordinates(obs[j,:,:,c],uv,order=1) for c in range(3)],axis=1)
            rgb[alpha<.9]=np.nan
            samples.append(rgb)
        color=np.full((len(pts),3),.45)
        if samples:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                estimate=np.nanmedian(samples,axis=0)
            color=np.where(np.isfinite(estimate),estimate,color)
        color=np.clip(color,.01,.99)
        # World-axis aligned faces permit identity initial quaternion.
        scale=np.empty(3)
        scale[tangent]=pitch*.76
        scale[axis]=.002
        values=(pts,np.tile(np.log(scale),(len(pts),1)),np.tile([1,0,0,0],(len(pts),1)),
                np.full((len(pts),1),3.),np.log(color/(1-color)))
        for bucket,value in zip(parts,values): bucket.append(value)
    return [torch.nn.Parameter(torch.tensor(np.concatenate(p),dtype=torch.float32)) for p in parts],center,radii

def main():
    meta,cams,obs,masks,train,test=read_data()
    params,c,r=surface_seed(meta,cams[train].numpy(),obs[train],masks[train])
    n=len(params[0])
    OUT.mkdir(exist_ok=True,parents=True)
    opt=torch.optim.Adam([dict(params=[p],lr=lr) for p,lr in zip(params,[.00015,.006,.003,.008,.036])])
    anchor=params[0].detach().clone()
    rng=np.random.default_rng(SEED)
    schedule=np.concatenate([rng.permutation(train) for _ in range(STEPS//len(train)+1)])
    for step,j in enumerate(schedule[:STEPS],1):
        pred,splats,values,order=raster(params,cams[j],meta,n)
        diff=pred-obs[j]
        gi=(.35*np.sign(diff)+1.3*diff)/diff.size
        _,grad=pass_image(values,order,meta['width'],meta['height'],pred,gi,True)
        opt.zero_grad()
        splats.backward(torch.from_numpy(grad).float())
        opt.step()
        with torch.no_grad():
            params[0].copy_(torch.maximum(anchor-.009,torch.minimum(anchor+.009,params[0])))
        if step==600:
            for g in opt.param_groups: g['lr']*=.35
        if step%100==0: print(step,n,flush=True)
    np.savez_compressed(OUT/'model.npz',**{k:p.detach().numpy() for k,p in zip(KEYS,params)})
    results=[]
    with torch.no_grad():
        for i in test:
            pred=raster(params,cams[i],meta,n)[0]
            m=masks[i]>.5
            results.append(dict(view=int(i),psnr=psnr(obs[i],pred),foreground_psnr=psnr(obs[i][m],pred[m])))
    (OUT/'metrics.json').write_text(json.dumps(dict(count=n,steps=STEPS,center=c.tolist(),half_sizes=r.tolist(),views=results),indent=2)+'\n')
    print(results,flush=True)

if __name__=='__main__': main()
