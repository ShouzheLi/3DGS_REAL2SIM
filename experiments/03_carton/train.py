"""Two paired CPU 3DGS runs. All geometry and colors are learned from training views."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
import torch
from raster import BG, pass_image

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
EMPTY=np.zeros((1,1,3))
STEPS=1200
CHECKS=(0,30,100,200,300,450,600,800,1000,1200)
SPLITS=(200,400,600,800)
N_START=350
CAPACITY=1600
SEED=619
torch.set_num_threads(1)

def read_data():
    meta=json.loads((DATA/'cameras.json').read_text())
    rgba=np.stack([np.asarray(Image.open(DATA/f['file']).convert('RGBA')) for f in meta['frames']])/255.
    obs=rgba[:,:,:,:3]*rgba[:,:,:,3:]+BG*(1-rgba[:,:,:,3:])
    cameras=torch.tensor([f['world_to_camera'] for f in meta['frames']],dtype=torch.float32)
    train=np.array([i for i,f in enumerate(meta['frames']) if f['split']=='train'])
    test=np.array([i for i,f in enumerate(meta['frames']) if f['split']=='test'])
    return meta,cameras,obs,rgba[:,:,:,3],train,test

def hull_seed(cameras,masks,meta):
    grid=np.linspace(-.8,.8,61)
    xyz=np.stack(np.meshgrid(grid,grid,grid,indexing='ij'),axis=-1).reshape(-1,3)
    inside=np.ones(len(xyz),bool)
    for cam,mask in zip(cameras.numpy(),masks):
        view=xyz@cam[:3,:3].T+cam[:3,3]
        uv=np.rint(meta['focal']*view[:,:2]/view[:,2:]+meta['principal']).astype(int)
        x,y=uv.T
        ok=(x>=0)&(x<meta['width'])&(y>=0)&(y<meta['height'])
        inside[ok]&=mask[y[ok],x[ok]]>.5
        inside&=ok
    hull=inside.reshape((len(grid),)*3)
    surface=xyz[(hull & ~binary_erosion(hull)).ravel()]
    return surface[np.random.default_rng(SEED).choice(len(surface),N_START,replace=False)]

def rotation(q):
    w,x,y,z=torch.nn.functional.normalize(q,dim=1).T
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),1).reshape(-1,3,3)

def project(parts,cam,meta,n):
    xyz,logs,q,op,colors=[p[:n] for p in parts]
    view=xyz@cam[:3,:3].T+cam[:3,3]
    z=view[:,2:]
    xy=view[:,:2]/z
    uv=meta['focal']*xy+xyz.new_tensor(meta['principal'])
    axes=cam[:3,:3]@(rotation(q)*logs.exp()[:,None,:])
    screen=meta['focal']/z[:,:,None]*(axes[:,:2]-xy[:,:,None]*axes[:,2:3])
    cov=screen@screen.transpose(1,2)
    splats=torch.cat((uv,cov[:,0,0:1]+.3,cov[:,0,1:2],cov[:,1,1:2]+.3,
                      op.sigmoid()*.99,colors.sigmoid()),dim=1)
    return splats,z.detach().numpy().ravel().argsort(kind='stable')

def raster(parts,cam,meta,n):
    splats,order=project(parts,cam,meta,n)
    values=splats.detach().double().numpy()
    image,_=pass_image(values,order,meta['width'],meta['height'],EMPTY,EMPTY,False)
    return image,splats,values,order

def psnr(a,b):
    return float(-10*np.log10(np.maximum(np.mean((a-b)**2),1e-12)))

def frame(image):
    return Image.fromarray(np.uint8(np.round(np.clip(image,0,1)*255)))

def train_run(mode):
    meta,cams,obs,masks,train,test=read_data()
    init=hull_seed(cams[train],masks[train],meta)
    rng=np.random.default_rng(SEED)
    schedule=np.concatenate([rng.permutation(train) for _ in range(STEPS//len(train)+1)])[:STEPS]
    out=ROOT/'runs'/mode
    out.mkdir(exist_ok=True,parents=True)
    params=[torch.nn.Parameter(torch.zeros(CAPACITY,k)) for k in (3,3,4,1,3)]
    xyz,logs,q,op,colors=params
    with torch.no_grad():
        xyz[:N_START]=torch.from_numpy(init)
        q[:,0]=1
        logs.fill_(np.log(.073))
        op.fill_(.2)
    opt=torch.optim.Adam([dict(params=[p],lr=lr) for p,lr in zip(params,[.002,.013,.012,.018,.026])])
    n=N_START
    scores=np.zeros(CAPACITY)
    history=[]
    events=[]
    for step in range(STEPS+1):
        if step:
            i=schedule[step-1]
            pred,splats,values,order=raster(params,cams[i],meta,n)
            diff=pred-obs[i]
            # L1 + MSE on RGB; no gradients from masks or held-out images.
            loss_grad=(.45*np.sign(diff)+1.1*diff)/diff.size
            _,grads=pass_image(values,order,meta['width'],meta['height'],pred,loss_grad,True)
            opt.zero_grad()
            splats.backward(torch.from_numpy(grads).float())
            scores[:n]+=np.linalg.norm(grads[:,:2],axis=1)
            opt.step()
            with torch.no_grad():
                logs.clamp_(-6,-1.15)
            if step in SPLITS and mode=='dense':
                count=min(n//2,CAPACITY-n)
                parent=np.argsort(scores[:n],kind='stable')[-count:]
                child=np.arange(n,n+count)
                with torch.no_grad():
                    for p in params:
                        p[child]=p[parent]
                    axis=logs[parent].argmax(1)
                    direction=rotation(q[parent])[torch.arange(count),:,axis]
                    radius=logs[parent,axis].exp()[:,None]
                    shift=.42*radius*direction
                    xyz[parent]-=shift
                    xyz[child]+=shift
                    logs[parent,axis]-=.35
                    logs[child,axis]-=.35
                    # Retain Adam history for existing splats; child moments start at zero.
                n+=count
                events.append([step,count,n])
                scores.fill(0)
        if step in CHECKS:
            with torch.no_grad():
                predictions=[raster(params,cams[i],meta,n)[0] for i in test]
            record=dict(step=step,count=n,per_view_psnr=[psnr(a,obs[i]) for a,i in zip(predictions,test)],
                        foreground_psnr=[psnr(a[masks[i]>.5],obs[i][masks[i]>.5]) for a,i in zip(predictions,test)])
            history.append(record)
            frame(predictions[2]).save(out/f'step_{step:04d}.png')
            print(mode,step,n,round(np.mean(record['per_view_psnr']),3),flush=True)
    np.savez_compressed(out/'model.npz',**{k:p[:n].detach().numpy() for k,p in zip(
        ['xyz','log_scale','quaternion_wxyz','opacity_logit','rgb_logit'],params)})
    (out/'training.json').write_text(json.dumps(dict(seed=SEED,train=train.tolist(),test=test.tolist(),
        init_sha256=hashlib.sha256(init.tobytes()).hexdigest(),
        schedule_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),
        steps=STEPS,events=events,history=history),indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['fixed','dense'])
    train_run(parser.parse_args().mode)
