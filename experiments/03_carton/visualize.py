"""Generate Markdown figures and movies from saved checkpoints, simulation frames and logs."""
import json
import os
import subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from train import ROOT,frame,read_data,raster,psnr

OUT=ROOT.parents[1]/'docs/media'
OUT.mkdir(exist_ok=True,parents=True)
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(FONT)
plt.rcParams['font.family']=font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams['axes.unicode_minus']=False
NAVY='#132331'
MUTED='#bacecf'
GOLD='#ffd386'
TEAL='#7cdecf'
FFMPEG=os.environ.get('FFMPEG','ffmpeg')
meta,cams,obs,masks,train,test=read_data()
modes=['fixed','dense']
logs={m:json.loads((ROOT/'runs'/m/'training.json').read_text()) for m in modes}
models={}
for m in modes:
    with np.load(ROOT/'runs'/m/'model.npz') as weights:
        models[m]=[torch.from_numpy(weights[k]) for k in
                   ('xyz','log_scale','quaternion_wxyz','opacity_logit','rgb_logit')]

def label(draw,xy,s,size=18,color='white'):
    draw.text(xy,s,font=ImageFont.truetype(FONT,size),fill=color)

def prediction(m,i):
    parts=models[m]
    return raster(parts,cams[i],meta,len(parts[0]))[0]

def residual(pred,gt):
    return frame(np.abs(pred-gt)*4)

def panel(images,names,title,subtitle):
    canvas=Image.new('RGB',(960,344),NAVY)
    d=ImageDraw.Draw(canvas)
    label(d,(16,5),title,25,GOLD)
    label(d,(17,42),subtitle,15,MUTED)
    for k,(im,name) in enumerate(zip(images,names)):
        x=14+k*237
        canvas.paste(im.resize((224,168),Image.Resampling.NEAREST),(x,110))
        label(d,(x,77),name,19,TEAL)
    return canvas

def video(path,frames,fps):
    w,h=frames[0].size
    args=[FFMPEG,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
          '-r',str(fps),'-i','pipe:','-vf','fps=24','-c:v','libx264','-preset','fast',
          '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for im in frames:
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('ffmpeg failed')

def load_step(mode,step):
    return Image.open(ROOT/'runs'/mode/f'step_{step:04d}.png').convert('RGB')

# Input views and the held-out contiguous arc.
fig=plt.figure(figsize=(10.7,4.0),layout='constrained')
gs=fig.add_gridspec(2,4,width_ratios=[1.6,1,1,1])
ax=fig.add_subplot(gs[:,0])
eyes=np.linalg.inv(cams.numpy())[:,:3,3]
for group,color,text in [(train,'#237d84','训练 · 35'),(test,'#ba4a22','留出 · 5')]:
    ax.scatter(eyes[group,0],eyes[group,1],color=color,s=23,label=text)
ax.plot([-.6,.6,.6,-.6,-.6],[-.41,-.41,.41,.41,-.41],color='#967049')
ax.axis('equal')
ax.legend(loc='upper left',fontsize=8)
ax.set_title('虚拟相机轨迹 · 俯视')
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
for j,i in enumerate([0,5,7,9,18,30]):
    ax=fig.add_subplot(gs[j//3,1+j%3])
    ax.imshow(obs[i]); ax.axis('off')
    ax.set_title(f'{i:02} · '+('留出' if i in test else '训练'),fontsize=10)
fig.savefig(OUT/'capture.png',dpi=135)
plt.close(fig)

steps=[h['step'] for h in logs['dense']['history']]
records={m:{v['step']:v for v in logs[m]['history']} for m in modes}
i=7
frames=[]
for step in steps:
    fixed=load_step('fixed',step)
    dense=load_step('dense',step)
    card=panel([frame(obs[i]),fixed,dense,residual(np.asarray(dense)/255.,obs[i])],
               ['仿真相机真值','固定数量','自适应增密','增密误差 ×4'],
               f'从轮廓到封箱胶带   /   第 {step:,} 步',
               '固定留出机位 07 · 两组共享初始化、训练视角与更新次数')
    d=ImageDraw.Draw(card)
    for x,m in [(251,'fixed'),(488,'dense')]:
        h=records[m][step]
        label(d,(x,287),f"{h['count']:,} 个高斯 · {h['per_view_psnr'][2]:.2f} dB",15)
    frames.append(card)
video(OUT/'training.mp4',frames,1)
frames[0].save(OUT/'training.gif',save_all=True,append_images=frames[1:],duration=780,loop=0,optimize=False)
# Static early/middle/late plate.
fig,axes=plt.subplots(2,4,figsize=(11,4.6),layout='constrained')
for row,m in enumerate(modes):
    desc=['固定数量','自适应增密'][row]
    for col,step in enumerate([30,450,1200]):
        ax=axes[row,col]; ax.imshow(load_step(m,step)); ax.axis('off')
        ax.set_title(f'{desc} · {step} 步',fontsize=11)
    ax=axes[row,3];ax.imshow(residual(prediction(m,i),obs[i]));ax.axis('off')
    ax.set_title('最终绝对误差 ×4',fontsize=11)
fig.savefig(OUT/'stages.png',dpi=145);plt.close(fig)

fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for m,color,desc in [('fixed','#8b614e','固定数量'),('dense','#077c81','自适应增密')]:
    h=logs[m]['history']
    ax.plot(steps,[np.mean(s['per_view_psnr']) for s in h],'.-',color=color,label=desc)
    points=[(0,350)]+[(s,n) for s,_,n in logs[m]['events']]+[(1200,h[-1]['count'])]
    bx.step(*zip(*points),where='post',color=color,label=desc)
for a,title,y in [(ax,'5 个留出视角的平均 PSNR','dB'),(bx,'参与渲染的高斯数量','个')]:
    a.set_title(title);a.set_xlabel('训练步数');a.set_ylabel(y);a.grid(alpha=.2);a.legend()
fig.savefig(OUT/'curves.png',dpi=150);plt.close(fig)

# Quantify label and lower front lip in view 07 via projected physical corners, for evaluation only.
def region(xmin,xmax,zmin,zmax,y):
    from PIL import ImageDraw
    corners=np.array([[x,y,z,1] for x,z in [(xmin,zmin),(xmin,zmax),(xmax,zmax),(xmax,zmin)]])
    xyz=corners@cams[i].numpy()[:3].T
    uv=meta['focal']*xyz[:,:2]/xyz[:,2:]+meta['principal']
    mask=Image.new('1',(meta['width'],meta['height']))
    ImageDraw.Draw(mask).polygon([tuple(p) for p in uv],fill=1)
    return np.asarray(mask)
regions={'printed_label':region(-.095,.435,-.104,.236,-.415),
         'lower_front_edge':region(-.59,.59,-.378,-.338,-.41)}
stats={}
for name,mask in regions.items():
    stats[name]={'pixels':int(mask.sum()),'mean_abs_8bit':{m:float(np.mean(np.abs(prediction(m,i)[mask]-obs[i][mask]))*255) for m in modes}}
fig,axes=plt.subplots(2,3,figsize=(9,3.8),layout='constrained')
for row,(name,mask) in enumerate(regions.items()):
    yy,xx=np.where(mask)
    images=[obs[i]]+[prediction(m,i) for m in modes]
    for col,(img,title) in enumerate(zip(images,['仿真真值','固定数量','自适应增密'])):
        pad=3
        axes[row,col].imshow(img[max(0,yy.min()-pad):yy.max()+pad+1,max(0,xx.min()-pad):xx.max()+pad+1],interpolation='nearest')
        desc=['印刷标签','纸盒下沿'][row]
        axes[row,col].set_title(desc+' · '+title,fontsize=10)
        axes[row,col].axis('off')
fig.savefig(OUT/'details.png',dpi=145);plt.close(fig)
(OUT/'regions.json').write_text(json.dumps(stats,indent=2)+'\n')
clip=[]
for j in range(len(cams)):
    a,b=[prediction(m,j) for m in modes]
    card=panel([frame(obs[j]),frame(a),frame(b),residual(b,obs[j])],
        ['仿真相机真值','350 个高斯','1,600 个高斯','增密误差 ×4'],
        f'纸盒环绕对照   /   机位 {j:02}   ·   '+('留出测试' if j in test else '训练视角'),
        '同一相机标定 · 最终检查点 · 各视角按采集顺序播放')
    label(ImageDraw.Draw(card),(15,289),'蓝绿色条带与顶面封箱带便于观察边缘随视角的连续性',16,MUTED)
    clip.append(card)
video(OUT/'orbit.mp4',clip,5)
clip[7].save(OUT/'orbit_poster.jpg',quality=93)
print(stats)
