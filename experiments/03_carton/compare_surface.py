"""Re-render both saved models for a paired comparison on the original cameras."""
import json
import os
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from train import ROOT,read_data,raster,frame,psnr
from refine import KEYS,project_points

OUT=ROOT.parents[1]/'docs/media'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
NAMES=('仿真相机真值','原模型 · 1,600 个高斯','新版 · 沿盒面初始化','新版与真值的误差 ×4')

def caption(draw,xy,s,size=18):
    draw.text(xy,s,font=ImageFont.truetype(FONT,size),fill='#e8f2f1')

def panel(images,title):
    card=Image.new('RGB',(960,238),'#142431')
    draw=ImageDraw.Draw(card)
    caption(draw,(8,0),title,21)
    for k,(im,label) in enumerate(zip(images,NAMES)):
        x=6+k*238
        caption(draw,(x,32),label,16)
        card.paste(im.resize((232,174),Image.Resampling.NEAREST),(x,58))
    return card

def roi(coords,cam,meta):
    xmin,xmax,zmin,zmax,y=coords
    points=np.array([[x,y,z] for x,z in [(xmin,zmin),(xmin,zmax),(xmax,zmax),(xmax,zmin)]])
    uv=project_points(points,cam.numpy(),meta)
    im=Image.new('1',(meta['width'],meta['height']))
    ImageDraw.Draw(im).polygon(list(map(tuple,uv)),fill=1)
    return np.asarray(im)

def main():
    meta,cams,obs,masks,train,test=read_data()
    models=[]
    for mode in ('dense','surface'):
        with np.load(ROOT/'runs'/mode/'model.npz') as weights:
            models.append([torch.from_numpy(weights[k]) for k in KEYS])
    test_stats=[]
    regions={}
    movie=[]
    for i,cam in enumerate(cams):
        images=[obs[i]]+[raster(p,cam,meta,len(p[0]))[0] for p in models]
        raw=[frame(v) for v in images]+[frame(4*np.abs(images[2]-images[0]))]
        card=panel(raw,f'纸盒环绕  /  机位 {i:02}  ·  '+('留出' if i in test else '训练'))
        movie.append(card)
        if i in test:
            m=masks[i]>.5
            test_stats.append(dict(view=i,full=[psnr(a,obs[i]) for a in images[1:]],foreground=[psnr(a[m],obs[i][m]) for a in images[1:]]))
        if i==7:
            sheet=Image.new('RGB',(960,498),'#142431')
            sheet.paste(card)
            d=ImageDraw.Draw(sheet)
            caption(d,(8,243),'机位 07 局部放大 · 印刷标签与条码',20)
            for name,coords in [('printed_label',(-.095,.435,-.104,.236,-.415)),
                                ('arrows',(-.52,-.27,.015,.24,-.415)),
                                ('lower_front_edge',(-.59,.59,-.378,-.338,-.41))]:
                mask=roi(coords,cam,meta)
                regions[name]=dict(pixels=int(mask.sum()),mae8=[float(255*np.abs(a[mask]-obs[i][mask]).mean()) for a in images[1:]])
                if name=='printed_label':
                    y,x=np.where(mask)
                    box=(x.min()-2,y.min()-2,x.max()+3,y.max()+3)
                    for k,im in enumerate(raw):
                        crop=im.crop(box)
                        crop=crop.resize((224,round(224*crop.height/crop.width)),Image.Resampling.NEAREST)
                        sheet.paste(crop,(8+k*238,280))
            sheet.save(OUT/'surface-comparison.png')
    result=dict(model_order=['dense','surface'],views=test_stats,regions_view07=regions)
    (ROOT/'runs/surface/comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    args=[os.getenv('FFMPEG','ffmpeg'),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
          '-s','960x238','-r','5','-i','pipe:','-vf','fps=25','-c:v','libx264','-pix_fmt','yuv420p',
          '-crf','16','-movflags','+faststart',str(OUT/'surface-orbit.mp4')]
    subprocess.run(args,input=b''.join(f.tobytes() for f in movie),check=True)
    print(regions)
if __name__=='__main__': main()
