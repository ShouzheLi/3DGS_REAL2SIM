"""Estimate three scan-relative phone poses using labeled fixed landmarks."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from pxr import Usd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'01_shape'))
import render as gs

here=Path(__file__).resolve().parent
out=here/'local_results'
names=['right','middle','left']
w,h=504,672
# Hand-read landmarks in the 800x800 reference splat render, intersected with
# supporting scan planes estimated from nearby Gaussian centers in scan meters.
# Last three columns: photo observations in right, middle, left order at 504x672.
marks=[
 ('wall_L','fit',(210,203),1,-3.64,(255,171),(49,130),None),
 ('wall_R','fit',(577,205),1,-3.60,None,(435,136),(304,129)),
 ('screen_TL','fit',(344,302),1,-3.56,(351,247),(190,238),(92,212)),
 ('screen_TR','fit',(505,303),1,-3.56,None,(359,241),(250,219)),
 ('screen_BL','fit',(345,396),1,-3.56,(348,335),(190,338),(98,317)),
 ('table_FL','fit',(330,454),2,-.19,(298,386),(172,404),None),
 ('table_FR','fit',(484,455),2,-.19,(432,404),(334,407),(269,367)),
 ('table_NR','fit',(622,645),2,-.19,(157,563),None,None),
 ('table_NL','fit',(189,640),2,-.19,None,None,(410,622)),
 ('screen_BR','check',(504,398),1,-3.56,None,(355,341),(250,310)),
 ('board_top','check',(214,281),1,-3.64,(254,235),(51,213),None),
 ('vent_left','check',(332,163),2,2.01,(295,127),(171,83),(121,52)),
 ('light_tip','check',(444,137),2,2.02,(359,85),(298,53),(268,48)),
]
eye=np.array([0.,1.65,.6])
forward=np.array([0.,-1.,-.08]);forward/=np.linalg.norm(forward)
right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
basis=np.stack([right,np.cross(forward,right),forward])
def landmark(mark):
    _,_,uv,axis,value,*_=mark
    ray=np.r_[(np.array(uv)-399.5)/550,1.]@basis
    return eye+ray*(value-eye[axis])/ray[axis]
xyz=np.array([landmark(m) for m in marks])
def project(p,f):
    R=Rotation.from_rotvec(p[3:]).as_matrix()
    camera=(xyz-p[:3])@R.T
    return camera[:,:2]/camera[:,2:]*f+[(w-1)/2,(h-1)/2]
def pairs(i,role):
    return [k for k,m in enumerate(marks) if m[1]==role and m[5+i] is not None]
def residual(u):
    r=[]
    for i,p in enumerate(u[1:].reshape(3,6)):
        uv=project(p,u[0])
        for k in pairs(i,'fit'): r.extend(uv[k]-marks[k][5+i])
    return r
start=np.r_[500,np.tile(np.r_[eye,Rotation.from_matrix(basis).as_rotvec()],3)]
sol=least_squares(residual,start,loss='soft_l1',f_scale=2,max_nfev=300)
f=sol.x[0]
archive = "20261202_g2_bottle_v1"
asset = (Path(sys.argv[1]) if len(sys.argv) > 1 else
         here.parents[2] / "Real2Sim-GPT6/experiments/meeting_room_g2/archives" /
         archive / "opaque_detail/room_detail.usdc")
digest = hashlib.sha256(asset.read_bytes()).hexdigest()
if digest != "35c8495d6d324c27882efac88f9d00f18eff9a38a67701e0339571d7ea8f37de":
    raise ValueError("M3 expects the archived glass-optimized room_detail.usdc")
stage = Usd.Stage.Open(str(asset))
scan = stage.GetPrimAtPath("/Room/Scan")
def attribute(name):
    return np.asarray(scan.GetAttribute(name).Get())
positions = attribute("positions")
opacity = np.clip(attribute("opacities"), 1e-7, 1-1e-7)
# Vt exposes quaternions as xyzw in its NumPy buffer; the CPU rasterizer expects wxyz.
rows = np.column_stack((positions, attribute("radiance:sphericalHarmonicsCoefficients"),
                        np.log(opacity / (1-opacity)), np.log(attribute("scales")),
                        attribute("orientations")[:, [3,0,1,2]]))
assert np.isfinite(rows).all()
gs.WIDTH,gs.HEIGHT,gs.FOCAL=w,h,f
sheet=Image.new('RGB',(2*w,3*(h+40)),'#182431')
d=ImageDraw.Draw(sheet)
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',23)
report={'asset':{'archive':archive,'file':asset.name,'sha256':digest,'gaussians':len(rows)},'working_resolution':[w,h],'source_resolution':[6048,8064],'focal_px':f,'views':{}}
for i,(name,p) in enumerate(zip(names,sol.x[1:].reshape(3,6))):
    R=Rotation.from_rotvec(p[3:]).as_matrix()
    centers=(rows[:,:3]-p[:3])@R.T
    sim=Image.fromarray(gs.render(rows,centers,R,np.argsort(centers[:,2],kind='stable'),False))
    real=Image.open(out/(name+'.jpg')).resize((w,h),Image.Resampling.LANCZOS)
    uv=project(p,f)
    info={'eye':p[:3].tolist(),'world_to_camera_rotation':R.tolist(),'points':{}}
    for k,m in enumerate(marks):
        point=m[5+i]
        if point is None: continue
        info['points'][m[0]]={'role':m[1],'scan_xyz':xyz[k].tolist(),'photo':point,'projected':uv[k].tolist(),'error_px':float(np.linalg.norm(uv[k]-point))}
    report['views'][name]=info
    sim.save(out/(name+'-render.png'))
    for j,(im,title) in enumerate(zip((real,sim),('实拍','玻璃优化版 · 高斯渲染'))):
        x=j*w;y=i*(h+40)
        sheet.paste(im,(x,y+40));d.text((x+10,y+3),['右','中','左'][i]+'  /  '+title,font=font,fill='white')
sheet.save(out/'comparison-glass.jpg',quality=92)
(out/'registration.json').write_text(json.dumps(report,indent=2))
for n,v in report['views'].items():
 print(n,[(k,round(x['error_px'],1)) for k,x in v['points'].items()])
print('focal',f)
