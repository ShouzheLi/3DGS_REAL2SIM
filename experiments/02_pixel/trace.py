"""Recompute two M0 pixels from the Gaussian PLY with independent batched projection."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '01_shape'))
import render as m0

def project(rows, eye):
    forward = m0.TARGET-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0,0,1])
    right /= np.linalg.norm(right)
    basis = np.stack((right,np.cross(forward,right),forward))
    xyz = (rows[:,:3]-eye) @ basis.T
    valid = np.flatnonzero(xyz[:,2] > .05)
    xyz = xyz[valid]
    xy = xyz[:,:2] / xyz[:,2,None]
    center = xy*m0.FOCAL + [(m0.WIDTH-1)/2,(m0.HEIGHT-1)/2]
    r = rows[valid]
    axes = Rotation.from_quat(r[:,[11,12,13,10]]).as_matrix()*np.exp(r[:,None,7:10].astype(float))
    jac = np.zeros((len(r),2,3))
    jac[:,0,0] = jac[:,1,1] = 1
    bounds = .65*np.array([m0.WIDTH,m0.HEIGHT])/m0.FOCAL
    jac[:,:,2] = -np.clip(xy,-bounds,bounds)
    screen = ((jac @ basis) @ axes) * (m0.FOCAL/xyz[:,2,None,None])
    cov = screen @ screen.transpose(0,2,1) + .3*np.eye(2)
    return valid,center,cov,xyz[:,2]

def ellipse(draw, center, cov, origin, zoom, rgb):
    angles = np.linspace(0,2*np.pi,81)
    circle = np.stack((np.cos(angles),np.sin(angles)))
    points = (center[:,None] + np.linalg.cholesky(cov)@circle - origin[:,None])*zoom
    draw.line(list(map(tuple,points.T)),fill=rgb,width=2)

def main(path, reference, output):
    rows = m0.read_room(path)
    original = np.asarray(Image.open(reference))
    ids,centers,cov,depth = project(rows,m0.EYE)
    result = {}
    canvas = Image.new('RGB',(960,305),'#111b29')
    draw = ImageDraw.Draw(canvas)
    with (output/'contributions.csv').open('w') as stream:
        writer=csv.writer(stream, lineterminator="\n")
        writer.writerow(['sample','id','depth_m','R','G','B','alpha','T_before','weight'])
        for idx,(name,xy) in enumerate([('whiteboard',[222,180]),('table_edge',[329,433])]):
            delta = xy-centers
            dist = np.einsum('ni,nij,nj->n',delta,np.linalg.inv(cov),delta)
            keep=np.flatnonzero(dist<=9)
            ordered=keep[np.argsort(depth[keep],kind='stable')]
            trans=1.
            rgb=np.zeros(3)
            weights=[]
            for j in ordered:
                if trans<1e-4: break
                row=rows[ids[j]]
                alpha=min(.99,np.exp(-dist[j]/2)/(1+np.exp(-float(row[6]))))
                color=np.maximum(0,.5+.2820947918*row[3:6].astype(float))
                weight=alpha*trans
                writer.writerow([name,ids[j],depth[j],*color,alpha,trans,weight])
                weights.append((weight,j))
                rgb+=weight*color
                trans*=1-alpha
            actual=original[xy[1],xy[0]].astype(int)
            calc=np.clip(np.rint(rgb*255),0,255).astype(int)
            assert np.max(abs(actual-calc))<=1
            top=sorted(weights,reverse=True)[:3]
            tracked=int(ids[top[0][1]])
            eye2=m0.EYE+np.array([.38,.22,.05])
            _,c2,v2,_=project(rows[[tracked]],eye2)
            result[name]=dict(pixel=xy,reference=actual.tolist(),computed=calc.tolist(),
                count=len(weights),tracked_id=tracked,first_center=centers[top[0][1]].tolist(),
                second_eye=eye2.tolist(),second_center=c2[0].tolist())
            for panel,(title,items,pivot) in enumerate([
                ('top 3 / view A',[(centers[j],cov[j]) for _,j in top],np.array(xy)),
                ('same ID / view B',[(c2[0],v2[0])],c2[0])]):
                tile=Image.new('RGB',(235,220),'#1c2a3c')
                td=ImageDraw.Draw(tile)
                extent=max(3,max(np.linalg.norm(c-pivot)+2*np.sqrt(np.linalg.eigvalsh(v)[-1]) for c,v in items))
                zoom=96/extent
                origin=pivot-np.array([118,110])/zoom
                for (center,v),color in zip(items,['#ffce65','#60c8d9','#d68de2']):
                    ellipse(td,center,v,origin,zoom,color)
                td.line((112,110,124,110),fill='white')
                td.line((118,104,118,116),fill='white')
                px=idx*480+panel*238
                canvas.paste(tile,(px,48))
                draw.text((px+6,25),title,fill='white')
                draw.text((px+6,274),f'{1/zoom:.3f} source px / diagram px',fill='white')
            draw.text((idx*480+6,4),f'{name} {xy}   ID {tracked}',fill='#ffce65')
    (output/'pixels.json').write_text(json.dumps(result,indent=2)+'\n')
    canvas.save(output/'ellipses.png')
    print(result)

if __name__=='__main__':
    dst=Path(sys.argv[3])
    dst.mkdir(parents=True,exist_ok=True)
    main(Path(sys.argv[1]),Path(sys.argv[2]),dst)
