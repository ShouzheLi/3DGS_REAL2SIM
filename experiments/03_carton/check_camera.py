"""blender -b -P check_camera.py -- path/to/data/cameras.json"""
import json
import sys
import math
from itertools import product
from pathlib import Path
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

path=Path(sys.argv[-1])
data=json.loads(path.read_text())
scene=bpy.context.scene
w,h=data['width'],data['height']
scene.render.resolution_x=w
scene.render.resolution_y=h
scene.render.resolution_percentage=100
bpy.ops.object.camera_add()
cam=bpy.context.object
cam.data.lens=48
cam.data.sensor_width=36
cam.data.sensor_fit='HORIZONTAL'
worst=0.
for f in data['frames']:
    theta=math.radians(f['angle_deg'])
    cam.location=(2.65*math.cos(theta),2.65*math.sin(theta),.87+.23*math.sin(2*theta))
    cam.rotation_euler=(-cam.location).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
    for corner in product([-.6,.6],[-.41,.41],[-.36,.36]):
        ndc=world_to_camera_view(scene,cam,Vector(corner))
        pixel=[ndc.x*w-.5,(1-ndc.y)*h-.5]
        view=[sum(a*b for a,b in zip(row,(*corner,1))) for row in f['world_to_camera'][:3]]
        proj=[data['focal']*v/view[2]+c for v,c in zip(view[:2],data['principal'])]
        worst=max(worst,math.dist(pixel,proj))
assert worst<.001,worst
print('camera reprojection',worst)
(path.parent.parent/'calibration.json').write_text(json.dumps(dict(cameras=len(data['frames']),
    corners_per_view=8,max_error_px=worst,oracle='Blender world_to_camera_view'),indent=2)+'\n')
