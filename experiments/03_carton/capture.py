"""Run in Blender background mode. Camera matrices map world to right/down/forward."""
import bpy
import json
import math
import sys
from pathlib import Path
from mathutils import Vector, Matrix

out=Path(sys.argv[-1]).resolve()
out.mkdir(parents=True,exist_ok=True)
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.cycles.samples=24
scene.cycles.use_denoising=False
scene.render.resolution_x,scene.render.resolution_y=192,144
scene.render.resolution_percentage=100
scene.render.film_transparent=True
scene.view_settings.view_transform='Standard'
scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.8,.85,1,1)
scene.world.node_tree.nodes['Background'].inputs[1].default_value=.65

def material(name,color):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(*color,1)
    mat.use_nodes=True
    shader=mat.node_tree.nodes['Principled BSDF']
    shader.inputs['Base Color'].default_value=(*color,1)
    shader.inputs['Roughness'].default_value=.82
    return mat

kraft=material('Kraft paper',(.47,.245,.097))
tape=material('Paper tape',(.72,.49,.24))
ink=material('Shipping ink',(.024,.058,.062))
label=material('Ivory shipping label',(.91,.87,.71))
blue=material('Teal route stripe',(.025,.25,.27))

def block(name,location,size,mat,bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=location)
    obj=bpy.context.object
    obj.name=name
    obj.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    obj.data.materials.append(mat)
    if bevel:
        mod=obj.modifiers.new('Folded edge','BEVEL')
        mod.width=bevel
        mod.segments=3
    return obj

block('Carton',(0,0,0),(1.2,.82,.72),kraft,.014)
block('Top tape',(0,0,.36),(1.19,.13,.004),tape)
block('Tape seam',(0,0,.363),(1.18,.009,.002),ink)
for side in [-1,1]:
    block('Folded tape',(side*.6,0,.22),(.004,.13,.26),tape)
    block('Printed stripe',(0,side*.41,-.22),(1.18,.004,.046),blue)
block('Label',(.17,-.413,.066),(.53,.004,.34),label)
for i,width in enumerate([1,2,1,3,2,2,1,1,3,1,2,1]):
    block('Barcode',(-.045+i*.036,-.417,.044),(width*.008,.003,.138),ink)
for side in [-1,1]:
    for x in [-.45,-.33]:
        block('This side up',(x,side*.415,.105),(.027,.004,.16),ink)
        for k in range(4):
            block('Arrow head',(x,side*.415,.177+k*.014),(.095-k*.022,.004,.015),ink)
block('Label header',(.17,-.417,.19),(.46,.003,.034),blue)
for loc,power,size in [((2,-3,4),170,4),((-2,1,3),100,3)]:
    bpy.ops.object.light_add(type='AREA',location=loc)
    obj=bpy.context.object
    obj.rotation_euler=(-obj.location).to_track_quat('-Z','Y').to_euler()
    obj.data.energy=power
    obj.data.shape='DISK'
    obj.data.size=size
bpy.ops.object.camera_add()
cam=bpy.context.object
scene.camera=cam
cam.data.lens=48
cam.data.sensor_width=36
cam.data.sensor_fit='HORIZONTAL'
frames=[]
for i in range(40):
    angle=math.radians(-135+i*9)
    height=.87+.23*math.sin(2*angle)
    cam.location=(2.65*math.cos(angle),2.65*math.sin(angle),height)
    cam.rotation_euler=(-cam.location).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
    world_to_cv=Matrix.Diagonal(Vector((1,-1,-1,1)))@cam.matrix_world.inverted()
    file=f'view_{i:02}.png'
    scene.render.filepath=str(out/file)
    bpy.ops.render.render(write_still=True)
    frames.append(dict(file=file,angle_deg=-135+i*9,split='test' if 5<=i<=9 else 'train',
                       world_to_camera=[list(v) for v in world_to_cv]))
(out/'cameras.json').write_text(json.dumps(dict(width=192,height=144,focal=256,
    principal=[95.5,71.5],unit='meters',frames=frames),indent=2)+'\n')
