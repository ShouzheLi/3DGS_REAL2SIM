"""Fixed-camera shape ablation for the meeting-room DC-only Gaussian PLY."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 960, 600
EYE = np.array([-1.9, 1.1, 0.42])
TARGET = np.array([0.7, -2.1, -0.28])
FOCAL = WIDTH * 0.59
FIELDS = ("x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 "
          "rot_0 rot_1 rot_2 rot_3").split()


def read_room(path):
    with path.open('rb') as stream:
        lines = []
        for _ in range(128):
            line = stream.readline(1024).decode('ascii').strip()
            if line == 'end_header':
                break
            lines.append(line)
        else:
            raise ValueError('Missing PLY header terminator')
        header = [s for s in lines if not s.startswith('comment ')]
        count = int(header[2].split()[-1])
        expected = ['ply', 'format binary_little_endian 1.0', f'element vertex {count}']
        if header != expected + [f'property float {field}' for field in FIELDS]:
            raise ValueError('Expected the meeting-room DC-only 14-float Gaussian layout')
        return np.fromfile(stream, '<f4').reshape(count, len(FIELDS))


def camera_basis():
    forward = TARGET - EYE
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(forward, right), forward])


@njit
def render(rows, centers, basis, order, spherical):
    # Near-to-far alpha compositing onto a black background.
    rgb = np.zeros((HEIGHT, WIDTH, 3))
    transmittance = np.ones((HEIGHT, WIDTH))
    for i in order:
        x, y, z = centers[i]
        if z <= 0.05:
            continue
        row = rows[i]
        scale = np.exp(row[7:10].astype(np.float64))
        if spherical:
            scale[:] = np.exp(np.mean(row[7:10].astype(np.float64)))
        q = row[10:14].astype(np.float64)
        w, a, b, c = q / np.linalg.norm(q)
        rotation = np.array([
            [1-2*(b*b+c*c), 2*(a*b-w*c), 2*(a*c+w*b)],
            [2*(a*b+w*c), 1-2*(a*a+c*c), 2*(b*c-w*a)],
            [2*(a*c-w*b), 2*(b*c+w*a), 1-2*(a*a+b*b)]])
        # Each column is one oriented axis projected through the pinhole Jacobian.
        axes = (basis @ rotation) * scale
        sx = min(max(x/z, -0.65*WIDTH/FOCAL), 0.65*WIDTH/FOCAL)
        sy = min(max(y/z, -0.65*HEIGHT/FOCAL), 0.65*HEIGHT/FOCAL)
        du = FOCAL/z * (axes[0] - sx * axes[2])
        dv = FOCAL/z * (axes[1] - sy * axes[2])
        uu, uv, vv = du@du + 0.3, du@dv, dv@dv + 0.3
        determinant = uu*vv - uv*uv
        u, v = FOCAL*x/z + (WIDTH-1)/2, FOCAL*y/z + (HEIGHT-1)/2
        rx, ry = 3*math.sqrt(uu), 3*math.sqrt(vv)
        opacity = 1/(1+math.exp(-row[6]))
        color = np.maximum(0., 0.5 + 0.2820947918 * row[3:6])
        for py in range(max(0, math.ceil(v-ry)), min(HEIGHT, math.floor(v+ry)+1)):
            for px in range(max(0, math.ceil(u-rx)), min(WIDTH, math.floor(u+rx)+1)):
                dx, dy = px-u, py-v
                d2 = (vv*dx*dx - 2*uv*dx*dy + uu*dy*dy)/determinant
                if d2 > 9 or transmittance[py, px] < 1e-4:
                    continue
                alpha = min(0.99, opacity*math.exp(-0.5*d2))
                weight = alpha*transmittance[py, px]
                for ch in range(3):
                    rgb[py, px, ch] += weight*color[ch]
                transmittance[py, px] *= 1-alpha
    return np.rint(np.minimum(rgb, 1.)*255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ply', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_room(args.ply)
    basis = camera_basis()
    centers = (rows[:, :3] - EYE) @ basis.T
    order = np.argsort(centers[:, 2], kind='stable')
    original, spheres = [render(rows, centers, basis, order, mode) for mode in (False, True)]
    delta = np.abs(original.astype(int) - spheres.astype(int))
    images = [original, spheres, np.minimum(255, delta*4).astype(np.uint8)]
    labels = ['Original axes', 'Equal-volume spheres', 'Absolute RGB difference x4']
    sheet = Image.new('RGB', (3*480, 330), 'white')
    for idx, (array, label, name) in enumerate(zip(images, labels, ['original','spheres','difference_x4'])):
        frame = Image.fromarray(array)
        frame.save(args.output / (name+'.png'))
        sheet.paste(frame.resize((480, 300), Image.Resampling.LANCZOS), (idx*480, 30))
        ImageDraw.Draw(sheet).text((idx*480+10, 8), label, fill='black')
    sheet.save(args.output / 'comparison.jpg', quality=94)
    # Same native-resolution region in all panels: near tabletop edge and chairs.
    region = (155, 348, 445, 516)
    crop_sheet = Image.new('RGB', (3*290, 168))
    for idx, array in enumerate(images):
        crop_sheet.paste(Image.fromarray(array).crop(region), (idx*290, 0))
    crop_sheet.save(args.output / 'table_edge.png')
    metrics = dict(gaussians=len(rows), source_sha256=hashlib.sha256(args.ply.read_bytes()).hexdigest(),
                   width=WIDTH, height=HEIGHT, eye=EYE.tolist(), target=TARGET.tolist(), focal_px=FOCAL,
                   mean_absolute_rgb_difference=float(delta.mean()),
                   pixels_mean_channel_difference_over_10=int((delta.mean(axis=2)>10).sum()))
    (args.output/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(metrics)


if __name__ == '__main__':
    main()
