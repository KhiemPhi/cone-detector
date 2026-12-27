"""Scanned instrument meshes -> MuJoCo assets.

    MUJOCO_GL=egl python scripts/mesh_to_mujoco.py <mesh file or folder> <out folder> [unit in metres=0.001] [pictures=8]

Per mesh <out>/<name>/: visual.obj (reduced), hull_*.obj (convex pieces for contact), <name>.xml (steel, free body), and test
pictures at random poses with the box of the instrument, read from the renderer's own segmentation. A scan is one rigid piece:
hinged instruments stay at the opening they were scanned at.
"""
import os
import sys

import coacd
import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw

STEEL = 7900.


def convert(file, out, unit):
    name = os.path.splitext(os.path.basename(file))[0].replace(' ', '_')
    folder = os.path.join(out, name)
    os.makedirs(folder, exist_ok=True)
    mesh = trimesh.load(file, force='mesh')
    mesh.apply_scale(unit)
    mesh.apply_translation(-mesh.bounds.mean(0))
    if len(mesh.faces) > 40000:
        mesh = mesh.simplify_quadric_decimation(face_count=40000)
    mesh.export(os.path.join(folder, 'visual.obj'))
    coarse = mesh.simplify_quadric_decimation(face_count=8000) if len(mesh.faces) > 8000 else mesh
    coacd.set_log_level('error')
    pieces = coacd.run_coacd(coacd.Mesh(coarse.vertices, coarse.faces), threshold=.05, max_convex_hull=24)
    for i, (v, f) in enumerate(pieces):
        trimesh.Trimesh(v, f).export(os.path.join(folder, f'hull_{i}.obj'))
    volume = abs(mesh.volume) if mesh.is_watertight else sum(trimesh.Trimesh(v, f).convex_hull.volume for v, f in pieces)
    assets = ''.join(f'<mesh name="h{i}" file="hull_{i}.obj"/>' for i in range(len(pieces)))
    geoms = ''.join(f'<geom type="mesh" mesh="h{i}" group="3" mass="{STEEL * volume / len(pieces):.6f}"/>' for i in range(len(pieces)))
    xml = f'''<mujoco model="{name}">
  <compiler meshdir="."/>
  <visual><global offwidth="1280" offheight="960"/><headlight ambient=".35 .35 .35" diffuse=".4 .4 .4"/></visual>
  <asset>
    <mesh name="visual" file="visual.obj" inertia="shell"/>{assets}
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".8 .8 .8" rgb2=".3 .3 .3" width="256" height="1536"/>
    <material name="steel" rgba=".72 .73 .75 1" specular="1" shininess=".8" reflectance=".2"/>
    <material name="table" rgba=".80 .68 .50 1"/>
  </asset>
  <worldbody>
    <light pos=".3 .2 1.2" dir="-.2 -.1 -1" castshadow="true"/>
    <geom name="table" type="plane" size="1 1 .05" material="table"/>
    <body name="{name}" pos="0 0 .15"><freejoint/>
      <geom name="skin" type="mesh" mesh="visual" material="steel" contype="0" conaffinity="0" group="1" mass="0"/>{geoms}
    </body>
  </worldbody>
</mujoco>'''
    path = os.path.join(folder, name + '.xml')
    with open(path, 'w') as f:
        f.write(xml)
    return path, len(pieces), STEEL * volume


def pictures(path, n, seed=0):
    model = mujoco.MjModel.from_xml_path(path)
    data, gen, out = mujoco.MjData(model), np.random.default_rng(seed), []
    skin = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'skin')
    reach = float(np.linalg.norm(model.geom_aabb[skin][3:]))
    with mujoco.Renderer(model, 480, 640) as r:
        for _ in range(n):
            q = gen.normal(size=4)
            data.qpos[:] = [0, 0, 1.2 * reach, *(q / np.linalg.norm(q))]
            mujoco.mj_forward(model, data)
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance = data.qpos[:3], reach * gen.uniform(2.6, 4)
            cam.azimuth, cam.elevation = gen.uniform(0, 360), gen.uniform(-85, -35)
            r.update_scene(data, cam)
            image = r.render().copy()
            r.enable_segmentation_rendering()
            r.update_scene(data, cam)
            seg = r.render()
            r.disable_segmentation_rendering()
            ys, xs = np.where((seg[..., 0] == skin) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
            out.append((image, (xs.min(), ys.min(), xs.max(), ys.max()) if len(ys) else None))
    # and does it come to rest on the table?
    mujoco.mj_resetData(model, data)
    for _ in range(1500):
        mujoco.mj_step(model, data)
    return out, float(np.abs(data.qvel).max()), float(data.qpos[2])


if __name__ == '__main__':
    source, out = sys.argv[1:3]
    unit, n = float(sys.argv[3]) if len(sys.argv) > 3 else .001, int(sys.argv[4]) if len(sys.argv) > 4 else 8
    files = [source] if os.path.isfile(source) else sorted(os.path.join(d, f) for d, _, fs in os.walk(source) for f in fs if f.lower().endswith(('.stl', '.obj', '.ply')))
    for file in files:
        path, pieces, mass = convert(file, out, unit)
        shots, speed, height = pictures(path, n)
        tiles = []
        for image, box in shots:
            im = Image.fromarray(image)
            if box:
                ImageDraw.Draw(im).rectangle([int(v) for v in box], outline=(0, 220, 0), width=2)
            tiles.append(np.asarray(im.resize((320, 240))))
        w = 4
        Image.fromarray(np.vstack([np.hstack(tiles[i:i + w]) for i in range(0, len(tiles) - w + 1, w)])).save(os.path.join(os.path.dirname(path), 'poses.jpg'))
        print(f'{path}: {pieces} contact pieces, {1000 * mass:.0f} g, speed after 3 s {speed:.3f}, height {1000 * height:.0f} mm', flush=True)
