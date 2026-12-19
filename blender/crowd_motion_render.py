"""
Turntable renders of every crowd clip (app issue #157), for review by eye.

Each clip gets one image: a body posed at eight moments across its loop,
each turned a further 45 degrees, so one row shows the motion from every
side. The body is skinned on the CPU from the baked texture itself (float16,
glTF space, as the app reads it), so the renders show what the app will draw.
Props in the hand and head bones show where a phone or lighter will sit.
"""

import math
import os

import bpy
import numpy as np

G = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # Blender to glTF
COLOURS = {'body': (0.78, 0.6, 0.5, 1), 'outfit': (0.2, 0.35, 0.65, 1), 'hair': (0.25, 0.18, 0.12, 1), 'phone': (0.05, 0.05, 0.06, 1), 'lighter': (0.85, 0.2, 0.1, 1), 'flame': (1.0, 0.8, 0.2, 1)}
POSES = 8
SPACING = 1.25


def from_texture(rows):
    """Baked rows (F, B * 3, 4) float16 in glTF space to Blender-space matrices (F, B, 3, 4)."""
    m = rows.astype(np.float64).reshape(rows.shape[0], -1, 3, 4)
    out = np.zeros_like(m)
    out[..., :3] = G.T @ m[..., :3] @ G
    out[..., 3] = m[..., 3] @ G
    return out


def skin(positions, joints, weights, m):
    """Linear blend skinning of rest positions by one frame's matrices (B, 3, 4)."""
    posed = np.zeros_like(positions)
    for k in range(joints.shape[1]):
        mk = m[joints[:, k]]
        posed += weights[:, k:k + 1] * (np.einsum('vij,vj->vi', mk[..., :3], positions) + mk[..., 3])
    return posed


def material(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = COLOURS[name]
    return mat


def mesh_object(name, positions, triangles, kind):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(positions.tolist(), [], triangles.tolist())
    mesh.shade_smooth() if hasattr(mesh, 'shade_smooth') else None
    mesh.materials.append(material(kind))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def box(name, size, kind):
    bpy.ops.mesh.primitive_cube_add(size=1)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.data.materials.append(material(kind))
    return obj


def stage(width):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'MATERIAL'
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = False
    scene.render.resolution_x, scene.render.resolution_y = 2000, 560
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 82
    world = bpy.data.worlds.new('world')
    world.color = (0.08, 0.08, 0.1)
    scene.world = world
    camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = width
    camera.location = (0.0, -12.0, 1.05)
    camera.rotation_euler = (math.radians(90), 0.0, 0.0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    floor = box('floor', (width + 2, 3.0, 0.02), 'outfit')
    floor.location = (0.0, 0.5, -0.011)
    floor.data.materials[0] = bpy.data.materials.new('floor')
    floor.data.materials[0].diffuse_color = (0.3, 0.3, 0.33, 1)


def render_clips(out_dir, rig, texture, catalogue, person, parts):
    """
    person: {(kind, name, lod): (positions, normals)} for one body (Blender
    space); parts: the matching Parts (triangles, joints, weights).
    """
    os.makedirs(out_dir, exist_ok=True)
    keys = [k for k in person if k[2] == 'near']
    for entry in catalogue.values():
        if 'timing' in entry:
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        stage(POSES * SPACING + 0.4)
        m = from_texture(texture[entry['row']:entry['row'] + entry['frames']])
        centre = rig.heads[0] * np.array([1, 1, 0])
        for k in range(POSES):
            frame = int(round(k * entry['frames'] / POSES)) % entry['frames']
            angle = math.radians(45 * k)
            turn = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
            offset = np.array([(k - (POSES - 1) / 2) * SPACING, 0.0, 0.0])
            place = lambda p: (p - centre) @ turn.T + offset  # noqa: E731
            for key in keys:
                part = parts[key]
                positions, _ = person[key]
                posed = skin(positions, part.joints.astype(int), part.weights.astype(np.float64), m[frame])
                mesh_object(f'{key[0]}-{key[1]}-{k}', place(posed), part.triangles, key[0])
            for bone, prop in entry.get('holds', {}).items():
                b = rig.index[bone]
                d = m[frame, b, :, :3]
                head = d @ rig.heads[b] + m[frame, b, :, 3]
                along = d @ (rig.dirs[b] / np.linalg.norm(rig.dirs[b]))
                size = (0.07, 0.012, 0.14) if prop == 'phone' else (0.022, 0.014, 0.06)
                obj = box(f'{prop}-{k}', size, prop)
                up = along / np.linalg.norm(along)
                side = np.cross(up, d @ np.array([0.0, -1.0, 0.0]))
                side /= max(np.linalg.norm(side), 1e-9)
                normal = np.cross(side, up)
                basis = turn @ np.stack([side, normal, up], axis=1)
                obj.matrix_world = _matrix(basis, place(head[None])[0] + turn @ up * size[2] * 0.45, size)
                if prop == 'lighter':
                    flame = box(f'flame-{k}', (0.03, 0.03, 0.06), 'flame')
                    flame.matrix_world = _matrix(basis, place(head[None])[0] + turn @ up * 0.1, (0.03, 0.03, 0.06))
        bpy.context.scene.render.filepath = os.path.join(out_dir, f'{entry["id"]}.jpg')
        bpy.ops.render.render(write_still=True)


def _matrix(basis, location, size):
    from mathutils import Matrix
    m = np.identity(4)
    m[:3, :3] = basis * np.array(size)[None, :]
    m[:3, 3] = location
    return Matrix(m.tolist())


STRIP_POSES = 16


def render_strips(out_dir, rig, texture, catalogue, person, parts, only=None):
    """
    A strip of every clip in `only` (all, if None) for judging motion by eye:
    the body seen from the front and a little above, as from the Booth, at
    16 moments evenly across the loop, in two rows of eight.
    """
    os.makedirs(out_dir, exist_ok=True)
    keys = [k for k in person if k[2] == 'near']
    for entry in catalogue.values():
        if 'timing' in entry or (only and entry['id'] not in only):
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        stage(8 * 0.9 + 0.4)
        scene = bpy.context.scene
        scene.render.resolution_x, scene.render.resolution_y = 1800, 1000
        scene.camera.data.ortho_scale = 8 * 0.9 + 0.4
        scene.camera.location = (0.0, -12.0, 1.0 + 1.0 + 0.6)
        scene.camera.rotation_euler = (math.radians(87), 0.0, 0.0)
        crop = os.environ.get('STRIP_CROP')  # 'x0,x1,y0,y1' fractions, for a close look (development only)
        if crop:
            x0, x1, y0, y1 = (float(v) for v in crop.split(','))
            scene.render.resolution_x, scene.render.resolution_y = 7200, 4000
            scene.render.use_border, scene.render.use_crop_to_border = True, True
            scene.render.border_min_x, scene.render.border_max_x, scene.render.border_min_y, scene.render.border_max_y = x0, x1, y0, y1
        m = from_texture(texture[entry['row']:entry['row'] + entry['frames']])
        centre = rig.heads[0] * np.array([1, 1, 0])
        for k in range(STRIP_POSES):
            frame = int(round(k * entry['frames'] / STRIP_POSES)) % entry['frames']
            angle = math.radians(-20)
            turn = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
            offset = np.array([((k % 8) - 3.5) * 0.9, 0.0, 2.15 * (1 - k // 8)])
            place = lambda p: (p - centre) @ turn.T + offset  # noqa: E731
            for key in keys:
                part = parts[key]
                positions, _ = person[key]
                posed = skin(positions, part.joints.astype(int), part.weights.astype(np.float64), m[frame])
                mesh_object(f'{key[0]}-{key[1]}-{k}', place(posed), part.triangles, key[0])
        bpy.context.scene.render.filepath = os.path.join(out_dir, f'{entry["id"]}.jpg')
        bpy.ops.render.render(write_still=True)
