"""
Review renders of the crowd (app issue #156), all under one lighting set-up,
tinted from the app's palettes the way the manifest's `shading` describes:

- `<body>.jpg`: the body in every outfit cut it wears, near level of detail;
- `hair.jpg`, `hair-back.jpg`, `hair-men.jpg`: every hair style;
- `lineup.jpg`: all 16 bodies at their own heights;
- `lods.jpg`: the near and far levels of detail side by side;
- `booth.jpg`: the front rows as the DJ sees them from the Booth.

Called by crowd.py with `--renders <folder>`.
"""

import math
import os

import bpy
import numpy as np

import crowd_parts as cp

# The app's crowd palettes (Crowd.tsx).
CLOTHES = ['#2b2f3a', '#3a2440', '#1f3b3a', '#4a3324', '#262626', '#5b5f6e', '#7a2e3b', '#2e4a7a', '#6b5b2e', '#d8d4cc']
SKIN = ['#f1c7a5', '#e0ac85', '#c68863', '#9a6447', '#6e4630', '#4a2f22']
HAIR = ['#14110f', '#2a1c14', '#4a3020', '#7a5a35', '#b89a6a', '#3b3b3b']
GREY_HAIR = ['#b9b6b0', '#d8d5cf', '#8f8b85', '#efece6']
LIP = (0.86, 0.58, 0.56)


def linear(hex_colour):
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels) + (1.0,)


class Look:
    """One person's tints."""

    def __init__(self, rng, age):
        pick = lambda palette: linear(palette[int(rng.integers(len(palette)))])  # noqa: E731
        self.skin = pick(SKIN)
        self.hair = pick(GREY_HAIR if age == 'older' else HAIR)
        self.top, self.bottoms, self.shoes = pick(CLOTHES), pick(CLOTHES), pick(CLOTHES)


def _nodes(material):
    material.use_nodes = True
    tree = material.node_tree
    for node in list(tree.nodes):
        if node.type != 'OUTPUT_MATERIAL':
            tree.nodes.remove(node)
    bsdf = tree.nodes.new('ShaderNodeBsdfPrincipled')
    tree.links.new(bsdf.outputs[0], tree.nodes['Material Output'].inputs[0])
    tint = tree.nodes.new('ShaderNodeVertexColor')
    tint.layer_name = 'tint'
    split = tree.nodes.new('ShaderNodeSeparateColor')
    tree.links.new(tint.outputs['Color'], split.inputs[0])
    return tree, bsdf, tint, split


def _rgb(tree, colour):
    node = tree.nodes.new('ShaderNodeRGB')
    node.outputs[0].default_value = colour
    return node.outputs[0]


def _mix(tree, a, b, factor, blend='MIX'):
    node = tree.nodes.new('ShaderNodeMix')
    node.data_type = 'RGBA'
    node.blend_type = blend
    tree.links.new(factor, node.inputs['Factor']) if not isinstance(factor, float) else None
    if isinstance(factor, float):
        node.inputs['Factor'].default_value = factor
    tree.links.new(a, node.inputs['A'])
    tree.links.new(b, node.inputs['B'])
    return node.outputs['Result']


def _scale(tree, colour, value):
    """colour * value (a float socket)."""
    node = tree.nodes.new('ShaderNodeMix')
    node.data_type = 'RGBA'
    node.blend_type = 'MULTIPLY'
    node.inputs['Factor'].default_value = 1.0
    tree.links.new(colour, node.inputs['A'])
    combine = tree.nodes.new('ShaderNodeCombineColor')
    for i in range(3):
        tree.links.new(value, combine.inputs[i])
    tree.links.new(combine.outputs[0], node.inputs['B'])
    return node.outputs['Result']


def material(kind, look, face_image):
    m = bpy.data.materials.new(kind)
    tree, bsdf, tint, split = _nodes(m)
    if kind == 'outfit':
        colour = _scale(tree, _rgb(tree, look.top), split.outputs['Red'])
        colour = _mix(tree, colour, _scale(tree, _rgb(tree, look.bottoms), split.outputs['Green']), 1.0, 'ADD')
        colour = _mix(tree, colour, _scale(tree, _rgb(tree, look.shoes), split.outputs['Blue']), 1.0, 'ADD')
        roughness = 0.85
    elif kind == 'hair':
        colour = _rgb(tree, look.hair)
        roughness = 0.55
        m.use_backface_culling = False
    else:
        face = tree.nodes.new('ShaderNodeTexImage')
        face.image = face_image
        face.interpolation = 'Linear'
        face_split = tree.nodes.new('ShaderNodeSeparateColor')
        tree.links.new(face.outputs['Color'], face_split.inputs[0])
        colour = _mix(tree, _rgb(tree, look.skin), _rgb(tree, (1, 1, 1, 1)), split.outputs['Blue'])
        colour = _mix(tree, colour, _rgb(tree, look.hair), face_split.outputs['Green'])
        colour = _scale(tree, colour, face_split.outputs['Red'])
        lip = _mix(tree, colour, _rgb(tree, LIP + (1,)), 1.0, 'MULTIPLY')
        colour = _mix(tree, colour, lip, face_split.outputs['Blue'])
        roughness = 0.6
    colour = _scale(tree, colour, tint.outputs['Alpha'])
    tree.links.new(colour, bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = roughness
    if kind == 'body':
        bsdf.inputs['Subsurface Weight'].default_value = 0.08
        bsdf.inputs['Subsurface Radius'].default_value = (0.4, 0.15, 0.08)
        bsdf.inputs['Subsurface Scale'].default_value = 0.01
    return m


def figure(name, part, positions, mat, offset, turn, scale):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(positions.tolist(), [], part.triangles.tolist())
    mesh.shade_smooth()
    attribute = mesh.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT')
    attribute.data.foreach_set('color', (part.colour / 255.0).astype(np.float32).ravel())
    if part.uv is not None:
        uv = mesh.uv_layers.new(name='UVMap')
        loops = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get('vertex_index', loops)
        uv.data.foreach_set('uv', part.uv[loops].astype(np.float32).ravel())
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = offset
    obj.rotation_euler = (0, 0, math.radians(turn))
    obj.scale = (scale, scale, scale)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def person(prefix, parts, meshes, body, cut, style, look, face_image, offset, turn=0.0, scale=1.0, lod='near'):
    objects = []
    for key in (('body', 'body', lod), ('outfit', cut, lod), ('hair', style, lod)):
        positions, _ = meshes[key]
        objects.append(figure(f'{prefix}-{key[0]}', parts[key], positions, material(key[0], look, face_image), offset, turn, scale))
    return objects


def stage(samples, width, height):
    """The one lighting set-up: a warm key, a cool fill, a rim and a dark floor."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    try:
        scene.cycles.device = 'GPU'
        bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'METAL'
        bpy.context.preferences.addons['cycles'].preferences.get_devices()
        for device in bpy.context.preferences.addons['cycles'].preferences.devices:
            device.use = True
    except Exception:  # noqa: BLE001 - CPU rendering works everywhere
        scene.cycles.device = 'CPU'
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 86
    world = bpy.data.worlds.new('studio')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.02, 0.02, 0.025, 1)
    scene.world = world
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor_material = bpy.data.materials.new('floor')
    floor_material.use_nodes = True
    floor_material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.05, 0.05, 0.06, 1)
    floor_material.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.6
    floor.data.materials.append(floor_material)
    for name, location, power, size, colour in (
        ('key', (-3.0, -4.0, 4.0), 380, 3.0, (1.0, 0.94, 0.88)),
        ('fill', (4.0, -3.0, 2.0), 110, 4.0, (0.82, 0.88, 1.0)),
        ('rim', (1.0, 4.0, 3.5), 260, 2.5, (0.9, 0.85, 1.0)),
    ):
        data = bpy.data.lights.new(name, 'AREA')
        data.energy, data.size, data.color = power, size, colour
        light = bpy.data.objects.new(name, data)
        light.location = location
        direction = -np.array(location, dtype=np.float64) + np.array([0, 0, 1.0])
        light.rotation_euler = _aim(direction)
        scene.collection.objects.link(light)
    camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, camera


def _aim(direction):
    from mathutils import Vector

    return Vector(direction).to_track_quat('-Z', 'Y').to_euler()


def shoot(scene, camera, path, location, target, lens):
    camera.location = location
    camera.rotation_euler = _aim(np.array(target, dtype=np.float64) - np.array(location, dtype=np.float64))
    camera.data.lens = lens
    scene.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)


def render_all(folder, ref, parts, people, bodies, face_rgba, samples, seed):
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    meshes = dict(people)
    info = {b['id']: b for b in bodies}
    # CROWD_RENDERS=hair,booth (bodies, hair, lineup, lods, booth) renders only those sheets, while working on them.
    only = set(os.environ['CROWD_RENDERS'].split(',')) if os.environ.get('CROWD_RENDERS') else None

    def wanted(sheet):
        return only is None or sheet in only

    def face_image():
        image = bpy.data.images.new('face', cp.FACE_MAP, cp.FACE_MAP, alpha=True)
        image.colorspace_settings.name = 'Non-Color'
        image.alpha_mode = 'CHANNEL_PACKED'
        image.pixels.foreach_set((face_rgba[::-1].astype(np.float32) / 255).ravel())
        image.update()
        image.pack()
        return image

    # Every body in every outfit it wears.
    for body in bodies if wanted('bodies') else []:
        scene, camera = stage(samples, 1600, 900)
        image = face_image()
        count = len(body['outfits'])
        for i, cut in enumerate(body['outfits']):
            style = body['hair'][i % len(body['hair'])]
            x = (i - (count - 1) / 2) * 0.85
            person(f'{body["id"]}-{cut}', parts, meshes[body['id']], body, cut, style, Look(rng, body['age']), image, (x, 0, 0), turn=-12 + 8 * i)
        shoot(scene, camera, os.path.join(folder, f'{body["id"]}.jpg'), (0.3, -4.6, 1.25), (0, 0, 0.88), 42)

    # Every hair style, head and shoulders, front and back, on bodies that have them all.
    for name, pid, turn in (('hair', 'adult-04', 0), ('hair-back', 'adult-04', 180), ('hair-men', 'adult-07', 0)) if wanted('hair') else ():
        scene, camera = stage(samples, 1600, 640)
        image = face_image()
        body = info[pid]
        look = Look(rng, body['age'])
        styles = body['hair']
        for col, style in enumerate(styles):
            person(f'{name}-{style}', parts, meshes[pid], body, body['outfits'][0], style, look, image, ((col - (len(styles) - 1) / 2) * 0.42, 0, 0), turn=turn)
        shoot(scene, camera, os.path.join(folder, f'{name}.jpg'), (0, -3.4, 1.55), (0, 0, 1.42), 50)

    # The lineup at their own heights.
    if wanted('lineup'):
        scene, camera = stage(samples, 2000, 800)
        image = face_image()
        for i, body in enumerate(bodies):
            cut, style = body['outfits'][i % len(body['outfits'])], body['hair'][i % len(body['hair'])]
            person(f'line-{body["id"]}', parts, meshes[body['id']], body, cut, style, Look(rng, body['age']), image, ((i - 7.5) * 0.62, 0, 0), scale=body['scale'])
        shoot(scene, camera, os.path.join(folder, 'lineup.jpg'), (0, -12.5, 1.1), (0, 0, 0.9), 38)

    # Near and far levels of detail.
    if wanted('lods'):
        scene, camera = stage(samples, 1600, 900)
        image = face_image()
        for i, pid in enumerate(['adult-03', 'adult-10', 'older-02']):
            body = info[pid]
            look = Look(rng, body['age'])
            for j, lod in enumerate(cp.LODS):
                person(f'lod-{pid}-{lod}', parts, meshes[pid], body, body['outfits'][0], body['hair'][0], look, image, ((i * 2 + j - 2.5) * 0.7, 0, 0), lod=lod)
        shoot(scene, camera, os.path.join(folder, 'lods.jpg'), (0, -5.2, 1.2), (0, 0, 0.88), 40)

    # From the Booth: the DJ's eye about 1.4 m above a dance floor 0.9 m below the table.
    if wanted('booth'):
        scene, camera = stage(samples, 1600, 900)
        image = face_image()
        ids = [b['id'] for b in bodies]
        order = rng.permutation(len(ids))
        k = 0
        for row in range(3):
            for col in range(6):
                pid = ids[order[k % len(ids)]]
                k += 1
                body = info[pid]
                cut = body['outfits'][int(rng.integers(len(body['outfits'])))]
                style = body['hair'][int(rng.integers(len(body['hair'])))]
                x = (col - 2.5) * 0.72 + (0.2 if row % 2 else 0)
                y = 1.6 + row * 0.9
                person(f'booth-{k}', parts, meshes[pid], body, cut, style, Look(rng, body['age']), image, (x, y, 0), turn=float(rng.uniform(-20, 20)), scale=body['scale'])
        shoot(scene, camera, os.path.join(folder, 'booth.jpg'), (0, -0.3, 2.3), (0, 3.2, 1.2), 32)

    print('RENDERED', folder)
