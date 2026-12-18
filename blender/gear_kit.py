"""
Shared modelling kit for gear assets: coordinates, bevelled parts, UVs,
materials (procedural or from CC0 texture sets) and glTF export.

Coordinates follow the app's gear manifests (ADR-0011): metres, origin at the
centre of the model's base, +x right, +y up and +z towards the player. Blender
is Z-up with the player at -Y, so app (x, y, z) is Blender (x, -z, y). The glTF
exporter turns Blender's Z-up back into the app's Y-up.
"""

import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


def at(x, y, z):
    """App coordinates to Blender coordinates."""
    return Vector((x, -z, y))


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def mesh_object(name, bm):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return link(bpy.data.objects.new(name, mesh))


def box(name, size, centre, bevel=0.0, segments=3):
    """A box of app-space `size` (width, height, depth) centred at app `centre`."""
    w, h, d = size
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((w, d, h)), verts=bm.verts)
    obj = mesh_object(name, bm)
    obj.location = at(*centre)
    if bevel > 0:
        add_bevel(obj, bevel, segments)
    return obj


def cylinder(name, radius, height, centre, segments=64, bevel=0.0, bevel_segments=3, flutes=0, flute_depth=0.0):
    """
    An upright cylinder centred at app `centre`. `flutes` cuts that many
    grooves round the side (a knurled knob or jog edge).
    """
    bm = bmesh.new()
    # Four vertices per flute: two on the ridge, two in the groove, so ridges stay square when smoothed.
    count = max(segments, flutes * 4) if flutes else segments
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=count, radius1=radius, radius2=radius, depth=height)
    if flutes:
        for vert in bm.verts:
            angle = math.atan2(vert.co.y, vert.co.x)
            r = math.hypot(vert.co.x, vert.co.y)
            if r < radius * 0.5:
                continue
            step = round(angle / (2 * math.pi) * count)
            if step % 4 >= 2:
                scale = (radius - flute_depth) / r
                vert.co.x *= scale
                vert.co.y *= scale
    obj = mesh_object(name, bm)
    obj.location = at(*centre)
    if bevel > 0:
        add_bevel(obj, bevel, bevel_segments)
    return obj


def ring(name, inner, outer, height, centre, segments=96, bevel=0.0):
    """A flat ring (a collar round a jog or button), centred at app `centre`."""
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=False, segments=segments, radius=outer)
    outer_edges = list(bm.edges)
    bmesh.ops.create_circle(bm, cap_ends=False, segments=segments, radius=inner)
    inner_edges = [edge for edge in bm.edges if edge not in outer_edges]
    bmesh.ops.bridge_loops(bm, edges=outer_edges + inner_edges)
    face_geom = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    verts = [geom for geom in face_geom['geom'] if isinstance(geom, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=Vector((0, 0, height)), verts=verts)
    bmesh.ops.translate(bm, vec=Vector((0, 0, -height / 2)), verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = mesh_object(name, bm)
    obj.location = at(*centre)
    if bevel > 0:
        add_bevel(obj, bevel, 2)
    return obj


def lathe(name, profile, centre, segments=64, flutes=0, flute_depth=0.0, flute_band=(0.0, 1.0), smooth_caps=True):
    """
    A solid turned about the vertical axis, centred at app `centre`: `profile`
    is a list of (radius, height) from the base up, heights from 0 to the
    part's height, like the app's `LatheGeometry` knobs. A profile point with
    radius 0 closes that end. `flutes` cuts grooves into the points whose
    height lies in `flute_band` (fractions of the full height).
    """
    bm = bmesh.new()
    count = max(segments, flutes * 4) if flutes else segments
    top = max(y for _, y in profile)
    rings = []
    for r, y in profile:
        if r == 0:
            rings.append([bm.verts.new((0, 0, y - top / 2))])
            continue
        fluted = flutes and flute_band[0] <= y / top <= flute_band[1]
        ring_verts = []
        for i in range(count):
            angle = 2 * math.pi * i / count
            radius = r - flute_depth if fluted and i % 4 >= 2 else r
            ring_verts.append(bm.verts.new((radius * math.cos(angle), radius * math.sin(angle), y - top / 2)))
        rings.append(ring_verts)
    for lower, upper in zip(rings, rings[1:]):
        if len(lower) == 1 and len(upper) == 1:
            continue
        for i in range(count):
            j = (i + 1) % count
            if len(lower) == 1:
                bm.faces.new((lower[0], upper[i], upper[j]))
            elif len(upper) == 1:
                bm.faces.new((lower[i], lower[j], upper[0]))
            else:
                bm.faces.new((lower[i], lower[j], upper[j], upper[i]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = mesh_object(name, bm)
    obj.location = at(*centre)
    return obj


def sphere(name, radius, centre, segments=28):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=segments // 2, radius=radius)
    obj = mesh_object(name, bm)
    obj.location = at(*centre)
    return obj


def wedge(name, width, depth, front_height, back_height, centre_xz, bevel=0.0):
    """
    A wedge on the panel whose top slopes up away from the player, such as a
    tilted screen housing. `centre_xz` is its centre on the panel.
    """
    x, z = centre_xz
    hw, hd = width / 2, depth / 2
    bm = bmesh.new()
    # Front is +z in app space, which is -y in Blender.
    corners = [
        (-hw, -hd, 0), (hw, -hd, 0), (hw, hd, 0), (-hw, hd, 0),
        (-hw, -hd, front_height), (hw, -hd, front_height), (hw, hd, back_height), (-hw, hd, back_height),
    ]
    verts = [bm.verts.new(c) for c in corners]
    for face in [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]:
        bm.faces.new([verts[i] for i in face])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = mesh_object(name, bm)
    obj.location = at(x, 0, z)
    if bevel > 0:
        add_bevel(obj, bevel, 3)
    return obj


def add_bevel(obj, width, segments):
    mod = obj.modifiers.new('Bevel', 'BEVEL')
    mod.width = width
    mod.segments = segments
    mod.limit_method = 'ANGLE'
    mod.angle_limit = math.radians(40)
    mod.harden_normals = True
    mod.miter_outer = 'MITER_ARC'


def apply_modifiers(obj):
    bpy.context.view_layer.objects.active = obj
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def shade_smooth(obj, angle=35):
    for poly in obj.data.polygons:
        poly.use_smooth = True
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle), keep_sharp_edges=True)
    obj.select_set(False)


def join(name, objects):
    """Joins objects into one mesh (one draw call per material in three.js)."""
    for obj in objects:
        apply_modifiers(obj)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = name
    joined.data.name = name
    bpy.ops.object.select_all(action='DESELECT')
    return joined


def box_uv(obj, texels_per_metre):
    """
    Box-projects UVs in world space, so tiling textures keep one scale and the
    brushing runs left to right on the top faces.
    """
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name='UVMap')
    uv = mesh.uv_layers.active.data
    matrix = obj.matrix_world
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop_index in poly.loop_indices:
            co = matrix @ mesh.vertices[mesh.loops[loop_index].vertex_index].co
            if az >= ax and az >= ay:
                u, v = co.x, co.y
            elif ax >= ay:
                u, v = co.y, co.z
            else:
                u, v = co.x, co.z
            uv[loop_index].uv = (u * texels_per_metre, v * texels_per_metre)


def planar_uv(obj, centre, radius):
    """Top-down UVs that fit a disc of `radius` round app `centre` into 0..1."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name='UVMap')
    uv = mesh.uv_layers.active.data
    c = at(*centre)
    matrix = obj.matrix_world
    for loop in mesh.loops:
        co = matrix @ mesh.vertices[loop.vertex_index].co
        uv[loop.index].uv = (0.5 + (co.x - c.x) / (2 * radius), 0.5 + (co.y - c.y) / (2 * radius))


# ---- Procedural textures ----


def _image(name, pixels, non_color):
    height, width, _ = pixels.shape
    image = bpy.data.images.new(name, width, height, alpha=False)
    image.colorspace_settings.name = 'Non-Color' if non_color else 'sRGB'
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = pixels
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    return image


def _smooth_noise(rng, height, width, scale_y, scale_x):
    """Value noise stretched along x: the look of brushed metal."""
    coarse = rng.random((max(2, height // scale_y), max(2, width // scale_x)))
    ys = np.linspace(0, coarse.shape[0] - 1, height)
    xs = np.linspace(0, coarse.shape[1] - 1, width)
    y0 = np.floor(ys).astype(int).clip(0, coarse.shape[0] - 2)
    x0 = np.floor(xs).astype(int).clip(0, coarse.shape[1] - 2)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    a = coarse[y0][:, x0]
    b = coarse[y0][:, x0 + 1]
    c = coarse[y0 + 1][:, x0]
    d = coarse[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def brushed_maps(name, size=512, radial=False, seed=7, strength=0.35):
    """
    A brushed-metal normal map and roughness/metallic map, linear or radial
    (a jog platter). Tiles seamlessly when linear.
    """
    rng = np.random.default_rng(seed)
    if radial:
        yy, xx = np.mgrid[0:size, 0:size]
        r = np.hypot(xx - size / 2, yy - size / 2)
        rings = rng.random(int(size))
        idx = r.astype(int).clip(0, size - 1)
        frac = r - np.floor(r)
        height_field = rings[idx] * (1 - frac) + rings[(idx + 1).clip(0, size - 1)] * frac
        height_field += 0.15 * _smooth_noise(rng, size, size, 16, 16)
    else:
        height_field = 0.7 * _smooth_noise(rng, size, size, 1, 96) + 0.3 * _smooth_noise(rng, size, size, 1, 24)
        height_field += 0.08 * _smooth_noise(rng, size, size, 32, 32)
    dy, dx = np.gradient(height_field)
    nx, ny = -dx * strength * 20, -dy * strength * 20
    nz = np.ones_like(nx)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack([nx / length, ny / length, nz / length], axis=-1) * 0.5 + 0.5
    rough = 0.32 + 0.18 * height_field / max(height_field.max(), 1e-6)
    orm = np.stack([np.ones_like(rough), rough, np.ones_like(rough)], axis=-1)
    return _image(f'{name}_normal', normal.astype(np.float32), True), _image(f'{name}_orm', orm.astype(np.float32), True)


def grain_maps(name, size=256, seed=3, roughness=0.55, metallic=0.0, strength=0.15):
    """A fine, even grain: textured paint or moulded plastic."""
    rng = np.random.default_rng(seed)
    height_field = 0.6 * _smooth_noise(rng, size, size, 2, 2) + 0.4 * _smooth_noise(rng, size, size, 6, 6)
    dy, dx = np.gradient(height_field)
    nx, ny = -dx * strength * 20, -dy * strength * 20
    nz = np.ones_like(nx)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack([nx / length, ny / length, nz / length], axis=-1) * 0.5 + 0.5
    rough = roughness + 0.08 * (height_field - 0.5)
    orm = np.stack([np.ones_like(rough), rough, np.full_like(rough, metallic)], axis=-1)
    return _image(f'{name}_normal', normal.astype(np.float32), True), _image(f'{name}_orm', orm.astype(np.float32), True)


# ---- Materials ----


def hex_colour(value):
    value = value.lstrip('#')
    srgb = [int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return (*linear, 1.0)


def material(name, colour, roughness=0.5, metallic=0.0, normal=None, orm=None, base=None, coat=0.0, emission=None):
    """
    A Principled material the glTF exporter understands: base colour (factor
    and optional texture), metallic/roughness from one ORM image (G and B),
    and a tangent-space normal map.
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = hex_colour(colour) if isinstance(colour, str) else colour
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    if coat:
        bsdf.inputs['Coat Weight'].default_value = coat
        bsdf.inputs['Coat Roughness'].default_value = 0.08
    if emission:
        bsdf.inputs['Emission Color'].default_value = hex_colour(emission)
        bsdf.inputs['Emission Strength'].default_value = 1.0
    if base is not None:
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = base
        mix = nodes.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        mix.blend_type = 'MULTIPLY'
        mix.inputs['Factor'].default_value = 1.0
        mix.inputs[6].default_value = hex_colour(colour) if isinstance(colour, str) else colour
        links.new(tex.outputs['Color'], mix.inputs[7])
        links.new(mix.outputs[2], bsdf.inputs['Base Color'])
    if orm is not None:
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = orm
        split = nodes.new('ShaderNodeSeparateColor')
        links.new(tex.outputs['Color'], split.inputs['Color'])
        links.new(split.outputs['Green'], bsdf.inputs['Roughness'])
        links.new(split.outputs['Blue'], bsdf.inputs['Metallic'])
    if normal is not None:
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = normal
        normal_map = nodes.new('ShaderNodeNormalMap')
        links.new(tex.outputs['Color'], normal_map.inputs['Color'])
        links.new(normal_map.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def load_image(path, non_color):
    image = bpy.data.images.load(path, check_existing=True)
    image.colorspace_settings.name = 'Non-Color' if non_color else 'sRGB'
    image.pack()
    return image


def orm_from_files(name, roughness_path, metalness_path=None, metallic=0.0, size=1024):
    """Packs separate CC0 roughness and metalness maps into one ORM image."""
    rough = load_image(roughness_path, True)
    rough.scale(size, size)
    r = np.array(rough.pixels[:], dtype=np.float32).reshape(size, size, 4)[:, :, 0]
    if metalness_path and os.path.exists(metalness_path):
        metal = load_image(metalness_path, True)
        metal.scale(size, size)
        m = np.array(metal.pixels[:], dtype=np.float32).reshape(size, size, 4)[:, :, 0]
    else:
        m = np.full_like(r, metallic)
    orm = np.stack([np.ones_like(r), r, m], axis=-1)
    return _image(f'{name}_orm', orm, True)


def assign(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


# ---- Export ----


def centred_at(obj, centre):
    """
    Records where a control's node must be centred, in app coordinates: where
    the manifest's primitive is centred. `set_origin` moves it there once the
    mesh is final.
    """
    obj['centre'] = tuple(at(*centre))
    return obj


def set_origin(obj, point):
    """Moves an object's origin to a Blender-space point, leaving its mesh where it is."""
    offset = point - obj.matrix_world.translation
    obj.data.transform(Matrix.Translation(-offset))
    obj.location = obj.location + offset
    del obj['centre']


def pivot(obj):
    """
    Moves a mesh under an empty at its location and takes the empty's name,
    so its node's transform is only the pivot. The mesh node is `<name>-mesh`.
    """
    name = obj.name
    obj.name = f'{name}-mesh'
    empty = link(bpy.data.objects.new(name, None))
    empty.location = obj.location.copy()
    obj.parent = empty
    obj.location = (0, 0, 0)
    return empty


def triangles(objects):
    total = 0
    for obj in objects:
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        mesh.calc_loop_triangles()
        total += len(mesh.loop_triangles)
    return total


def export_glb(path, objects):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format='GLB',
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials='EXPORT',
        export_image_format='AUTO',
        export_cameras=False,
        export_lights=False,
        export_extras=True,
    )
