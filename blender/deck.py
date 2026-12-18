"""
Builds a digital Deck Model from its gear manifest (ADR-0011) and exports it
as an uncompressed GLB, ready for the compression pipeline.

    blender -b --factory-startup -P blender/deck.py -- \
        --manifest <gear manifest.json> --out out/raw/<id>.glb \
        [--route procedural|cc0] [--textures sources/textures] [--blend out/<id>.blend]

The design is original (ADR-0023): no real brand's shapes, logos or names.

Nodes the app uses (names survive three.js's node-name sanitising):
- `body`: everything that doesn't move: chassis, top panel, screen housing,
  jog surround, fader slot, button collars, feet and rear sockets.
- one node per control, named after the control's `mesh.node` (its id): an
  empty pivot where the manifest's primitive would be centred, holding the
  mesh, which has the primitive's size, so the app can swap one for the other.
  The mesh sits in its own child node because quantisation (in the
  compression pipeline) writes a dequantising transform onto mesh nodes.
- `<jog node>-top`: the platter top that turns with the Track, likewise.
"""

import argparse
import json
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(__file__))
import gear_kit as kit  # noqa: E402

BEZEL = 0.006
SCREEN_BASE = 0.012  # Must match DeckScreen.tsx's BASE in the app.
FEET = 0.005


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--route', choices=['procedural', 'cc0'], default='procedural')
    parser.add_argument('--textures', default='sources/textures')
    parser.add_argument('--blend')
    parser.add_argument('--stats')
    return parser.parse_args(argv)


class Materials:
    """Every material the deck uses, from one route."""

    def __init__(self, manifest, route, textures):
        body = manifest['body']
        self.route = route
        if route == 'procedural':
            panel_n, panel_orm = kit.brushed_maps('panel', 512, seed=11, strength=0.025)
            jog_n, jog_orm = kit.brushed_maps('platter', 512, radial=True, seed=5, strength=0.05)
            grain_n, grain_orm = kit.grain_maps('chassis', 256, seed=2, roughness=0.62, metallic=0.0, strength=0.012)
            rubber_n, rubber_orm = kit.grain_maps('rubber', 128, seed=9, roughness=0.78, strength=0.015)
            self.chassis = kit.material('chassis', body['color'], normal=grain_n, orm=grain_orm, coat=0.15)
            self.panel = kit.material('panel', body['panelColor'], normal=panel_n, orm=panel_orm)
            self.platter = kit.material('platter', '#3c3b44', normal=jog_n, orm=jog_orm)
            self.rubber = kit.material('rubber', '#3a3946', normal=rubber_n, orm=rubber_orm)
        else:
            t = lambda asset, kind: os.path.join(textures, asset, f'{asset}_1K-JPG_{kind}.jpg')  # noqa: E731
            metal = 'Metal009'
            plastic = 'Plastic006'
            rubber = 'Rubber004'
            panel_orm = kit.orm_from_files('panel', t(metal, 'Roughness'), t(metal, 'Metalness'))
            plastic_orm = kit.orm_from_files('chassis', t(plastic, 'Roughness'), metallic=0.0)
            rubber_orm = kit.orm_from_files('rubber', t(rubber, 'Roughness'), metallic=0.0)
            metal_base = kit.load_image(t(metal, 'Color'), False)
            plastic_base = kit.load_image(t(plastic, 'Color'), False)
            rubber_base = kit.load_image(t(rubber, 'Color'), False)
            metal_n = kit.load_image(t(metal, 'NormalGL'), True)
            plastic_n = kit.load_image(t(plastic, 'NormalGL'), True)
            rubber_n = kit.load_image(t(rubber, 'NormalGL'), True)
            # The scanned colour is tinted towards the manifest's colours.
            self.chassis = kit.material('chassis', body['color'], base=plastic_base, normal=plastic_n, orm=plastic_orm, coat=0.15)
            self.panel = kit.material('panel', body['panelColor'], base=metal_base, normal=metal_n, orm=panel_orm)
            self.platter = kit.material('platter', '#3c3b44', base=metal_base, normal=metal_n, orm=panel_orm)
            self.rubber = kit.material('rubber', '#3a3946', base=rubber_base, normal=rubber_n, orm=rubber_orm)
        self.chrome = kit.material('chrome', '#c9c9d2', roughness=0.18, metallic=1.0)
        self.satin = kit.material('satin', '#2a2932', roughness=0.35, metallic=0.85)
        self.gloss = kit.material('gloss-black', '#060608', roughness=0.08, metallic=0.0, coat=1.0)
        self.slot = kit.material('slot', '#040405', roughness=0.9)
        self.feet = kit.material('feet', '#0b0b0d', roughness=0.9)
        self.fader = kit.material('fader-cap', '#d8d6e2', roughness=0.4, metallic=0.1)
        self.tick = kit.material('tick', '#9a98a8', roughness=0.6)


def control_colour_material(control, mats):
    """Controls with a light-coloured cap in the manifest get the fader cap's material."""
    mesh = control['mesh']
    return mats.fader if mesh.get('color', '').lower() in ('#d8d6e2',) else mats.rubber


def build(manifest, mats):
    width, height, depth = manifest['body']['size']
    body_parts = {}  # material -> objects
    controls = []

    def body(obj, mat):
        body_parts.setdefault(mat.name, (mat, []))[1].append(obj)
        return obj

    # Chassis: a softly bevelled shell on rubber feet, with a chamfered front.
    chassis_h = height - FEET - 0.003
    shell = body(kit.box('shell', (width, chassis_h, depth), (0, FEET + chassis_h / 2, 0), bevel=0.006, segments=4), mats.chassis)
    del shell
    # Side cheeks: slightly proud rubberised grips.
    for side in (-1, 1):
        body(kit.box(f'cheek{side}', (0.004, chassis_h * 0.62, depth * 0.86), (side * (width / 2 + 0.0008), FEET + chassis_h * 0.5, 0.01), bevel=0.0016), mats.rubber)
    # The top panel, inset in a thin raised rim.
    body(kit.box('rim', (width - 0.006, 0.003, depth - 0.006), (0, height - 0.0015 - 0.0004, 0), bevel=0.0012), mats.satin)
    body(kit.box('panel', (width - 0.012, 0.003, depth - 0.012), (0, height - 0.0015, 0), bevel=0.0008), mats.panel)
    for sx in (-1, 1):
        for sz in (-1, 1):
            body(kit.cylinder(f'foot{sx}{sz}', 0.012, FEET, (sx * (width / 2 - 0.03), FEET / 2, sz * (depth / 2 - 0.035)), segments=32, bevel=0.0015), mats.feet)
    # Rear sockets: barely seen, but they make the back read as real gear.
    for i, x in enumerate((-0.09, -0.07, 0.06, 0.08)):
        socket = kit.cylinder(f'socket{i}', 0.0045, 0.006, (x, FEET + 0.022, -depth / 2 - 0.002), segments=24)
        socket.rotation_euler = (math.radians(90), 0, 0)
        body(socket, mats.chrome)
    body(kit.box('rear-port', (0.03, 0.012, 0.004), (0, FEET + 0.024, -depth / 2 - 0.001), bevel=0.001), mats.slot)

    for indicator in manifest['indicators']:
        if indicator['type'] != 'screen':
            continue
        sw, sd = indicator['size']
        tilt = math.radians(indicator.get('tiltDegrees', 0))
        rise = math.sin(tilt) * sd / 2
        hw, hd = sw + 0.012, sd + 0.01
        # Matches the app's screen plane: bottom edge at BASE, far edge at BASE + 2 * rise.
        slope = (2 * rise) / (math.cos(tilt) * sd)
        front = SCREEN_BASE - slope * (hd - math.cos(tilt) * sd) / 2
        back = SCREEN_BASE + 2 * rise + slope * (hd - math.cos(tilt) * sd) / 2
        x, z = indicator['at']
        housing = body(kit.wedge('screen-housing', hw, hd, front, back, (x, z), bevel=0.002), mats.gloss)
        housing.location.z += height
        # A satin frame round the housing, as the bezel's edge.
        frame = body(kit.wedge('screen-frame', hw + 0.006, hd + 0.006, front - 0.0015, back - 0.0015, (x, z), bevel=0.0025), mats.satin)
        frame.location.z += height

    for control in manifest['controls']:
        mesh = control['mesh']
        node = mesh.get('node')
        cx, cz = control['at']
        kind = control['type']
        if kind == 'jog':
            r = control['radius']
            h = mesh['height']
            top_r = r * control['edgeFrom']
            body(kit.ring('jog-collar', r + 0.0012, r + 0.009, 0.0026, (cx, height + 0.0013, cz), bevel=0.0008), mats.chrome)
            body(kit.cylinder('jog-well', r + 0.0012, 0.0008, (cx, height + 0.0004, cz), segments=96), mats.slot)
            if node:
                edge = kit.cylinder(node, r, h, (cx, height + h / 2, cz), segments=192, bevel=0.0012, flutes=96, flute_depth=0.0009)
                kit.assign(edge, mats.satin)
                controls.append(edge)
                top = kit.cylinder(f'{node}-top', top_r, 0.002, (cx, height + h + 0.001, cz), segments=128, bevel=0.0006)
                kit.assign(top, mats.platter)
                controls.append(top)
            continue
        if kind == 'fader':
            travel = control['travel']
            size = mesh['size']
            horizontal = control['direction'] in ('left', 'right')
            length = travel + (size[0] if horizontal else size[2])
            slot_size = (length, 0.0012, 0.0035) if horizontal else (0.0035, 0.0012, length)
            body(kit.box('fader-slot', slot_size, (cx, height + 0.0002, cz), bevel=0.0003), mats.slot)
            plate = (length + 0.012, 0.0008, 0.016) if horizontal else (0.016, 0.0008, length + 0.012)
            body(kit.box('fader-plate', plate, (cx, height + 0.0004, cz), bevel=0.0003), mats.satin)
            for i in range(11):
                t = i / 10 - 0.5
                along = t * travel
                long_tick = i in (0, 5, 10)
                tick_len = 0.006 if long_tick else 0.0035
                for side in (-1, 1):
                    off = side * (0.006 + tick_len / 2)
                    pos = (cx + along, height + 0.0009, cz + off) if horizontal else (cx + off, height + 0.0009, cz + along)
                    tick = (0.0008, 0.0003, tick_len) if horizontal else (tick_len, 0.0003, 0.0008)
                    body(kit.box(f'tick{i}{side}', tick, pos), mats.tick)
            if node:
                w, h, d = size
                cap = kit.box(node, (w, h * 0.55, d), (cx, height + h / 2 + 0.004 - h * 0.225, cz), bevel=0.0012)
                ridge_parts = [cap]
                for i in range(3):
                    off = (i - 1) * d * 0.28
                    ridge = kit.box(f'{node}-ridge{i}', (w * 0.94, h * 0.45, d * 0.16), (cx, height + h / 2 + 0.004 + h * 0.275, cz + off), bevel=0.0007)
                    ridge_parts.append(ridge)
                stem = kit.box(f'{node}-stem', (0.003, 0.004, 0.003), (cx, height + 0.002, cz))
                ridge_parts.append(stem)
                cap = kit.join(node, ridge_parts)
                kit.assign(cap, control_colour_material(control, mats))
                controls.append(cap)
            continue
        if mesh['primitive'] == 'cylinder':
            r, h = mesh['radius'], mesh['height']
            if kind == 'knob':
                body(kit.ring(f'{control["id"]}-skirt', r * 0.6, r + 0.003, 0.0012, (cx, height + 0.0006, cz), segments=64), mats.satin)
                if node:
                    knob = kit.cylinder(node, r, h, (cx, height + h / 2, cz), segments=96, bevel=0.0015, flutes=24, flute_depth=0.0007)
                    kit.assign(knob, mats.rubber)
                    controls.append(knob)
            else:
                body(kit.ring(f'{control["id"]}-collar', r + 0.0006, r + 0.0032, 0.0022, (cx, height + 0.0011, cz), bevel=0.0006), mats.chrome)
                if node:
                    button = kit.cylinder(node, r, h, (cx, height + h / 2, cz), segments=64, bevel=0.0018)
                    kit.assign(button, mats.rubber)
                    controls.append(button)
            continue
        # A box button: a soft rubber pad in a recessed well.
        w, h, d = mesh['size']
        body(kit.box(f'{control["id"]}-well', (w + 0.003, 0.0006, d + 0.003), (cx, height + 0.0003, cz), bevel=0.0006), mats.slot)
        if node:
            pad = kit.box(node, (w, h, d), (cx, height + h / 2, cz), bevel=0.0018, segments=3)
            kit.assign(pad, control_colour_material(control, mats))
            controls.append(pad)

    # One body object per material, then joined into one mesh.
    merged = []
    for name, (mat, objects) in body_parts.items():
        for obj in objects:
            kit.assign(obj, mat)
        merged.extend(objects)
    body_obj = kit.join('body', merged)
    return body_obj, controls


def finish(objects, mats):
    for obj in objects:
        kit.apply_modifiers(obj)
        kit.shade_smooth(obj)
    # Tiling textures repeat every 10 cm; the platter's radial brushing fits its disc.
    for obj in objects:
        if obj.name.endswith('-top'):
            centre = obj.matrix_world.translation
            kit.planar_uv(obj, (centre.x, 0, -centre.y), max(obj.dimensions.x, obj.dimensions.y) / 2)
        else:
            kit.box_uv(obj, 10.0)


def main():
    options = args()
    with open(options.manifest) as handle:
        manifest = json.load(handle)
    if manifest['kind'] != 'deck' or manifest['style'] != 'digital':
        raise SystemExit(f'{manifest["id"]} is not a digital Deck Model')
    for control in manifest['controls']:
        control['mesh'].setdefault('node', control['id'])
    kit.reset_scene()
    mats = Materials(manifest, options.route, options.textures)
    body_obj, controls = build(manifest, mats)
    objects = [body_obj, *controls]
    finish(objects, mats)
    pivots = [kit.pivot(obj) for obj in controls]
    kit.export_glb(options.out, [body_obj, *pivots, *controls])
    if options.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(options.blend))
    stats = {
        'id': manifest['id'],
        'route': options.route,
        'triangles': kit.triangles(objects),
        'nodes': sorted(['body', *(pivot.name for pivot in pivots)]),
        'textures': sorted({image.name: [image.size[0], image.size[1]] for image in bpy.data.images}.items()),
    }
    if options.stats:
        with open(options.stats, 'w') as handle:
            json.dump(stats, handle, indent=2)
    print('DECK_STATS', json.dumps({k: stats[k] for k in ('id', 'route', 'triangles')}))


main()
