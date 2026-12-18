"""
Builds a digital Deck Model from its gear manifest (ADR-0011) and exports it
as an uncompressed GLB, ready for the compression pipeline.

    blender -b --factory-startup -P blender/deck.py -- \
        --manifest <gear manifest.json> --out out/raw/<id>.glb \
        [--route procedural|cc0] [--textures sources/textures] [--blend out/<id>.blend]

The design is original (ADR-0023): no real brand's shapes, logos or names.

Nodes the app uses (names survive three.js's node-name sanitising):
- `body`: everything that doesn't move: chassis, top panel, screen housing,
  the manifest's decorative parts (rings, trims, plates, wells), the jog's
  well and glow ring, fader slot and ticks, button collars and wells, feet
  and rear sockets.
- one node per control, named after the control's `mesh.node` (its id): an
  empty pivot where the manifest's primitive would be centred, holding the
  mesh, which has the primitive's size, colour and finish, so the app can
  swap one for the other. A turned knob keeps the app's knob profile.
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


# The app's finishes (FINISH_SURFACES in booth3d/parts.ts): roughness, metallic.
FINISHES = {
    'matte': (0.72, 0.05),
    'gloss': (0.22, 0.05),
    'metal': (0.38, 0.85),
    'chrome': (0.12, 1.0),
    'rubber': (0.92, 0.0),
}
# The app's turned-knob profile (KNOB_PROFILE in booth3d/parts.ts): radius and height fractions.
KNOB_PROFILE = [(0, 0), (1.16, 0), (1.18, 0.08), (1.12, 0.16), (0.98, 0.2), (0.96, 0.24), (0.96, 0.84), (0.92, 0.95), (0.84, 1), (0, 1)]


class Materials:
    """
    Every material the Deck uses, from one route. A part's material is its
    manifest colour with its finish; matte, rubber and metal finishes carry a
    tiling surface map, shared by every material with that finish.
    """

    def __init__(self, route, textures):
        self.route = route
        self.cache = {}
        if route == 'procedural':
            self.maps = {
                'metal': kit.brushed_maps('brushed', 256, seed=11, strength=0.025),
                'matte': kit.grain_maps('grain', 256, seed=2, roughness=FINISHES['matte'][0], metallic=FINISHES['matte'][1], strength=0.012),
                'rubber': kit.grain_maps('rubber', 128, seed=9, roughness=FINISHES['rubber'][0] - 0.1, strength=0.015),
            }
            self.platter_maps = kit.brushed_maps('platter', 256, radial=True, seed=5, strength=0.05)
            self.bases = {}
        else:
            t = lambda asset, kind: os.path.join(textures, asset, f'{asset}_1K-JPG_{kind}.jpg')  # noqa: E731
            sets = {'metal': ('Metal009', True), 'matte': ('Plastic006', False), 'rubber': ('Rubber004', False)}
            self.maps, self.bases = {}, {}
            for finish, (asset, metal) in sets.items():
                orm = kit.orm_from_files(finish, t(asset, 'Roughness'), t(asset, 'Metalness') if metal else None, metallic=0.0)
                self.maps[finish] = (kit.load_image(t(asset, 'NormalGL'), True), orm)
                self.bases[finish] = kit.load_image(t(asset, 'Color'), False)
            self.platter_maps = self.maps['metal']
        self.slot = kit.material('slot', '#040405', roughness=0.9)
        self.feet = kit.material('feet', '#0b0b0d', roughness=0.9)
        self.tick = kit.material('tick', '#9a98a8', roughness=0.6)
        self.gloss = kit.material('screen-housing', '#060608', roughness=0.08, metallic=0.0, coat=1.0)

    def of(self, colour, finish='matte', glow=False):
        key = (colour.lower(), finish, glow)
        if key not in self.cache:
            roughness, metallic = FINISHES[finish]
            normal, orm = self.maps.get(finish, (None, None))
            self.cache[key] = kit.material(
                f'{finish}-{colour.lstrip("#")}{"-glow" if glow else ""}',
                colour,
                roughness=roughness,
                metallic=metallic,
                normal=normal,
                orm=orm,
                base=self.bases.get(finish),
                coat=0.6 if finish == 'gloss' else 0.0,
                emission=colour if glow else None,
            )
        return self.cache[key]

    def platter(self, colour):
        key = ('platter', colour.lower())
        if key not in self.cache:
            normal, orm = self.platter_maps
            self.cache[key] = kit.material(f'platter-{colour.lstrip("#")}', colour, normal=normal, orm=orm, base=self.bases.get('metal'))
        return self.cache[key]


def build(manifest, mats):
    width, height, depth = manifest['body']['size']
    body_spec = manifest['body']
    bevel = body_spec.get('bevel', 0.006)
    chassis = mats.of(body_spec['color'], body_spec.get('finish', 'matte'))
    panel_mat = mats.of(body_spec.get('panelColor', body_spec['color']), 'metal')
    body_parts = []
    controls = []

    def body(obj, mat):
        kit.assign(obj, mat)
        body_parts.append(obj)
        return obj

    # Chassis: a bevelled shell on rubber feet, as wide and deep as the manifest's body.
    chassis_h = height - FEET
    body(kit.box('shell', (width, chassis_h, depth), (0, FEET + chassis_h / 2, 0), bevel=bevel, segments=4), chassis)
    # The top panel, inset where the app prints it: inside the bevel.
    body(kit.box('panel', (width - bevel * 2, 0.002, depth - bevel * 2), (0, height - 0.001 + 0.0001, 0), bevel=0.0006), panel_mat)
    for sx in (-1, 1):
        for sz in (-1, 1):
            body(kit.cylinder(f'foot{sx}{sz}', 0.012, FEET, (sx * (width / 2 - 0.03), FEET / 2, sz * (depth / 2 - 0.035)), segments=32, bevel=0.0015), mats.feet)
    # Rear sockets: barely seen, but they make the back read as real gear.
    chrome = mats.of('#c9ccd3', 'chrome')
    for i, x in enumerate((-0.09, -0.07, 0.06, 0.08)):
        socket = kit.cylinder(f'socket{i}', 0.0045, 0.006, (x, FEET + 0.022, -depth / 2 - 0.002), segments=24)
        socket.rotation_euler = (math.radians(90), 0, 0)
        body(socket, chrome)
    body(kit.box('rear-port', (0.03, 0.012, 0.004), (0, FEET + 0.024, -depth / 2 - 0.001), bevel=0.001), mats.slot)

    # The manifest's decorative parts, placed on the panel as the app places them.
    for part in body_spec.get('parts', []):
        if part.get('rotationDegrees'):
            raise SystemExit(f'part {part["id"]}: rotated parts are not supported yet')
        x, y, z = part['at']
        centre = (x, height + y, z)
        shape = part['shape']
        name = f'part-{part["id"]}'
        if shape == 'box':
            size = part['size']
            obj = kit.box(name, size, centre, bevel=min(size) * 0.08)
        elif shape == 'roundedBox':
            obj = kit.box(name, part['size'], centre, bevel=part['radius'])
        elif shape == 'cylinder':
            obj = kit.cylinder(name, part['radius'], part['height'], centre, segments=96, bevel=min(part['height'] / 3, 0.001), bevel_segments=2)
        elif shape == 'ring':
            obj = kit.ring(name, part['innerRadius'], part['radius'], part['height'], centre, segments=128, bevel=min(part['height'] / 3, 0.0008))
        else:
            obj = kit.sphere(name, part['radius'], centre)
        body(obj, mats.of(part['color'], part.get('finish', 'matte'), part.get('glow', False)))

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
        frame = body(kit.wedge('screen-frame', hw + 0.006, hd + 0.006, front - 0.0015, back - 0.0015, (x, z), bevel=0.0025), mats.of('#2a2932', 'metal'))
        frame.location.z += height

    for control in manifest['controls']:
        mesh = control['mesh']
        node = mesh.get('node')
        cx, cz = control['at']
        kind = control['type']
        primitive = mesh['primitive']
        colour = mesh.get('color', '#34343c')
        finish = mesh.get('finish', 'matte')
        mat = mats.of(colour, finish)
        if kind == 'jog':
            r = control['radius']
            h = mesh['height']
            top_r = r * control['edgeFrom']
            body(kit.cylinder('jog-well', r + 0.0015, 0.0008, (cx, height + 0.0004, cz), segments=96), mats.slot)
            if control.get('glowColor'):
                # The lit ring round the platter top, as the app draws it.
                body(kit.ring('jog-glow', top_r * 1.01, top_r * 1.05, 0.0004, (cx, height + h + 0.0004, cz), segments=96), mats.of(control['glowColor'], 'gloss', True))
            if node:
                # The app's edge flares slightly, 2 % wider at the base.
                edge = kit.lathe(node, [(0, 0), (r * 1.02, 0), (r * 1.02, h * 0.1), (r, h * 0.9), (r * 0.985, h), (0, h)], (cx, height + h / 2, cz), segments=192, flutes=48, flute_depth=0.0009, flute_band=(0.05, 0.95))
                kit.assign(edge, mat)
                controls.append(kit.centred_at(edge, (cx, height + h / 2, cz)))
                top = kit.cylinder(f'{node}-top', top_r, 0.002, (cx, height + h + 0.001, cz), segments=96, bevel=0.0006, bevel_segments=2)
                kit.assign(top, mats.platter('#3c3b44'))
                controls.append(kit.centred_at(top, (cx, height + h + 0.001, cz)))
            continue
        if kind == 'fader':
            travel = control['travel']
            size = mesh['size']
            horizontal = control['direction'] in ('left', 'right')
            length = travel + (size[0] if horizontal else size[2])
            slot_size = (length, 0.0012, 0.0035) if horizontal else (0.0035, 0.0012, length)
            body(kit.box('fader-slot', slot_size, (cx, height + 0.0012, cz), bevel=0.0003), mats.slot)
            for i in range(11):
                t = i / 10 - 0.5
                along = t * travel
                long_tick = i in (0, 5, 10)
                tick_len = 0.006 if long_tick else 0.0035
                for side in (-1, 1):
                    off = side * (0.0085 + tick_len / 2)
                    pos = (cx + along, height + 0.0014, cz + off) if horizontal else (cx + off, height + 0.0014, cz + along)
                    tick = (0.0008, 0.0003, tick_len) if horizontal else (tick_len, 0.0003, 0.0008)
                    body(kit.box(f'tick{i}{side}', tick, pos), mats.tick)
            if node:
                w, h, d = size
                # The Fader component centres its cap 4 mm above the panel.
                y = height + h / 2 + 0.004
                radius = mesh.get('radius', 0.0012)
                parts = [kit.box(node, (w, h * 0.55, d), (cx, y - h * 0.225, cz), bevel=radius)]
                for i in range(3):
                    off = (i - 1) * d * 0.28
                    parts.append(kit.box(f'{node}-ridge{i}', (w * 0.94, h * 0.45, d * 0.16), (cx, y + h * 0.275, cz + off), bevel=0.0007))
                parts.append(kit.box(f'{node}-stem', (0.003, 0.004, 0.003), (cx, height + 0.002, cz)))
                cap = kit.join(node, parts)
                kit.assign(cap, mat)
                controls.append(kit.centred_at(cap, (cx, y, cz)))
            continue
        if primitive == 'knob':
            r, h = mesh['radius'], mesh['height']
            if node:
                knob = kit.lathe(node, [(pr * r, py * h) for pr, py in KNOB_PROFILE], (cx, height + h / 2, cz), segments=56, flutes=14, flute_depth=r * 0.06, flute_band=(0.3, 0.8))
                kit.assign(knob, mat)
                parts = [knob]
                if mesh.get('capColor'):
                    cap = kit.cylinder(f'{node}-cap', r * 0.8, 0.0006, (cx, height + h + 0.0001, cz), segments=48)
                    kit.assign(cap, mats.of(mesh['capColor'], 'metal'))
                    parts.append(cap)
                knob = kit.join(node, parts)
                controls.append(kit.centred_at(knob, (cx, height + h / 2, cz)))
            continue
        if primitive == 'cylinder':
            r, h = mesh['radius'], mesh['height']
            body(kit.ring(f'{control["id"]}-collar', r + 0.0006, r + 0.0032, 0.0022, (cx, height + 0.0011, cz), bevel=0.0006), chrome)
            if node:
                button = kit.cylinder(node, r, h, (cx, height + h / 2, cz), segments=48, bevel=0.0018, bevel_segments=2)
                kit.assign(button, mat)
                controls.append(kit.centred_at(button, (cx, height + h / 2, cz)))
            continue
        # A box or rounded-box button: a pad in a recessed well.
        w, h, d = mesh['size']
        radius = mesh['radius'] if primitive == 'roundedBox' else min(w, h, d) * 0.08
        body(kit.box(f'{control["id"]}-well', (w + 0.003, 0.0006, d + 0.003), (cx, height + 0.0003, cz), bevel=0.0006), mats.slot)
        if node:
            pad = kit.box(node, (w, h, d), (cx, height + h / 2, cz), bevel=radius, segments=3)
            kit.assign(pad, mat)
            controls.append(kit.centred_at(pad, (cx, height + h / 2, cz)))

    return kit.join('body', body_parts), controls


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


def export(options, manifest, body_obj, controls, mats, label):
    """Finishes the model, puts each control on its pivot, exports the GLB and writes the stats. Shared with the other gear builders."""
    objects = [body_obj, *controls]
    finish(objects, mats)
    for obj in controls:
        kit.set_origin(obj, kit.Vector(obj['centre']))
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
    print(label, json.dumps({k: stats[k] for k in ('id', 'route', 'triangles')}))
    return stats


def main():
    options = args()
    with open(options.manifest) as handle:
        manifest = json.load(handle)
    if manifest['kind'] != 'deck' or manifest['style'] != 'digital':
        raise SystemExit(f'{manifest["id"]} is not a digital Deck Model')
    for control in manifest['controls']:
        control['mesh'].setdefault('node', control['id'])
    kit.reset_scene()
    mats = Materials(options.route, options.textures)
    body_obj, controls = build(manifest, mats)
    export(options, manifest, body_obj, controls, mats, 'DECK_STATS')


# Blender runs a `-P` script as __main__; the other gear builders import this one.
if __name__ == '__main__':
    main()
