"""
Builds a Sampler Model from its gear manifest (the app's ADR-0011, ADR-0056)
and exports it as an uncompressed GLB, ready for the compression pipeline.

    blender -b --factory-startup -P blender/sampler.py -- \
        --manifest <gear manifest.json> --out out/raw/<id>.glb \
        [--route procedural|cc0] [--textures sources/textures] [--blend out/<id>.blend]

The layout is inspired by a DJS-style tabletop sampler (a 4×4 pad grid, a
row of step buttons, a tilted screen and a few knobs), but the design and
branding are original (the app's ADR-0023): no real brand's shapes, logos or
names.

It shares the Deck builder's chassis, panel, decorative parts, screen
housing, controls and materials (`deck.build`), so a Sampler Model's controls
are modelled exactly as a Deck's are, and adds what a sampler has and a Deck
doesn't:

- a raised lattice between the pads, so each pad sits in its own cell;
- a light guide above each step button, the sequencer's LED row;
- brushed side rails along the top panel's edges;
- a palm rest along the front edge;
- a rear connector plate with MIDI, USB and output sockets.

Nodes are the same as a Deck's: `body`, and one node per control named by its
`mesh.node` (`pad-1` to `pad-16`, `step-1` to `step-16`, `transport`, `level`,
`kit` and `sync`), an empty pivot where the primitive is centred holding the
mesh. Every control must name its node: the manifest's ids have dots, which
three.js strips from node names.
"""

import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import deck  # noqa: E402
import gear_kit as kit  # noqa: E402

NODE_NAME = re.compile(r'^[a-z0-9-]+$')
# How high the pad lattice stands above the panel, against the pads' 8 mm.
LATTICE_HEIGHT = 0.0028
LATTICE_WIDTH = 0.0026


def controls_by(manifest, binding):
    return [control for control in manifest['controls'] if control['behaviour'].get('binding') == binding]


def edges(centres, size):
    """The lines halfway between neighbouring centres, and the two outer edges half a cell beyond the first and last."""
    centres = sorted(set(centres))
    pitch = (centres[-1] - centres[0]) / (len(centres) - 1) if len(centres) > 1 else size
    lines = [(a + b) / 2 for a, b in zip(centres, centres[1:])]
    return [centres[0] - pitch / 2, *lines, centres[-1] + pitch / 2]


def sampler_details(manifest, mats):
    """The parts of the body a sampler has beyond a Deck's, all fixed, to be joined into `body`."""
    width, height, depth = manifest['body']['size']
    bevel = manifest['body'].get('bevel', 0.006)
    parts = []

    def add(obj, mat):
        kit.assign(obj, mat)
        parts.append(obj)

    # The pad lattice: ribs between the 16 pads, so each sits in its own cell.
    pads = controls_by(manifest, 'sampler.pad')
    xs = edges([pad['at'][0] for pad in pads], 0.045)
    zs = edges([pad['at'][1] for pad in pads], 0.045)
    lattice = mats.of('#17181d', 'rubber')
    span_x, span_z = xs[-1] - xs[0] + LATTICE_WIDTH, zs[-1] - zs[0] + LATTICE_WIDTH
    mid_x, mid_z = (xs[0] + xs[-1]) / 2, (zs[0] + zs[-1]) / 2
    y = height + LATTICE_HEIGHT / 2 + 0.0002
    for i, x in enumerate(xs):
        add(kit.box(f'lattice-x{i}', (LATTICE_WIDTH, LATTICE_HEIGHT, span_z), (x, y, mid_z), bevel=0.0006, segments=2), lattice)
    for i, z in enumerate(zs):
        add(kit.box(f'lattice-z{i}', (span_x, LATTICE_HEIGHT, LATTICE_WIDTH), (mid_x, y, z), bevel=0.0006, segments=2), lattice)

    # The sequencer's LED row: a light guide behind each step button, dark until the app lights the step.
    guide = mats.of('#3a2a4a', 'gloss')
    for step in controls_by(manifest, 'sampler.step'):
        x, z = step['at']
        _, _, d = step['mesh']['size']
        add(kit.box(f'led-{step["mesh"]["node"]}', (0.008, 0.0008, 0.0022), (x, height + 0.0004, z - d / 2 - 0.0045), bevel=0.0003, segments=1), guide)

    # Brushed side rails along the panel's long edges.
    rail = mats.of('#2b2c33', 'metal')
    rail_depth = depth - bevel * 2 - 0.02
    for side in (-1, 1):
        add(kit.box(f'rail{side}', (0.007, 0.0022, rail_depth), (side * (width / 2 - bevel - 0.0055), height + 0.0011, 0), bevel=0.0009, segments=2), rail)

    # A soft palm rest along the front edge, in front of the step buttons.
    front = depth / 2 - bevel
    add(kit.box('palm-rest', (width - bevel * 2 - 0.03, 0.0024, 0.0075), (0, height + 0.0012, front - 0.0055), bevel=0.0011, segments=3), mats.of('#121317', 'rubber'))

    # The rear connector plate: MIDI in and out, USB, the outputs and the power switch.
    back = -depth / 2
    plate_h = height - deck.FEET - 0.02
    add(kit.box('rear-plate', (width - 0.06, plate_h, 0.0016), (0, deck.FEET + 0.01 + plate_h / 2, back - 0.0008), bevel=0.0005, segments=1), mats.of('#24252b', 'metal'))
    chrome = mats.of('#c9ccd3', 'chrome')
    socket_y = deck.FEET + 0.01 + plate_h / 2
    for i, x in enumerate((0.13, 0.155)):
        din = kit.ring(f'midi{i}', 0.0062, 0.0082, 0.004, (x, socket_y, back - 0.002), segments=40, bevel=0.0004)
        din.rotation_euler = (math.radians(90), 0, 0)
        add(din, chrome)
        hole = kit.cylinder(f'midi{i}-hole', 0.0062, 0.003, (x, socket_y, back - 0.0016), segments=32)
        hole.rotation_euler = (math.radians(90), 0, 0)
        add(hole, mats.slot)
    add(kit.box('usb', (0.012, 0.011, 0.003), (-0.12, socket_y, back - 0.0018), bevel=0.0008, segments=1), mats.slot)
    switch = kit.box('power', (0.008, 0.012, 0.004), (-0.155, socket_y, back - 0.002), bevel=0.0012, segments=2)
    add(switch, mats.of('#3a3b44', 'rubber'))
    return parts


def main():
    options = deck.args()
    with open(options.manifest) as handle:
        manifest = json.load(handle)
    if manifest['kind'] != 'sampler':
        raise SystemExit(f'{manifest["id"]} is not a Sampler Model')
    # A control with no mesh.node (the Touch Strip and effects, app #182-#185) is drawn by the app from its primitive.
    manifest = {**manifest, 'controls': [control for control in manifest['controls'] if 'node' in control['mesh']]}
    unnamed = [control['id'] for control in manifest['controls'] if not NODE_NAME.match(control['mesh']['node'])]
    if unnamed:
        raise SystemExit(f'{manifest["id"]}: every mesh.node must be lower-case letters, digits and dashes: {", ".join(unnamed)}')
    kit.reset_scene()
    mats = deck.Materials(options.route, options.textures)
    body_obj, controls = deck.build(manifest, mats)
    body_obj = kit.join('body', [body_obj, *sampler_details(manifest, mats)])
    deck.export(options, manifest, body_obj, controls, mats, 'SAMPLER_STATS')


main()
