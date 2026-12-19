"""
Builds the crowd's bodies (app issue #156, ADR-0054) from MakeHuman's CC0
base mesh and macro targets, reproducibly from a seed, as one uncompressed
GLB ready for the compression pipeline.

    blender -b --factory-startup -P blender/crowd.py -- \
        --sources sources/makehuman --seed 156 --out out/raw/crowd.glb \
        [--stats out/raw/crowd.json] [--renders docs/crowd] \
        [--motion sources/cmu --animations out/raw/crowd-animations.bin] \
        [--motion-renders docs/crowd/animations]

What it makes:
- 16 bodies (12 adults of a range of builds, heights and sexes, 2 children
  and 2 older adults), all fitted to one shared skeleton.
- Five outfit cuts (T-shirt, vest, shirt, hoodie, dress), each body wearing
  three or four of them, and six hair styles, each body having four to six.
- Each body, outfit and hair style at a near and a far level of detail: a
  person is 4,000-6,000 triangles near and 1,700-2,300 far.

The same seed gives the same bytes. `--renders` also renders every body in
every outfit under one lighting set-up (crowd_render.py). With `--motion`,
it also bakes the animations (crowd_motion.py, app issue #157) into the bone
animation texture at `--animations`, checks the Music Moment clips for
interpenetration on every body (crowd_motion_check.py, issue #211), and
`--motion-renders` renders a turntable of every clip (crowd_motion_render.py).
"""

import argparse
import json
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import crowd_body as cb  # noqa: E402
import crowd_gltf  # noqa: E402
import crowd_motion as cm  # noqa: E402
import crowd_parts as cp  # noqa: E402

# The body the clips' turntable renders are drawn on.
MOTION_MODEL = 'adult-07'

# Person budgets (ADR-0054): triangles per person, body + outfit + hair.
BUDGET = {'near': (4000, 6000), 'far': (1700, 2300)}

# The people. Each entry: id, age group, sex (0 female to 1 male), age in
# years, muscle and weight ranges (0 to 1, 0.5 average), natural height range
# in metres, the outfit cuts they may wear and how many, and hair styles.
ADULT_HAIR = ('crop', 'short', 'curly', 'bob', 'long', 'bun')
PEOPLE = [
    ('adult-01', 'adult', 'female', 'slim', (0.0, 0.08), (24, 32), (0.35, 0.5), (0.25, 0.4), (1.62, 1.72)),
    ('adult-02', 'adult', 'female', 'average', (0.0, 0.1), (25, 38), (0.45, 0.55), (0.45, 0.6), (1.58, 1.68)),
    ('adult-03', 'adult', 'female', 'curvy', (0.0, 0.08), (27, 40), (0.4, 0.55), (0.75, 0.95), (1.56, 1.66)),
    ('adult-04', 'adult', 'female', 'athletic', (0.05, 0.15), (22, 30), (0.7, 0.85), (0.35, 0.5), (1.66, 1.76)),
    ('adult-05', 'adult', 'female', 'petite', (0.0, 0.08), (20, 28), (0.4, 0.5), (0.35, 0.5), (1.50, 1.58)),
    ('adult-06', 'adult', 'female', 'tall', (0.05, 0.15), (28, 45), (0.5, 0.6), (0.5, 0.65), (1.74, 1.82)),
    ('adult-07', 'adult', 'male', 'slim', (0.9, 1.0), (21, 30), (0.4, 0.5), (0.2, 0.35), (1.72, 1.82)),
    ('adult-08', 'adult', 'male', 'average', (0.88, 1.0), (26, 40), (0.5, 0.6), (0.5, 0.6), (1.72, 1.80)),
    ('adult-09', 'adult', 'male', 'heavy', (0.9, 1.0), (30, 48), (0.4, 0.55), (0.85, 1.0), (1.70, 1.80)),
    ('adult-10', 'adult', 'male', 'muscular', (0.92, 1.0), (24, 34), (0.8, 0.95), (0.45, 0.6), (1.76, 1.86)),
    ('adult-11', 'adult', 'male', 'tall', (0.88, 1.0), (22, 35), (0.5, 0.6), (0.35, 0.5), (1.86, 1.94)),
    ('adult-12', 'adult', 'male', 'stocky', (0.85, 0.95), (35, 50), (0.6, 0.75), (0.65, 0.8), (1.64, 1.72)),
    ('child-01', 'child', 'female', 'child', (0.15, 0.3), (9, 11), (0.45, 0.55), (0.4, 0.55), (1.28, 1.40)),
    ('child-02', 'child', 'male', 'child', (0.7, 0.85), (9, 11), (0.45, 0.55), (0.4, 0.6), (1.30, 1.42)),
    ('older-01', 'older', 'female', 'older', (0.0, 0.1), (66, 74), (0.3, 0.4), (0.55, 0.75), (1.56, 1.64)),
    ('older-02', 'older', 'male', 'older', (0.9, 1.0), (68, 76), (0.3, 0.45), (0.5, 0.7), (1.68, 1.76)),
]
WARDROBES = {
    ('adult', 'female'): (('tshirt', 'vest', 'shirt', 'hoodie', 'dress'), 4, ('dress',)),
    ('adult', 'male'): (('tshirt', 'vest', 'shirt', 'hoodie'), (3, 4), ()),
    ('child', 'female'): (('tshirt', 'hoodie', 'vest', 'dress'), 3, ('tshirt',)),
    ('child', 'male'): (('tshirt', 'hoodie', 'vest'), 3, ()),
    ('older', 'female'): (('shirt', 'tshirt', 'dress', 'hoodie'), 3, ('shirt',)),
    ('older', 'male'): (('shirt', 'tshirt', 'hoodie', 'vest'), 3, ('shirt',)),
}
HAIRDOS = {
    ('adult', 'female'): (('bob', 'long', 'bun', 'curly', 'short', 'crop'), (5, 6), ('long', 'bob', 'bun')),
    ('adult', 'male'): (('crop', 'short', 'curly', 'bun', 'long', 'bob'), (4, 5), ('crop', 'short')),
    ('child', 'female'): (('long', 'bob', 'bun', 'curly', 'short'), 5, ()),
    ('child', 'male'): (('short', 'crop', 'curly', 'bob'), 4, ()),
    ('older', 'female'): (('bob', 'short', 'bun', 'curly', 'crop'), 4, ('bob', 'short')),
    ('older', 'male'): (('crop', 'short', 'curly', 'bun'), 4, ('crop', 'short')),
}


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', default='sources/makehuman')
    parser.add_argument('--seed', type=int, default=156)
    parser.add_argument('--out', required=True)
    parser.add_argument('--stats')
    parser.add_argument('--renders')
    parser.add_argument('--samples', type=int, default=48)
    parser.add_argument('--motion', help='the CMU BVH sources (sources/cmu); with --animations, bakes the clips')
    parser.add_argument('--animations', help='where to write the bone animation texture')
    parser.add_argument('--motion-renders', help='where to render the clips (default: <renders>/animations)')
    parser.add_argument('--strip-renders', help='where to render front-view strips of clips, for judging motion by eye')
    parser.add_argument('--strip-clips', help='the clips to strip-render, comma separated (default: all)')
    return parser.parse_args(argv)


def choose(rng, options, count, always):
    """`always`, then the rest of `count` picked at random from `options`, in the options' order."""
    if isinstance(count, tuple):
        count = int(rng.integers(count[0], count[1] + 1))
    rest = [o for o in options if o not in always]
    picked = set(always) | set(rng.choice(rest, size=count - len(always), replace=False).tolist())
    return [o for o in options if o in picked]


def specs(seed):
    """Every person's shape and wardrobe, from the seed."""
    rng = np.random.default_rng(seed)
    out = []
    for pid, group, sex, build, sexes, ages, muscles, weights, heights in PEOPLE:
        pick = lambda r: float(r[0] + (r[1] - r[0]) * rng.random())  # noqa: E731
        mix = rng.dirichlet([0.7, 0.7, 0.7])
        cuts, count, always = WARDROBES[(group, sex)]
        styles, hair_count, hair_always = HAIRDOS[(group, sex)]
        out.append({
            'id': pid,
            'age': group,
            'sex': sex,
            'build': build,
            'shape': {
                'sex': round(pick(sexes), 3),
                'age': round(pick(ages), 1),
                'muscle': round(pick(muscles), 3),
                'weight': round(pick(weights), 3),
                'ancestry': {a: round(float(m), 3) for a, m in zip(cb.ANCESTRIES, mix)},
            },
            'height': round(pick(heights), 3),
            'outfits': choose(rng, cuts, count, always),
            'hair': choose(rng, styles, hair_count, hair_always),
        })
    return out


def build(options):
    started = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    base = cb.Base(os.path.join(options.sources, 'base.obj'))
    targets = cb.load_targets(os.path.join(options.sources, 'targets'), len(base.positions))

    # The reference body: the shared skeleton, the weights and the parts are built on it.
    even = {a: 1 / 3 for a in cb.ANCESTRIES}
    reference = cb.morph(base, targets, {'sex': 0.5, 'age': 25, 'muscle': 0.5, 'weight': 0.5, 'ancestry': even})
    joints = cb.joints(base, reference)
    skeleton = cb.Skeleton(joints)
    body_tris, _ = base.triangles('body')
    body_verts = base.group_vertices('body')
    weights = cb.skin_weights(reference, body_verts, body_tris, skeleton, joints)
    weights = cb.spread_weights(weights, reference, body_verts, np.setdiff1d(np.arange(len(reference)), body_verts))
    ref = cp.Reference(base, reference, weights, skeleton, joints)
    parts = cp.build_parts(ref)

    people = []
    bodies = []
    for spec in specs(options.seed):
        positions = cb.morph(base, targets, spec['shape'])
        own_joints = cb.joints(base, positions)
        scale = skeleton.height / cb.Skeleton(own_joints).height
        positions *= scale
        fitted = positions
        for _ in range(2):  # a second pass takes up what the first leaves (a few mm)
            own = cb.Skeleton(cb.joints(base, fitted))
            fitted = cb.refit(fitted, weights, own, skeleton)
        normals = cp.vertex_normals(fitted, ref.tris)
        meshes = {}
        for lod in cp.LODS:
            meshes[('body', 'body', lod)] = parts[('body', 'body', lod)].on(fitted, normals, ref)
            for cut in spec['outfits']:
                meshes[('outfit', cut, lod)] = parts[('outfit', cut, lod)].on(fitted, normals, ref)
            for style in spec['hair']:
                meshes[('hair', style, lod)] = parts[('hair', style, lod)].on(fitted, normals, ref)
        refit_error = max(float(np.linalg.norm(cb.joints(base, fitted)[n] - joints[n])) for n in ('l-knee', 'r-elbow', 'l-shoulder', 'neck', 'head', 'r-ankle', 'pelvis'))
        people.append((spec['id'], meshes))
        bodies.append({**spec, 'scale': round(spec['height'] / skeleton.height, 4), 'refitError': round(refit_error, 4)})

    face = cp.face_map(ref)
    os.makedirs(os.path.dirname(os.path.abspath(options.out)), exist_ok=True)
    crowd_gltf.write_crowd(options.out, skeleton, parts, people, face)
    seconds = time.perf_counter() - started

    stats = catalogue(options, skeleton, parts, bodies, seconds)
    problems = check(stats)
    texture = clips = None
    if options.motion and options.animations:
        started = time.perf_counter()
        rig = cm.Rig(skeleton)
        body = parts[('body', 'body', 'near')]
        cm.find_palms(rig, body.reference, body.joints, body.weights)
        texture, clips, _ = cm.bake(rig, options.motion)
        with open(options.animations, 'wb') as out:
            out.write(np.ascontiguousarray(texture).astype('<f2').tobytes())
        stats['animations'] = {**cm.animations_catalogue(rig, texture, clips), 'seconds': round(time.perf_counter() - started, 2)}
        problems += cm.check(stats['animations'])
        # The Music Moments, on every body and hair style: nothing goes through anything.
        import crowd_motion_check
        checked = time.perf_counter()
        problems += crowd_motion_check.collisions(skeleton.names, texture, clips, people, parts)
        print(f'animations: Music Moments checked for interpenetration on {len(people)} bodies in {time.perf_counter() - checked:.1f} s')
        print(f'animations: {len([c for c in clips.values() if "timing" not in c])} clips, {texture.shape[0]} rows, baked in {stats["animations"]["seconds"]:.1f} s')
    if options.stats:
        with open(options.stats, 'w') as out:
            json.dump({**stats, 'problems': problems}, out, indent=2)
    print(f'crowd: {len(bodies)} bodies, {stats["combinations"]} combinations, built in {seconds:.1f} s')
    if options.renders:
        import crowd_render

        crowd_render.render_all(options.renders, ref, parts, people, bodies, face, options.samples, options.seed)
    motion_renders = options.motion_renders or (options.renders and os.path.join(options.renders, 'animations'))
    if texture is not None and motion_renders:
        import crowd_motion_render
        info = next(b for b in bodies if b['id'] == MOTION_MODEL)
        cut = 'tshirt' if 'tshirt' in info['outfits'] else info['outfits'][0]
        wear = {('body', 'body'), ('outfit', cut), ('hair', info['hair'][0])}
        person = {k: v for k, v in dict(people)[MOTION_MODEL].items() if k[:2] in wear}
        crowd_motion_render.render_clips(motion_renders, cm.Rig(skeleton), texture, clips, person, parts)
    if texture is not None and options.strip_renders:
        import crowd_motion_render
        info = next(b for b in bodies if b['id'] == MOTION_MODEL)
        cut = 'tshirt' if 'tshirt' in info['outfits'] else info['outfits'][0]
        wear = {('body', 'body'), ('outfit', cut), ('hair', info['hair'][0])}
        person = {k: v for k, v in dict(people)[MOTION_MODEL].items() if k[:2] in wear}
        only = set(options.strip_clips.split(',')) if options.strip_clips else None
        crowd_motion_render.render_strips(options.strip_renders, cm.Rig(skeleton), texture, clips, person, parts, only)
    if problems:
        print('\n'.join(f'PROBLEM {p}' for p in problems))
        sys.exit(1)


def catalogue(options, skeleton, parts, bodies, seconds):
    """What the asset manifest records about the crowd, and the numbers the checks use."""
    triangles = {f'{kind}/{name}/{lod}': part.triangle_count for (kind, name, lod), part in parts.items()}
    people = {}
    combinations = 0
    for body in bodies:
        for lod in cp.LODS:
            counts = [parts[('body', 'body', lod)].triangle_count + parts[('outfit', c, lod)].triangle_count + parts[('hair', h, lod)].triangle_count for c in body['outfits'] for h in body['hair']]
            people.setdefault(body['id'], {})[lod] = [min(counts), max(counts)]
        combinations += len(body['outfits']) * len(body['hair'])
    return {
        'seed': options.seed,
        'seconds': round(seconds, 2),
        'combinations': combinations,
        'skeleton': {
            'height': round(skeleton.height, 4),
            'bones': skeleton.names,
            'parents': {n: skeleton.parents.get(n) for n in skeleton.names},
            'attachments': {'hand-l': 'prop-hand-l', 'hand-r': 'prop-hand-r', 'head': 'prop-head'},
        },
        'lods': {lod: {'min': BUDGET[lod][0], 'max': BUDGET[lod][1]} for lod in cp.LODS},
        'tints': cp.TINT_SLOTS,
        'outfits': list(cp.CUTS),
        'hair': list(cp.HAIR_STYLES),
        'triangles': triangles,
        'people': people,
        'bodies': bodies,
    }


def check(stats):
    """The build's own checks: every combination within the person budget, wardrobes the right size."""
    problems = []
    for body in stats['bodies']:
        for lod, (low, high) in stats['people'][body['id']].items():
            least, most = BUDGET[lod]
            if low < least or high > most:
                problems.append(f'{body["id"]}: {lod} people are {low}-{high} triangles; the budget is {least}-{most}')
        if not 3 <= len(body['outfits']) <= 4:
            problems.append(f'{body["id"]} has {len(body["outfits"])} outfit cuts, not 3-4')
        if not 4 <= len(body['hair']) <= 6:
            problems.append(f'{body["id"]} has {len(body["hair"])} hair styles, not 4-6')
        if body['refitError'] > 0.01:
            problems.append(f'{body["id"]}: its joints are {body["refitError"] * 1000:.0f} mm off the shared skeleton')
    return problems


build(args())
