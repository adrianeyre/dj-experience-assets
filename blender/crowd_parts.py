"""
The crowd's parts (app issue #156): the exposed skin, the outfit cuts and the
hair styles. Each part is built once, at full resolution, on the reference
body; decimated to the near and far levels of detail; and bound to the
reference body's surface. Binding stores, for each vertex, the base-mesh
triangle under it, where on that triangle, and its offset in the triangle's
own frame, so the same part fits every body (MakeHuman's proxy fitting,
reimplemented): one topology per part and level of detail, shared by every
body that wears it.

Every part carries a tint mask in COLOR_0: RGB are the weights of the part's
three tint slots (see TINT_SLOTS) and A is a shade the tint is multiplied by.
"""

import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

import crowd_body as cb

TINT_SLOTS = {
    'body': ['skin', 'hair', 'white'],
    'outfit': ['top', 'bottoms', 'shoes'],
    'hair': ['hair', 'hair', 'hair'],
}

# Outfit cuts: the top's neckline (how far below the neck joint, at the back
# and the front, and a V's depth), its sleeves (how far along the arm: 1 is
# the elbow, 2 the wrist; 0 is sleeveless), the bottoms' legs (1 is the knee,
# 2 the ankle), each layer's thickness and any extras.
CUTS = {
    'tshirt': {'neck': (0.035, 0.065, 0.0), 'sleeve': 0.45, 'hem': 0.06, 'legs': 1.93, 'top': 0.018, 'bottoms': 0.009},
    'vest': {'neck': (0.05, 0.11, 0.0), 'sleeve': 0.0, 'hem': 0.07, 'legs': 0.62, 'top': 0.017, 'bottoms': 0.009},
    'shirt': {'neck': (0.02, 0.05, 0.07), 'sleeve': 1.9, 'hem': 0.08, 'legs': 1.93, 'top': 0.019, 'bottoms': 0.009, 'collar': True},
    'hoodie': {'neck': (0.025, 0.05, 0.0), 'sleeve': 1.93, 'hem': 0.09, 'legs': 1.93, 'top': 0.023, 'bottoms': 0.009, 'hood': True},
    'dress': {'neck': (0.05, 0.10, 0.0), 'sleeve': 0.0, 'hem': 0.05, 'legs': 0.5, 'top': 0.015, 'bottoms': 0.004, 'skirt': 0.43},
}
# Where every cut's bottoms meet its top, measured up from the pelvis joint.
WAIST = 0.085
SHOES_FROM = 1.95

HAIR_STYLES = ('crop', 'short', 'curly', 'bob', 'long', 'bun')

# Triangles at each level of detail. A person is a body, an outfit and a
# hair style: 4,000-6,000 triangles near, 1,700-2,300 far (ADR-0054). The far
# level was 600-800 until asset version 6, which left the people behind the
# front rows with spiked hands, faceted heads and smeared faces.
TARGETS = {
    'body': {'near': 2900, 'far': 1100},
    'eyes': {'near': 96, 'far': 48},
    'outfit': {'tshirt': (1650, 640), 'vest': (1450, 560), 'shirt': (1850, 720), 'hoodie': (1950, 760), 'dress': (1900, 740)},
    'hair': {'crop': (320, 120), 'short': (420, 160), 'curly': (520, 200), 'bob': (560, 220), 'long': (720, 280), 'bun': (520, 200)},
}

LODS = ('near', 'far')
PRESERVE, PRESERVE_FACTOR = 0.8, 1.0


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def vertex_normals(positions, triangles):
    a, b, c = positions[triangles[:, 0]], positions[triangles[:, 1]], positions[triangles[:, 2]]
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(positions)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)


class Reference:
    """The reference body, its skeleton and weights, and where each point is on it."""

    def __init__(self, base, positions, weights, skeleton, joint_positions):
        self.base = base
        self.positions = positions
        self.weights = weights
        self.skeleton = skeleton
        self.j = joint_positions
        self.tris, self.tri_uvs = base.triangles('body')
        self.normals = vertex_normals(positions, self.tris)
        self.tree = BVHTree.FromPolygons([tuple(p) for p in positions], [tuple(t) for t in self.tris])
        names = skeleton.deform_names()
        self.names = names
        self.heads = np.array([skeleton.heads[n] for n in names])
        self.tails = np.array([skeleton.tails[n] for n in names])
        j = joint_positions
        # The head's centre, between the ears at eye height.
        self.head_centre = np.array([0.0, (j['head'][1] + j['head-2'][1]) / 2 + 0.005, j['l-eye'][2] + 0.005])

    def zones(self, points):
        """
        For each point: its zone (head, neck, torso, arm, leg), how far along
        its limb it is (arm: 0 shoulder, 1 elbow, 2 wrist, 3 fingertips; leg:
        0 hip, 1 knee, 2 ankle, 3 ball of the foot, 4 toes) and its distance
        to the upper arm.
        """
        distance, t = cb._segment_distance(points, self.heads, self.tails)
        index = {n: i for i, n in enumerate(self.names)}
        left = points[:, 0] >= 0
        pick = lambda name: np.where(left, index[f'{name}-l'], index[f'{name}-r'])  # noqa: E731
        rows = np.arange(len(points))

        def chain(names):
            ds = np.stack([distance[rows, pick(n)] for n in names], axis=1)
            ts = np.stack([t[rows, pick(n)] for n in names], axis=1)
            k = np.argmin(ds, axis=1)
            return ds[rows, k], k + ts[rows, k]

        arm_d, arm_s = chain(['upper-arm', 'forearm', 'hand'])
        fingers = np.minimum(distance[rows, pick('fingers')], distance[rows, pick('thumb')])
        arm_s = np.where(fingers < arm_d, 3.0, arm_s)
        arm_d = np.minimum(arm_d, fingers)
        leg_d, leg_s = chain(['thigh', 'shin', 'foot', 'toes'])
        torso_d = np.min(np.stack([distance[:, index[n]] for n in ('hips', 'spine', 'chest', 'upper-chest')] + [distance[rows, pick('clavicle')]], axis=1), axis=1)
        neck_d = distance[:, index['neck']]
        zone = np.argmin(np.stack([neck_d, torso_d, arm_d, leg_d], axis=1), axis=1)
        names = np.array(['neck', 'torso', 'arm', 'leg'])[zone]
        names[cb.above_jaw(points, self.j)] = 'head'
        upper_arm = distance[rows, pick('upper-arm')]
        return {'zone': names, 'arm': arm_s, 'leg': leg_s, 'upper_arm': upper_arm}

    # ------------------------------------------------------------ Binding.
    def bind(self, points):
        """Binds points to the reference body's surface (see the module's docstring)."""
        faces = np.zeros(len(points), dtype=np.int64)
        for i, p in enumerate(points):
            _, _, index, _ = self.tree.find_nearest(Vector(p))
            faces[i] = index
        tri = self.tris[faces]
        bary = barycentric(points, self.positions[tri])
        frames = frame(self.positions, self.normals, tri, bary)
        nearest = np.einsum('ij,ijk->ik', bary, self.positions[tri])
        offset = np.einsum('ijk,ik->ij', frames, points - nearest)
        return {'faces': faces, 'bary': bary, 'offset': offset}

    def bound_weights(self, binding):
        tri = self.tris[binding['faces']]
        return cb.top_four(np.einsum('ij,ijk->ik', binding['bary'], self.weights[tri]))

    def bound_uvs(self, binding):
        uv = self.base.uvs[self.tri_uvs[binding['faces']]]
        return np.einsum('ij,ijk->ik', binding['bary'], uv)


def barycentric(points, corners):
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    v0, v1, v2 = b - a, c - a, points - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    denom = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-18, 1e-18, d00 * d11 - d01 * d01)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    bary = np.clip(np.stack([1 - v - w, v, w], axis=1), 0, 1)
    return bary / bary.sum(axis=1, keepdims=True)


def frame(positions, normals, tri, bary):
    """Rows: tangent, bitangent and normal at each bound point."""
    n = np.einsum('ij,ijk->ik', bary, normals[tri])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    edge = positions[tri[:, 1]] - positions[tri[:, 0]]
    e1 = edge - (edge * n).sum(1, keepdims=True) * n
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = np.cross(n, e1)
    return np.stack([e1, e2, n], axis=1)


def place(base_tris, positions, normals, binding):
    """A bound part's vertices on a body (its base-mesh positions and normals)."""
    tri = base_tris[binding['faces']]
    frames = frame(positions, normals, tri, binding['bary'])
    nearest = np.einsum('ij,ijk->ik', binding['bary'], positions[tri])
    return nearest + np.einsum('ijk,ij->ik', frames, binding['offset'])


# ---------------------------------------------------------------- Meshes.
class Piece:
    """A full-resolution piece of a part: vertices, triangles and per-vertex attributes."""

    def __init__(self, positions, triangles, slot=0, shade=None, head_weight=None, white=None):
        used = np.unique(triangles)
        remap = np.full(int(triangles.max()) + 1 if len(triangles) else 1, -1)
        remap[used] = np.arange(len(used))
        self.positions = positions[used]
        self.triangles = remap[triangles]
        self.slot = slot
        n = len(used)
        self.shade = np.ones(n) if shade is None else shade[used]
        self.head_weight = None if head_weight is None else head_weight[used]
        self.white = np.zeros(n) if white is None else white[used]


def decimate(piece, target, preserve=None):
    """
    Decimates a piece to about `target` triangles (Blender's collapse
    decimation, mirrored across X), and carries each attribute over from the
    nearest full-resolution vertex. Returns (positions, triangles, attributes).
    """
    triangles = len(piece.triangles)
    if target >= triangles:
        positions, tris = piece.positions.copy(), piece.triangles.copy()
    else:
        mesh = bpy.data.meshes.new('decimate')
        mesh.from_pydata(piece.positions.tolist(), [], piece.triangles.tolist())
        obj = bpy.data.objects.new('decimate', mesh)
        bpy.context.scene.collection.objects.link(obj)
        modifier = obj.modifiers.new('decimate', 'DECIMATE')
        modifier.use_symmetry, modifier.symmetry_axis = True, 'X'
        if preserve is not None:
            # Collapse weight: 1 decimates freely, lower keeps more detail.
            group = obj.vertex_groups.new(name='collapse')
            weight = 1 - PRESERVE * preserve
            for value in np.unique(weight):
                group.add(np.nonzero(weight == value)[0].tolist(), float(value), 'REPLACE')
            modifier.vertex_group = 'collapse'
            modifier.vertex_group_factor = PRESERVE_FACTOR
        ratio = target / triangles
        for attempt in range(3):
            modifier.ratio = min(ratio, 1.0)
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            got = evaluated.to_mesh()
            got.calc_loop_triangles()
            count = len(got.loop_triangles)
            if attempt == 2 or abs(count - target) <= max(4, target * 0.015):
                break
            evaluated.to_mesh_clear()
            ratio *= target / max(count, 1)
        positions = np.zeros(len(got.vertices) * 3)
        got.vertices.foreach_get('co', positions)
        tris = np.zeros(len(got.loop_triangles) * 3, dtype=np.int64)
        got.loop_triangles.foreach_get('vertices', tris)
        positions, tris = positions.reshape(-1, 3), tris.reshape(-1, 3)
        evaluated.to_mesh_clear()
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
    tree = KDTree(len(piece.positions))
    for i, p in enumerate(piece.positions):
        tree.insert(p, i)
    tree.balance()
    nearest = np.array([tree.find(p)[1] for p in positions], dtype=np.int64)
    attributes = {
        'slot': np.full(len(positions), piece.slot),
        'shade': piece.shade[nearest],
        'white': piece.white[nearest],
        'head': None if piece.head_weight is None else piece.head_weight[nearest],
    }
    return positions, tris, attributes


class Part:
    """A decimated, bound part at one level of detail: what every body shares."""

    def __init__(self, ref, kind, name, lod, pieces, uv=None):
        positions, triangles, slots, shades, whites, heads = [], [], [], [], [], []
        offset = 0
        for piece, target, preserve in pieces:
            p, t, a = decimate(piece, target, preserve)
            positions.append(p)
            triangles.append(t + offset)
            offset += len(p)
            slots.append(a['slot'])
            shades.append(a['shade'])
            whites.append(a['white'])
            heads.append(a['head'] if a['head'] is not None else np.full(len(p), np.nan))
        self.kind, self.name, self.lod = kind, name, lod
        self.reference = np.concatenate(positions)
        self.triangles = np.concatenate(triangles)
        self.binding = ref.bind(self.reference)
        weights = ref.bound_weights(self.binding)
        head = np.concatenate(heads)
        fixed = ~np.isnan(head)
        if fixed.any():
            # Hair follows the head; long hair's ends follow the upper chest.
            h, c = ref.names.index('head'), ref.names.index('upper-chest')
            weights[fixed] = 0
            weights[fixed, h] = head[fixed]
            weights[fixed, c] = 1 - head[fixed]
        joints = np.argsort(-weights, axis=1)[:, :4]
        values = np.take_along_axis(weights, joints, axis=1)
        values /= values.sum(axis=1, keepdims=True)
        self.joints = joints.astype(np.uint8)
        self.weights = values.astype(np.float32)
        slot = np.concatenate(slots)
        white = np.concatenate(whites)
        colour = np.zeros((len(slot), 4))
        colour[np.arange(len(slot)), slot] = 1
        if kind == 'body':
            colour[:, 0] = 1 - white
            colour[:, 2] = white
        colour[:, 3] = np.concatenate(shades)
        self.colour = np.round(np.clip(colour, 0, 1) * 255).astype(np.uint8)
        self.uv = uv(self.reference) if uv else None

    @property
    def triangle_count(self):
        return len(self.triangles)

    def on(self, body_positions, body_normals, ref):
        """This part's vertices and normals on one body."""
        points = place(ref.tris, body_positions, body_normals, self.binding)
        return points, vertex_normals(points, self.triangles)


# ------------------------------------------------------------ The parts.
def neckline(ref, points, cut):
    """The height of a cut's neckline above each point's place around the neck."""
    neck = ref.j['neck']
    back, front, v_depth = CUTS[cut]['neck']
    forward = smoothstep(0.0, 0.09, -(points[:, 1] - neck[1]))
    drop = back + (front - back) * forward + v_depth * np.clip(1 - np.abs(points[:, 0]) / 0.05, 0, 1) * forward
    # Out over the shoulders the line rises to the neck, so straps reach over them.
    return neck[2] - drop * (1 - smoothstep(0.055, 0.075, np.abs(points[:, 0])))


OUTSIDE = -1.0


def coverage(ref, zones, points, cut):
    """
    How far inside each layer of a cut each point is, in metres (negative
    outside): (top, bottoms, shoes). Edges are cut where these cross zero.
    """
    j, spec = ref.j, CUTS[cut]
    zone, arm, leg, z = zones['zone'], zones['arm'], zones['leg'], points[:, 2]
    waist = j['pelvis'][2] + WAIST
    torso = (zone == 'torso') | (zone == 'neck')
    trunk = torso | (zone == 'leg')
    line = neckline(ref, points, cut) + (0.035 if spec.get('collar') else 0)
    body = np.minimum(line - z, z - (waist - spec['hem']))
    armpit = j['l-shoulder'][2] - 0.07
    if spec['sleeve'] > 0:
        top = np.where(trunk, body, np.where(zone == 'arm', (spec['sleeve'] - arm) * 0.28, OUTSIDE))
    else:
        # Straps: a band over each shoulder, about 3 cm wide.
        strap = 0.016 - np.abs(np.abs(points[:, 0]) - 0.088)
        armhole = np.where(zone == 'arm', zones['upper_arm'] - 0.065, np.maximum.reduce([zones['upper_arm'] - 0.065, armpit - z, strap]))
        top = np.where(trunk | (zone == 'arm'), np.minimum(body, armhole), OUTSIDE)
        side = np.minimum(np.maximum(zones['upper_arm'] - 0.065, armpit - z), (0.12 - arm) * 0.5)
        top = np.where(zone == 'arm', np.minimum(body, side), top)
    if spec.get('hood'):
        neck = j['neck']
        d = np.linalg.norm(points - np.array([0.0, neck[1] + 0.065, neck[2] - 0.03]), axis=1)
        hood = np.minimum.reduce([0.13 - d, points[:, 1] - (neck[1] - 0.01), neck[2] + 0.07 - z])
        top = np.where(zone == 'head', top, np.maximum(top, hood))
    # The bottoms stop just above the top's hem, so they can't show through it.
    rise = waist - spec['hem'] + 0.025
    bottoms = np.where(torso, rise - z, np.where(zone == 'leg', np.minimum((spec['legs'] - leg) * 0.4, rise - z), OUTSIDE))
    shoes = np.where(zone == 'leg', (leg - SHOES_FROM) * 0.4, OUTSIDE)
    return top, bottoms, shoes


def cut_faces(triangles, positions, field):
    """
    The faces inside a field, with their edge snapped to the field's zero:
    each outside vertex moves to where its edges to inside vertices cross
    zero. Returns (moved positions, faces).
    """
    inside = field > 0
    faces = triangles[inside[triangles].any(axis=1)]
    moved = positions.copy()
    if len(faces) == 0:
        return moved, faces
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    crossing = edges[~inside[edges[:, 0]] & inside[edges[:, 1]]]
    a, b = crossing[:, 0], crossing[:, 1]
    t = field[a] / (field[a] - field[b])
    points = positions[a] + (positions[b] - positions[a]) * t[:, None]
    total = np.zeros_like(positions)
    np.add.at(total, a, points)
    count = np.bincount(a, minlength=len(positions))
    snap = count > 0
    moved[snap] = total[snap] / count[snap, None]
    # Drop slivers whose corners all snapped onto the edge.
    keep = inside[faces].any(axis=1)
    return moved, faces[keep]


def outfit_pieces(ref, cut):
    """Full-resolution pieces of an outfit cut, cut from MakeHuman's tights (and skirt) helpers."""
    base, spec, j = ref.base, CUTS[cut], ref.j
    tris, _ = base.triangles('helper-tights')
    positions = ref.positions
    normals = vertex_normals(positions, tris)
    fields = [np.full(len(positions), OUTSIDE) for _ in range(3)]
    verts = np.unique(tris)
    for field, got in zip(fields, coverage(ref, ref.zones(positions[verts]), positions[verts], cut)):
        field[verts] = got
    top, bottoms, shoes = fields
    neck = j['neck']

    def shell(field, thickness, slot, shade=None):
        moved, faces = cut_faces(tris, positions, field)
        if len(faces) == 0:
            return None
        return Piece(moved + normals * np.reshape(thickness, (-1, 1)), faces, slot=slot, shade=shade)

    # The top: hood and collar as extra thickness, pocket and placket as shades.
    thickness = np.full(len(positions), spec['top'])
    shade = np.ones(len(positions))
    if spec.get('hood'):
        d = np.linalg.norm(positions - np.array([0.0, neck[1] + 0.065, neck[2] - 0.03]), axis=1)
        behind = smoothstep(neck[1] - 0.03, neck[1] + 0.01, positions[:, 1])
        bump = np.cos(np.clip(d / 0.13, 0, 1) * math.pi / 2) ** 2
        thickness += 0.05 * bump * behind
        shade -= 0.25 * behind * smoothstep(0.03, 0.11, d) * (d < 0.13)
        pocket = smoothstep(0.1, 0.09, np.abs(positions[:, 0])) * (positions[:, 1] < -0.05) * smoothstep(0.05, 0.04, np.abs(positions[:, 2] - (j['pelvis'][2] + 0.09)))
        shade -= 0.12 * pocket
    if spec.get('collar'):
        band = smoothstep(-0.004, 0.004, positions[:, 2] - neckline(ref, positions, cut))
        thickness += 0.005 * band
        shade -= 0.1 * band
        shade -= 0.14 * smoothstep(0.008, 0.005, np.abs(positions[:, 0])) * (positions[:, 1] < -0.04)
    pieces = [shell(top, thickness, 0, np.clip(shade, 0.5, 1))]
    if spec.get('skirt'):
        skirt_tris, _ = base.triangles('helper-skirt')
        skirt_normals = vertex_normals(positions, skirt_tris)
        moved, faces = cut_faces(skirt_tris, positions, positions[:, 2] - spec['skirt'])
        hem = smoothstep(spec['skirt'] + 0.04, spec['skirt'], moved[:, 2])
        pieces.append(Piece(moved + skirt_normals * 0.014, faces, slot=0, shade=1 - 0.15 * hem))
    pieces.append(shell(bottoms, spec['bottoms'], 1))
    moved, faces = cut_faces(tris, positions, shoes)
    sole = 1 - 0.45 * (moved[:, 2] < 0.022)
    shoe = moved + normals * 0.011
    shoe[:, 2] = np.maximum(shoe[:, 2], 0.0)
    pieces.append(Piece(shoe, faces, slot=2, shade=sole))
    return [p for p in pieces if p is not None]


SKIN_MARGIN = 0.03


def skin_field(ref):
    """
    How far each body vertex is from being covered by every cut (positive:
    left showing). Skin stays a margin under each garment's edge.
    """
    positions = ref.positions
    body = ref.base.group_vertices('body')
    points = positions[body]
    zones = ref.zones(points)
    covered = np.full(len(body), np.inf)
    for cut in CUTS:
        top, bottoms, shoes = coverage(ref, zones, points, cut)
        covered = np.minimum(covered, np.maximum.reduce([top, bottoms, shoes]))
    field = np.full(len(positions), OUTSIDE)
    field[body] = SKIN_MARGIN - covered
    return field, zones, body


def scalp(ref, positions):
    """How far inside the hairline each point is, in metres."""
    d = positions - ref.head_centre
    azimuth = np.abs(np.arctan2(d[:, 0], -d[:, 1]))  # 0 at the face, pi at the back
    line = np.interp(azimuth, [0, 0.55, 1.15, 1.6, 2.1, math.pi], [0.07, 0.065, 0.035, 0.04, -0.035, -0.06])
    return d[:, 2] - line


def hair_pieces(ref, style):
    """A hair style's full-resolution piece, grown from the scalp of the reference body."""
    positions, tris, normals = ref.positions, ref.tris, ref.normals
    c = ref.head_centre
    d = positions - c
    head = ref.zones(positions)['zone'] == 'head'
    hairline = np.where(head, scalp(ref, positions), OUTSIDE)
    inside = smoothstep(0.0, 0.012, hairline)
    top = smoothstep(0.02, 0.09, d[:, 2])
    behind = smoothstep(-0.02, 0.04, d[:, 1])
    noise = np.random.default_rng(len(style)).random(len(positions))
    # Hair lies flush at the hairline, so no lip stands off the forehead (it
    # read as the rim of a helmet), and thickens over the first 2.5 cm.
    edge = smoothstep(0.0, 0.025, hairline)
    crown = smoothstep(0.03, 0.11, d[:, 2]) * (1 - 0.5 * behind)
    azimuth = np.abs(np.arctan2(d[:, 0], -d[:, 1]))
    # Strands: shallow ridges running back from the hairline and down the
    # sides, which catch the light as hair does rather than a smooth shell.
    around = np.arctan2(d[:, 0], -d[:, 1])
    strands = 0.5 + 0.5 * np.sin(around * 23.0 + 6.0 * d[:, 2])
    field = hairline
    if style == 'crop':
        thickness = 0.006 * edge + 0.003 * crown * edge
        shade = 0.9 - 0.1 * noise
    elif style == 'short':
        thickness = (0.008 + 0.012 * top + 0.008 * crown) * edge
        shade = 0.93 - 0.12 * noise * (1 - top) - 0.06 * strands
    elif style == 'curly':
        thickness = (0.026 + 0.014 * top) * np.maximum(edge, 0.3) + 0.006 * noise
        shade = 0.82 + 0.18 * noise
    elif style in ('bob', 'long'):
        drop = 0.1 if style == 'bob' else 0.26
        # Bob: to the jaw all round the back. Long: behind the ears, a rounded fall that narrows down the back.
        if style == 'bob':
            hangs = np.minimum.reduce([0.04 - d[:, 2], d[:, 2] + drop, (azimuth - 1.25) * 0.08, 0.15 - np.abs(d[:, 0])])
        else:
            width = 0.11 - 0.25 * np.clip(-d[:, 2] - 0.1, 0, None)
            hangs = np.minimum.reduce([0.04 - d[:, 2], d[:, 2] + drop - 8 * d[:, 0] ** 2, (azimuth - 1.7) * 0.08, width - np.abs(d[:, 0])])
        field = np.maximum(hairline, np.where(ref.zones(positions)['zone'] == 'arm', OUTSIDE, hangs))
        thickness = np.where(hairline > 0, (0.008 + 0.014 * top + 0.01 * crown) * np.maximum(edge, 0.08), 0.009) + 0.016 * smoothstep(-0.07, -0.15, d[:, 2])
        thickness = thickness + 0.003 * strands
        # The hanging hair thins to its edge too (at the temples and the hem), rather than ending in a lip.
        thickness = thickness * np.maximum(smoothstep(0.0, 0.03, field), 0.06)
        shade = 0.92 + 0.08 * noise - 0.1 * strands - 0.15 * smoothstep(-0.02, -drop, d[:, 2])
    elif style == 'bun':
        thickness = (0.005 + 0.004 * top) * edge
        shade = 0.9 + 0.1 * noise - 0.06 * strands
    # Shaded as light falls on a head of hair: brightest on the crown, darker
    # under the sides and at the nape and the hairline, where it sits closest.
    shade = shade * (0.72 + 0.28 * smoothstep(-0.06, 0.09, d[:, 2])) * (0.85 + 0.15 * edge)
    snapped, faces = cut_faces(tris, positions, field)
    moved = snapped + normals * thickness[:, None]
    if style in ('bob', 'long'):
        # Below the crown, hair hangs straight down from the widest part of the head.
        lower = (snapped[:, 2] - c[2]) < 0.0
        widest = 0.085 + 0.012 * behind
        r = np.linalg.norm(moved[:, :2] - c[:2], axis=1)
        direction = (moved[:, :2] - c[:2]) / np.maximum(r, 1e-9)[:, None]
        moved[:, :2] += direction * np.where(lower, np.maximum(widest - r, 0), 0)[:, None]
        if style == 'bob':
            moved[:, :2] -= direction * (0.012 * smoothstep(-0.05, -0.1, snapped[:, 2] - c[2]))[:, None]
    head_weight = np.where(d[:, 2] > -0.06, 1.0, np.clip(1 + (d[:, 2] + 0.06) / 0.2, 0.2, 1))
    pieces = [Piece(moved, faces, slot=0, shade=np.clip(shade, 0.45, 1), head_weight=head_weight)]
    if style == 'bun':
        pieces.append(bun(c + np.array([0.0, 0.088, 0.055]), 0.045))
    return pieces



def bun(centre, radius):
    """A ball of hair: an ico sphere, slightly squashed."""
    t = (1 + 5 ** 0.5) / 2
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    for _ in range(2):
        cache, new = {}, []
        for a, b, cc in faces:
            def mid(i, k):
                key = (min(i, k), max(i, k))
                if key not in cache:
                    m = verts[i] + verts[k]
                    verts.append(m / np.linalg.norm(m))
                    cache[key] = len(verts) - 1
                return cache[key]
            ab, bc, ca = mid(a, b), mid(b, cc), mid(cc, a)
            new += [(a, ab, ca), (b, bc, ab), (cc, ca, bc), (ab, bc, ca)]
        faces = new
    points = np.array(verts) * radius * np.array([1.0, 0.9, 0.85]) + centre
    shade = 0.82 + 0.18 * np.clip(points[:, 2] - centre[2] + radius, 0, 2 * radius) / (2 * radius)
    return Piece(points, np.array(faces), slot=0, shade=shade, head_weight=np.ones(len(points)))


def body_pieces(ref, inset=0.006, close_mouth=False):
    """The exposed skin (limbs `inset` in, under the sleeves and legs), and the eyes."""
    field, zones, body = skin_field(ref)
    positions = ref.positions.copy()
    limb = ((zones['zone'] == 'arm') & (zones['arm'] < 1.95)) | ((zones['zone'] == 'leg') & (zones['leg'] < 1.9))
    positions[body[limb]] -= ref.normals[body[limb]] * inset
    if close_mouth:
        # Pull the mouth's inside (it runs back into the throat) up behind the
        # lips, so a heavy decimation can't open a dark hole there.
        upper = ref.positions[ref.base.group_vertices('helper-upper-teeth')]
        lower = ref.positions[ref.base.group_vertices('helper-lower-teeth')]
        mz = (upper[:, 2].min() + lower[:, 2].max()) / 2
        at = positions[body]
        lips = body[(np.abs(at[:, 0]) < 0.01) & (np.abs(at[:, 2] - mz) < 0.012)]
        front = positions[lips, 1].min()
        cavity = body[(np.abs(at[:, 0]) < 0.028) & (np.abs(at[:, 2] - mz) < 0.016)
                      & (at[:, 1] > front + 0.012) & (at[:, 1] < front + 0.17)]
        positions[cavity, 1] = front + 0.006
        positions[cavity, 2] = mz + (positions[cavity, 2] - mz) * 0.3
    moved, faces = cut_faces(ref.tris, positions, field)
    zones_moved = ref.zones(moved)
    head = zones_moved['zone'] == 'head'
    front = smoothstep(0.02, -0.04, moved[:, 1] - ref.head_centre[1])
    # Hands keep their fingers' shape: decimated freely, they collapse into spikes.
    hands = (zones_moved['zone'] == 'arm') & (zones_moved['arm'] >= 2.0)
    preserve = np.round(np.clip(np.maximum(head * (0.35 + 0.65 * front), 0.6 * hands), 0, 1) * 4) / 4
    skin = Piece(moved, faces, slot=0)
    preserve = preserve[np.unique(faces)]
    eye_tris = np.concatenate([ref.base.triangles('helper-l-eye')[0], ref.base.triangles('helper-r-eye')[0]])
    white = np.zeros(len(positions))
    shade = np.ones(len(positions))
    eye_verts = np.unique(eye_tris)
    for s in ('l', 'r'):
        centre = ref.j[f'{s}-eye']
        look = ref.j[f'{s}-eye-target'] - centre
        look /= np.linalg.norm(look)
        to = ref.positions - centre
        cos = (to @ look) / np.maximum(np.linalg.norm(to, axis=1), 1e-9)
        eye = np.zeros(len(positions), dtype=bool)
        eye[eye_verts] = True
        eye &= np.sign(ref.positions[:, 0]) == (1 if s == 'l' else -1)
        white[eye] = 1
        shade[eye] = 0.92 - 0.12 * (cos[eye] < 0.5)
    eyes = Piece(ref.positions, eye_tris, slot=0, shade=shade, white=white)
    return skin, preserve, eyes



# --------------------------------------------------------------- Face map.
FACE_MAP = 256
FACE_BOX = 0.2  # metres across the face map


def face_uv(ref):
    """
    UVs for the body: the front of the head projected straight on to the
    face map; everything else on its neutral edge.
    """
    j = ref.j
    centre = np.array([0.0, j['l-eye'][2] - 0.035])

    def uv(points):
        u = 0.5 + (points[:, 0] - centre[0]) / FACE_BOX
        v = 0.5 + (points[:, 2] - centre[1]) / FACE_BOX
        zones = ref.zones(points)
        head = zones['zone'] == 'head'
        front = points[:, 1] < ref.head_centre[1] - 0.03
        on_face = head & front
        out = np.stack([u, v], axis=1)
        out[~on_face & head, 0] = np.where(points[~on_face & head, 0] >= 0, 1.0, 0.0)
        out[~head] = [0.5, 0.0]
        return np.clip(out, 0, 1)

    return uv


def face_map(ref):
    """
    The face map (RGB, 8 bits, opaque): R shade, G hair (brows), B lips.
    Soft and simple on purpose: from the Booth a face should read as a face,
    and up close it shouldn't pretend to be skin.
    """
    j = ref.j
    n = FACE_MAP
    centre = np.array([0.0, j['l-eye'][2] - 0.035])
    xs = centre[0] + (np.arange(n) + 0.5) / n * FACE_BOX - FACE_BOX / 2
    zs = centre[1] + (np.arange(n) + 0.5) / n * FACE_BOX - FACE_BOX / 2
    x, z = np.meshgrid(xs, zs)
    shade = np.ones_like(x)
    hair = np.zeros_like(x)
    lips = np.zeros_like(x)

    def ellipse(cx, cz, rx, rz, soft):
        d = np.sqrt(((x - cx) / rx) ** 2 + ((z - cz) / rz) ** 2)
        return smoothstep(1 + soft, 1 - soft, d)

    # The eyeball's own centre: the eye joint sits a few millimetres above it.
    eye = ref.positions[ref.base.group_vertices('helper-l-eye')].mean(axis=0)
    for s in (1, -1):
        ex, ez = s * abs(eye[0]), eye[2]
        # Eye sockets a little darker, lids and lash line darker still.
        shade -= 0.1 * ellipse(ex, ez + 0.002, 0.024, 0.016, 0.5)
        lash = ellipse(ex, ez + 0.004, 0.0155, 0.0055, 0.25) - ellipse(ex, ez + 0.0015, 0.0145, 0.0042, 0.25)
        shade -= 0.45 * np.clip(lash, 0, 1)
        # Iris and pupil, painted where the eyeballs project; the lids hide their edges.
        shade -= 0.62 * ellipse(ex, ez, 0.0058, 0.0058, 0.2) + 0.2 * ellipse(ex, ez, 0.0024, 0.0024, 0.3)
        # Brows: an arch above each eye, thicker towards the nose.
        bx = (x - ex) * s
        arch = ez + 0.017 + 0.003 * np.cos(np.clip((bx - 0.004) / 0.02, -1.5, 1.5)) - 0.002 * np.clip(bx / 0.02, -1, 1)
        thick = 0.0022 + 0.001 * np.clip(-bx / 0.012, 0, 1)
        brow = smoothstep(thick + 0.0012, thick - 0.0012, np.abs(z - arch)) * smoothstep(-0.016, -0.011, bx) * smoothstep(0.026, 0.019, bx)
        hair = np.maximum(hair, 0.9 * brow)
    # The mouth line: between the upper and lower teeth (the mouth joint sits under the nose).
    upper = ref.positions[ref.base.group_vertices('helper-upper-teeth')]
    lower = ref.positions[ref.base.group_vertices('helper-lower-teeth')]
    mz = (upper[:, 2].min() + lower[:, 2].max()) / 2
    lip_shape = ellipse(0.0, mz, 0.025, 0.0105, 0.35)
    lips = np.maximum(lips, lip_shape)
    shade -= 0.35 * ellipse(0.0, mz, 0.022, 0.0016, 0.5)
    # Nostrils and the shadow under the nose.
    nose_z = mz + 0.022
    for s in (1, -1):
        shade -= 0.2 * ellipse(s * 0.008, nose_z, 0.0045, 0.0025, 0.5)
    rgba = np.stack([np.clip(shade, 0, 1), np.clip(hair, 0, 1), np.clip(lips, 0, 1), np.ones_like(x)], axis=-1)
    return np.round(rgba * 255).astype(np.uint8)[::-1]  # rows top-down for the PNG


def build_parts(ref):
    """Every part, at both levels of detail."""
    parts = {}
    uv = face_uv(ref)
    for lod in LODS:
        # The far body is coarser, so its limbs sit a little deeper under the clothes.
        skin, preserve, eyes = body_pieces(ref, inset=0.006 if lod == 'near' else 0.01, close_mouth=False)
        parts[('body', 'body', lod)] = Part(ref, 'body', 'body', lod, [(skin, TARGETS['body'][lod], preserve), (eyes, TARGETS['eyes'][lod], None)], uv=uv)
    for cut in CUTS:
        pieces = outfit_pieces(ref, cut)
        total = sum(len(p.triangles) for p in pieces)
        for i, lod in enumerate(LODS):
            target = TARGETS['outfit'][cut][i]
            parts[('outfit', cut, lod)] = Part(ref, 'outfit', cut, lod, [(p, max(12, round(target * len(p.triangles) / total)), None) for p in pieces])
    for style in HAIR_STYLES:
        pieces = hair_pieces(ref, style)
        total = sum(len(p.triangles) for p in pieces)
        for i, lod in enumerate(LODS):
            target = TARGETS['hair'][style][i]
            parts[('hair', style, lod)] = Part(ref, 'hair', style, lod, [(p, max(12, round(target * len(p.triangles) / total)), None) for p in pieces])
    return parts
