"""
The crowd's bodies (app issue #156, ADR-0054): MakeHuman's CC0 base mesh
(hm08), shaped by its CC0 macro targets, fitted to one shared skeleton.

Everything here is numpy on the base mesh's vertices, so every body has the
same topology: vertex k is the same point of anatomy on every body. Parts
(crowd_parts.py) are built once, on the reference body, and fitted to each
body through that correspondence.

Only MakeHuman's data is used (the base mesh and the macro targets, both
released as CC0 in September 2020). Its program code (AGPL) and its rig and
weights files (marked AGPL) are not: the skeleton is defined below from the
base mesh's own joint helpers, and the weights are computed here.
"""

import os
import re

import numpy as np

# Blender metres from MakeHuman's decimetres, Y-up, facing +Z: x right,
# -y forward (towards the Booth, +Z in glTF), z up.
DECIMETRES = 0.1


def to_blender(points):
    return np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1) * DECIMETRES


class Base:
    """The hm08 base mesh: vertices, faces by group, UVs and joint helpers."""

    def __init__(self, path):
        positions, uvs = [], []
        faces = {}
        group = None
        with open(path) as obj:
            for line in obj:
                if line.startswith('v '):
                    positions.append([float(x) for x in line.split()[1:4]])
                elif line.startswith('vt '):
                    uvs.append([float(x) for x in line.split()[1:3]])
                elif line.startswith('g '):
                    group = line.split()[1]
                elif line.startswith('f '):
                    corners = [corner.split('/') for corner in line.split()[1:]]
                    faces.setdefault(group, []).append(([int(c[0]) - 1 for c in corners], [int(c[1]) - 1 for c in corners]))
        self.positions = to_blender(np.array(positions, dtype=np.float64))
        self.uvs = np.array(uvs, dtype=np.float64)
        self.faces = faces
        # Each joint helper is a small cube around a joint centre.
        self.joint_vertices = {name[len('joint-'):]: np.array(sorted({v for f, _ in polys for v in f})) for name, polys in faces.items() if name.startswith('joint-')}

    def triangles(self, group):
        """A group's faces as triangles: (vertex indices, uv indices), fanned."""
        tris, tri_uvs = [], []
        for verts, uv in self.faces[group]:
            for i in range(1, len(verts) - 1):
                tris.append((verts[0], verts[i], verts[i + 1]))
                tri_uvs.append((uv[0], uv[i], uv[i + 1]))
        return np.array(tris, dtype=np.int64), np.array(tri_uvs, dtype=np.int64)

    def group_vertices(self, group):
        return np.array(sorted({v for f, _ in self.faces[group] for v in f}), dtype=np.int64)


# ------------------------------------------------------------------ Targets.
ANCESTRIES = ('african', 'asian', 'caucasian')
SEXES = ('female', 'male')
AGES = (('child', 11.0), ('young', 25.0), ('old', 90.0))
LEVELS = ('min', 'average', 'max')


def target_names():
    """Every macro target a body is blended from (no babies, no height targets)."""
    names = []
    for sex in SEXES:
        for age, _ in AGES:
            names += [f'{ancestry}-{sex}-{age}' for ancestry in ANCESTRIES]
            names += [f'universal-{sex}-{age}-{m}muscle-{w}weight' for m in LEVELS for w in LEVELS]
    return names


def load_targets(folder, vertex_count):
    """
    The macro targets as dense offsets (Blender metres), cached as an .npz
    beside the text files so later builds load them in milliseconds.
    """
    cache = os.path.join(folder, 'targets.npz')
    names = target_names()
    if os.path.exists(cache):
        data = np.load(cache)
        if all(name in data.files for name in names):
            return {name: data[name] for name in names}
    targets = {}
    for name in names:
        dense = np.zeros((vertex_count, 3), dtype=np.float32)
        with open(os.path.join(folder, f'{name}.target')) as text:
            rows = [line.split() for line in text if line.strip() and not line.startswith('#')]
        if rows:
            table = np.array(rows, dtype=np.float64)
            dense[table[:, 0].astype(np.int64)] = to_blender(table[:, 1:4])
        targets[name] = dense
    np.savez_compressed(cache, **targets)
    return targets


def piecewise(value, stops):
    """Weights of the two stops either side of `value` (clamped), as {name: weight}."""
    names = [name for name, _ in stops]
    points = [point for _, point in stops]
    if value <= points[0]:
        return {names[0]: 1.0}
    if value >= points[-1]:
        return {names[-1]: 1.0}
    for i in range(len(points) - 1):
        if points[i] <= value <= points[i + 1]:
            t = (value - points[i]) / (points[i + 1] - points[i])
            return {names[i]: 1 - t, names[i + 1]: t}
    raise AssertionError


def morph(base, targets, spec):
    """
    A body's vertices: the base mesh plus its macro targets, each weighted by
    how near the body's sex, age, muscle, weight and ancestry are to it
    (multilinear between the targets' corners). Feet on the ground at z = 0.
    """
    sexes = {'female': 1 - spec['sex'], 'male': spec['sex']}
    ages = piecewise(spec['age'], AGES)
    muscles = piecewise(spec['muscle'], (('min', 0.0), ('average', 0.5), ('max', 1.0)))
    weights = piecewise(spec['weight'], (('min', 0.0), ('average', 0.5), ('max', 1.0)))
    offset = np.zeros_like(base.positions)
    for sex, ws in sexes.items():
        for age, wa in ages.items():
            if ws * wa == 0:
                continue
            for ancestry, wr in spec['ancestry'].items():
                offset += ws * wa * wr * targets[f'{ancestry}-{sex}-{age}']
            for muscle, wm in muscles.items():
                for weight, ww in weights.items():
                    offset += ws * wa * wm * ww * targets[f'universal-{sex}-{age}-{muscle}muscle-{weight}weight']
    positions = base.positions + offset
    ground = positions[base.joint_vertices['ground']].mean(axis=0)
    return positions - np.array([0.0, 0.0, ground[2]])


def joints(base, positions):
    """Each joint helper's centre."""
    return {name: positions[idx].mean(axis=0) for name, idx in base.joint_vertices.items()}


# ----------------------------------------------------------------- Skeleton.
# The shared skeleton: (bone, parent, head joint, tail joint). Names use
# lower-case letters, digits and dashes, which three.js keeps (ADR-0048).
# Bones marked as props carry no weight: the app reads their matrices to put
# phones and lighters in the hands and headphones on the head (ADR-0054).
def _sided():
    bones = []
    for s in ('l', 'r'):
        bones += [
            (f'clavicle-{s}', 'upper-chest', f'{s}-clavicle', f'{s}-shoulder'),
            (f'upper-arm-{s}', f'clavicle-{s}', f'{s}-shoulder', f'{s}-elbow'),
            (f'forearm-{s}', f'upper-arm-{s}', f'{s}-elbow', f'{s}-hand'),
            (f'hand-{s}', f'forearm-{s}', f'{s}-hand', f'{s}-finger-3-1'),
            (f'fingers-{s}', f'hand-{s}', f'{s}-finger-3-1', f'{s}-finger-3-4'),
            (f'thumb-{s}', f'hand-{s}', f'{s}-finger-1-2', f'{s}-finger-1-4'),
            (f'thigh-{s}', 'hips', f'{s}-upper-leg', f'{s}-knee'),
            (f'shin-{s}', f'thigh-{s}', f'{s}-knee', f'{s}-ankle'),
            (f'foot-{s}', f'shin-{s}', f'{s}-ankle', f'{s}-foot-1'),
            (f'toes-{s}', f'foot-{s}', f'{s}-foot-1', f'{s}-foot-2'),
        ]
    return bones


DEFORM_BONES = [
    ('hips', None, 'pelvis', 'spine-3'),
    ('spine', 'hips', 'spine-3', 'spine-2'),
    ('chest', 'spine', 'spine-2', 'spine-1'),
    ('upper-chest', 'chest', 'spine-1', 'neck'),
    ('neck', 'upper-chest', 'neck', 'head'),
    ('head', 'neck', 'head', 'head-2'),
] + _sided()
PROP_BONES = ('prop-hand-l', 'prop-hand-r', 'prop-head')
SIDES = {name: name[-1] for name, *_ in DEFORM_BONES if re.search(r'-[lr]$', name)}


class Skeleton:
    """
    Bone heads and tails, from a body's joints. Prop bones: a grip in each
    palm, its tail along the fingers, and a mount at the centre of the head
    between the ears, its tail straight up.
    """

    def __init__(self, joint_positions):
        j = joint_positions
        self.names = [name for name, *_ in DEFORM_BONES] + list(PROP_BONES)
        self.parents = {name: parent for name, parent, *_ in DEFORM_BONES}
        self.heads, self.tails = {}, {}
        for name, _, head, tail in DEFORM_BONES:
            self.heads[name], self.tails[name] = j[head].copy(), j[tail].copy()
        for s in ('l', 'r'):
            knuckle, wrist, thumb = j[f'{s}-finger-3-1'], j[f'{s}-hand'], j[f'{s}-finger-1-2']
            grip = (knuckle + wrist) / 2 * 0.6 + thumb * 0.4
            along = knuckle - wrist
            self.heads[f'prop-hand-{s}'], self.tails[f'prop-hand-{s}'] = grip, grip + along / np.linalg.norm(along) * 0.08
            self.parents[f'prop-hand-{s}'] = f'hand-{s}'
        ears = np.array([0.0, (j['head'][1] + j['head-2'][1]) / 2, (j['l-eye'][2] + j['head'][2]) / 2])
        self.heads['prop-head'], self.tails['prop-head'] = ears, ears + np.array([0.0, 0.0, 0.1])
        self.parents['prop-head'] = 'head'
        self.height = float(j['head-2'][2])

    def deform_names(self):
        return [name for name, *_ in DEFORM_BONES]


# ------------------------------------------------------------------ Weights.
def _segment_distance(points, heads, tails):
    """Distance from each point to each bone's segment, and where along it (0 to 1)."""
    along = tails - heads
    length2 = np.maximum((along * along).sum(axis=1), 1e-12)
    t = np.clip(((points[:, None, :] - heads[None]) * along[None]).sum(axis=2) / length2[None], 0, 1)
    nearest = heads[None] + t[..., None] * along[None]
    return np.linalg.norm(points[:, None, :] - nearest, axis=2), t


def neighbours(vertex_count, triangles):
    """Each vertex's neighbours along the mesh's edges, as (order, starts, counts) for reduceat."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.unique(np.sort(np.concatenate([edges, edges[:, ::-1]]), axis=1), axis=0)
    both = np.concatenate([edges, edges[:, ::-1]])
    both = both[np.argsort(both[:, 0], kind='stable')]
    counts = np.bincount(both[:, 0], minlength=vertex_count)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return both[:, 1], starts, counts


def above_jaw(points, joint_positions, margin=0.0):
    """
    Whether each point is above the line from under the chin to the base of
    the skull: the part of the head that moves as one.
    """
    jaw, head = joint_positions['jaw'], joint_positions['head']
    ya, za = jaw[1], jaw[2] - 0.02
    yb, zb = head[1] + 0.08, head[2] - 0.03
    line = za + (points[:, 1] - ya) * (zb - za) / (yb - ya)
    return points[:, 2] > line + margin


def skin_weights(positions, body_vertices, triangles, skeleton, joint_positions, iterations=40):
    """
    Bone weights for the body's surface: each vertex starts on the bone whose
    segment is nearest (a limb's bones only on its own side; the face and
    skull on the head), then the weights diffuse along the mesh's edges so
    joints bend smoothly, and each vertex keeps its four strongest. Returns
    (vertex count, bones) with rows summing to 1 on the body and 0 elsewhere.
    """
    names = skeleton.deform_names()
    head = names.index('head')
    heads = np.array([skeleton.heads[n] for n in names])
    tails = np.array([skeleton.tails[n] for n in names])
    points = positions[body_vertices]
    distance, _ = _segment_distance(points, heads, tails)
    for b, name in enumerate(names):
        side = SIDES.get(name)
        if side == 'l':
            distance[points[:, 0] < -0.01, b] = np.inf
        elif side == 'r':
            distance[points[:, 0] > 0.01, b] = np.inf
    distance[:, head] = np.inf
    nearest = np.argmin(distance, axis=1)
    nearest[above_jaw(points, joint_positions)] = head
    weights = np.zeros((len(positions), len(names)))
    weights[body_vertices, nearest] = 1
    order, starts, counts = neighbours(len(positions), triangles)
    has = counts > 0
    for _ in range(iterations):
        summed = np.zeros_like(weights)
        summed[has] = np.add.reduceat(weights[order], starts[has], axis=0)
        weights[has] = (weights[has] + summed[has]) / (1 + counts[has, None])
    # The face and skull stay rigid, so faces don't smear on a nod.
    rigid = np.zeros(len(positions), dtype=bool)
    rigid[body_vertices] = above_jaw(points, joint_positions, margin=0.015)
    weights[rigid] = 0
    weights[rigid, head] = 1
    return top_four(weights)


def top_four(weights):
    weights = weights.copy()
    if weights.shape[1] > 4:
        cut = np.argsort(weights, axis=1)[:, :-4]
        np.put_along_axis(weights, cut, 0, axis=1)
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def spread_weights(weights, positions, sources, targets):
    """Gives each vertex in `targets` the weights of its nearest vertex in `sources`."""
    from mathutils.kdtree import KDTree

    tree = KDTree(len(sources))
    for i, v in enumerate(sources):
        tree.insert(positions[v], i)
    tree.balance()
    weights = weights.copy()
    for v in targets:
        _, i, _ = tree.find(positions[v])
        weights[v] = weights[sources[i]]
    return weights


# ------------------------------------------------------------------- Refit.
def refit(positions, weights, own, shared):
    """
    Moves a body onto the shared skeleton. Each vertex follows its bones:
    along each bone, the move blends from the head joint's to the tail
    joint's, weighted by the vertex's skin weights. Afterwards the body's
    joints sit on the shared skeleton's, so one set of baked bone matrices
    animates every body.
    """
    names = shared.deform_names()
    heads = np.array([own.heads[n] for n in names])
    tails = np.array([own.tails[n] for n in names])
    head_moves = np.array([shared.heads[n] - own.heads[n] for n in names])
    tail_moves = np.array([shared.tails[n] - own.tails[n] for n in names])
    _, t = _segment_distance(positions, heads, tails)
    moves = head_moves[None] + t[..., None] * (tail_moves - head_moves)[None]
    return positions + (weights[..., None] * moves).sum(axis=1)
