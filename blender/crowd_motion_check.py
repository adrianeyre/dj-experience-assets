"""
The Music Moment clips' interpenetration check (app issue #211): every
body, with every hair style it has, is skinned from the baked texture at
every frame of each Music Moment clip, and the triangles of body regions
that must never meet are tested against each other (Blender's BVH overlap):
a forearm or hand against the head and hair, the other arm or the torso;
an upper arm against the head; a hand against its thigh or shin; one shin
and foot against the other. The rest pose has no such overlaps on any body,
so any found is the motion's fault. Returns problems.
"""

import numpy as np
from mathutils.bvhtree import BVHTree

REGIONS = {
    'left forearm and hand': ('forearm-l', 'hand-l', 'fingers-l', 'thumb-l'),
    'right forearm and hand': ('forearm-r', 'hand-r', 'fingers-r', 'thumb-r'),
    'left upper arm': ('upper-arm-l',),
    'right upper arm': ('upper-arm-r',),
    'head and hair': ('head', 'neck'),
    'torso': ('hips', 'spine', 'chest', 'upper-chest'),
    'left thigh': ('thigh-l',),
    'right thigh': ('thigh-r',),
    'left shin and foot': ('shin-l', 'foot-l', 'toes-l'),
    'right shin and foot': ('shin-r', 'foot-r', 'toes-r'),
}
PAIRS = [
    ('left forearm and hand', 'head and hair'), ('right forearm and hand', 'head and hair'),
    ('left upper arm', 'head and hair'), ('right upper arm', 'head and hair'),
    ('left forearm and hand', 'right forearm and hand'),
    ('left forearm and hand', 'right upper arm'), ('right forearm and hand', 'left upper arm'),
    ('left forearm and hand', 'torso'), ('right forearm and hand', 'torso'),
    ('left forearm and hand', 'left thigh'), ('right forearm and hand', 'right thigh'),
    ('left forearm and hand', 'left shin and foot'), ('right forearm and hand', 'right shin and foot'),
    ('left shin and foot', 'right shin and foot'),
]
G = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # Blender to glTF


def _skin(positions, joints, weights, m):
    posed = np.zeros_like(positions)
    for k in range(joints.shape[1]):
        mk = m[joints[:, k]]
        posed += weights[:, k:k + 1] * (np.einsum('vij,vj->vi', mk[..., :3], positions) + mk[..., 3])
    return posed


def _played(rows):
    """Baked rows (F, B * 3, 4) float16 in glTF space to Blender-space matrices (F, B, 3, 4)."""
    m = rows.astype(np.float64).reshape(rows.shape[0], -1, 3, 4)
    out = np.zeros_like(m)
    out[..., :3] = G.T @ m[..., :3] @ G
    out[..., 3] = m[..., 3] @ G
    return out


def _tree(positions, triangles):
    return BVHTree.FromPolygons(positions.tolist(), triangles.tolist(), all_triangles=True)


def collisions(names, texture, catalogue, people, parts, group='moment'):
    """
    names: the skeleton's bones in texture order; people: [(id, {(kind, name,
    lod): (positions, normals)})]; parts: the Parts. Checks the near level
    of detail of every body and hair style. Returns problems.
    """
    body = parts[('body', 'body', 'near')]
    joints, weights = body.joints.astype(int), body.weights.astype(np.float64)
    dominant = joints[np.arange(len(joints)), np.argmax(weights, axis=1)][body.triangles]
    region_tris = {region: body.triangles[np.isin(dominant, [names.index(b) for b in bones]).all(axis=1)] for region, bones in REGIONS.items()}
    problems = []
    for entry in catalogue.values():
        if entry['group'] != group or 'timing' in entry:
            continue
        m = _played(texture[entry['row']:entry['row'] + entry['frames']])
        found = {}
        for person, meshes in people:
            styles = sorted(name for kind, name, lod in meshes if kind == 'hair' and lod == 'near')
            for frame in range(len(m)):
                posed = _skin(meshes[('body', 'body', 'near')][0], joints, weights, m[frame])
                trees = {region: _tree(posed, tris) for region, tris in region_tris.items() if region != 'head and hair'}
                for style in styles:
                    hair = parts[('hair', style, 'near')]
                    hair_posed = _skin(meshes[('hair', style, 'near')][0], hair.joints.astype(int), hair.weights.astype(np.float64), m[frame])
                    trees['head and hair'] = _tree(np.concatenate([posed, hair_posed]), np.concatenate([region_tris['head and hair'], hair.triangles + len(posed)]))
                    for a, b in PAIRS:
                        if trees[a].overlap(trees[b]):
                            found.setdefault((a, b), (person, style, frame))
        for (a, b), (person, style, frame) in found.items():
            problems.append(f'{entry["id"]}: the {a} goes into the {b} (first on {person} with {style} hair, frame {frame})')
    return problems
