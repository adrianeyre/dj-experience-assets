"""
Writes the crowd as one uncompressed GLB, ready for the compression pipeline.

Written directly rather than through Blender's exporter, so the file is
exactly what the app needs and the same seed gives the same bytes: one skin
on one skeleton for every mesh, and the data every body shares (indices,
joints, weights, UVs and tint masks of a part) written once.
"""

import json
import struct

import numpy as np
from mathutils import Matrix

ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
FLOAT, UNSIGNED_BYTE, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5121, 5123, 5125


def to_gltf(points):
    """Blender (x right, y back, z up) to glTF (x right, y up, z towards the viewer)."""
    points = np.asarray(points, dtype=np.float64)
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


class Writer:
    def __init__(self):
        self.gltf = {
            'asset': {'version': '2.0', 'generator': 'dj-experience-assets blender/crowd.py'},
            'scene': 0,
            'scenes': [{'name': 'crowd', 'nodes': []}],
            'nodes': [],
            'meshes': [],
            'materials': [],
            'accessors': [],
            'bufferViews': [],
            'buffers': [{'byteLength': 0}],
        }
        self.blob = bytearray()

    def _view(self, data, target=None):
        while len(self.blob) % 4:
            self.blob.append(0)
        view = {'buffer': 0, 'byteOffset': len(self.blob), 'byteLength': len(data)}
        if target:
            view['target'] = target
        self.blob += data
        self.gltf['bufferViews'].append(view)
        return len(self.gltf['bufferViews']) - 1

    def accessor(self, array, kind, component, normalized=False, target=ARRAY_BUFFER, bounds=False):
        array = np.ascontiguousarray(array)
        view = self._view(array.tobytes(), target)
        count = array.shape[0] if kind != 'SCALAR' else array.size
        accessor = {'bufferView': view, 'componentType': component, 'count': int(count), 'type': kind}
        if normalized:
            accessor['normalized'] = True
        if bounds:
            accessor['min'] = [float(x) for x in array.min(axis=0)]
            accessor['max'] = [float(x) for x in array.max(axis=0)]
        self.gltf['accessors'].append(accessor)
        return len(self.gltf['accessors']) - 1

    def node(self, node):
        self.gltf['nodes'].append(node)
        return len(self.gltf['nodes']) - 1

    def material(self, material):
        self.gltf['materials'].append(material)
        return len(self.gltf['materials']) - 1

    def image(self, png, name):
        view = self._view(png)
        self.gltf.setdefault('images', []).append({'bufferView': view, 'mimeType': 'image/png', 'name': name})
        self.gltf.setdefault('samplers', [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}])
        self.gltf.setdefault('textures', []).append({'source': len(self.gltf['images']) - 1, 'sampler': 0, 'name': name})
        return len(self.gltf['textures']) - 1

    def write(self, path):
        while len(self.blob) % 4:
            self.blob.append(0)
        self.gltf['buffers'][0]['byteLength'] = len(self.blob)
        text = json.dumps(self.gltf, separators=(',', ':')).encode()
        text += b' ' * (-len(text) % 4)
        with open(path, 'wb') as out:
            out.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(self.blob)))
            out.write(struct.pack('<II', len(text), 0x4E4F534A) + text)
            out.write(struct.pack('<II', len(self.blob), 0x004E4942) + bytes(self.blob))


def bone_matrices(skeleton):
    """Each bone's rest matrix in glTF space: at its head, its Y axis along the bone."""
    world = {}
    for name in skeleton.names:
        head, tail = to_gltf(skeleton.heads[name]), to_gltf(skeleton.tails[name])
        y = tail - head
        y /= np.linalg.norm(y)
        reference = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = np.cross(y, reference)
        x /= np.linalg.norm(x)
        z = np.cross(x, y)
        matrix = np.identity(4)
        matrix[:3, 0], matrix[:3, 1], matrix[:3, 2], matrix[:3, 3] = x, y, z, head
        world[name] = matrix
    return world


def png(rgba):
    """An RGBA image (rows top-down, uint8) as PNG bytes."""
    import zlib

    height, width, _ = rgba.shape
    raw = b''.join(b'\x00' + rgba[row].tobytes() for row in range(height))

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xFFFFFFFF)

    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')


def write_crowd(path, skeleton, parts, people, face_rgba):
    """
    people: [(body id, {(kind, name, lod): (positions, normals)})], in Blender
    space. Nodes: `crowd` holds the skeleton (from `hips`) and one skinned
    mesh node per body, part and level of detail, named
    `<body>-<kind>[-<name>]-<lod>`.
    """
    w = Writer()
    root = w.node({'name': 'crowd', 'children': []})
    w.gltf['scenes'][0]['nodes'].append(root)

    # The skeleton.
    world = bone_matrices(skeleton)
    index = {}
    for name in skeleton.names:
        parent = skeleton.parents.get(name)
        local = world[name] if parent is None else np.linalg.inv(world[parent]) @ world[name]
        m = Matrix(local.tolist())
        translation, rotation, _ = m.decompose()
        node = {'name': name, 'translation': [round(float(v), 6) for v in translation], 'rotation': [round(float(v), 7) for v in (rotation.x, rotation.y, rotation.z, rotation.w)]}
        index[name] = w.node(node)
    for name in skeleton.names:
        parent = skeleton.parents.get(name)
        if parent is None:
            w.gltf['nodes'][root]['children'].append(index[name])
        else:
            w.gltf['nodes'][index[parent]].setdefault('children', []).append(index[name])
    inverse = np.stack([np.linalg.inv(world[n]).T.astype(np.float32) for n in skeleton.names])
    deform = skeleton.deform_names()
    w.gltf['skins'] = [{
        'name': 'crowd',
        'skeleton': index[skeleton.names[0]],
        'joints': [index[n] for n in skeleton.names],
        'inverseBindMatrices': w.accessor(inverse.reshape(-1, 16), 'MAT4', FLOAT, target=None),
    }]

    # Materials: skin (with the face map), cloth and hair.
    face = w.image(png(face_rgba), 'crowd-face')
    materials = {
        'body': w.material({'name': 'crowd-skin', 'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 0.6}, 'occlusionTexture': {'index': face}}),
        'outfit': w.material({'name': 'crowd-cloth', 'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 0.85}}),
        'hair': w.material({'name': 'crowd-hair', 'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 0.55}, 'doubleSided': True}),
    }

    # What every body shares, per part and level of detail.
    shared = {}
    for key, part in parts.items():
        # The skin's joints index the skeleton; deform bones come first, in order.
        joints = np.array([[skeleton.names.index(deform[j]) for j in row] for row in part.joints], dtype=np.uint8)
        weights = np.round(part.weights * 255).astype(np.int64)
        weights[:, 0] += 255 - weights.sum(axis=1)
        attributes = {
            'JOINTS_0': w.accessor(joints, 'VEC4', UNSIGNED_BYTE),
            'WEIGHTS_0': w.accessor(weights.astype(np.uint8), 'VEC4', UNSIGNED_BYTE, normalized=True),
            'COLOR_0': w.accessor(part.colour, 'VEC4', UNSIGNED_BYTE, normalized=True),
        }
        if part.uv is not None:
            uv = part.uv.copy()
            uv[:, 1] = 1 - uv[:, 1]
            attributes['TEXCOORD_0'] = w.accessor(uv.astype(np.float32), 'VEC2', FLOAT)
        large = len(part.reference) > 65535
        indices = w.accessor(part.triangles.reshape(-1).astype(np.uint32 if large else np.uint16), 'SCALAR', UNSIGNED_INT if large else UNSIGNED_SHORT, target=ELEMENT_ARRAY_BUFFER)
        shared[key] = (attributes, indices)

    for body_id, meshes in people:
        for key, (positions, normals) in meshes.items():
            kind, name, lod = key
            attributes, indices = shared[key]
            label = f'{body_id}-{kind}-{lod}' if kind == 'body' else f'{body_id}-{kind}-{name}-{lod}'
            primitive = {
                'attributes': {
                    'POSITION': w.accessor(to_gltf(positions).astype(np.float32), 'VEC3', FLOAT, bounds=True),
                    'NORMAL': w.accessor(to_gltf(normals).astype(np.float32), 'VEC3', FLOAT),
                    **attributes,
                },
                'indices': indices,
                'material': materials[kind],
            }
            w.gltf['meshes'].append({'name': label, 'primitives': [primitive]})
            mesh_node = w.node({'name': label, 'mesh': len(w.gltf['meshes']) - 1, 'skin': 0})
            w.gltf['nodes'][root]['children'].append(mesh_node)
    w.write(path)
