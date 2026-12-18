// Compresses a raw GLB exported from Blender for the web (PRD §9.3):
// - geometry: Meshopt (EXT_meshopt_compression), with quantised attributes;
// - textures: KTX2 (KHR_texture_basisu) with `basisu`. Base colour and
//   emissive maps are ETC1S in sRGB, metallic/roughness/occlusion maps ETC1S
//   in linear, and normal maps UASTC (ETC1S blocks band normals visibly).
//
// Meshopt rather than Draco: its decoder is a small module three.js ships
// with no WebAssembly worker to host, it decodes faster, and it compresses
// animation and instancing data too. Draco only wins on raw mesh size, and
// gzip on the Pages CDN closes most of that gap.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRTextureBasisu } from '@gltf-transform/extensions';
import { dedup, meshopt, prune } from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';

await MeshoptEncoder.ready;
await MeshoptDecoder.ready;

export const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({
  'meshopt.encoder': MeshoptEncoder,
  'meshopt.decoder': MeshoptDecoder,
});

/** How each texture is used: decides its KTX2 codec and colour space. */
function textureRoles(document) {
  const roles = new Map();
  const mark = (texture, role) => {
    if (!texture) return;
    const previous = roles.get(texture);
    // A texture used as a normal map anywhere is encoded as one.
    if (previous === 'normal') return;
    roles.set(texture, role);
  };
  for (const material of document.getRoot().listMaterials()) {
    mark(material.getBaseColorTexture(), 'color');
    mark(material.getEmissiveTexture(), 'color');
    mark(material.getMetallicRoughnessTexture(), 'data');
    mark(material.getOcclusionTexture(), 'data');
    mark(material.getNormalTexture(), 'normal');
  }
  return roles;
}

const BASISU_ARGS = {
  color: ['-etc1s', '-srgb', '-quality', '128', '-effort', '4'],
  data: ['-etc1s', '-linear', '-quality', '160', '-effort', '4'],
  normal: ['-uastc', '-linear', '-normal_map', '-uastc_level', '2', '-uastc_rdo_l', '1.0'],
};

function encodeKtx2(bytes, extension, role, maxSize, size, work, index) {
  const input = join(work, `texture-${index}.${extension}`);
  const output = join(work, `texture-${index}.ktx2`);
  writeFileSync(input, bytes);
  const args = [input, '-ktx2', '-mipmap', '-quiet', '-no_stats', '-output_file', output, ...BASISU_ARGS[role]];
  const [width, height] = size;
  if (Math.max(width, height) > maxSize) {
    const scale = maxSize / Math.max(width, height);
    args.push('-resample', String(Math.round(width * scale)), String(Math.round(height * scale)));
  }
  execFileSync('basisu', args, { stdio: ['ignore', 'ignore', 'inherit'] });
  return readFileSync(output);
}

/**
 * Compresses `input` (a raw GLB) to `output`. Returns what it wrote, for the
 * asset manifest and the budget check.
 *
 * `quantizationVolume: 'scene'` quantises every mesh in one volume. The crowd
 * needs it: quantising writes the dequantising transform into a skinned
 * mesh's inverse bind matrices, and only one shared volume keeps one skin
 * that every body uses (the skins quantising clones are merged again).
 */
export async function compress(input, output, { maxTextureSize = 1024, quantizationVolume = 'mesh' } = {}) {
  const document = await io.read(input);
  await document.transform(dedup(), prune(), meshopt({ encoder: MeshoptEncoder, level: 'medium', quantizationVolume }));
  mergeSkins(document);

  const roles = textureRoles(document);
  const work = mkdtempSync(join(tmpdir(), 'dj-assets-'));
  const textures = [];
  try {
    document.createExtension(KHRTextureBasisu).setRequired(true);
    for (const [index, texture] of document.getRoot().listTextures().entries()) {
      const role = roles.get(texture) ?? 'color';
      const size = texture.getSize() ?? [0, 0];
      const extension = texture.getMimeType() === 'image/jpeg' ? 'jpg' : 'png';
      const ktx2 = encodeKtx2(texture.getImage(), extension, role, maxTextureSize, size, work, index);
      texture.setImage(ktx2).setMimeType('image/ktx2');
      if (texture.getURI()) texture.setURI(texture.getURI().replace(/\.(png|jpe?g)$/i, '.ktx2'));
      const scale = Math.min(1, maxTextureSize / Math.max(...size));
      textures.push({ name: texture.getName(), role, size: size.map((n) => Math.round(n * scale)), bytes: ktx2.byteLength });
    }
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
  const glb = await io.writeBinary(document);
  writeFileSync(output, glb);
  return { bytes: glb.byteLength, textures, ...geometryStats(document) };
}

/** Merges skins with the same joints and inverse bind matrices into one. */
function mergeSkins(document) {
  const kept = [];
  const key = (skin) => `${skin.listJoints().map((joint) => joint.getName()).join(',')}|${Array.from(skin.getInverseBindMatrices()?.getArray() ?? []).join(',')}`;
  for (const skin of document.getRoot().listSkins()) {
    const same = kept.find((other) => key(other) === key(skin));
    if (!same) {
      kept.push(skin);
      continue;
    }
    for (const node of document.getRoot().listNodes()) if (node.getSkin() === skin) node.setSkin(same);
    skin.dispose();
  }
  for (const accessor of document.getRoot().listAccessors()) if (accessor.listParents().length === 1) accessor.dispose();
}

/** Triangles and named nodes, read back from a document. */
export function geometryStats(document) {
  let triangles = 0;
  for (const mesh of document.getRoot().listMeshes()) {
    for (const primitive of mesh.listPrimitives()) {
      const indices = primitive.getIndices();
      triangles += (indices ? indices.getCount() : primitive.getAttribute('POSITION').getCount()) / 3;
    }
  }
  const nodes = document
    .getRoot()
    .listNodes()
    .map((node) => node.getName())
    .filter((name) => name && !name.endsWith('-mesh'))
    .sort();
  return { triangles, nodes };
}
