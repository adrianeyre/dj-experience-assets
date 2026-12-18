// The crowd in the asset manifest, and its checks (app issue #156, ADR-0054).
// Used by build.mjs when it builds the crowd and by check.mjs on every
// published version, so CI holds a published crowd to the same rules.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ROOT } from './blender.mjs';

/** How the app tints a crowd mesh, recorded in the manifest beside the data. */
export const SHADING = {
  color: 'COLOR_0 is the tint mask: RGB weigh the part\'s three tint slots (`tints`), A is a shade the result is multiplied by.',
  outfit: 'albedo = (R * top + G * bottoms + B * shoes) * A, each slot a colour from the Venue\'s `clothes` palette.',
  hair: 'albedo = hair * A, from the hair palette (grey for older guests).',
  body: 'albedo = mix(mix(skin, white, B), hair, face.G) * A * face.R, then mix(albedo, albedo * lip, face.B). `face` is the face map, the occlusionTexture in TEXCOORD_0: R shade, G brows, B lips. The eyes are the white slot; the face map paints their irises.',
  lip: [0.86, 0.58, 0.56],
};

export const GROUPS = { adult: 12, child: 2, older: 2 };

/** The manifest's `crowd` entry, from the builder's stats. */
export function crowdCatalogue(stats, budget) {
  const lock = JSON.parse(readFileSync(join(ROOT, 'crowd-sources.json'), 'utf8'));
  return {
    seed: stats.seed,
    skeleton: stats.skeleton,
    lods: Object.fromEntries(Object.entries(budget.people).map(([lod, [min, max]]) => [lod, { min, max }])),
    tints: stats.tints,
    shading: SHADING,
    outfits: stats.outfits,
    hair: stats.hair,
    nodes: { body: '<body>-body-<lod>', outfit: '<body>-outfit-<cut>-<lod>', hair: '<body>-hair-<style>-<lod>' },
    triangles: stats.triangles,
    combinations: stats.combinations,
    bodies: stats.bodies.map(({ id, age, sex, build, height, scale, outfits, hair }) => ({ id, age, sex, build, height, scale, outfits, hair })),
    sources: [
      {
        name: 'MakeHuman base mesh (hm08) and macro targets',
        licence: lock.licence,
        url: `https://github.com/${lock.repository}/tree/${lock.commit}/makehuman/data`,
        files: Object.keys(lock.files).length,
      },
    ],
  };
}

/** Mesh node names a body has, at each level of detail. */
export function bodyNodes(body, lods) {
  return lods.flatMap((lod) => [`${body.id}-body-${lod}`, ...body.outfits.map((cut) => `${body.id}-outfit-${cut}-${lod}`), ...body.hair.map((style) => `${body.id}-hair-${style}-${lod}`)]);
}

/**
 * Checks a compressed crowd GLB against its manifest entry: one skin on one
 * skeleton for every mesh, the attachment bones, every body's meshes present,
 * every person (body + outfit + hair) within its triangle budget, the mix of
 * people and wardrobes, and CC0 sources. Returns problems.
 */
export function checkCrowd(where, document, crowd) {
  const problems = [];
  const root = document.getRoot();
  const skins = root.listSkins();
  if (skins.length !== 1) problems.push(`${where}: has ${skins.length} skins; every body shares one skeleton`);
  const skin = skins[0];
  const joints = skin ? skin.listJoints().map((joint) => joint.getName()) : [];
  if (skin && joints.join(',') !== crowd.skeleton.bones.join(',')) problems.push(`${where}: the skin's joints don't match the manifest's skeleton`);
  for (const bone of Object.values(crowd.skeleton.attachments)) if (!joints.includes(bone)) problems.push(`${where}: the attachment bone "${bone}" is missing`);
  const triangles = new Map();
  for (const node of root.listNodes()) {
    const mesh = node.getMesh();
    if (!mesh) continue;
    if (node.getSkin() !== skin) problems.push(`${where}: mesh node "${node.getName()}" doesn't use the shared skin`);
    let count = 0;
    for (const primitive of mesh.listPrimitives()) count += (primitive.getIndices()?.getCount() ?? primitive.getAttribute('POSITION').getCount()) / 3;
    triangles.set(node.getName(), count);
  }
  const lods = Object.keys(crowd.lods);
  const groups = {};
  for (const body of crowd.bodies) {
    groups[body.age] = (groups[body.age] ?? 0) + 1;
    for (const node of bodyNodes(body, lods)) if (!triangles.has(node)) problems.push(`${where}: no mesh node "${node}"`);
    if (body.outfits.length < 3 || body.outfits.length > 4) problems.push(`${where}: ${body.id} has ${body.outfits.length} outfit cuts, not 3-4`);
    if (body.hair.length < 4 || body.hair.length > 6) problems.push(`${where}: ${body.id} has ${body.hair.length} hair styles, not 4-6`);
    for (const lod of lods) {
      const { min, max } = crowd.lods[lod];
      const bodyCount = triangles.get(`${body.id}-body-${lod}`) ?? 0;
      for (const cut of body.outfits) {
        for (const style of body.hair) {
          const person = bodyCount + (triangles.get(`${body.id}-outfit-${cut}-${lod}`) ?? 0) + (triangles.get(`${body.id}-hair-${style}-${lod}`) ?? 0);
          if (person < min || person > max) problems.push(`${where}: ${body.id} in ${cut} with ${style} hair is ${person} triangles ${lod}; the budget is ${min}-${max}`);
        }
      }
    }
  }
  for (const [group, count] of Object.entries(GROUPS)) if ((groups[group] ?? 0) !== count) problems.push(`${where}: has ${groups[group] ?? 0} ${group} bodies, not ${count}`);
  for (const source of crowd.sources) if (source.licence !== 'CC0-1.0') problems.push(`${where}: source "${source.name}" is ${source.licence}, not CC0`);
  return problems;
}
