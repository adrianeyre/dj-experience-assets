// The crowd in the asset manifest, and its checks (app issue #156, ADR-0054).
// Used by build.mjs when it builds the crowd and by check.mjs on every
// published version, so CI holds a published crowd to the same rules.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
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

/** The reactions and Crowd Behaviour clips the app's issue #157 asks for. */
export const REACTIONS = ['boo', 'turn-away', 'look-aside', 'murmur', 'cheer', 'phone', 'lighter', 'crowd-surf', 'walk', 'shout', 'stand-side'];

/** The Dance Styles (the app's issue #164), and the Energy Groups each has its own loops in. */
export const STYLES = ['skank', 'footwork', 'stomp', 'conga'];
export const STYLE_GROUPS = ['groove', 'dance', 'jump'];
/** The Music Moment clips the app's issue #211 asks for (ADR-0060), each with half-time and double-time versions. */
export const MOMENTS = ['moment-hands-up', 'moment-clap', 'moment-crouch', 'moment-sway', 'moment-sway-phone', 'moment-sway-lighter'];

/** A ball of the foot within this of its rest height is on the floor (a heel, 3 mm), and may move at most MAX_SLIDE a frame (metres). */
const PLANTED = 0.005;
const MAX_SLIDE = 0.003;

/** The head and hair's half widths in glTF space (side, up, front-back) about the head mount's head moved 2 cm back, and the margin a palm centre keeps outside them, in metres. */
const HEAD_REACH = [0.11, 0.165, 0.1];
const HEAD_CENTRE = [0, 0, -0.02];
const HAND_MARGIN = 0.035;

/** All bodies and animations together, gzipped (ADR-0054). */
export const DOWNLOAD_BUDGET = 3_000_000;

/** A seam may move a bone up to this many times as far as the frames either side of it do (plus 5 mm). */
const SEAM_SLACK = 1.5;

/** The animations' sources for the manifest: each CMU clip, and the hand-keyed clips. */
function motionSources(clips) {
  const lock = JSON.parse(readFileSync(join(ROOT, 'crowd-motion-sources.json'), 'utf8'));
  const used = new Set(Object.values(clips).flatMap((clip) => (clip.source?.mocap ? [clip.source.mocap.replace('CMU ', '')] : [])));
  return [
    {
      name: 'CMU Graphics Lab Motion Capture Database (Bruce Hahne\'s BVH conversion)',
      licence: lock.licence,
      terms: lock.licenceText,
      url: `https://github.com/${lock.repository}/tree/${lock.commit}`,
      clips: Object.values(lock.files)
        .map(({ path }) => ({ clip: path.split('/').at(-1).replace('.bvh', ''), url: `https://github.com/${lock.repository}/blob/${lock.commit}/${path}` }))
        .filter(({ clip }) => used.has(clip)),
    },
    { name: 'Keyed by hand in blender/crowd_motion.py', licence: 'MIT', clips: Object.values(clips).flatMap((clip) => (clip.source?.keyed && !clip.of ? [clip.id] : [])) },
  ];
}

/** The manifest's `animations` entry: the texture's file and format, every clip, and the download. */
export function animationsCatalogue(stats, file, bytes, glbBytes) {
  const { seconds: _seconds, ...animations } = stats.animations;
  const gzip = { bodies: gzipSync(glbBytes, { level: 9 }).byteLength, animations: gzipSync(bytes, { level: 9 }).byteLength };
  return {
    url: file,
    bytes: bytes.byteLength,
    sha256: createHash('sha256').update(bytes).digest('hex'),
    ...animations,
    download: { gzipBytes: { ...gzip, total: gzip.bodies + gzip.animations }, budget: DOWNLOAD_BUDGET },
    sources: motionSources(animations.clips),
  };
}

/**
 * Checks a crowd's bone animation texture against its manifest entry and
 * the crowd's skin: its size and layout, every clip's beats, frames and
 * place in the texture, each loop's seam (the bones' heads, recomputed from
 * the float16 data, move no further from the last frame to the first than
 * in the frames either side), the Energy Groups with half-time and
 * double-time versions, every reaction, the Music Moments (with both
 * timings, no planted foot sliding, palms clear of the head and hair), and
 * the gzipped download within budget. Returns problems.
 */
export function checkAnimations(where, document, crowd, bytes, glbBytes) {
  const problems = [];
  const animations = crowd.animations;
  const { width, height, texelsPerBone, bones, framesPerBeat } = animations.format;
  if (bytes.byteLength !== width * height * 8) problems.push(`${where}: the animation texture is ${bytes.byteLength} bytes, not ${width} x ${height} RGBA16F texels`);
  if (bytes.byteLength !== animations.bytes) problems.push(`${where}: the animation texture is ${bytes.byteLength} bytes, the manifest says ${animations.bytes}`);
  if (createHash('sha256').update(bytes).digest('hex') !== animations.sha256) problems.push(`${where}: the animation texture's SHA-256 doesn't match the manifest`);
  if (height > 2048) problems.push(`${where}: the animation texture is ${height} rows; WebGL2 only promises 2048`);
  if (bones.join(',') !== crowd.skeleton.bones.join(',') || width !== bones.length * texelsPerBone) problems.push(`${where}: the animation texture's bones don't match the skeleton`);
  if (problems.length > 0) return problems;

  // The bind pose's bone heads: the joints' rest positions, in metres. Each
  // bone's rest skinning matrix (joint world x inverse bind) must be one and
  // the same matrix, the quantisation's dequantize transform, which the app
  // multiplies the texture's matrices by.
  const skin = document.getRoot().listSkins()[0];
  const joints = skin.listJoints();
  const ibm = skin.getInverseBindMatrices().getArray();
  const restSkinning = joints.map((joint, b) => {
    const world = joint.getWorldMatrix();
    const inverse = ibm.subarray(b * 16, b * 16 + 16);
    return Array.from({ length: 16 }, (_, i) => [0, 1, 2, 3].reduce((sum, k) => sum + world[k * 4 + (i % 4)] * inverse[Math.floor(i / 4) * 4 + k], 0));
  });
  if (restSkinning.some((m) => m.some((v, i) => Math.abs(v - restSkinning[0][i]) > 1e-4))) problems.push(`${where}: the bones' rest skinning matrices differ, so one bind transform can't be applied to the texture`);
  const heads = joints.map((joint) => joint.getWorldTranslation());
  const data = new Float16Array(new Uint8Array(bytes).slice().buffer);
  const posed = (frame, b) => {
    const at = (frame * width + b * texelsPerBone) * 4;
    return [0, 1, 2].map((k) => data[at + k * 4] * heads[b][0] + data[at + k * 4 + 1] * heads[b][1] + data[at + k * 4 + 2] * heads[b][2] + data[at + k * 4 + 3]);
  };
  const rotation = (frame, b) => {
    const at = (frame * width + b * texelsPerBone) * 4;
    return [0, 1, 2].map((k) => [0, 1, 2].map((j) => data[at + k * 4 + j]));
  };
  const index = (name) => bones.indexOf(name);
  /** The furthest a planted foot (the ball on the floor, or the ankle with the heel down) moves across the floor in a frame, wrapping round the loop. */
  const footSlide = (clip) => {
    let worst = 0;
    for (const side of ['l', 'r']) {
      for (const [bone, slack] of [[`toes-${side}`, PLANTED], [`foot-${side}`, 0.003]]) {
        const b = index(bone);
        const down = (frame) => posed(frame, b)[1] <= heads[b][1] + slack;
        for (let f = 0; f < clip.frames; f += 1) {
          const a = clip.row + f;
          const next = clip.row + ((f + 1) % clip.frames);
          if (!down(a) || !down(next)) continue;
          const [p, q] = [posed(a, b), posed(next, b)];
          worst = Math.max(worst, Math.hypot(q[0] - p[0], q[2] - p[2]));
        }
      }
    }
    return worst;
  };
  /** The least scaled distance of a palm centre (prop-hand bone) from the ellipsoid round the head and hair, in the head's frame: below 1 is inside. */
  const handClearance = (clip) => {
    const head = index('head');
    const centre = heads[index('prop-head')].map((v, i) => v + HEAD_CENTRE[i]);
    let least = Infinity;
    for (let f = clip.row; f < clip.row + clip.frames; f += 1) {
      const r = rotation(f, head);
      const at = (f * width + head * texelsPerBone) * 4;
      const posedCentre = [0, 1, 2].map((k) => r[k][0] * centre[0] + r[k][1] * centre[1] + r[k][2] * centre[2] + data[at + k * 4 + 3]);
      for (const side of ['l', 'r']) {
        const offset = posed(f, index(`prop-hand-${side}`)).map((v, i) => v - posedCentre[i]);
        const local = [0, 1, 2].map((j) => r[0][j] * offset[0] + r[1][j] * offset[1] + r[2][j] * offset[2]);
        least = Math.min(least, Math.hypot(...local.map((v, i) => v / (HEAD_REACH[i] + HAND_MARGIN))));
      }
    }
    return least;
  };
  const furthest = (a, b) => Math.max(...bones.map((_, bone) => Math.hypot(...posed(a, bone).map((v, i) => v - posed(b, bone)[i]))));

  const clips = animations.clips;
  for (const clip of Object.values(clips)) {
    const at = `${where}: clip ${clip.id}`;
    if (clip.row < 0 || clip.row + clip.frames > height || clip.loop.start !== clip.row || clip.loop.end !== clip.row + clip.frames) problems.push(`${at} doesn't fit its rows`);
    if (clip.of) {
      const loop = clips[clip.of];
      if (!loop || loop.row !== clip.row || loop.frames !== clip.frames || Math.abs(clip.beats / clip.bpm - loop.beats / loop.bpm) > 1e-3) problems.push(`${at} doesn't share ${clip.of}'s rows and length`);
      continue;
    }
    if (clip.frames !== clip.beats * framesPerBeat) problems.push(`${at} is ${clip.frames} frames for ${clip.beats} beats at ${framesPerBeat} a beat`);
    if (clip.beats % 2 !== 0) problems.push(`${at} is ${clip.beats} beats; loops are an even number, so each has a double-time version`);
    for (const bone of Object.keys(clip.holds ?? {})) if (!bones.includes(bone)) problems.push(`${at} holds a prop in "${bone}", which isn't a bone`);
    if (clip.row + clip.frames > height) continue;
    const first = clip.row;
    const last = clip.row + clip.frames - 1;
    const seam = furthest(last, first);
    const beside = Math.max(furthest(first, first + 1), furthest(last - 1, last));
    if (seam > SEAM_SLACK * beside + 0.005) problems.push(`${at}: its seam moves a bone ${(seam * 1000).toFixed(0)} mm, against ${(beside * 1000).toFixed(0)} mm in the frames either side`);
  }
  for (const group of animations.energyGroups) {
    const timings = animations.groups[group] ?? {};
    const loops = timings.normal ?? [];
    if (loops.length < 3) problems.push(`${where}: Energy Group ${group} has ${loops.length} loops, not at least 3`);
    for (const timing of ['half-time', 'double-time']) if ((timings[timing] ?? []).length !== loops.length) problems.push(`${where}: Energy Group ${group} lacks ${timing} versions`);
  }
  for (const reaction of REACTIONS) if (!clips[reaction]) problems.push(`${where}: no ${reaction} clip`);
  // Dance Styles (from version 8, the app's issue #164): each style's own nodding, dancing and jumping loops, with hands up among the jumps.
  if (animations.styles) {
    for (const style of STYLES) {
      const groups = animations.styles[style] ?? {};
      for (const group of STYLE_GROUPS) {
        const timings = groups[group] ?? {};
        const loops = timings.normal ?? [];
        if (loops.length < (group === 'jump' ? 2 : 1)) problems.push(`${where}: Dance Style ${style} has ${loops.length} ${group} loops`);
        for (const timing of ['half-time', 'double-time']) if ((timings[timing] ?? []).length !== loops.length) problems.push(`${where}: Dance Style ${style} lacks ${timing} versions of its ${group} loops`);
        for (const id of Object.values(timings).flat()) if (clips[id]?.style !== style || clips[id]?.group !== group) problems.push(`${where}: Dance Style ${style}'s ${group} lists ${id}, which isn't one of its ${group} clips`);
      }
      if (!(groups.jump?.normal ?? []).some((id) => /hands-up/.test(id))) problems.push(`${where}: Dance Style ${style} has no hands-up jump`);
    }
    for (const clip of Object.values(clips)) {
      if (!clip.style) continue;
      if (!STYLES.includes(clip.style)) problems.push(`${where}: clip ${clip.id} has the unknown Dance Style ${clip.style}`);
      if (Object.values(animations.groups[clip.group] ?? {}).flat().includes(clip.id)) problems.push(`${where}: clip ${clip.id} is a ${clip.style} loop, but is listed with the general ${clip.group} loops`);
    }
  }
  // The Music Moments (from asset version 7): present with both timings, feet planted, hands clear of the head.
  const moments = Object.values(clips).filter((clip) => clip.group === 'moment' && !clip.of);
  if (moments.length > 0) {
    for (const id of MOMENTS) {
      if (!clips[id]) problems.push(`${where}: no ${id} clip`);
      for (const timing of ['half-time', 'double-time']) if (clips[id] && clips[`${id}-${timing}`]?.of !== id) problems.push(`${where}: ${id} has no ${timing} version`);
    }
    for (const clip of moments) {
      if (clip.row + clip.frames > height) continue;
      const slide = footSlide(clip);
      if (slide > MAX_SLIDE) problems.push(`${where}: clip ${clip.id}: a planted foot slides ${(slide * 1000).toFixed(1)} mm in a frame (at most ${MAX_SLIDE * 1000} mm)`);
      const clearance = handClearance(clip);
      if (clearance < 1) problems.push(`${where}: clip ${clip.id}: a hand comes within ${HAND_MARGIN * 1000} mm of the head and hair (clearance ${clearance.toFixed(2)}, at least 1)`);
    }
  }
  const total = gzipSync(glbBytes, { level: 9 }).byteLength + gzipSync(bytes, { level: 9 }).byteLength;
  if (total > DOWNLOAD_BUDGET) problems.push(`${where}: the bodies and animations are ${(total / 1e6).toFixed(2)} MB gzipped; the budget is ${DOWNLOAD_BUDGET / 1e6} MB`);
  for (const source of animations.sources) if (!['CMU-mocap', 'MIT'].includes(source.licence)) problems.push(`${where}: animation source "${source.name}" is ${source.licence}`);
  return problems;
}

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
