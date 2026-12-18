// Builds every model in models.json and publishes them as a new asset
// version: `docs/v<version>/models/<id>.glb` plus `docs/v<version>/manifest.json`.
// The app pins one version (ADR-0024 in the app repo), so a published version
// is never changed: fixes and new models go in the next version.
//
//     node pipeline/build.mjs --app ../dj-experience --version 4 [--renders] [--clip-renders]
//
// `--replace` rebuilds a version that hasn't been published yet. `--renders`
// also renders every crowd body in every outfit into docs/crowd/, and
// `--clip-renders` a turntable of every crowd clip into docs/crowd/animations/.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { ROOT, buildCrowd, buildRaw } from './blender.mjs';
import { compress, io } from './compress.mjs';
import { animationsCatalogue, checkAnimations, checkCrowd, crowdCatalogue } from './crowd.mjs';
import { fetchCrowdSources, fetchMotionSources } from './fetch-crowd-sources.mjs';
import { checkBudget, writeIndex } from './site.mjs';

const { values } = parseArgs({ options: { app: { type: 'string' }, version: { type: 'string' }, replace: { type: 'boolean', default: false }, renders: { type: 'boolean', default: false }, 'clip-renders': { type: 'boolean', default: false } } });
if (!values.app || !values.version) throw new Error('Pass --app <path to the app repo> and --version <n>');
const version = Number(values.version);
if (!Number.isInteger(version) || version < 1) throw new Error('--version must be a whole number from 1');

const config = JSON.parse(readFileSync(join(ROOT, 'models.json'), 'utf8'));
const folder = join(ROOT, 'docs', `v${version}`);
if (existsSync(folder) && !values.replace) {
  throw new Error(`docs/v${version} already exists. Published versions never change; build v${version + 1}, or pass --replace if v${version} isn't published yet.`);
}
rmSync(folder, { recursive: true, force: true });
mkdirSync(join(folder, 'models'), { recursive: true });
const raw = join(ROOT, 'out', 'raw');
mkdirSync(raw, { recursive: true });

const models = {};
const problems = [];
for (const model of config.models) {
  const budget = config.budgets[model.budget];
  if (!budget) throw new Error(`${model.id}: no budget called "${model.budget}"`);
  const rawGlb = join(raw, `${model.id}.glb`);
  const stats = join(raw, `${model.id}.json`);
  const crowd = model.builder === 'crowd';
  const rawAnimations = join(raw, `${model.id}-animations.bin`);
  const renders = join(ROOT, 'docs', 'crowd');
  const built = crowd
    ? buildCrowd({
        sources: await fetchCrowdSources(),
        motion: model.motion ? await fetchMotionSources() : undefined,
        seed: model.seed,
        out: rawGlb,
        animations: rawAnimations,
        stats,
        renders: values.renders ? renders : undefined,
        clipRenders: values.renders || values['clip-renders'] ? join(renders, 'animations') : undefined,
      })
    : buildRaw({ builder: model.builder, manifest: resolve(values.app, model.manifest), route: model.route, out: rawGlb, stats });
  const file = `models/${model.id}.glb`;
  const result = await compress(rawGlb, join(folder, file), { maxTextureSize: budget.maxTextureSize, quantizationVolume: crowd ? 'scene' : 'mesh' });
  problems.push(...checkBudget(model.id, result, budget));
  const bytes = readFileSync(join(folder, file));
  models[model.id] = {
    url: file,
    bytes: result.bytes,
    sha256: createHash('sha256').update(bytes).digest('hex'),
    triangles: result.triangles,
    textures: result.textures.map(({ size, role }) => ({ size, role })),
    nodes: result.nodes,
    source: crowd ? { builder: model.builder, route: model.route, seed: model.seed, sources: model.sources, ...(model.motion ? { motion: model.motion } : {}) } : { builder: model.builder, route: model.route, manifest: model.manifest },
  };
  if (crowd) {
    models[model.id].crowd = crowdCatalogue(built, budget);
    const document = await io.readBinary(new Uint8Array(bytes));
    problems.push(...checkCrowd(model.id, document, models[model.id].crowd));
    if (model.motion) {
      const animationsFile = `models/${model.id}-animations.bin`;
      const animationBytes = readFileSync(rawAnimations);
      writeFileSync(join(folder, animationsFile), animationBytes);
      models[model.id].crowd.animations = animationsCatalogue(built, animationsFile, animationBytes, bytes);
      problems.push(...checkAnimations(model.id, document, models[model.id].crowd, animationBytes, bytes));
      const { gzipBytes } = models[model.id].crowd.animations.download;
      console.log(`${model.id}: ${Object.keys(built.animations.clips).length} clips in ${built.animations.format.height} rows; ${(gzipBytes.total / 1e6).toFixed(2)} MB gzipped with the bodies`);
    }
  }
  console.log(`${model.id}: ${result.triangles} triangles, ${(result.bytes / 1e6).toFixed(2)} MB, ${result.textures.length} textures (${built.seconds.toFixed(1)} s in Blender)`);
}
if (problems.length > 0) {
  rmSync(folder, { recursive: true, force: true });
  throw new Error(`Over budget:\n${problems.map((p) => `  - ${p}`).join('\n')}`);
}
writeFileSync(join(folder, 'manifest.json'), `${JSON.stringify({ version, models }, null, 2)}\n`);
writeIndex(join(ROOT, 'docs'));
console.log(`Wrote docs/v${version}/manifest.json`);
