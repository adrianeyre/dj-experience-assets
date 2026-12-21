// Checks the repo and every published version:
// - each manifest's models exist, match their size and SHA-256, parse as
//   glTF, and use Meshopt geometry and KTX2 textures only;
// - a crowd (pipeline/crowd.mjs) has one shared skeleton with its attachment
//   bones, every person within budget and CC0 sources, listed in SOURCES.md;
//   its animations (if any) have seamless loops, whole beats, every Energy
//   Group and reaction, fit the download budget, and every motion capture
//   clip is listed in SOURCES.md;
// - no Blender source files or raw textures are committed, and no Git LFS;
// - with `--base <ref>`, no file in a version published on <ref> changed.
//
//     node pipeline/check.mjs [--base origin/main]
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { ROOT } from './blender.mjs';
import { geometryStats, io } from './compress.mjs';
import { checkAnimations, checkCrowd } from './crowd.mjs';
import { versions } from './site.mjs';

const { values } = parseArgs({ options: { base: { type: 'string' } } });
const problems = [];
const docs = join(ROOT, 'docs');
const git = (...args) => execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' });

for (const version of versions(docs)) {
  const manifest = JSON.parse(readFileSync(join(docs, `v${version}`, 'manifest.json'), 'utf8'));
  if (manifest.version !== version) problems.push(`docs/v${version}/manifest.json says it is version ${manifest.version}`);
  for (const [id, model] of Object.entries(manifest.models)) {
    const where = `v${version}/${id}`;
    const path = join(docs, `v${version}`, model.url);
    if (!existsSync(path)) {
      problems.push(`${where}: ${model.url} is missing`);
      continue;
    }
    const bytes = readFileSync(path);
    if (bytes.byteLength !== model.bytes) problems.push(`${where}: is ${bytes.byteLength} bytes, the manifest says ${model.bytes}`);
    if (createHash('sha256').update(bytes).digest('hex') !== model.sha256) problems.push(`${where}: SHA-256 doesn't match the manifest`);
    const document = await io.readBinary(new Uint8Array(bytes));
    const used = document.getRoot().listExtensionsUsed().map((extension) => extension.extensionName);
    if (!used.includes('EXT_meshopt_compression')) problems.push(`${where}: geometry isn't Meshopt-compressed`);
    const images = document.getRoot().listTextures();
    if (images.length > 0 && !used.includes('KHR_texture_basisu')) problems.push(`${where}: textures aren't KTX2`);
    for (const texture of images) if (texture.getMimeType() !== 'image/ktx2') problems.push(`${where}: texture "${texture.getName()}" is ${texture.getMimeType()}, not KTX2`);
    const { nodes } = geometryStats(document);
    for (const node of model.nodes) if (!nodes.includes(node)) problems.push(`${where}: the manifest lists node "${node}", which the model doesn't have`);
    if (model.crowd) {
      problems.push(...checkCrowd(where, document, model.crowd));
      const note = existsSync(join(ROOT, 'SOURCES.md')) ? readFileSync(join(ROOT, 'SOURCES.md'), 'utf8') : '';
      for (const source of model.crowd.sources) if (!note.includes(source.url)) problems.push(`${where}: SOURCES.md doesn't record the source ${source.url}`);
      const animations = model.crowd.animations;
      if (animations) {
        const file = join(docs, `v${version}`, animations.url);
        if (!existsSync(file)) problems.push(`${where}: ${animations.url} is missing`);
        else problems.push(...checkAnimations(where, document, model.crowd, readFileSync(file), bytes));
        for (const source of animations.sources) for (const clip of source.clips ?? []) if (clip.url && !note.includes(clip.url)) problems.push(`${where}: SOURCES.md doesn't record the clip ${clip.url}`);
      }
    }
  }
}

// Source files and raw textures stay out of the repo; so does Git LFS.
const tracked = git('ls-files').split('\n').filter(Boolean);
for (const file of tracked) {
  if (/\.(blend\d*|psd|kra|exr|hdr|tga|tiff?)$/i.test(file)) problems.push(`${file}: source files aren't committed`);
  if (/\.(png|jpe?g|webp)$/i.test(file) && !/^docs\/(spike|crowd)\//.test(file)) problems.push(`${file}: raw textures aren't committed (only review renders, in docs/spike/ and docs/crowd/, are)`);
}
if (existsSync(join(ROOT, '.gitattributes')) && /filter=lfs/.test(readFileSync(join(ROOT, '.gitattributes'), 'utf8'))) problems.push('.gitattributes uses Git LFS');

// Published versions never change, unless the versions are deliberately reset:
// every version above the new latest is removed, so the history starts again
// (as when v1–v8 were removed and v9 became v1). The app must move its pin.
let reset = false;
if (values.base) {
  let baseVersions = [];
  try {
    baseVersions = git('ls-tree', '--name-only', `${values.base}:docs`).split('\n').filter((name) => /^v\d+$/.test(name)).map((name) => Number(name.slice(1)));
  } catch {
    // No docs/ on the base.
  }
  const latest = versions(docs).at(-1) ?? 0;
  if (baseVersions.some((version) => version > latest)) {
    reset = true;
    console.log(`Versions reset: ${values.base} has v${Math.max(...baseVersions)}, now the latest is v${latest}, so published versions aren't compared`);
  }
}
if (values.base && !reset) {
  for (const version of versions(docs)) {
    const prefix = `docs/v${version}/`;
    let published;
    try {
      published = git('ls-tree', '-r', '--name-only', values.base, '--', prefix).split('\n').filter(Boolean);
    } catch {
      continue;
    }
    if (published.length === 0) continue;
    const changed = git('diff', '--name-only', values.base, '--', prefix).split('\n').filter(Boolean);
    for (const file of changed) problems.push(`${file}: v${version} is published on ${values.base}, so it can't change; publish v${versions(docs).at(-1) + 1} instead`);
  }
}

if (problems.length > 0) {
  console.error(problems.map((problem) => `- ${problem}`).join('\n'));
  process.exit(1);
}
console.log(`OK: ${versions(docs).length} version(s) checked`);
