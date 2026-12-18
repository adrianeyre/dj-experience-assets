// The sourcing spike (app issue #97): builds the same Deck Model through each
// route that can be produced here, compresses each one, renders them under
// the same lighting, and writes the comparison to docs/spike/results.json.
//
//     node pipeline/spike.mjs --app ../dj-experience [--manifest <gear manifest>]
//
// The recorded results were built from the placeholder digital Deck's
// manifest (app commit 5acd181), before the production gear replaced it.
import { mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { gzipSync } from 'node:zlib';
import { ROOT, buildRaw, render } from './blender.mjs';
import { compress } from './compress.mjs';

const { values } = parseArgs({
  options: { app: { type: 'string' }, manifest: { type: 'string', default: 'apps/web/src/app/gear/models/flagship-digital-deck.json' }, samples: { type: 'string', default: '96' } },
});
if (!values.app) throw new Error('Pass --app <path to the app repo>');
const manifest = resolve(values.app, values.manifest);

const ROUTES = [
  { id: 'route-a', route: 'procedural', name: 'A: procedural Blender script, generated textures' },
  { id: 'route-b', route: 'cc0', name: 'B: procedural geometry, CC0 scanned textures (ambientCG)' },
];

const out = join(ROOT, 'out', 'spike');
mkdirSync(out, { recursive: true });
const rows = [];
for (const route of ROUTES) {
  const raw = join(out, `${route.id}.raw.glb`);
  const built = buildRaw({ builder: 'deck', manifest, route: route.route, out: raw, stats: join(out, `${route.id}.stats.json`) });
  const compressed = join(out, `${route.id}.glb`);
  const started = performance.now();
  const result = await compress(raw, compressed);
  const compressSeconds = (performance.now() - started) / 1000;
  render(raw, join(ROOT, 'docs', 'spike', route.id), Number(values.samples));
  rows.push({
    route: route.name,
    triangles: result.triangles,
    'raw MB': (statSync(raw).size / 1e6).toFixed(2),
    'compressed MB': (result.bytes / 1e6).toFixed(2),
    'gzip MB': (gzipSync(readFileSync(compressed)).byteLength / 1e6).toFixed(2),
    textures: result.textures.map((t) => `${t.size.join('x')} ${t.role}`).join(', '),
    'build s': built.seconds.toFixed(1),
    'compress s': compressSeconds.toFixed(1),
  });
}
console.table(rows);
writeFileSync(join(ROOT, 'docs', 'spike', 'results.json'), `${JSON.stringify(rows, null, 2)}\n`);
