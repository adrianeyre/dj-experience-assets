// The published site in `docs/` (GitHub Pages serves it): the version folders
// and an index page listing them.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/** The published versions, oldest first. */
export function versions(docs) {
  return readdirSync(docs)
    .filter((name) => /^v\d+$/.test(name) && existsSync(join(docs, name, 'manifest.json')))
    .map((name) => Number(name.slice(1)))
    .sort((a, b) => a - b);
}

/** Checks a compressed model against its budget; returns problems. */
export function checkBudget(id, result, budget) {
  const problems = [];
  if (budget.triangles !== undefined && result.triangles > budget.triangles) problems.push(`${id} has ${result.triangles} triangles; the budget is ${budget.triangles}`);
  if (result.bytes > budget.bytes) problems.push(`${id} is ${result.bytes} bytes; the budget is ${budget.bytes}`);
  if (result.textures.length > budget.textures) problems.push(`${id} has ${result.textures.length} textures; the budget is ${budget.textures}`);
  for (const texture of result.textures) {
    if (Math.max(...texture.size) > budget.maxTextureSize) problems.push(`${id}'s ${texture.role} texture is ${texture.size.join('x')}; the budget is ${budget.maxTextureSize}`);
  }
  return problems;
}

const escape = (text) => String(text).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

/** Writes `versions.json` and `index.html`. */
export function writeIndex(docs) {
  const all = versions(docs);
  writeFileSync(join(docs, 'versions.json'), `${JSON.stringify({ latest: all.at(-1), versions: all }, null, 2)}\n`);
  const sections = all
    .toReversed()
    .map((version) => {
      const manifest = JSON.parse(readFileSync(join(docs, `v${version}`, 'manifest.json'), 'utf8'));
      const rows = Object.entries(manifest.models)
        .map(([id, model]) => `<tr><td><a href="v${version}/${escape(model.url)}">${escape(id)}</a></td><td>${model.triangles.toLocaleString('en-GB')}</td><td>${(model.bytes / 1e6).toFixed(2)} MB</td><td>${model.textures.length}</td></tr>`)
        .join('\n');
      return `<h2>Version ${version}</h2>\n<p><a href="v${version}/manifest.json">manifest.json</a></p>\n<table><thead><tr><th>Model</th><th>Triangles</th><th>Size</th><th>Textures</th></tr></thead><tbody>\n${rows}\n</tbody></table>`;
    })
    .join('\n');
  writeFileSync(
    join(docs, 'index.html'),
    `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>DJ Experience assets</title>
<style>
  :root { color-scheme: light dark; --fg: #1d1c24; --bg: #f6f5f9; --muted: #5d5b6b; }
  @media (prefers-color-scheme: dark) { :root { --fg: #ecebf2; --bg: #141319; --muted: #a3a1b2; } }
  body { margin: 0 auto; max-width: 46rem; padding: 2rem 1rem; font: 16px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: 0.35rem 0.5rem; border-bottom: 1px solid color-mix(in srgb, var(--fg) 15%, transparent); }
  td:not(:first-child), th:not(:first-child) { text-align: right; font-variant-numeric: tabular-nums; }
  p { color: var(--muted); }
  a { color: inherit; }
</style>
</head>
<body>
<h1>DJ Experience assets</h1>
<p>Compressed 3D models (glTF with Meshopt geometry and KTX2 textures) for <a href="https://dj-experience.adrianeyre.co.uk">DJ Experience</a>. The game pins one version; a published version never changes.</p>
${sections}
</body>
</html>
`,
  );
}
