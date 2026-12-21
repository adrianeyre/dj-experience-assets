// The published site in `docs/` (GitHub Pages serves it): the version folders,
// an index page (a live preview, the latest version's models, the crowd's
// renders and every version) and a 3D viewer. Both pages share a sticky
// footer that links to the repository ("Website design") and shows the site's
// version (package.json's, which semantic-release sets on every release).
//
// The pages' styles and scripts are static files in `docs/site/`; this writes
// only the HTML, from the manifests.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { describe, formatBytes, formatCount, humanize } from '../docs/site/models.js';

/** The repository the footer's "Website design" link and version point to. */
export const REPOSITORY = 'https://github.com/adrianeyre/dj-experience-assets';

/** The site's version: package.json's, beside `docs/`. */
export function siteVersion(docs) {
  return JSON.parse(readFileSync(join(dirname(docs), 'package.json'), 'utf8')).version;
}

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

// Lucide icons (ISC licence), drawn at 24 by 24, as the app's footer uses.
const ICONS = {
  design: '<path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4"/><path d="M9 18c-4.51 2-5-2-7-2"/>',
  version: '<path d="M12 8v4l3 3"/><path d="M3.05 11a9 9 0 1 1 .5 4"/><path d="M3 4v5h5"/>',
  box: '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/>',
  arrowRight: '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
  arrowLeft: '<path d="m12 19-7-7 7-7"/><path d="M19 12H5"/>',
  spin: '<path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/>',
  reset: '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="3"/>',
  wire: '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/><path d="M9 3v18"/><path d="M15 3v18"/>',
  camera: '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/>',
  full: '<path d="M8 3H5a2 2 0 0 0-2 2v3"/><path d="M21 8V5a2 2 0 0 0-2-2h-3"/><path d="M3 16v3a2 2 0 0 0 2 2h3"/><path d="M16 21h3a2 2 0 0 0 2-2v-3"/>',
  close: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  prev: '<path d="m15 18-6-6 6-6"/>',
  next: '<path d="m9 18 6-6-6-6"/>',
  external: '<path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>',
  keyboard: '<path d="M10 8h.01"/><path d="M12 12h.01"/><path d="M14 8h.01"/><path d="M16 12h.01"/><path d="M18 8h.01"/><path d="M6 8h.01"/><path d="M7 16h10"/><path d="M8 12h.01"/><rect width="20" height="16" x="2" y="4" rx="2"/>',
  alert: '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
};
const icon = (name, size = 18) => `<svg class="icon" aria-hidden="true" focusable="false" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;

// The brand mark: a record, as DJ Experience's.
const BRAND_MARK = '<svg class="brand-mark" aria-hidden="true" focusable="false" viewBox="0 0 32 32"><circle cx="16" cy="16" r="14.5" fill="currentColor" opacity=".18"/><circle cx="16" cy="16" r="14.5" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="16" cy="16" r="9" fill="none" stroke="currentColor" stroke-width="1.25" opacity=".55"/><circle cx="16" cy="16" r="4" fill="currentColor"/><path d="M16 4.5a11.5 11.5 0 0 1 11.5 11.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';

/** The footer: "Website design" (the repository) and the site's version (its release notes). */
export function footerHtml(version) {
  const v = escape(version);
  return `<footer class="site-footer">
  <ul class="site-footer-list" aria-label="About this site">
    <li><a class="site-footer-item" href="${REPOSITORY}" target="_blank" rel="noopener noreferrer">${icon('design')}<span>Website design<span class="visually-hidden"> (source on GitHub, opens in a new tab)</span></span></a></li>
    <li><a class="site-footer-item" href="${REPOSITORY}/releases" target="_blank" rel="noopener noreferrer" aria-label="Version ${v}, release notes on GitHub, opens in a new tab">${icon('version')}<span>Version <span class="site-footer-version">${v}</span></span></a></li>
  </ul>
</footer>`;
}

// three.js for the stage, pinned, from jsDelivr (docs/site/stage.js says the same).
const THREE = 'https://cdn.jsdelivr.net/npm/three@0.170.0';
const IMPORT_MAP = `<script type="importmap">${JSON.stringify({ imports: { three: `${THREE}/build/three.module.js`, 'three/addons/': `${THREE}/examples/jsm/` } })}</script>`;

const page = ({ title, description, bodyClass, head = '', body, version }) => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex">
<meta name="description" content="${escape(description)}">
<meta name="theme-color" content="#0b0a10" media="(prefers-color-scheme: dark)">
<meta name="theme-color" content="#f7f6fa" media="(prefers-color-scheme: light)">
<title>${escape(title)}</title>
<link rel="icon" href="data:image/svg+xml,${encodeURIComponent(BRAND_MARK.replace('class="brand-mark" aria-hidden="true" focusable="false" ', 'xmlns="http://www.w3.org/2000/svg" color="#ff4f8b" '))}">
<link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>
<link rel="stylesheet" href="site/site.css">
${head}</head>
<body class="${bodyClass}">
<a class="skip-link" href="#main">Skip to content</a>
${body}
${footerHtml(version)}
</body>
</html>
`;

const header = (nav) => `<header class="site-header">
  <div class="wrap site-header-inner">
    <a class="brand" href="./">${BRAND_MARK}<span>DJ Experience <small>assets</small></span></a>
    <nav class="site-nav" aria-label="Site">${nav}</nav>
  </div>
</header>`;

/** A JPEG's size in pixels, from its start-of-frame marker. */
function jpegSize(file) {
  const bytes = readFileSync(file);
  let at = 2;
  while (at < bytes.length) {
    const marker = bytes[at + 1];
    const length = bytes.readUInt16BE(at + 2);
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) return { width: bytes.readUInt16BE(at + 7), height: bytes.readUInt16BE(at + 5) };
    at += 2 + length;
  }
  return { width: 1600, height: 900 };
}

// The crowd's review sheets (`--renders`), with what each shows.
const SHEETS = {
  lineup: 'Every person in the crowd, side by side',
  booth: 'The crowd as the DJ sees it from the Booth',
  hair: 'Every hair style',
  'hair-men': 'Hair styles on the men',
  'hair-back': 'Hair from behind',
  lods: 'Near and far levels of detail',
};

/** The crowd's renders in docs/crowd/: the review sheets, each person in their outfits, and each clip's turntable. */
function renders(docs, crowd) {
  const folder = join(docs, 'crowd');
  if (!existsSync(folder)) return [];
  const jpgs = (dir) => (existsSync(dir) ? readdirSync(dir).filter((name) => name.endsWith('.jpg')).sort() : []);
  const items = [];
  for (const name of jpgs(folder)) {
    const id = basename(name, '.jpg');
    const person = crowd?.bodies.find((b) => b.id === id);
    const group = SHEETS[id] ? 'sheets' : 'people';
    const caption = SHEETS[id] ?? (person ? `${humanize(id)}: ${person.sex}, ${person.build}, ${person.height.toFixed(2)} m, in every outfit` : `${humanize(id)} in every outfit`);
    items.push({ group, src: `crowd/${name}`, caption, ...jpegSize(join(folder, name)) });
  }
  const order = Object.keys(SHEETS);
  items.sort((a, b) => (a.group === b.group ? (a.group === 'sheets' ? order.indexOf(basename(a.src, '.jpg')) - order.indexOf(basename(b.src, '.jpg')) : a.src.localeCompare(b.src)) : a.group === 'sheets' ? -1 : 1));
  for (const name of jpgs(join(folder, 'animations'))) {
    const id = basename(name, '.jpg');
    const clip = crowd?.animations?.clips[id];
    const where = clip?.style ? `${humanize(clip.style)} style` : clip?.group ? humanize(clip.group) : 'clip';
    items.push({ group: 'animations', src: `crowd/animations/${name}`, caption: `${humanize(id)} (${where.toLowerCase()}), a turntable across its loop`, ...jpegSize(join(folder, 'animations', name)) });
  }
  return items;
}

/** Writes `versions.json`, `index.html` and `viewer.html`. */
export function writeIndex(docs, version = siteVersion(docs)) {
  const all = versions(docs);
  writeFileSync(join(docs, 'versions.json'), `${JSON.stringify({ latest: all.at(-1), versions: all }, null, 2)}\n`);
  const manifests = new Map(all.map((v) => [v, JSON.parse(readFileSync(join(docs, `v${v}`, 'manifest.json'), 'utf8'))]));
  writeFileSync(join(docs, 'index.html'), indexHtml(docs, all, manifests, version));
  writeFileSync(join(docs, 'viewer.html'), viewerHtml(all, version));
}

function indexHtml(docs, all, manifests, siteVersion) {
  const latest = all.at(-1);
  const manifest = manifests.get(latest);
  const models = Object.entries(manifest.models);
  const crowd = models.find(([, m]) => m.crowd)?.[1].crowd;
  const triangles = models.reduce((sum, [, m]) => sum + m.triangles, 0);
  const bytes = models.reduce((sum, [, m]) => sum + m.bytes + (m.crowd?.animations?.bytes ?? 0), 0);
  const featured = models.find(([id]) => /deck/.test(id))?.[0] ?? models[0][0];

  const cards = models
    .map(([id, model]) => {
      const { kind, summary } = describe(id, model);
      return `<li class="model-card">
        <div class="model-card-head"><h3>${escape(humanize(id))}</h3><span class="tag">${escape(kind)}</span></div>
        <p>${escape(summary)}</p>
        <dl class="model-card-stats">
          <div><dt>Triangles</dt><dd class="num">${formatCount(model.triangles)}</dd></div>
          <div><dt>Size</dt><dd class="num">${formatBytes(model.bytes)}</dd></div>
          <div><dt>Textures</dt><dd class="num">${model.textures.length}</dd></div>
        </dl>
        <div class="model-card-actions">
          <a class="button button-primary button-sm" href="viewer.html#v${latest}/${escape(id)}">${icon('box')}View in 3D<span class="visually-hidden">: ${escape(humanize(id))}</span></a>
          <a class="button button-quiet button-sm" href="v${latest}/${escape(model.url)}" download>${icon('download')}GLB<span class="visually-hidden"> of ${escape(humanize(id))}, ${formatBytes(model.bytes)}</span></a>
        </div>
      </li>`;
    })
    .join('\n      ');

  const items = renders(docs, crowd);
  const counts = { all: items.length, sheets: 0, people: 0, animations: 0 };
  for (const item of items) counts[item.group] += 1;
  const filters = [['all', 'All'], ['sheets', 'Sheets'], ['people', 'People'], ['animations', 'Animations']]
    .filter(([key]) => counts[key] > 0)
    .map(([key, label]) => `<button type="button" class="chip" data-filter="${key}" aria-pressed="${key === 'sheets'}">${label} <span class="num">${counts[key]}</span></button>`)
    .join('');
  const gallery = items
    .map((item, i) => `<li data-group="${item.group}"><a href="${escape(item.src)}" data-caption="${escape(item.caption)}" data-width="${item.width}" data-height="${item.height}"><img src="${escape(item.src)}" alt="${escape(item.caption)}" width="${item.width}" height="${item.height}" loading="${i < 6 ? 'eager' : 'lazy'}" decoding="async"><span class="render-caption">${escape(item.caption)}</span></a></li>`)
    .join('\n        ');

  const versionRows = all
    .toReversed()
    .map((v) => {
      const m = manifests.get(v);
      const entries = Object.entries(m.models);
      const size = entries.reduce((sum, [, model]) => sum + model.bytes + (model.crowd?.animations?.bytes ?? 0), 0);
      return `<tr>
          <th scope="row"><span class="num">v${v}</span>${v === latest ? ' <span class="tag tag-accent">Latest</span>' : ''}</th>
          <td>${entries.map(([id]) => `<a href="viewer.html#v${v}/${escape(id)}">${escape(humanize(id))}</a>`).join(', ')}</td>
          <td class="num">${formatBytes(size)}</td>
          <td><a href="v${v}/manifest.json">manifest.json</a></td>
        </tr>`;
    })
    .join('\n        ');

  const previewChoices = models
    .map(([id]) => `<button type="button" class="chip" data-preview="${escape(id)}" aria-pressed="${id === featured}">${escape(humanize(id))}</button>`)
    .join('');

  return page({
    title: 'DJ Experience assets',
    description: 'Compressed 3D models for DJ Experience: decks, a sampler and a rigged, animated crowd, with a 3D viewer.',
    bodyClass: 'home',
    version: siteVersion,
    head: `${IMPORT_MAP}\n<script type="module" src="site/home.js"></script>\n`,
    body: `${header(`<a class="nav-section" href="#models">Models</a><a class="nav-section" href="#renders">Renders</a><a class="nav-section" href="#versions">Versions</a><a class="button button-primary button-sm" href="viewer.html">${icon('box')}3D viewer</a>`)}
<main id="main">
  <section class="hero" aria-labelledby="hero-title">
    <div class="wrap hero-grid">
      <div class="hero-copy">
        <h1 id="hero-title">3D models for DJ&nbsp;Experience</h1>
        <p class="lead">Asset version ${latest} holds the decks, sampler and crowd of <a href="https://dj-experience.adrianeyre.co.uk">DJ Experience</a>, modelled in Blender from code and compressed for the web: Meshopt geometry and KTX2 textures. The game pins one version, and a published version never changes.</p>
        <div class="hero-actions">
          <a class="button button-primary" href="viewer.html">${icon('box')}Open the 3D viewer</a>
          <a class="button button-quiet" href="#models">Browse the models${icon('arrowRight')}</a>
        </div>
        <dl class="stats">
          <div class="stat"><dt>Models</dt><dd>${models.length}</dd></div>
          <div class="stat"><dt>Triangles</dt><dd>${formatCount(triangles)}</dd></div>
          <div class="stat"><dt>Download</dt><dd>${formatBytes(bytes)}</dd></div>
          ${crowd ? `<div class="stat"><dt>People</dt><dd>${crowd.bodies.length}</dd></div>` : ''}
        </dl>
      </div>
      <figure class="hero-stage-card">
        <div class="stage-host hero-stage" id="hero-stage" data-version="${latest}" aria-busy="true">
          <p class="stage-hint">Drag to turn · scroll to zoom</p>
        </div>
        <figcaption>
          <div class="chips" role="group" aria-label="Model to preview">${previewChoices}</div>
          <div class="hero-stage-foot"><span id="hero-caption" class="hero-caption" aria-live="polite"></span><a id="hero-open" class="hero-open" href="viewer.html#v${latest}/${escape(featured)}">Open in the viewer${icon('arrowRight')}</a></div>
        </figcaption>
      </figure>
    </div>
  </section>

  <section class="section" id="models" aria-labelledby="models-title">
    <div class="wrap">
      <div class="section-head">
        <h2 id="models-title">Models</h2>
        <p>Version ${latest}, as the game loads it. <a href="v${latest}/manifest.json">manifest.json</a> lists every model's size, SHA-256 and named nodes.</p>
      </div>
      <ul class="model-grid" role="list">
      ${cards}
      </ul>
    </div>
  </section>
${items.length ? `
  <section class="section" id="renders" aria-labelledby="renders-title">
    <div class="wrap">
      <div class="section-head">
        <h2 id="renders-title">Crowd renders</h2>
        <p>Review renders from the build: every person in every outfit under one lighting set-up, the hair and level-of-detail sheets, and a turntable of each animation clip across its loop.</p>
      </div>
      <div class="gallery-bar">
        <div class="chips" role="group" aria-label="Show">${filters}</div>
        <p id="renders-count" class="gallery-count" aria-live="polite"></p>
      </div>
      <ul class="render-grid" id="renders-grid" role="list">
        ${gallery}
      </ul>
    </div>
  </section>
  <dialog class="lightbox" id="lightbox" aria-labelledby="lightbox-title">
    <div class="lightbox-frame">
      <header class="lightbox-head">
        <h2 id="lightbox-title"></h2>
        <a class="icon-button" id="lightbox-full" target="_blank" rel="noopener" aria-label="Open the full-size render in a new tab">${icon('external')}</a>
        <button type="button" class="icon-button" data-close aria-label="Close">${icon('close')}</button>
      </header>
      <img id="lightbox-image" src="${escape(items[0]?.src ?? '')}" alt="${escape(items[0]?.caption ?? '')}" width="${items[0]?.width ?? 1600}" height="${items[0]?.height ?? 900}" loading="lazy" decoding="async">
      <div class="lightbox-nav">
        <button type="button" class="button button-quiet button-sm" id="lightbox-prev">${icon('prev')}Previous</button>
        <button type="button" class="button button-quiet button-sm" id="lightbox-next">Next${icon('next')}</button>
      </div>
    </div>
  </dialog>` : ''}

  <section class="section" id="pipeline" aria-labelledby="pipeline-title">
    <div class="wrap">
      <div class="section-head">
        <h2 id="pipeline-title">How they're made</h2>
        <p>Every model is built from source by <a href="${REPOSITORY}">this repository</a>'s pipeline; nothing is modelled by hand, and source files never enter Git.</p>
      </div>
      <ol class="steps" role="list">
        <li><h3>Model in Blender</h3><p>Procedural Blender Python builds each Deck and Sampler from its gear manifest in the app, every control where the manifest puts it. The crowd is built on MakeHuman's CC0 base mesh.</p></li>
        <li><h3>Animate</h3><p>Motion capture and hand-keyed loops are retargeted onto one shared skeleton and baked into a bone animation texture.</p></li>
        <li><h3>Compress</h3><p>glTF Transform quantises geometry and compresses it with Meshopt; Basis Universal turns textures into KTX2.</p></li>
        <li><h3>Check and publish</h3><p>Budgets, SHA-256s, loop seams and foot slide are checked, then the version is committed here and served by GitHub Pages.</p></li>
      </ol>
    </div>
  </section>

  <section class="section" id="versions" aria-labelledby="versions-title">
    <div class="wrap">
      <div class="section-head">
        <h2 id="versions-title">Versions</h2>
        <p>Each version is a folder, <code>v&lt;n&gt;/</code>, with its manifest. Fixes and new models go in a new version, which the game takes by moving its pin.</p>
      </div>
      <div class="table-scroll" role="region" aria-labelledby="versions-title" tabindex="0">
        <table class="versions">
          <thead><tr><th scope="col">Version</th><th scope="col">Models</th><th scope="col">Size</th><th scope="col">Manifest</th></tr></thead>
          <tbody>
        ${versionRows}
          </tbody>
        </table>
      </div>
    </div>
  </section>
</main>`,
  });
}

/** The 3D viewer: every model of every version, turned, panned and zoomed with the mouse. */
export function viewerHtml(all, siteVersion) {
  const latest = all.at(-1);
  const shortcuts = [
    ['Drag', 'Turn and tilt'],
    ['Right-drag or Shift-drag', 'Pan'],
    ['Scroll or pinch', 'Zoom'],
    ['Arrow keys', 'Pan (on the model)'],
    ['S', 'Spin'],
    ['W', 'Wireframe'],
    ['R', 'Reset the view'],
    ['C', 'Save a screenshot'],
    ['F', 'Full screen'],
  ];
  return page({
    title: '3D model viewer · DJ Experience assets',
    description: 'Turn, pan and zoom every DJ Experience 3D model.',
    bodyClass: 'viewer-page',
    version: siteVersion,
    head: `${IMPORT_MAP}\n<link rel="modulepreload" href="site/stage.js">\n<script type="module" src="site/viewer.js"></script>\n`,
    body: `${header(`<a href="./" aria-label="All assets">${icon('arrowLeft')}<span class="nav-label" aria-hidden="true">All assets</span></a><label class="version-picker"><span class="nav-label">Version</span><select id="version">${all.toReversed().map((v) => `<option value="${v}">v${v}${v === latest ? ' (latest)' : ''}</option>`).join('')}</select></label>`)}
<main id="main" class="viewer">
  <div class="stage-host viewer-stage" id="stage">
    <div class="stage-toolbar" role="toolbar" aria-label="View">
      <button type="button" class="icon-button" id="spin" aria-pressed="false" aria-keyshortcuts="S" title="Spin (S)">${icon('spin')}<span class="visually-hidden">Spin</span></button>
      <button type="button" class="icon-button" id="wire" aria-pressed="false" aria-keyshortcuts="W" title="Wireframe (W)">${icon('wire')}<span class="visually-hidden">Wireframe</span></button>
      <button type="button" class="icon-button" id="reset" aria-keyshortcuts="R" title="Reset the view (R)">${icon('reset')}<span class="visually-hidden">Reset the view</span></button>
      <button type="button" class="icon-button" id="shot" aria-keyshortcuts="C" title="Save a screenshot (C)">${icon('camera')}<span class="visually-hidden">Save a screenshot</span></button>
      <button type="button" class="icon-button" id="full" aria-pressed="false" aria-keyshortcuts="F" title="Full screen (F)">${icon('full')}<span class="visually-hidden">Full screen</span></button>
    </div>
    <div class="stage-loading" id="loading" hidden>
      <p id="loading-text">Loading</p>
      <div class="progress" aria-hidden="true"><div class="progress-bar" id="loading-bar"></div></div>
    </div>
    <div class="stage-error" id="error" role="alert" hidden>
      ${icon('alert', 22)}
      <p id="error-text"></p>
      <button type="button" class="button button-quiet button-sm" id="retry">Try again</button>
    </div>
    <p class="stage-hint">Drag to turn · right-drag to pan · scroll to zoom</p>
  </div>

  <aside class="panel" aria-label="Models and details">
    <section class="panel-section" aria-labelledby="models-title">
      <h2 class="panel-title" id="models-title">Models</h2>
      <ul class="model-list" id="models" role="list"></ul>
    </section>

    <section class="panel-section details" aria-labelledby="model-name">
      <p class="eyebrow" id="model-kind"></p>
      <h2 id="model-name">Loading…</h2>
      <p class="details-summary" id="model-summary"></p>
      <fieldset class="crowd-picker" id="crowd" hidden>
        <legend>Person</legend>
        <label class="field"><span>Who</span><select id="body"></select></label>
        <div class="field-row">
          <label class="field"><span>Outfit</span><select id="outfit"></select></label>
          <label class="field"><span>Hair</span><select id="hair"></select></label>
        </div>
        <div class="field">
          <span id="lod-label">Detail</span>
          <div class="segmented" role="radiogroup" aria-labelledby="lod-label">
            <label><input type="radio" name="lod" value="near" checked><span>Near</span></label>
            <label><input type="radio" name="lod" value="far"><span>Far</span></label>
          </div>
        </div>
      </fieldset>
      <dl class="stats stats-compact" id="model-stats"></dl>


      <div class="details-files" id="model-files"></div>
    </section>

    <details class="panel-section shortcuts">
      <summary>${icon('keyboard')}Mouse and keyboard</summary>
      <dl>${shortcuts.map(([keys, what]) => `<div><dt>${keys.split(' or ').map((k) => `<kbd>${escape(k)}</kbd>`).join(' or ')}</dt><dd>${escape(what)}</dd></div>`).join('')}</dl>
    </details>
  </aside>
  <p class="visually-hidden" id="live" role="status" aria-live="polite"></p>
</main>`,
  });
}
