// The published site in `docs/` (GitHub Pages serves it): the version folders
// and an index page listing them, with a sticky footer that links to the
// repository ("Website design") and shows the site's version (package.json's,
// which semantic-release sets on every release).
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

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
};
const icon = (name) => `<svg aria-hidden="true" focusable="false" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;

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

// The styles both pages share: the theme, the layout and the sticky footer.
const BASE_STYLE = `  :root { color-scheme: light dark; --fg: #1d1c24; --bg: #f6f5f9; --muted: #5d5b6b; --surface: #ffffff; --line: #dcd9e5; --accent: #c4245b; --focus: #7a1238; }
  @media (prefers-color-scheme: dark) { :root { --fg: #ecebf2; --bg: #141319; --muted: #a3a1b2; --surface: #14131b; --line: #2f2d3b; --accent: #ff4f8b; --focus: #ffd1e1; } }
  html { scroll-padding-bottom: 5rem; }
  body { margin: 0; min-height: 100dvh; display: flex; flex-direction: column; font: 16px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); }
  p { color: var(--muted); }
  a { color: inherit; }
  :focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
  .visually-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
  .site-footer { position: sticky; bottom: 0; z-index: 1; padding: 0.375rem max(1rem, env(safe-area-inset-left)) max(0.375rem, env(safe-area-inset-bottom)); border-top: 1px solid var(--line); background: var(--surface); color: var(--muted); font-size: 0.875rem; line-height: 1.3; }
  @supports (backdrop-filter: blur(1px)) { .site-footer { background: color-mix(in srgb, var(--surface) 84%, transparent); backdrop-filter: blur(16px) saturate(1.3); } }
  .site-footer-list { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.125rem 0.25rem; max-width: 72rem; margin: 0 auto; padding: 0; list-style: none; }
  .site-footer-item { display: inline-flex; align-items: center; gap: 0.45rem; min-height: 44px; padding: 0.5rem 0.8rem; border-radius: 999px; color: inherit; text-decoration: none; transition: color 150ms ease, background-color 150ms ease; }
  .site-footer-item svg { flex: none; color: var(--accent); }
  .site-footer-item:hover { color: var(--fg); background: color-mix(in srgb, var(--fg) 8%, transparent); }
  .site-footer-version { font-variant-numeric: tabular-nums; }
  @media (prefers-reduced-motion: reduce) { .site-footer-item { transition: none; } }`;

const page = ({ title, style, body, version, head = '' }) => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>${title}</title>
<style>
${BASE_STYLE}
${style}
</style>
${head}</head>
<body>
${body}
${footerHtml(version)}
</body>
</html>
`;

/** Writes `versions.json`, `index.html` and `viewer.html`. */
export function writeIndex(docs, version = siteVersion(docs)) {
  const all = versions(docs);
  writeFileSync(join(docs, 'versions.json'), `${JSON.stringify({ latest: all.at(-1), versions: all }, null, 2)}\n`);
  const sections = all
    .toReversed()
    .map((version) => {
      const manifest = JSON.parse(readFileSync(join(docs, `v${version}`, 'manifest.json'), 'utf8'));
      const rows = Object.entries(manifest.models)
        .map(([id, model]) => `<tr><td><a href="v${version}/${escape(model.url)}">${escape(id)}</a></td><td>${model.triangles.toLocaleString('en-GB')}</td><td>${(model.bytes / 1e6).toFixed(2)} MB</td><td>${model.textures.length}</td><td><a href="viewer.html#v${version}/${escape(id)}">View in 3D</a></td></tr>`)
        .join('\n');
      return `<h2>Version ${version}</h2>\n<p><a href="v${version}/manifest.json">manifest.json</a></p>\n<table><thead><tr><th>Model</th><th>Triangles</th><th>Size</th><th>Textures</th><th><span class="visually-hidden">Viewer</span></th></tr></thead><tbody>\n${rows}\n</tbody></table>`;
    })
    .join('\n');
  writeFileSync(
    join(docs, 'index.html'),
    page({
      title: 'DJ Experience assets',
      version,
      style: `  main { flex: 1; width: 100%; max-width: 46rem; margin: 0 auto; padding: 2rem 1rem; box-sizing: border-box; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: 0.35rem 0.5rem; border-bottom: 1px solid color-mix(in srgb, var(--fg) 15%, transparent); }
  td:not(:first-child), th:not(:first-child) { text-align: right; font-variant-numeric: tabular-nums; }`,
      body: `<main>
<h1>DJ Experience assets</h1>
<p>Compressed 3D models (glTF with Meshopt geometry and KTX2 textures) for <a href="https://dj-experience.adrianeyre.co.uk">DJ Experience</a>. The game pins one version; a published version never changes.</p>
<p><a href="viewer.html">Open the 3D viewer</a> to turn, pan and zoom every model.</p>
${sections}
</main>`,
    }),
  );
  writeFileSync(join(docs, 'viewer.html'), viewerHtml(all, version));
}

// three.js for the viewer, pinned, from jsDelivr.
const THREE = 'https://cdn.jsdelivr.net/npm/three@0.170.0';

/** The 3D viewer: every model of every version, turned, panned and zoomed with the mouse. */
export function viewerHtml(all, version) {
  return page({
    title: '3D model viewer',
    version,
    head: `<script type="importmap">${JSON.stringify({ imports: { three: `${THREE}/build/three.module.js`, 'three/addons/': `${THREE}/examples/jsm/` } })}</script>\n`,
    style: `  body { height: 100dvh; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 1rem; padding: 0.75rem 1rem; border-bottom: 1px solid var(--line); background: var(--surface); }
  .bar h1 { margin: 0 auto 0 0; font-size: 1.1rem; }
  .bar label { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.875rem; color: var(--muted); }
  .bar select, .bar button { font: inherit; font-size: 0.875rem; min-height: 36px; padding: 0.25rem 0.6rem; border: 1px solid var(--line); border-radius: 0.5rem; color: var(--fg); background: var(--bg); }
  .bar button { cursor: pointer; }
  .crowd-only[hidden] { display: none; }
  .stage { position: relative; flex: 1; min-height: 18rem; }
  .stage canvas { display: block; width: 100%; height: 100%; touch-action: none; cursor: grab; }
  .stage canvas:active { cursor: grabbing; }
  .status { position: absolute; inset: auto 0 0 0; margin: 0; padding: 0.5rem 1rem; font-size: 0.8125rem; pointer-events: none; }
  .help { position: absolute; top: 0.5rem; left: 1rem; margin: 0; font-size: 0.8125rem; pointer-events: none; }`,
    body: `<header class="bar">
  <h1>3D model viewer</h1>
  <a href="./">All versions</a>
  <label>Version <select id="version">${all.toReversed().map((v) => `<option value="${v}">${v}</option>`).join('')}</select></label>
  <label>Model <select id="model"></select></label>
  <span class="crowd-only" hidden>
    <label>Person <select id="body"></select></label>
    <label>Outfit <select id="outfit"></select></label>
    <label>Hair <select id="hair"></select></label>
    <label>Detail <select id="lod"><option value="near">Near</option><option value="far">Far</option></select></label>
  </span>
  <label><input type="checkbox" id="spin"> Spin</label>
  <button type="button" id="reset">Reset view</button>
</header>
<div class="stage" id="stage">
  <p class="help">Drag to turn and tilt · right-drag or shift-drag to pan · scroll or pinch to zoom</p>
  <p class="status" id="status" role="status" aria-live="polite"></p>
</div>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const $ = (id) => document.getElementById(id);
const stage = $('stage');
const status = (text) => { $('status').textContent = text; };

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
stage.prepend(renderer.domElement);
renderer.domElement.setAttribute('aria-label', 'The model; drag to turn, right-drag to pan, scroll to zoom');
renderer.domElement.tabIndex = 0;

const scene = new THREE.Scene();
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
const sun = new THREE.DirectionalLight(0xffffff, 1.5);
sun.position.set(2, 4, 3);
scene.add(sun, new THREE.HemisphereLight(0xffffff, 0x444455, 0.6));

const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 200);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.screenSpacePanning = true;
controls.listenToKeyEvents(window);

const ktx2 = new KTX2Loader().setTranscoderPath('${THREE}/examples/jsm/libs/basis/').detectSupport(renderer);
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx2);

const theme = () => {
  scene.background = new THREE.Color(getComputedStyle(document.body).backgroundColor);
};
theme();
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', theme);

const resize = () => {
  const { clientWidth: w, clientHeight: h } = stage;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
};
new ResizeObserver(resize).observe(stage);

let manifest = null;
let current = null;
let token = 0;
const cache = new Map();

/** Frames the visible parts of the model. */
function frame() {
  if (!current) return;
  current.updateMatrixWorld(true);
  const box = new THREE.Box3();
  current.traverseVisible((o) => { if (o.isMesh) box.expandByObject(o); });
  if (box.isEmpty()) return;
  const size = box.getSize(new THREE.Vector3());
  const centre = box.getCenter(new THREE.Vector3());
  const radius = size.length() / 2;
  const distance = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2));
  camera.position.copy(centre).add(new THREE.Vector3(0.6, 0.45, 1).normalize().multiplyScalar(distance));
  camera.near = distance / 100;
  camera.far = distance * 100;
  camera.updateProjectionMatrix();
  controls.target.copy(centre);
  controls.minDistance = radius * 0.2;
  controls.maxDistance = distance * 6;
  controls.update();
}

// The crowd's colours are a tint mask the app fills; here each part gets a plain colour.
const TINTS = { body: 0xc68e6a, outfit: 0x3d6fb6, hair: 0x3a2618 };

function showCrowd() {
  const body = $('body').value;
  const lod = $('lod').value;
  const wanted = new Set([\`\${body}-body-\${lod}\`, \`\${body}-outfit-\${$('outfit').value}-\${lod}\`, \`\${body}-hair-\${$('hair').value}-\${lod}\`]);
  current.traverse((o) => {
    // Only the people's parts: their parents (the skeleton and the crowd's root) stay visible.
    if (/^[a-z]+-\\d+-(body|outfit|hair)-/.test(o.name)) o.visible = wanted.has(o.name);
  });
  frame();
}

function fillCrowd(keep) {
  const crowd = manifest.models[$('model').value].crowd;
  const person = crowd.bodies.find((b) => b.id === $('body').value) ?? crowd.bodies[0];
  if (!keep) $('body').innerHTML = crowd.bodies.map((b) => \`<option value="\${b.id}">\${b.id} (\${b.sex}, \${b.build}, \${b.height.toFixed(2)} m)</option>\`).join('');
  $('body').value = person.id;
  const outfit = $('outfit').value;
  const hair = $('hair').value;
  $('outfit').innerHTML = person.outfits.map((o) => \`<option>\${o}</option>\`).join('');
  $('hair').innerHTML = person.hair.map((h) => \`<option>\${h}</option>\`).join('');
  if (person.outfits.includes(outfit)) $('outfit').value = outfit;
  if (person.hair.includes(hair)) $('hair').value = hair;
}

async function loadModel() {
  const version = $('version').value;
  const id = $('model').value;
  const model = manifest.models[id];
  history.replaceState(null, '', \`#v\${version}/\${id}\`);
  const mine = ++token;
  status(\`Loading \${id} (\${(model.bytes / 1e6).toFixed(2)} MB)…\`);
  const key = \`v\${version}/\${model.url}\`;
  try {
    if (!cache.has(key)) cache.set(key, loader.loadAsync(key));
    const gltf = await cache.get(key);
    if (mine !== token) return;
    if (current) scene.remove(current);
    current = gltf.scene;
    scene.add(current);
    document.querySelector('.crowd-only').hidden = !model.crowd;
    if (model.crowd) {
      current.traverse((o) => {
        if (!o.isMesh || o.userData.tinted) return;
        const part = /-(body|outfit|hair)-/.exec(o.name) ?? /-(body|outfit|hair)-/.exec(o.parent?.name ?? '');
        o.material = o.material.clone();
        o.material.vertexColors = false;
        o.material.color.set(TINTS[part?.[1] ?? 'body']);
        o.userData.tinted = true;
      });
      fillCrowd(false);
      showCrowd();
    } else {
      frame();
    }
    status(\`\${id}: \${model.triangles.toLocaleString('en-GB')} triangles, \${(model.bytes / 1e6).toFixed(2)} MB, \${model.textures.length} textures\${model.crowd ? ' · shown in its bind pose, one person at a time' : ''}\`);
  } catch (error) {
    cache.delete(key);
    if (mine === token) status(\`Couldn't load \${id}: \${error.message}\`);
  }
}

async function loadVersion(want) {
  const version = $('version').value;
  manifest = await (await fetch(\`v\${version}/manifest.json\`)).json();
  const ids = Object.keys(manifest.models);
  $('model').innerHTML = ids.map((id) => \`<option>\${id}</option>\`).join('');
  $('model').value = ids.includes(want) ? want : ids[0];
  await loadModel();
}

$('version').addEventListener('change', () => loadVersion($('model').value));
$('model').addEventListener('change', loadModel);
$('body').addEventListener('change', () => { fillCrowd(true); showCrowd(); });
for (const id of ['outfit', 'hair', 'lod']) $(id).addEventListener('change', showCrowd);
$('reset').addEventListener('click', frame);
$('spin').addEventListener('change', (e) => { controls.autoRotate = e.target.checked; });

const [, hashVersion, hashModel] = /^#v(\\d+)\\/(.+)$/.exec(location.hash) ?? [];
if (hashVersion && [...$('version').options].some((o) => o.value === hashVersion)) $('version').value = hashVersion;
resize();
loadVersion(hashModel);

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});
</script>`,
  });
}
