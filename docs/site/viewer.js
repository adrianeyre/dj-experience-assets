// The 3D viewer (viewer.html): every model of every asset version, on the
// shared stage. The address keeps what's shown (#v<version>/<model>, and for
// the crowd /<person>), so a view can be linked to.
import { CROWD_PART, createStage } from './stage.js';
import { describe, formatBytes, formatCount, humanize } from './models.js';

const $ = (id) => document.getElementById(id);
const stageHost = $('stage');
const stage = createStage(stageHost, { label: 'The selected model' });

const ui = {
  version: $('version'),
  models: $('models'),
  name: $('model-name'),
  kind: $('model-kind'),
  summary: $('model-summary'),
  stats: $('model-stats'),
  files: $('model-files'),
  crowd: $('crowd'),
  body: $('body'),
  outfit: $('outfit'),
  hair: $('hair'),
  spin: $('spin'),
  wire: $('wire'),
  reset: $('reset'),
  shot: $('shot'),
  full: $('full'),
  loading: $('loading'),
  bar: $('loading-bar'),
  loadingText: $('loading-text'),
  error: $('error'),
  errorText: $('error-text'),
  retry: $('retry'),
  live: $('live'),
};

let manifest = null;
let version = Number(ui.version.value);
let modelId = null;
let token = 0;

const say = (text) => { ui.live.textContent = text; };
const press = (button, on) => button.setAttribute('aria-pressed', String(on));
stage.onSpinChange = (on) => press(ui.spin, on);

function writeHash() {
  const parts = [`v${version}`, modelId];
  if (manifest?.models[modelId]?.crowd) parts.push(ui.body.value);
  history.replaceState(null, '', `#${parts.join('/')}`);
}

/** The model list: one button per model, the current one pressed. */
function renderModels() {
  ui.models.replaceChildren(
    ...Object.entries(manifest.models).map(([id, model]) => {
      const { kind } = describe(id, model);
      const li = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'model-option';
      button.dataset.model = id;
      button.innerHTML = `<span class="model-option-name"></span><span class="model-option-meta"><span class="tag"></span><span class="num"></span></span>`;
      button.querySelector('.model-option-name').textContent = humanize(id);
      button.querySelector('.tag').textContent = kind;
      button.querySelector('.num').textContent = formatBytes(model.bytes);
      button.addEventListener('click', () => selectModel(id));
      li.append(button);
      return li;
    }),
  );
}

function renderDetails(id, model) {
  const { kind, summary } = describe(id, model);
  ui.name.textContent = humanize(id);
  ui.kind.textContent = kind;
  ui.summary.textContent = summary;
  const rows = [
    ['Triangles', formatCount(model.triangles)],
    ['Size', formatBytes(model.bytes)],
    ['Textures', String(model.textures.length)],
    ['Named nodes', formatCount(model.nodes.length)],
  ];
  if (model.crowd?.animations) rows.push(['Animation clips', formatCount(Object.keys(model.crowd.animations.clips).length)]);
  ui.stats.replaceChildren(
    ...rows.map(([label, value]) => {
      const div = document.createElement('div');
      div.className = 'stat';
      div.innerHTML = '<dt></dt><dd></dd>';
      div.querySelector('dt').textContent = label;
      div.querySelector('dd').textContent = value;
      return div;
    }),
  );
  const links = [[`v${version}/${model.url}`, 'Download GLB'], [`v${version}/manifest.json`, 'manifest.json']];
  if (model.crowd?.animations) links.splice(1, 0, [`v${version}/${model.crowd.animations.url}`, 'Animation texture']);
  ui.files.replaceChildren(
    ...links.map(([href, text]) => {
      const a = document.createElement('a');
      a.className = 'button button-quiet button-sm';
      a.href = href;
      a.textContent = text;
      if (href.endsWith('.glb') || href.endsWith('.bin')) a.download = '';
      return a;
    }),
  );
  for (const button of ui.models.querySelectorAll('.model-option')) {
    if (button.dataset.model === id) button.setAttribute('aria-current', 'true');
    else button.removeAttribute('aria-current');
  }
}

/** The crowd's pickers for one person: their outfits and hair. */
function fillPerson(keepChoices) {
  const crowd = manifest.models[modelId].crowd;
  const person = crowd.bodies.find((b) => b.id === ui.body.value) ?? crowd.bodies[0];
  ui.body.value = person.id;
  const outfit = ui.outfit.value;
  const hair = ui.hair.value;
  ui.outfit.replaceChildren(...person.outfits.map((o) => new Option(humanize(o), o)));
  ui.hair.replaceChildren(...person.hair.map((h) => new Option(humanize(h), h)));
  if (keepChoices && person.outfits.includes(outfit)) ui.outfit.value = outfit;
  if (keepChoices && person.hair.includes(hair)) ui.hair.value = hair;
}

const lod = () => document.querySelector('input[name="lod"]:checked')?.value ?? 'near';

/** Shows one person of the crowd: their body, outfit and hair at the chosen detail. */
function showPerson({ reframe = true } = {}) {
  const body = ui.body.value;
  const wanted = new Set([`${body}-body-${lod()}`, `${body}-outfit-${ui.outfit.value}-${lod()}`, `${body}-hair-${ui.hair.value}-${lod()}`]);
  stage.model?.traverse((o) => {
    // Only the people's parts: their parents (the skeleton and the crowd's root) stay visible.
    if (CROWD_PART.test(o.name)) o.visible = wanted.has(o.name);
  });
  if (reframe) stage.frame();
  writeHash();
}

function setLoading(fraction, text) {
  ui.loading.hidden = fraction === null;
  if (fraction === null) return;
  ui.bar.style.transform = `scaleX(${Math.max(0.04, fraction)})`;
  ui.loadingText.textContent = text;
}

async function selectModel(id, { person } = {}) {
  modelId = id;
  const model = manifest.models[id];
  renderDetails(id, model);
  ui.crowd.hidden = !model.crowd;
  ui.error.hidden = true;
  if (model.crowd) {
    ui.body.replaceChildren(
      ...model.crowd.bodies.map((b) => new Option(`${humanize(b.id)} · ${b.sex}, ${b.build}, ${b.height.toFixed(2)} m`, b.id)),
    );
    if (person && model.crowd.bodies.some((b) => b.id === person)) ui.body.value = person;
    fillPerson(false);
  }
  writeHash();
  const mine = ++token;
  const label = `${humanize(id)} (${formatBytes(model.bytes)})`;
  setLoading(0, `Loading ${label}`);
  try {
    const gltf = await stage.load(`v${version}/${model.url}`, (f) => {
      if (mine === token) setLoading(f, `Loading ${label} · ${Math.round(f * 100)}%`);
    });
    if (mine !== token) return;
    stage.show(gltf.scene, { crowd: Boolean(model.crowd) });
    if (model.crowd) showPerson();
    setLoading(null);
    say(`${humanize(id)} loaded: ${formatCount(model.triangles)} triangles.`);
  } catch (error) {
    if (mine !== token) return;
    setLoading(null);
    ui.error.hidden = false;
    ui.errorText.textContent = `Couldn't load ${humanize(id)}: ${error.message}`;
    say(ui.errorText.textContent);
  }
}

async function selectVersion(want, person) {
  version = Number(ui.version.value);
  setLoading(0, `Loading version ${version}`);
  try {
    const response = await fetch(`v${version}/manifest.json`);
    if (!response.ok) throw new Error(`the manifest answered ${response.status}`);
    manifest = await response.json();
  } catch (error) {
    setLoading(null);
    ui.error.hidden = false;
    ui.errorText.textContent = `Couldn't load version ${version}: ${error.message}`;
    return;
  }
  renderModels();
  const ids = Object.keys(manifest.models);
  await selectModel(ids.includes(want) ? want : ids[0], { person });
}

// ---- Controls --------------------------------------------------------------

ui.version.addEventListener('change', () => selectVersion(modelId));
ui.body.addEventListener('change', () => { fillPerson(true); showPerson(); });
ui.outfit.addEventListener('change', () => showPerson({ reframe: false }));
ui.hair.addEventListener('change', () => showPerson({ reframe: false }));
for (const input of document.querySelectorAll('input[name="lod"]')) input.addEventListener('change', () => showPerson({ reframe: false }));
ui.retry.addEventListener('click', () => (manifest ? selectModel(modelId) : selectVersion(modelId)));

const actions = {
  spin() {
    const on = !stage.spinning;
    stage.setSpin(on);
    press(ui.spin, on);
    say(on ? 'Spinning' : 'Spin stopped');
  },
  wire() {
    const on = ui.wire.getAttribute('aria-pressed') !== 'true';
    stage.setWireframe(on);
    press(ui.wire, on);
    say(on ? 'Wireframe on' : 'Wireframe off');
  },
  reset() {
    stage.frame();
    say('View reset');
  },
  shot() {
    const a = document.createElement('a');
    a.href = stage.snapshot();
    a.download = `${modelId}${manifest.models[modelId].crowd ? `-${ui.body.value}` : ''}-v${version}.png`;
    a.click();
    say('Screenshot saved');
  },
  full() {
    if (document.fullscreenElement) document.exitFullscreen();
    else stageHost.requestFullscreen?.();
  },
};
for (const [name, act] of Object.entries(actions)) ui[name].addEventListener('click', act);
if (!document.fullscreenEnabled) ui.full.hidden = true;
document.addEventListener('fullscreenchange', () => press(ui.full, Boolean(document.fullscreenElement)));

// Single-key shortcuts, except while typing or choosing in a control.
const KEYS = { s: 'spin', w: 'wire', r: 'reset', f: 'full', c: 'shot' };
document.addEventListener('keydown', (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.target.closest('select, input, textarea')) return;
  const action = KEYS[event.key.toLowerCase()];
  if (!action || (action === 'full' && ui.full.hidden)) return;
  event.preventDefault();
  actions[action]();
});

// ---- Start -----------------------------------------------------------------

const [, hashVersion, hashModel, hashPerson] = /^#v(\d+)\/([^/]+)(?:\/([^/]+))?$/.exec(location.hash) ?? [];
if (hashVersion && [...ui.version.options].some((o) => o.value === hashVersion)) ui.version.value = hashVersion;
selectVersion(hashModel, hashPerson);
