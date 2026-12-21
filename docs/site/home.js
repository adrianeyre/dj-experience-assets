// The index's interactive parts: the hero's live preview of the latest
// version's models, and the renders gallery's filters and lightbox.
import { createStage } from './stage.js';
import { formatCount, humanize } from './models.js';

// ---- Hero preview -----------------------------------------------------------

const host = document.getElementById('hero-stage');
if (host) {
  const version = host.dataset.version;
  const caption = document.getElementById('hero-caption');
  const open = document.getElementById('hero-open');
  const choices = [...document.querySelectorAll('[data-preview]')];
  let stage = null;
  let token = 0;

  async function preview(id) {
    const manifest = await (await fetch(`v${version}/manifest.json`)).json();
    const model = manifest.models[id];
    for (const choice of choices) choice.setAttribute('aria-pressed', String(choice.dataset.preview === id));
    open.href = `viewer.html#v${version}/${id}`;
    caption.textContent = `${humanize(id)} · ${formatCount(model.triangles)} triangles`;
    host.setAttribute('aria-busy', 'true');
    const mine = ++token;
    try {
      const gltf = await stage.load(`v${version}/${model.url}`);
      if (mine !== token) return;
      stage.show(gltf.scene, { crowd: Boolean(model.crowd) });
      if (model.crowd) {
        // One person, near detail, in the first outfit and hair they have.
        const person = model.crowd.bodies[0];
        const wanted = new Set([`${person.id}-body-near`, `${person.id}-outfit-${person.outfits[0]}-near`, `${person.id}-hair-${person.hair[0]}-near`]);
        gltf.scene.traverse((o) => { if (/^[a-z]+-\d+-(body|outfit|hair)-/.test(o.name)) o.visible = wanted.has(o.name); });
        stage.frame();
      }
    } catch {
      caption.textContent = `Couldn't load ${humanize(id)}`;
    } finally {
      host.removeAttribute('aria-busy');
    }
  }

  // Start the preview only when it is about to come into view, so the page itself loads fast.
  const start = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    start.disconnect();
    stage = createStage(host, { spin: true, label: 'A preview of the model' });
    preview(choices.find((c) => c.getAttribute('aria-pressed') === 'true')?.dataset.preview ?? choices[0].dataset.preview);
  }, { rootMargin: '200px' });
  start.observe(host);
  for (const choice of choices) choice.addEventListener('click', () => stage && preview(choice.dataset.preview));
}

// ---- Renders gallery ----------------------------------------------------------

const gallery = document.getElementById('renders-grid');
if (gallery) {
  const tabs = [...document.querySelectorAll('[data-filter]')];
  const count = document.getElementById('renders-count');
  const show = (filter) => {
    let shown = 0;
    for (const item of gallery.children) {
      const match = filter === 'all' || item.dataset.group === filter;
      item.hidden = !match;
      if (match) shown += 1;
    }
    for (const tab of tabs) tab.setAttribute('aria-pressed', String(tab.dataset.filter === filter));
    count.textContent = `${shown} render${shown === 1 ? '' : 's'}`;
  };
  for (const tab of tabs) tab.addEventListener('click', () => show(tab.dataset.filter));
  show(tabs.find((t) => t.getAttribute('aria-pressed') === 'true')?.dataset.filter ?? 'all');

  // The lightbox: a modal dialog with the full render, its caption and previous/next.
  const dialog = document.getElementById('lightbox');
  const image = document.getElementById('lightbox-image');
  const title = document.getElementById('lightbox-title');
  const full = document.getElementById('lightbox-full');
  let index = -1;
  let opener = null;
  const visibleLinks = () => [...gallery.querySelectorAll('li:not([hidden]) a')];

  const openAt = (link) => {
    const links = visibleLinks();
    index = links.indexOf(link);
    image.src = link.href;
    image.alt = link.querySelector('img').alt;
    image.width = Number(link.dataset.width);
    image.height = Number(link.dataset.height);
    title.textContent = link.dataset.caption;
    full.href = link.href;
  };
  gallery.addEventListener('click', (event) => {
    const link = event.target.closest('a');
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    opener = link;
    openAt(link);
    dialog.showModal();
  });
  const step = (by) => {
    const links = visibleLinks();
    if (links.length) openAt(links[(index + by + links.length) % links.length]);
  };
  document.getElementById('lightbox-prev').addEventListener('click', () => step(-1));
  document.getElementById('lightbox-next').addEventListener('click', () => step(1));
  for (const close of dialog.querySelectorAll('[data-close]')) close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowLeft') step(-1);
    if (event.key === 'ArrowRight') step(1);
  });
  // A click on the backdrop closes it.
  dialog.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });
  dialog.addEventListener('close', () => {
    opener?.focus();
    image.removeAttribute('src');
  });
}
