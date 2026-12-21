# DJ Experience assets

Compressed 3D assets for [DJ Experience](https://dj-experience.adrianeyre.co.uk), published to their own GitHub Pages site at **https://dj-experience-assets.adrianeyre.co.uk** (from `docs/`; `docs/CNAME` sets the domain, and `https://adrianeyre.github.io/dj-experience-assets/` redirects to it). Keeping them out of the app repo stops models of several MB, re-exported again and again, from bloating its history; this repo's history can be squashed without touching the code (the app's ADR-0024).

## Custom domain

The site's domain is set by `docs/CNAME`. It resolves only while Cloudflare (which serves DNS for `adrianeyre.co.uk`) has this record:

| Type | Name | Target | Proxy |
| --- | --- | --- | --- |
| `CNAME` | `dj-experience-assets` | `adrianeyre.github.io` | Proxied |

Without it, the domain doesn't resolve, and because GitHub redirects the github.io address to the custom domain, the whole site goes down, including the asset copy in the app's build. The record is proxied, so Cloudflare serves the site's HTTPS certificate and redirects HTTP to HTTPS, like the other `adrianeyre.co.uk` sites.

## How the app uses them

Each asset version is a folder, `docs/v<n>/`, with a `manifest.json` and the models it lists:

```json
{
  "version": 1,
  "models": {
    "flagship-digital-deck": { "url": "models/flagship-digital-deck.glb", "bytes": 480508, "sha256": "…", "triangles": 27432, "nodes": ["body", "play", "…"] }
  }
}
```

The app pins one version (`ASSET_VERSION` in `apps/web/src/app/assets/manifest.ts`). Its build copies that version from this site, checking each model against its SHA-256, and serves it from the app's own site at `https://dj-experience.adrianeyre.co.uk/gear-assets/v<n>/` (the app's ADR-0048). A gear manifest's `asset` names a model in it, and each control's `mesh.node` names a node in that model.

**A published version never changes.** Fixes and new models go in a new version, and the app takes them by moving its pin. `pipeline/check.mjs --base origin/main` (run by CI) fails if a published version's files change. The versions were reset once: versions 1–8 were removed and version 9 became version 1 (the check allows a change only when every version above the new latest is removed, and the app's pin must move with it).

## The site

`docs/index.html` is the site's front page: a live, draggable preview of the latest version's models, a card for each model, the crowd's renders from `docs/crowd/` (filterable, in a lightbox), how the models are made and every version. `docs/viewer.html` is a 3D viewer for every model of every version: pick a model (the crowd one person at a time, with their outfit, hair and level of detail, in its bind pose with plain colours in place of the app's tints), then drag to turn and tilt, right-drag or shift-drag to pan, and scroll or pinch to zoom, with spin, wireframe, reset, screenshot and full-screen controls (keys S, W, R, C and F). Its address keeps the view (`viewer.html#v1/crowd/adult-05`). Both follow DJ Experience's own look, in dark and light.

The pages' styles and scripts are static files in `docs/site/` (`site.css`; `stage.js`, the shared three.js stage; `viewer.js`; `home.js`; `models.js`), and they load three.js 0.170 from jsDelivr. `pnpm site` (`pipeline/write-site.mjs`, also run by the build and by each release) writes the two pages' HTML from the manifests, and `versions.json`.

Both pages have a sticky footer with **Website design** (this repository) and the site's **version** (its GitHub releases), like the app's footer. The site's version is `package.json`'s, separate from the asset versions.

## Releases

Every merge into `main` runs semantic-release (`.github/workflows/release.yml`, `.releaserc.json`). If the merged commits include a releasable [Conventional Commit](https://www.conventionalcommits.org) (`feat:`, `fix:`, `perf:` or a breaking change), it sets the next version in `package.json`, rewrites the two pages so their footers show it, updates `CHANGELOG.md`, commits them to `main` as `chore(release): x.y.z [skip ci]`, tags it `vX.Y.Z` and creates a GitHub release. Pages then republishes `docs/`.

## Pipeline (the app's PRD §9.3)

1. **Model in Blender.** `blender/deck.py` builds a digital Deck Model from its gear manifest in the app repo, as procedural Blender Python (the sourcing route chosen in the app's ADR-0047): the chassis, panel, screen housing, the manifest's decorative parts and every control, placed exactly where the manifest puts them and named after them. `blender/sampler.py` builds a Sampler Model the same way, reusing the Deck builder's chassis, controls and materials, and adds a sampler's pad lattice, step LEDs, side rails, palm rest and rear sockets.
2. **Export glTF** (an uncompressed GLB in `out/raw/`).
3. **Compress geometry with Meshopt** and quantise it (`pipeline/compress.mjs`, with glTF Transform).
4. **Compress textures to KTX2** with Basis Universal: ETC1S for colour and data maps, UASTC for normal maps.
5. **Commit the compressed output** in `docs/v<n>/`, which Pages publishes.
6. The app **loads it in three.js** through React Three Fiber, with `GLTFLoader`, the Meshopt decoder and `KTX2Loader`.

Source `.blend` files and raw textures are never committed (`.gitignore`, enforced by `pipeline/check.mjs`), and Git LFS isn't used.

## Building a new version

Needs Blender 5.3+ on the `PATH` (or `BLENDER=/path/to/blender`), [Basis Universal](https://github.com/BinomialLLC/basis_universal) (`basisu`, for example `brew install basis_universal`), Node 26 and pnpm.

```sh
pnpm install
pnpm textures                      # only for the cc0 route: fetches CC0 textures into sources/ (ignored)
node pipeline/build.mjs --app <path to the app repo> --version 2 [--renders] [--clip-renders]
node pipeline/check.mjs
```

`--renders` also renders the crowd into `docs/crowd/` (Cycles, a minute or two), and `--clip-renders` only its animations' turntables into `docs/crowd/animations/` (Workbench, seconds). While working on the crowd, `blender/crowd.py`'s `--strip-renders <dir> --strip-clips <ids>` renders each clip's poses across its loop from the Booth's side (`STRIP_CROP=x0,x1,y0,y1` zooms in), and `CROWD_RENDERS=hair,booth` limits `--renders` to those sheets. `--replace` rebuilds a version that isn't on `main` yet.

`models.json` lists every model: its builder, route, the gear manifest it's built from, and its budget. The build fails if a model is over budget.

### Budgets

| Kind | Triangles | Largest texture | Textures | Compressed size |
| --- | ---: | ---: | ---: | ---: |
| Hero gear (Decks, Mixers) | 30,000 | 1024² | 10 | 2 MB |
| Venue (whole room) | 150,000 | 2048² | 24 | 15 MB |
| Crowd (all bodies, outfits and hair) | 4,000–6,000 a person near, 1,700–2,300 far | 512² | 3 | 2 MB |
| Prop | 5,000 | 512² | 3 | 300 kB |

## The crowd

`blender/crowd.py` builds the crowd's bodies (`crowd` in `models.json`, the app's issue #156). It is procedural Blender Python on a CC0 base, the MakeHuman hm08 mesh and its macro targets (`crowd-sources.json` pins them by commit and SHA-256; `pnpm crowd:sources` or the build fetches them into `sources/makehuman/`, which is ignored, along with the motion capture below into `sources/cmu/`). The same seed (156) gives the same bytes, and the build takes about 2 seconds inside Blender.

- **16 bodies**: 12 adults (a range of builds, heights and sexes), 2 children and 2 older adults, each a blend of the macro targets.
- **One shared skeleton** of 29 bones: 26 that deform, and `prop-hand-l`, `prop-hand-r` and `prop-head` for phones, lighters and headphones. Every body is refitted to it, so one animation set drives them all; a body's natural height is in the manifest, and the app scales an instance by `scale` (height ÷ skeleton height).
- **5 outfit cuts** (T-shirt, vest, shirt, hoodie, dress) and **6 hair styles** (crop, short, curly, bob, long, bun). Each body has 3–4 cuts and 4–6 styles: 273 combinations.
- **Relaxed hands and hair that lies flush**: MakeHuman's splayed modelling hand is posed relaxed in every body's mesh, every finger weighted to the `fingers` bone, and hair thins to its edges with strands and crown-to-nape shading, so it doesn't read as a helmet.
- **Two levels of detail**: near (4,000–6,000 triangles a person) and far (1,700–2,300). Each part is decimated once, on the reference body, and bound to its surface, so a part's topology is the same on every body.
- **Tinting**: `COLOR_0` is a tint mask. RGB weigh the part's three slots (`tints` in the manifest: skin/hair/white for the body, top/bottoms/shoes for outfits, hair for hair) and A is a shade. The app fills the slots from the Venue's `clothes`, skin and hair palettes (grey hair for older guests). A 256² face map (brows, lips, eyes and shading, KTX2) is the skin material's occlusion texture. `shading` in the manifest gives the formulas.

The manifest entry carries the catalogue under `crowd`: the skeleton, level-of-detail budgets, tint slots, shading, every body (age group, sex, build, height, scale, outfits, hair) and the node names (`<body>-body-<lod>`, `<body>-outfit-<cut>-<lod>`, `<body>-hair-<style>-<lod>`). The build and `pipeline/check.mjs` check it: triangle counts, one shared skeleton, the attachment bones, every listed node resolving, and the sources' licence.

[`docs/crowd/`](docs/crowd/) has renders of every body in every outfit under one lighting set-up, with hair, level-of-detail and Booth-view sheets. The sources and their licences are in [`SOURCES.md`](SOURCES.md).

### Animations

`blender/crowd_motion.py` bakes the crowd's animations (the app's issue #157) into one **bone animation texture**, `models/crowd-animations.bin` beside the crowd GLB, as ADR-0054 and the spike chose. The bake takes under a second.

- **Motion capture** from the CMU Graphics Lab database (`crowd-motion-sources.json` pins 8 clips) is retargeted on to the shared skeleton. Each crowd bone copies the world rotation of the dancer's bone it maps to, turned from the dancer's T-pose on to the crowd's A-pose, so limbs point where the dancer's did, in the crowd's proportions.
- **Loops**: each clip is cut into a loop a whole (even) number of beats long. A dance's reference tempo comes from the bounce of the dancer's hips when it clearly repeats, and otherwise from the tempo (100–135 BPM) whose loop ends match best; idle clips use 120 BPM. The dancer's travel and turn across the loop are taken out (a walk keeps its `metresPerBeat`), the loop is turned to face the Booth on average, and what is left of the seam is spread over the whole loop.
- **Keyed by hand**: nodding and two-stepping, the jumps with hands up, and the reactions motion capture lacks (booing, turning away, looking aside, murmuring, cheering, a phone or lighter held up, crowd surfing, shouting, standing at the side) are poses over beats, with leg IK keeping planted feet still.
- **Music Moments** (the app's ADR-0060 and issue #211): the crowd's reactions to what's in the music, keyed by hand at 120 BPM in group `moment`, each with half-time and double-time versions like the Energy Groups. `moment-hands-up` (4 beats, Lead In: both hands overhead waving side to side, wrists leading, a knee bounce on every beat, the hands highest on the downbeat), `moment-clap` (4 beats, Build: an overhead clap on every whole beat, above and in front of the head; its double-time version is the faster clap on a roll), `moment-crouch` (8 beats, Build into Drop: from a deep coil the person springs up on beat 0, is at the top of a ballistic jump with arms flung overhead at beat 0.5 and lands just before beat 1, bounces, then sinks a little more each beat back into the coil, the arms swinging back for the spring), and a loose Breakdown sway, two beats each way (`moment-sway`, `moment-sway-phone` filming with the right hand, `moment-sway-lighter` with a lighter held high in the left). They're keyed with more than the older clips: periodic monotone curves, arms by IK to wrist targets with the elbows on a true hinge and the hands aimed (fingers and palm, the palm found from the body mesh), legs on a knee hinge to feet that roll on the ball, and secondary motion (wrists, chest, head) trailing the main motion.
- **Energy Groups**: idle sway, groove (nodding and two-stepping), full dancing and jumping, each with at least 3 loops. Each loop also has a half-time and a double-time version that share its rows and count them as twice or half as many beats.
- **Dance Styles** (the app's issue #164): four styles that match Genres, each with its own loops in the groove, dancing and jumping Energy Groups, keyed by hand. The app plays them in place of the general club loops while a Track of a matching Genre leads; idle sway is shared. Each has a groove loop, a dancing loop and two jumping loops, one of them with hands up, all with half-time and double-time versions.

  | Style | Groove | Dancing | Jumping |
  | --- | --- | --- | --- |
  | `skank` (drum and bass) | nodding skank | the skank | gun fingers, hands up |
  | `footwork` (house) | the jack | heel-toe | skipping, hands up |
  | `stomp` (techno) | heavy nod | stamping | fist pump, hands up |
  | `conga` (disco, the wedding) | step-touch with snaps | the conga (one, two, three, kick) | conga kicks, hands up waving |

  A style's clips carry `style` and are listed under `styles` in the manifest, not `groups`, so an app that doesn't know about styles never picks them.
- **The texture**: RGBA16F, 87 texels wide (three a bone: the rows of its 3×4 matrix) and one row a frame at 8 frames a beat. Every clip's rows sit one after another, 2,048 rows in all, the most WebGL2 promises. A bone's matrix moves a point of the bind pose (metres, glTF space) to where it is posed; the GLB's positions are quantised, so the app multiplies it by the rest skinning matrix (joint world × inverse bind), which is the same for every bone. The manifest's `crowd.animations.format.layout` says the same.

The manifest's `crowd.animations` lists every clip (its rows, frames, beats, reference BPM, loop points, source, and the prop a clip `holds` in a hand bone), the Energy Groups and the Dance Styles by timing, the download (about 2 MB gzipped with the bodies, against a 3 MB budget) and the sources. The build and `pipeline/check.mjs` check it again from the float16 data: every loop's seam (no bone moves further from the last frame to the first than in the frames beside it), beat and frame counts, the groups and their timings, every Dance Style's loops, every reaction, the 2,048-row limit, the download budget, and every motion capture clip listed in `SOURCES.md`. For the Music Moments they also check, from the float16 data, that every one is there with both timings, that a planted foot (the ball on the floor, or the ankle with the heel down) moves less than 3 mm across the floor from frame to frame (`footSlideMetres` in the manifest), and that each palm's centre stays outside an ellipsoid round the head and hair grown by 35 mm (`handClearance`, at least 1). The build also skins every body with every hair style at every frame of each Music Moment and fails if a forearm or hand goes into the head and hair, the other arm, the torso or its own leg, an upper arm into the head, or one shin into the other (`blender/crowd_motion_check.py`, Blender's BVH overlap test; the rest pose has none on any body). That takes about 25 seconds.

[`docs/crowd/animations/`](docs/crowd/animations/) has a turntable of every clip: a body at eight moments across the loop, each turned a further 45°, skinned from the baked texture itself.

## The sourcing spike

`node pipeline/spike.mjs --app <path to the app repo>` builds the same Deck Model through each route that can be produced here, compresses both and renders them under one lighting set-up: [`docs/spike/`](docs/spike/) has the renders and `results.json`. The decision and the routes that couldn't be produced here (a freelancer, bought models) are in the app's ADR-0047. The recorded results come from the placeholder digital Deck the app had then (41,324 triangles); the production Decks are smaller.

## Licence

MIT, like the app. The models are original designs (the app's ADR-0023). The `cc0` route's textures come from [ambientCG](https://ambientcg.com) under CC0, and the crowd is built from MakeHuman's CC0 base mesh and targets (none of MakeHuman's AGPL code, rig or weights), with animations from the CMU motion capture database (free for all uses): see [`SOURCES.md`](SOURCES.md).
