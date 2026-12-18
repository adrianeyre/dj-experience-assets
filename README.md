# DJ Experience assets

Compressed 3D assets for [DJ Experience](https://dj-experience.adrianeyre.co.uk), published to their own GitHub Pages site at **https://adrianeyre.github.io/dj-experience-assets/** (from `docs/`). Keeping them out of the app repo stops models of several MB, re-exported again and again, from bloating its history; this repo's history can be squashed without touching the code (the app's ADR-0024).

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

**A published version never changes.** Fixes and new models go in a new version, and the app takes them by moving its pin. `pipeline/check.mjs --base origin/main` (run by CI) fails if a published version's files change.

## Pipeline (the app's PRD §9.3)

1. **Model in Blender.** `blender/deck.py` builds a digital Deck Model from its gear manifest in the app repo, as procedural Blender Python (the sourcing route chosen in the app's ADR-0047): the chassis, panel, screen housing, the manifest's decorative parts and every control, placed exactly where the manifest puts them and named after them.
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
node pipeline/build.mjs --app <path to the app repo> --version 2
node pipeline/check.mjs
```

`models.json` lists every model: its builder, route, the gear manifest it's built from, and its budget. The build fails if a model is over budget.

### Budgets

| Kind | Triangles | Largest texture | Textures | Compressed size |
| --- | ---: | ---: | ---: | ---: |
| Hero gear (Decks, Mixers) | 30,000 | 1024² | 10 | 2 MB |
| Venue (whole room) | 150,000 | 2048² | 24 | 15 MB |
| Crowd member (instanced, LOD0) | 3,000 | 512² | 3 | 250 kB |
| Prop | 5,000 | 512² | 3 | 300 kB |

## The sourcing spike

`node pipeline/spike.mjs --app <path to the app repo>` builds the same Deck Model through each route that can be produced here, compresses both and renders them under one lighting set-up: [`docs/spike/`](docs/spike/) has the renders and `results.json`. The decision and the routes that couldn't be produced here (a freelancer, bought models) are in the app's ADR-0047. The recorded results come from the placeholder digital Deck the app had then (41,324 triangles); the production Decks are smaller.

## Licence

MIT, like the app. The models are original designs (the app's ADR-0023). The `cc0` route's textures come from [ambientCG](https://ambientcg.com) under CC0.
