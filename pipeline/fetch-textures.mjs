// Downloads the CC0 texture sets the `cc0` route uses from ambientCG into
// `sources/textures/<asset>/`. Raw textures are never committed (ADR-0024 in
// the app repo): `sources/` is ignored, and only the compressed KTX2 output
// inside published GLBs is.
//
//     node pipeline/fetch-textures.mjs
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const ASSETS = ['Metal009', 'Plastic006', 'Rubber004'];
const RESOLUTION = '1K-JPG';
const root = join(import.meta.dirname, '..', 'sources', 'textures');

for (const asset of ASSETS) {
  const folder = join(root, asset);
  if (existsSync(join(folder, `${asset}_${RESOLUTION}_Color.jpg`))) {
    console.log(`${asset}: already here`);
    continue;
  }
  mkdirSync(folder, { recursive: true });
  const url = `https://ambientcg.com/get?file=${asset}_${RESOLUTION}.zip`;
  const response = await fetch(url, { headers: { 'User-Agent': 'dj-experience-assets pipeline' } });
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const zip = join(folder, `${asset}.zip`);
  writeFileSync(zip, Buffer.from(await response.arrayBuffer()));
  execFileSync('unzip', ['-o', '-q', zip, '-d', folder]);
  console.log(`${asset}: fetched (CC0, ambientCG)`);
}
