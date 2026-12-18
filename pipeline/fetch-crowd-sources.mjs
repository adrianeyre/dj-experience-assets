// Downloads the CC0 sources the crowd is built from (crowd-sources.json):
// MakeHuman's base mesh and macro targets, pinned to one commit and checked
// against their SHA-256, into `sources/makehuman/`. Like every source, they
// are never committed (ADR-0024 in the app repo): `sources/` is ignored.
//
//     node pipeline/fetch-crowd-sources.mjs
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { ROOT } from './blender.mjs';

export const CROWD_SOURCES = join(ROOT, 'sources', 'makehuman');

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

/** Fetches any missing source and checks every one; returns the sources folder. */
export async function fetchCrowdSources() {
  const lock = JSON.parse(readFileSync(join(ROOT, 'crowd-sources.json'), 'utf8'));
  const missing = Object.entries(lock.files).filter(([file]) => !existsSync(join(CROWD_SOURCES, file)));
  for (let i = 0; i < missing.length; i += 12) {
    await Promise.all(
      missing.slice(i, i + 12).map(async ([file, { path }]) => {
        const url = `https://raw.githubusercontent.com/${lock.repository}/${lock.commit}/${path}`;
        const response = await fetch(url);
        if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
        mkdirSync(dirname(join(CROWD_SOURCES, file)), { recursive: true });
        writeFileSync(join(CROWD_SOURCES, file), Buffer.from(await response.arrayBuffer()));
      }),
    );
  }
  for (const [file, { sha256: expected }] of Object.entries(lock.files)) {
    const actual = sha256(readFileSync(join(CROWD_SOURCES, file)));
    if (actual !== expected) throw new Error(`sources/makehuman/${file} has SHA-256 ${actual}, not ${expected}; delete it to fetch it again`);
  }
  if (missing.length > 0) console.log(`Fetched ${missing.length} crowd source(s) (CC0, MakeHuman ${lock.commit.slice(0, 7)})`);
  return CROWD_SOURCES;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await fetchCrowdSources();
  console.log('Crowd sources: all present and checked');
}
