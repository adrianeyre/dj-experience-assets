// Downloads the sources the crowd is built from, each pinned to one commit and
// checked against its SHA-256, into `sources/` (ignored: like every source,
// they are never committed, ADR-0024 in the app repo):
// - crowd-sources.json: MakeHuman's CC0 base mesh and macro targets, into
//   `sources/makehuman/` (the bodies, #156);
// - crowd-motion-sources.json: the CMU motion capture clips, into
//   `sources/cmu/` (the animations, #157).
//
//     node pipeline/fetch-crowd-sources.mjs
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { ROOT } from './blender.mjs';

export const CROWD_SOURCES = join(ROOT, 'sources', 'makehuman');
export const MOTION_SOURCES = join(ROOT, 'sources', 'cmu');

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

/** Fetches any file of a lock that's missing from `folder` and checks every one. */
async function fetchLocked(lockFile, folder) {
  const lock = JSON.parse(readFileSync(join(ROOT, lockFile), 'utf8'));
  const missing = Object.entries(lock.files).filter(([file]) => !existsSync(join(folder, file)));
  for (let i = 0; i < missing.length; i += 12) {
    await Promise.all(
      missing.slice(i, i + 12).map(async ([file, { path }]) => {
        const url = `https://raw.githubusercontent.com/${lock.repository}/${lock.commit}/${path}`;
        const response = await fetch(url);
        if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
        mkdirSync(dirname(join(folder, file)), { recursive: true });
        writeFileSync(join(folder, file), Buffer.from(await response.arrayBuffer()));
      }),
    );
  }
  for (const [file, { sha256: expected }] of Object.entries(lock.files)) {
    const actual = sha256(readFileSync(join(folder, file)));
    if (actual !== expected) throw new Error(`${join(folder, file)} has SHA-256 ${actual}, not ${expected}; delete it to fetch it again`);
  }
  if (missing.length > 0) console.log(`Fetched ${missing.length} source(s) from ${lock.repository} ${lock.commit.slice(0, 7)} (${lockFile})`);
  return folder;
}

/** The bodies' sources (MakeHuman, CC0); returns their folder. */
export function fetchCrowdSources() {
  return fetchLocked('crowd-sources.json', CROWD_SOURCES);
}

/** The animations' motion capture (CMU); returns its folder. */
export function fetchMotionSources() {
  return fetchLocked('crowd-motion-sources.json', MOTION_SOURCES);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await fetchCrowdSources();
  await fetchMotionSources();
  console.log('Crowd sources: all present and checked');
}
