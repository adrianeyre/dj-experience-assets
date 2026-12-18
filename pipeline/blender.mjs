// Runs the Blender model builders headless.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

export const ROOT = join(import.meta.dirname, '..');
const BLENDER = process.env.BLENDER ?? 'blender';

/**
 * Builds one model with `blender/<builder>.py` from its gear manifest and
 * returns the builder's stats (triangles, nodes, textures) and how long it took.
 */
export function buildRaw({ builder, manifest, route, out, stats }) {
  const started = performance.now();
  execFileSync(
    BLENDER,
    ['-b', '--factory-startup', '-P', join(ROOT, 'blender', `${builder}.py`), '--', '--manifest', manifest, '--out', out, '--route', route, '--textures', join(ROOT, 'sources', 'textures'), '--stats', stats],
    { stdio: ['ignore', 'ignore', 'inherit'] },
  );
  return { ...JSON.parse(readFileSync(stats, 'utf8')), seconds: (performance.now() - started) / 1000 };
}

/** Renders the review shots of a GLB. */
export function render(glb, out, samples = 96) {
  execFileSync(BLENDER, ['-b', '--factory-startup', '-P', join(ROOT, 'blender', 'render.py'), '--', '--glb', glb, '--out', out, '--samples', String(samples)], {
    stdio: ['ignore', 'ignore', 'inherit'],
  });
}
