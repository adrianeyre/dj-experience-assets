// Runs the Blender model builders headless.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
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

/**
 * Builds the crowd with `blender/crowd.py` from its CC0 sources and a seed,
 * and bakes its animations from the motion capture into `animations`. Returns
 * its stats (the catalogue, triangle counts, clips and any problems) and how
 * long it took. With `renders`, also renders every body and outfit into that
 * folder; with `clipRenders`, a turntable of every clip into that one.
 */
export function buildCrowd({ sources, motion, seed, out, animations, stats, renders, clipRenders, samples }) {
  const started = performance.now();
  const extra = [
    ...(renders ? ['--renders', renders, '--samples', String(samples ?? 48)] : []),
    ...(motion ? ['--motion', motion, '--animations', animations] : []),
    ...(clipRenders ? ['--motion-renders', clipRenders] : []),
  ];
  try {
    execFileSync(BLENDER, ['-b', '--factory-startup', '-P', join(ROOT, 'blender', 'crowd.py'), '--', '--sources', sources, '--seed', String(seed), '--out', out, '--stats', stats, ...extra], {
      stdio: ['ignore', 'ignore', 'inherit'],
    });
  } catch (error) {
    const problems = existsSync(stats) ? (JSON.parse(readFileSync(stats, 'utf8')).problems ?? []) : [];
    throw new Error(`blender/crowd.py failed${problems.length ? `:\n${problems.map((p) => `  - ${p}`).join('\n')}` : ''}`, { cause: error });
  }
  return { ...JSON.parse(readFileSync(stats, 'utf8')), seconds: (performance.now() - started) / 1000 };
}

/** Renders the review shots of a GLB. */
export function render(glb, out, samples = 96) {
  execFileSync(BLENDER, ['-b', '--factory-startup', '-P', join(ROOT, 'blender', 'render.py'), '--', '--glb', glb, '--out', out, '--samples', String(samples)], {
    stdio: ['ignore', 'ignore', 'inherit'],
  });
}
