// Rewrites `docs/versions.json`, `docs/index.html` and `docs/viewer.html` from the published
// versions and package.json's version. semantic-release runs it after it sets
// the new version (.releaserc.json), so the footer shows the release.
//
//     node pipeline/write-site.mjs
import { join } from 'node:path';
import { ROOT } from './blender.mjs';
import { writeIndex } from './site.mjs';

writeIndex(join(ROOT, 'docs'));
console.log('Wrote docs/index.html, docs/viewer.html and docs/versions.json');
