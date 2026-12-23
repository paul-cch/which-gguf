// Maintainer tool. Bind each source and output chunk to the supported release.
// The separate GGML check verifies the entire candidate before publication.
import { createHash } from 'node:crypto';
import { open, readFile, writeFile } from 'node:fs/promises';
import { checkRecipe, transform, digest, SOURCE } from '../../docs/loyal-6gb/fold.mjs';

const [path, layout, dest, manifest] = process.argv.slice(2);
if (!path || !layout || !dest || !manifest) throw Error('Usage: record.mjs ORIGINAL BASE_JSON OUTPUT MANIFEST');
const r = JSON.parse(await readFile(layout, 'utf8'));
checkRecipe(r, false);
const source = await open(path, 'r');
const out = await open(dest, 'wx', 0o600);
const before = createHash('sha256'), after = createHash('sha256');
const state = {};
r.blocks = [];
try {
  if ((await source.stat()).size !== r.size) throw Error('Unexpected source size');
  for (let i = 0; i < r.size; i += r.chunk) {
    const n = Math.min(r.chunk, r.size - i);
    const raw = Buffer.allocUnsafe(n);
    const { bytesRead } = await source.read(raw, 0, n, i);
    if (bytesRead !== n) throw Error('Incomplete source');
    before.update(raw);
    const check = await digest(raw);
    const result = transform(raw, i, r, state);
    after.update(result);
    r.blocks.push([check, await digest(result)]);
    await out.writeFile(result);
  }
  await out.sync();
  if (before.digest('hex') !== SOURCE) throw Error('Source digest mismatch');
  r.output = after.digest('hex');
  if ((await out.stat()).size !== r.size - r.header + r.data) throw Error('Output size mismatch');
  checkRecipe(r);
  await writeFile(manifest, JSON.stringify(r) + '\n', { flag: 'wx' });
  console.log('Verified source, wrote', r.blocks.length, 'chunks, output SHA-256', r.output);
} finally {
  await source.close();
  await out.close();
}
