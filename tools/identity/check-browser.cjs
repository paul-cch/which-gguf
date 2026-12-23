/* Compare every browser pair and every lookup with the three Parquet exports. */
'use strict';
const fs = require('node:fs');
const {join} = require('node:path');
const zlib = require('node:zlib');
const assert = require('node:assert/strict');
const GGUFIndex = require('../../docs/identify/lookup.js');
const packed = fs.readFileSync(join(__dirname, '../../docs/identify/catalog.js'), 'ascii');
const index = new GGUFIndex(JSON.parse(zlib.gunzipSync(Buffer.from(packed.split('"')[1], 'base64'))));
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
assert.equal(index.paths, data.files.length);
let urls = new Set();
for (const [sha, size, repo, revision, path] of data.files) {
  const match = index.check(sha, size);
  const entry = match.paths.find(p => p.name === path && p.repo === repo && p.revision === revision);
  assert.ok(entry);
  const url = new URL(GGUFIndex.link(entry));
  assert.equal(url.origin, 'https://huggingface.co');
  assert.equal(decodeURIComponent(url.pathname), '/' + repo + '/blob/' + revision + '/' + path);
  urls.add(url.href);
}
assert.equal(urls.size, data.files.length);
let layerCount = 0;
for (const file of index.files.values()) layerCount += file.layers.length;
assert.equal(layerCount, data.layers.length);
for (const [tag, id, role, sha, size, paths] of data.layers) {
  const result = index.lookup(tag);
  assert.equal(result.manifests[0].id, id);
  const matches = index.lookup(id.slice(0, 12));
  assert.ok(matches.manifests.some(m => m.id === id && m.tags.includes(tag)));
  const found = index.lookup('sha256-' + sha).files[0];
  assert.equal(found.size, size);
  assert.equal(found.paths.length, paths);
  assert.ok(found.layers.some(l => l.role === role && l.tag === tag && l.id === id));
}
const byFirst = new Map();
let pairs = 0;
for (const [key, choices] of index.choices()) {
  pairs += choices.length * (choices.length - 1) / 2;
  for (const group of choices) {
    const id = key + '/' + group.parts.get(1).path.name;
    assert.ok(!byFirst.has(id));
    byFirst.set(id, group);
  }
}
assert.equal(pairs, data.pairs.length);
for (const row of data.pairs) {
  const [repo, revision, left, right, countA, countB, sizeA, sizeB, n, shared, needB, needA] = row;
  const key = repo + '@' + revision + '/';
  const a = byFirst.get(key + left), b = byFirst.get(key + right);
  assert.equal(a.total, countA);
  assert.equal(b.total, countB);
  const p = GGUFIndex.compare(a, b), reverse = GGUFIndex.compare(b, a);
  assert.equal(p.reuse, shared);
  assert.equal(reverse.reuse, shared);
  assert.equal(p.need, needB);
  assert.equal(reverse.need, needA);
  assert.equal(p.total, sizeB);
  assert.equal(reverse.total, sizeA);
  assert.equal(p.parts.filter(t => t.old).length, n);
}
const keys = Array.from(byFirst.values());
assert.throws(() => GGUFIndex.compare(keys[0], keys[0]));
assert.throws(() => GGUFIndex.compare(keys[0], keys.at(-1)));
const all = Array.from(index.sets.values());
for (const g of all) {
  const parts = Array.from(g.parts.values());
  const first = index.groups([parts[0].sha, parts[0].sha]).find(r => r.parts === g.parts);
  assert.equal(first.present, 1);
  const checked = index.groups(parts.map(p => p.sha)).find(r => r.parts === g.parts);
  assert.equal(checked.present, parts.length);
  assert.equal(checked.total - checked.present, checked.unlisted);
  assert.equal(checked.missing.length, 0);
}
console.log(urls.size, 'Hub paths,', layerCount, 'layer records,', all.length, 'sets and', pairs, 'pairs in both directions passed');
