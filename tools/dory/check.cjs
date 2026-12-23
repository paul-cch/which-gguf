/* Compare every browser result, link and generated command with the CSV and its pinned sources. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {spawnSync} = require('node:child_process');
const root = path.resolve(__dirname, '../..');
const dir = path.join(root, 'docs/nemotron-dory-2');
const data = require(path.join(dir, 'plans.js'));
const Planner = require(path.join(dir, 'planner.js'));
const manifest = require('./manifest.json');
const planner = new Planner(data);
const csv = fs.readFileSync(path.join(root, 'data/dory-plans.csv'), 'utf8');
assert.equal(createHash('sha256').update(csv).digest('hex'), data.csv);
assert.equal(data.pin, manifest.llama_cpp);
const lines = csv.trimEnd().split('\n'), fields = lines.shift().split(',');
assert.equal(lines.length, 10944);
const links = new Set(), hashes = new Set(), commands = new Set(), groups = new Map();
for (const line of lines) {
  const values = line.split(',');
  assert.equal(values.length, fields.length);
  const x = Object.fromEntries(fields.map((f,i) => [f, values[i]]));
  const file = x.repo_id.split('/')[0] + '/' + x.build;
  const opts = {file, ctx:+x.context_tokens, mode:x.mode, loops:+x.loops, kv:x.cache, ram:8, reserve:2};
  const link = planner.url(opts);
  assert(!links.has(link));
  links.add(link);
  assert.deepEqual(planner.parse(new URL(link).search), {state:opts, invalid:[]});
  const m = planner.measure(opts);
  const f = manifest.files.find(y => y.path === x.path && y.repo === x.repo_id);
  assert(f && f.revision === x.revision && f.sha256 === x.sha256);
  hashes.add(f.sha256);
  assert.deepEqual(m.f, {repo:x.repo_id, revision:x.revision, path:x.path, sha256:x.sha256, name:x.build,
    header:f.header_sha256, bytes:+x.file_bytes, loops:+x.default_loops, mode:x.default_mode, weights:+x.model_bytes});
  assert.equal(planner.matches(f.bytes, f.header_sha256).filter(key => key === file).length, 1);
  assert(planner.matches(f.bytes, f.header_sha256).every(key => planner.files.get(key).sha256 === f.sha256));
  assert.equal(m.f.bytes, f.bytes);
  assert.equal(m.f.loops, f.default_loops);
  assert.equal(m.f.mode, f.default_mode);
  for (const [k,v] of Object.entries({total:'total', context:'context', attention:'attention_kv', rotations:'rotation',
    recurrent:'recurrent', compute:'compute', fitCompute:'fit_compute', fitTotal:'fit_total'})) {
    assert.equal(m[k], Number(x[v + '_bytes']), k);
  }
  assert.equal(m.fits, +x.total_bytes <= 6 * 2 ** 30);
  assert.equal(m.left, 6 * 2 ** 30 - Number(x.total_bytes));
  const id = [file,opts.loops,opts.mode,opts.kv].join(':');
  if (!groups.has(id)) groups.set(id, {opts, fit:[]});
  if (m.fits) groups.get(id).fit.push(opts.ctx);
  const c = planner.commands(opts);
  assert.equal(c.source, 'https://huggingface.co/' + f.repo + '/blob/' + f.revision + '/' + f.path);
  assert(c.build.includes('checkout --detach ' + manifest.llama_cpp));
  assert(c.download.includes('hf download ' + f.repo) && c.download.includes('--revision ' + f.revision));
  assert(c.download.includes(f.sha256) && c.download.includes(f.path) && c.download.includes('sha256sum --check'));
  assert(c.fit.includes('--fit-print on -dev none') && c.server.includes('--host 127.0.0.1'));
  assert(c.server.includes('--parallel 1') && c.server.includes('--fit off'));
  assert.equal(c.overrides, '--override-kv "dory2.num_loops=int:' + x.loops + ',dory2.recurrent_kv_cache_mode=str:' + x.mode + '"');
  for (const text of [c.fit,c.server]) {
    assert(text.includes('-m ./weights/' + f.path));
    assert(text.includes('--offline --no-repack -ngl 0 -fa on -t 2 -b 512 -ub 512'));
    assert(text.includes('-c ' + x.context_tokens + ' -ctk ' + x.cache + ' -ctv ' + x.cache));
    assert(text.endsWith(c.overrides));
  }
  for (const cmd of [c.build,c.download,c.fit,c.server]) commands.add(cmd);
}
assert.equal(hashes.size, 49);
assert.equal(planner.files.size, 57);
assert.deepEqual([...planner.files].filter(([, f]) => f.mode === 'last_loop').map(([key]) => key), ['paulccg/LastLoop-Q4_K_M']);
assert.throws(() => new Planner({...data, models:[{...data.models[0], mode:'bad'}, ...data.models.slice(1)]}));
assert.deepEqual(planner.matches(1,'0'.repeat(64)), []);
assert.equal(planner.matches(manifest.files[0].bytes, manifest.files[0].header_sha256).length, 3);
for (const {opts,fit} of groups.values()) assert.equal(planner.limit(opts), Math.max(0,...fit));
for (const query of ['ctx=1', 'loops=0', 'loops=5', 'file=constructor', 'file=../foo', 'kv=Q4', 'kv=f16&kv=q4_0',
  'mode=per_loop%0Aecho', 'file=%22%3E%3Cscript%3E', 'ram=0', 'ram=NaN', 'ram=8e0', 'reserve=8', 'reserve=-1']) {
  const {state,invalid} = planner.parse(query);
  assert(invalid.length);
  assert.deepEqual(planner.commands(state), planner.commands(planner.initial));
}
assert.equal(planner.limit({...planner.initial, ram:1, reserve:0}),0);
assert.throws(() => planner.measure({...planner.initial, reserve:8}));
assert.throws(() => planner.commands({...planner.initial, file:'a && b'}));
assert.throws(() => new Planner({...data, models:[{...data.models[0], path:'z$(id).gguf'}, ...data.models.slice(1)]}));
const result = spawnSync('bash',['-n'],{input:[...commands].join('\n'), encoding:'utf8'});
assert.equal(result.status, 0, result.stderr);
console.log(links.size, 'plans and URLs,', groups.size, 'context limits,', hashes.size, 'unique files,', commands.size, 'shell commands checked');
