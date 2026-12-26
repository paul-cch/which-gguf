'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const web = path.join(__dirname, '../docs/context-length/slots');
const api = require(path.join(web, 'slots.js'));
const data = path.join(__dirname, '../data/server-slots');
const json = name => JSON.parse(fs.readFileSync(path.join(data, name + '.json'), 'utf8'));
const bundle = JSON.parse(fs.readFileSync(path.join(web, 'runs.js'), 'utf8')
  .replace(/^const SlotRuns = /, '').replace(/;\s*$/, ''));
const defaults = api.defaults;

test('all displayed runs agree with the recorded log and all three server endpoints', () => {
  let runs = 0, slots = 0, trials = 0;
  for (const model of bundle.models) {
    const source = json(model.id);
    assert.equal(source.runs.length, model.rows.length);
    for (const [i, row] of model.rows.entries()) {
      const actual = source.runs[i];
      assert.equal(row.id, actual.case);
      assert.equal(row.flags, actual.args.join(' '));
      const info = api.predict(row.config);
      for (const field of ['pool','sequence','unified','slots','train','slot']) {
        assert.equal(info[field], actual[field], model.id + '/' + row.id + '/' + field);
        assert.equal(info[field], row[field]);
      }
      assert.equal(info.slot, actual.props);
      assert.equal(info.slot, actual.models);
      assert.deepEqual(actual.slot_sizes, Array(info.slots).fill(info.slot));
      assert.equal(info.sequence, actual.cells);
      assert.equal(row.kv_mib, actual.kv_mib);
      assert.equal(row.state_mib, actual.state_mib);
      runs++;
      slots += info.slots;
      const cfg = {...row.config, reply: 512};
      assert.deepEqual(api.parse(api.link(cfg)), cfg);
      if (actual.trials.length) {
        const n = info.slot;
        const [full, short, boundary, exact] = actual.trials;
        assert.equal(full.input, n);
        assert.equal(full.status, 400);
        assert.equal(short.input + short.output, n);
        assert.equal(short.output, short.request - 1);
        assert.equal(short.truncated, true);
        assert.equal(boundary.input + boundary.output, n);
        assert.equal(boundary.truncated, true);
        assert.equal(exact.input, api.budget(info, exact.request).single);
        assert.equal(exact.output, exact.request);
        assert.equal(exact.truncated, false);
        trials += actual.trials.length;
      }
    }
  }
  assert.deepEqual([runs, slots, trials], [48,168,12]);
});

test('automatic slots, explicit slots, omitted context, padding and training limits', () => {
  const split = {...defaults, layout:'split'};
  assert.deepEqual(api.budget(api.predict(defaults), 512), {single:7679, even:2048, together:1535});
  assert.deepEqual(api.budget(api.predict(split), 512), {single:1535, even:2048, together:1535});
  assert.equal(api.flags(defaults), '-c 8192');
  assert.equal(api.flags(split), '-c 8192 -np 4 --no-kv-unified');
  assert.equal(api.predict({...split, slots:3}).pool, 8448);
  assert.equal(api.predict({...split, ctx:8193}).pool, 9216);
  assert.equal(api.predict({...defaults, ctx:16384}).slot, 8192);
  assert.equal(api.predict({...defaults, ctx:null, cap:3072}).pool, 12288);
  assert.equal(api.predict({...defaults, ctx:0, cap:3072}).pool, 8192);
  assert.equal(api.flags({...defaults, ctx:null, cap:3072}), '--kv-unified-per-slot 3072');
  assert.equal(api.predict({...split, cap:3072}).slot, 2048);
  assert.equal(api.budget(api.predict(split), 2048).single, 0);
});

test('reverse planning pins the requested window even for non-aligned sizes', () => {
  for (let slots = 1; slots <= 64; slots++) {
    for (const n of [1,255,256,257,3000,8192,127999,524288]) {
      const plan = api.fixed(slots, n, 524288);
      const info = api.predict(plan);
      assert.equal(info.slot, n);
      assert.equal(info.pool, Math.ceil(n / 256) * 256 * slots);
      assert.equal(info.slots, slots);
      assert.equal(info.unified, false);
      assert.equal(info.sequence % 256, 0);
      assert.equal(plan.cap, n % 256 === 0 ? 0 : n);
    }
  }
  assert.throws(() => api.fixed(4, 8193, 8192));
  assert.throws(() => api.fixed(64, 2 ** 29, 2 ** 30));
});

test('both ways of reading a running server preserve missing fields', () => {
  for (const item of json('setup').examples) {
    assert.deepEqual(api.read(item.excerpt), item.log);
    assert.deepEqual(api.read('\x1b[34m' + item.excerpt.replaceAll('\n', '\x1b[0m\r\n')), item.log);
    assert.deepEqual(api.read(JSON.stringify(item.log)), item.log);
    const v = api.read(JSON.stringify(item.api));
    assert.deepEqual(v, item.api);
    assert.equal(api.budget(v, 120).together, null);
    const partial = api.read(item.excerpt.trim().split('\n').pop());
    assert.deepEqual(partial, {...item.log, train:null, pool:null, sequence:null});
    assert.equal(api.budget(partial, 120).together, partial.unified ? null : partial.slot - 121);
  }
});

test('ambiguous reports are rejected without reflecting log lines', () => {
  const [auto, split] = json('setup').examples;
  const secret = 'private-example';
  for (const value of [
    '', secret, auto.excerpt + split.excerpt, split.excerpt + split.excerpt,
    auto.excerpt.replace('n_slots = 4', 'n_slots = 9999'),
    split.excerpt.replace('n_ctx_slot = 2048', 'n_ctx_slot = 4096'),
    auto.excerpt.replace('kv_unified = \'true\'', 'kv_unified = \'false\''),
    auto.excerpt.replace('n_ctx_slot = 8192', 'n_ctx_slot = 0'),
    JSON.stringify({...split.log, path:secret}), JSON.stringify({...split.log, pool:8193}),
    JSON.stringify({...auto.api, slot:true}), JSON.stringify({...auto.api, slot:1.5}),
    JSON.stringify({...auto.api, unified:'no'}), JSON.stringify({...auto.api, train:8191}),
    ' '.repeat(api.limit + 1), '🥝'.repeat(api.limit / 4) + auto.excerpt,
  ]) {
    assert.throws(() => api.read(value), e => e.publicMessage && !e.message.includes(secret));
  }
});

test('links and commands accept only numerical settings and known layouts', () => {
  assert.equal(api.tokens(' 8k '), 8192);
  assert.equal(api.tokens('1 M'), 1048576);
  for (const raw of ['+123', '-1', '.', '1.2K', '34359738368', '3G', '1e8', '9 && whoami', '']) {
    assert.equal(api.tokens(raw), null);
  }
  for (const cfg of [{slots:65}, {ctx:2147483647}, {layout:'raw'}, {cap:-1}, {ctx:'2K'}]) {
    assert.throws(() => api.flags({...defaults, ...cfg}));
  }
  assert.deepEqual(api.parse('#layout=split&ctx=1%3Btest'), defaults);
  assert.equal(api.link(api.parse('#layout=auto&path=private')).includes('private'), false);
  assert.equal(api.link({...defaults, text:'secret'}), api.link(defaults));
});

test('preemption, truncation and rejection match the 16 four-prompt measurements', () => {
  const cases = json('four-prompts').runs;
  assert.equal(cases.length, 16);
  assert.equal(bundle.batches.length, 4);
  for (const [i, group] of bundle.batches.entries()) {
    assert.equal(group.modes.length, 4);
    for (const [j, result] of group.modes.entries()) {
      const row = cases[i * 4 + j];
      assert.deepEqual(group.lengths, row.inputs);
      assert.equal(result.mode, row.mode);
      assert.equal(row.slot, api.predict({...defaults, ctx:1024, layout:['auto','split','shared','shared'][j], cap:j===3?256:0}).slot);
      assert.equal(result.replayed, row.resumed.reduce((total, x) => total + x.tokens, 0));
      assert.equal(result.pauses, row.paused.length);
      assert.equal(result.replayed, j%2 === 0 ? [0,255,63,0][i] : 0);
      assert.equal(result.pauses, Number(result.replayed > 0));
      assert.equal(result.code, row.status);
      if (row.status === 400) {
        assert.equal(result.output, null);
        assert.equal(row.refused_input, Math.max(...group.lengths));
        assert.ok(row.refused_input > row.slot);
      } else {
        assert.deepEqual(row.responses.map(r => r.tokens_predicted), Array(4).fill(result.output));
        assert.equal(result.output, j%2 === 1 && i === 1 ? 8 : 16);
        assert.ok(row.responses.every(r => r.truncated === (result.output === 8)));
      }
    }
  }
});
