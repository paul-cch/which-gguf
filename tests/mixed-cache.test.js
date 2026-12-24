'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const engine = require('../docs/kv-cache/budget.js');
const raw = fs.readFileSync(require.resolve('../docs/catalog.json'));
const catalog = JSON.parse(raw);
const mixed = require('../docs/kv-cache/memory.json');
const calculate = engine.index(catalog,mixed);
const swap = rows => rows.find(r => r.kv==='q8_0:q4_0').total - rows.find(r => r.kv==='q4_0:q8_0').total;

test('Every measured context and command selects the stated K and V formats', () => {
  assert.equal(crypto.createHash('sha256').update(raw).digest('hex'),mixed.catalog_sha256);
  let original=0, extra=0, matched=0;
  for (const source of catalog.sources) for (const b of source.variants) {
    const symmetric = catalog.profiles[b.profile];
    const mixedOnly = mixed.profiles[b.profile];
    const supportsBoth = Object.keys(mixedOnly).length>0;
    if (!supportsBoth) matched++;
    const filename = b.files[0].path.split('/').pop();
    for (const ctx of Object.keys(symmetric.f16)) {
      const rows = calculate(b,+ctx);
      assert.equal(new Set(rows.map(r => r.kv)).size,supportsBoth ? 9 : 3);
      for (const r of rows) {
        const [k,v=k] = r.kv.split(':');
        if (k===v) original++;
        else extra++;
        const [state,compute] = (k===v ? symmetric : mixedOnly)[r.kv][ctx];
        assert.equal(r.state,state);
        assert.equal(r.compute,compute);
        assert.equal(r.total,state + compute + b.model_bytes);
        const cmd = engine.command(filename,+ctx,r.k,r.v);
        assert.ok(cmd.startsWith('llama-cli --offline -m ./' + filename + ' '));
        assert.ok(cmd.endsWith('-c ' + ctx + ' -b 512 -ub 128 -ctk ' + k + ' -ctv ' + v));
      }
    }
  }
  assert.equal(original,catalog.counts.plans);
  assert.equal(extra,mixed.plans);
  assert.equal(matched,mixed.matched_only);
});

test('Swapping types changes memory when K and V use different widths', () => {
  for (const [repo,delta] of [['Qwen4-35B-A3B',160],['NemoChonk-Nano-95B-A7B-Preview',64]]) {
    const s = catalog.sources.find(s => s.repo==='unsloth/'+repo+'-GGUF');
    assert.ok(s.variants.length);
    for (const b of s.variants) assert.equal(swap(calculate(b,131072)),delta*2**20);
  }
  const deep = catalog.sources.find(s => s.repo==='unsloth/DeepSeek-V4.1-Flash-1214-GGUF');
  for (const b of deep.variants) assert.equal(calculate(b,131072).length,3);
});

test('A stale table or unsafe command input cannot produce a run command', () => {
  assert.throws(() => engine.index(catalog,{...mixed,snapshot:'other'}));
  assert.throws(() => engine.index(catalog,{...mixed,llama_cpp:'other'}));
  const b = catalog.sources[0].variants[0];
  assert.throws(() => calculate(b,4000));
  const partial = structuredClone(mixed);
  delete partial.profiles[b.profile]['q4_0:q8_0']['2048'];
  assert.throws(() => engine.index(catalog,partial)(b,2048));
  for (const input of ['../test.gguf','$(echo bad).gguf','--help','file.gguf\nwhoami']) {
    assert.throws(() => engine.command(input,2048,'q8_0','q4_0'));
  }
  assert.throws(() => engine.command('file.gguf',2048,'q4_0','f16;exit'));
  assert.throws(() => engine.command('file.gguf','2048','q8_0','q4_0'));
  assert.equal(engine.spareLabel(-1),'>−0.01');
  assert.equal(engine.spareLabel(0),'0.00');
  assert.equal(engine.spareLabel(1),'<0.01');
});
