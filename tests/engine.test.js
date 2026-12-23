const test = require('node:test');
const assert = require('node:assert/strict');
const Fit = require('../docs/engine.js');
const data = require('../docs/catalog.json');
const index = Fit.catalog(data);

test('every displayed number comes from a distinct native plan', () => {
  let plans = 0;
  let split = 0;
  const seen = new Set();
  for (const [key, {source, build}] of index.keys) {
    const files = build.files;
    assert.ok(Fit.size(build) >= build.model_bytes * 0.60, key);
    assert.ok(build.repacked_bytes <= build.model_bytes);
    if (files.length > 1) {
      split++;
      for (const [n,f] of files.entries()) {
        const part = f.path.match(/-(\d{5})-of-(\d{5})\.gguf$/);
        assert.equal(Number(part[1]), n + 1);
        assert.equal(Number(part[2]), files.length);
      }
    }
    const s = {...Fit.defaults, repo:source.repo, quant:build.quant};
    assert.deepEqual(index.decode(Fit.encode(s)),s);
    for (const kv of Fit.caches) {
      for (const ctx of Fit.contexts) {
        const p = index.plan(build, {...s,kv,ctx});
        if (!p) continue;
        assert.ok(ctx <= build.context_limit);
        assert.equal(p.total, build.model_bytes + p.state + p.work);
        assert.ok(Number.isSafeInteger(p.total) && p.total > 0);
        const id = key + '-' + kv + '-' + ctx;
        assert.ok(!seen.has(id)); seen.add(id);
        plans++;
      }
    }
  }
  assert.equal(plans, data.counts.plans);
  assert.equal(split, data.counts.split_builds);
  assert.equal(index.keys.size, data.counts.builds);
  assert.equal(index.models.length, data.counts.models);
});

test('budget boundaries do not use rounded GiB', () => {
  const b = Fit.available(Fit.defaults);
  assert.equal(Fit.memoryState(b+1,Fit.defaults),'over');
  assert.equal(Fit.memoryState(b,Fit.defaults),'tight');
  assert.equal(Fit.memoryState(b - Fit.GiB/2,Fit.defaults),'fits');
  assert.equal(Fit.memoryState(null,Fit.defaults),'unavailable');
});

test('unsampled contexts stay empty and a changing cache changes the fit', () => {
  const {build} = index.keys.get('unsloth/Qwen3.5-9B-GGUF:Q4_K_M');
  assert.equal(index.plan(build,Fit.defaults,32000),null);
  const a = index.plan(build,Fit.defaults,262144);
  const b = index.plan(build,{...Fit.defaults,kv:'q8_0'},262144);
  assert.equal(a.status,'over');
  assert.equal(b.status,'fits');
  assert.ok(a.state > b.state);
});

test('pinned commands download all shards and start at shard one', () => {
  const {source,build} = index.keys.get('unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M');
  const cmd = Fit.command(source,build,Fit.defaults,true);
  for (const f of build.files) assert.ok(cmd.includes(' '+f.path+' '));
  assert.ok(cmd.includes(' --revision '+source.revision+' '));
  assert.ok(cmd.includes(' && llama-cli -m gguf-'+source.revision.slice(0,8)+'/'+build.files[0].path));
  assert.throws(() => Fit.command(source, {...build,files:[{path:'x; exit'}]},Fit.defaults));
});

test('links preserve comparisons while untrusted URL fields cannot become commands', () => {
  const malicious = index.decode('?ctx=0&repo=bad%20input&memory=-1&kv=f16%20bad&pin=unknown&device=other');
  assert.equal(malicious.ctx,Fit.defaults.ctx);
  assert.equal(malicious.repo,Fit.defaults.repo);
  assert.equal(malicious.kv,'f16');
  assert.equal(malicious.memory,1);
  assert.deepEqual(malicious.pins,[]);
  const s = {...index.decode(''), pins:[...index.keys.keys()].slice(0,4)};
  assert.deepEqual(index.decode('#'+Fit.encode(s)),s);
});
