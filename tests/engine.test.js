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

test('hf gguf checks preserve the budget, cache, exact build and vision digest', () => {
  const s = index.decode('#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q3_K_XL&memory=32.25&reserve=2&ctx=32768&kv=q8_0');
  const text = 'hf gguf unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL -m 32.25 --reserve 2 -c 32K --kv q8_0';
  assert.equal(Fit.hfCheck(s),text);
  const vision = {...s,vision:'b'.repeat(64),cap:512};
  assert.equal(Fit.hfCheck(vision),text + ' --vision --projector ' + vision.vision + ' --image-max-tokens 512');
  for (const bad of [{vision:'bad'}, {repo:'demo/bad$'}, {cap:300}, {device:'gpu'}, {memory:'2'}, {quant:'x y'}]) {
    assert.throws(() => Fit.hfCheck({...vision,...bad}));
  }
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

test('storage types reconcile to all builds and Qwen4 table sizes', () => {
  const table = require('../docs/tensor-types.json');
  assert.equal(Object.keys(table).length,index.keys.size);
  let rows = 0, tensors = 0;
  for (const {source,build} of index.keys.values()) {
    const group = Fit.tensorSummary(table,source,build);
    assert.ok(group.overhead > 0);
    assert.equal(group.elements,build.parameters);
    rows += group.rows.length;
    tensors += group.count;
  }
  assert.equal(rows,10770);
  assert.equal(tensors,1209147);
  const examples = require('../docs/qwen4-gguf-sizes/files.json');
  assert.equal(examples.length,8);
  for (const v of examples) {
    const {source,build} = index.keys.get(v.repo+':'+v.quant);
    assert.equal(source.revision,v.revision);
    assert.equal(v.disk,Fit.size(build));
    assert.equal(v.table,build.lazy_bytes);
    assert.equal(v.table+v.other+v.mtp+v.overhead,v.disk);
    assert.equal(v.table_elements,20480458752);
    for (const ctx of Fit.contexts) assert.equal(v.plans[ctx],index.plan(build,Fit.defaults,ctx).total);
  }
  const q = owner => examples.find(v => v.repo.startsWith(owner+'/') && v.quant==='Q8_0');
  assert.equal(q('unsloth').disk-q('ggml-org').disk,10989265536);
  assert.equal(q('unsloth').table-q('ggml-org').table,10240229376);
});

test('expert links cover precisely the builds with routed tensors', () => {
  const csv = require('node:fs').readFileSync(require.resolve('../data/moe-builds.csv'),'utf8');
  const routed = new Set(csv.trim().split(/\r?\n/).slice(1).map(row => row.split(',').slice(0,2).join(':')));
  const links = [...index.keys].filter(([,v])=>Fit.hasExperts(v.source)).map(([key])=>key);
  assert.equal(links.length,614);
  assert.deepEqual(new Set(links),routed);
});
