const test = require('node:test');
const assert = require('node:assert/strict');
const Fit = require('../docs/engine.js');
const data = require('../docs/catalog.json');
const metalBytes = require('node:fs').readFileSync(require.resolve('../docs/apple-metal.json.gz'));
const metal = JSON.parse(require('node:zlib').gunzipSync(metalBytes));
const index = Fit.catalog(data);
const memory = {device:'mac', memory:32, reserve:4, ctx:32768, kv:'q8_0'};
const first = 'ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF:MXFP4';
const mib = 2 ** 20;

test('Mac mode needs its own snapshot and refuses inconsistent allocations', () => {
  const clean = Fit.catalog(data);
  const {build} = clean.keys.get(first);
  assert.equal(clean.plan(build,memory),null);
  assert.throws(() => clean.attachMetal({...metal,columns:[...metal.columns].reverse()}),/snapshot/);
  const changed = structuredClone(metal);
  changed.profiles[changed.builds[first][1]].q8_0['32768'][3]--;
  changed.profiles[changed.builds[first][1]].q8_0['32768'][7]++;
  changed.profiles[changed.builds[first][1]].q8_0['32768'][2] += 5;
  assert.throws(() => clean.attachMetal(changed),/report/);
  assert.equal(clean.plan(build,memory),null);
});

test('the browser accepts raw gzip and decoded HTTP responses',async () => {
  for (const body of [metalBytes,require('node:zlib').gunzipSync(metalBytes)]) {
    const data = await Fit.metalResponse(new Response(body));
    assert.deepEqual(data,metal);
  }
  await assert.rejects(Fit.metalResponse(new Response(metalBytes.subarray(0,20))));
});

test('each Metal and host report is counted once in a single pool', () => {
  index.attachMetal(metal);
  const totals = new Map();
  for (const [k,{build}] of index.keys) {
    const [version,id] = metal.builds[k];
    for (const ctx of Fit.contexts) for (const kv of Fit.caches) {
      const plan = index.plan(build,{...memory,ctx,kv});
      const row = metal.profiles[id][kv][ctx];
      const cpu = index.plan(build,{...memory,ctx,kv,device:'cpu'});
      assert.equal(!!plan,!!cpu);
      if (!row) {
        assert.equal(plan,null);
        continue;
      }
      totals.set(version, (totals.get(version) || 0) + 1);
      const total = (row[3] + row[7] + 2) * mib;
      assert.equal(plan.version,version);
      assert.equal(plan.metal,row[3] * mib);
      assert.equal(plan.host,row[7] * mib);
      assert.equal(plan.model,(row[0]+row[4]) * mib);
      assert.equal(plan.state,(row[1]+row[5]) * mib);
      assert.equal(plan.work,(row[2]+row[6]) * mib);
      assert.equal(plan.total,total);
      assert.equal(plan.planBytes,row[8]);
      assert.equal(plan.chatBytes,row[9]);
      assert.ok(plan.planBytes < total && plan.planBytes >= total - 2*mib);
      assert.ok(plan.chatBytes >= plan.model + plan.state);
      assert.equal(plan.total,plan.model+plan.state+plan.work+plan.rounding);
      assert.ok(plan.rounding >= 2*mib && plan.rounding <= 6*mib);
      assert.equal(plan.spare,28 * Fit.GiB - total);
      assert.equal(plan.status,Fit.memoryState(total,memory));
    }
  }
  assert.equal(totals.get(13368),45840);
  assert.equal(totals.get(13638),192);
});

test('the official Mac build covers NemoChonk and command flags match the measurement', () => {
  const {source,build} = index.keys.get(first);
  const s = {...memory,repo:source.repo,quant:build.quant};
  const p = index.plan(build,s);
  assert.equal(p.version,13638);
  assert.equal(p.total,51290*mib);
  assert.equal(p.status,'over');
  assert.equal(index.plan(build,{...s,memory:54.25}).status,'tight');
  assert.equal(index.plan(build,{...s,memory:55}).status,'fits');
  assert.deepEqual(index.plan(build,index.decode(Fit.encode(s))),p);
  for (const pinned of [true,false]) {
    const cmd = Fit.command(source,build,s,pinned);
    assert.ok(cmd.endsWith('-c 32768 -fa on -ctk q8_0 -ctv q8_0 -b 512 -ub 128 -ngl all -dev MTL0 -t 2'));
    assert.equal(cmd.includes(source.revision),pinned);
    assert.ok(Fit.command(source,build,{...s,device:'gpu'},pinned).endsWith('-ngl auto'));
    assert.ok(Fit.command(source,build,{...s,device:'cpu'},pinned).endsWith('-ngl 0'));
  }
});
