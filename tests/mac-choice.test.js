const test = require('node:test');
const assert = require('node:assert/strict');
const Fit = require('../docs/engine.js');
const Mac = require('../docs/mac/plan.js');
const data = require('../docs/catalog.json');
const metalBytes = require('node:fs').readFileSync(require.resolve('../docs/apple-metal.json.gz'));
const metal = JSON.parse(require('node:zlib').gunzipSync(metalBytes));
const index = Fit.catalog(data);
index.attachMetal(metal);

test('every Mac tier counts each model once and picks the lowest eligible allocation',()=>{
  let checked=0;
  for (const ctx of Fit.contexts) for (const kv of Fit.caches) for (const bits of [0,4,8]) {
    const s = {...Mac.defaults,ctx,kv,bits};
    const d = Mac.compare(index,s);
    const wanted = new Map();
    for (const [k,{source,build}] of index.keys) {
      if (Fit.bitDepth(build.quant)<bits) continue;
      const row = metal.profiles[metal.builds[k][1]][kv][ctx];
      if (!row) continue;
      const total = (row[3]+row[7]+2)*2**20;
      wanted.set(source.name,Math.min(wanted.get(source.name)??Infinity,total));
      checked++;
    }
    assert.equal(d.plans,wanted.size);
    for (const row of d.rows) assert.equal(row.smallest?.main.total,wanted.get(row.name));
    for (const tier of d.chart) {
      const expected = [...wanted.values()].filter(n=>n<=(tier.size-s.reserve)*Fit.GiB).length;
      assert.equal(tier.n,expected);
    }
    for (const tab of Mac.tabs) assert.equal(Mac.shown(d,tab).length,d[tab]);
    assert.equal(d.change,Math.abs(d.fits-d.other));
    assert.deepEqual(Mac.decode(Mac.encode(s)),s);
  }
  assert.ok(checked>=46032);
});

test('memory and cache changes lead to the selected file on the machine that fits',()=>{
  const s = {...Mac.defaults,ctx:131072};
  const d = Mac.compare(index,s);
  const larger = Mac.shown(d,'change'), cache = Mac.shown(d,'cache');
  assert.ok(larger.length>0 && cache.length>0);
  for (const row of larger) {
    const choice = row.smallest;
    const dest = index.decode(Mac.picker(choice,s,s.compare));
    assert.equal(dest.device,'mac');
    assert.equal(dest.quant,choice.build.quant);
    assert.ok(choice.main.spare<0 && index.plan(choice.build,dest).spare>=0);
  }
  for (const row of cache) {
    const choice = row.here ? row.smallest : row.alternative;
    assert.notEqual(choice.main.spare<0,choice.alt.spare<0);
  }
  const csv=Mac.csv(larger,s).trim().split('\r\n');
  assert.equal(csv.length,1+larger.reduce((n,r)=>n+r.files.length,0));
  for (const line of csv) assert.equal(line.split(',').length,23);
});

test('a budget is never negative and share links omit searches and unknown fields',()=>{
  const bad = Mac.decode('#memory=0&compare=0&reserve=999&ctx=3000&kv=bad&tab=wrong&bits=3&query=secret');
  assert.equal(bad.reserve,0.75);
  assert.equal(bad.compare,1);
  assert.equal(bad.ctx,32768);
  assert.equal(bad.tab,'fits');
  assert.equal(bad.bits,4);
  assert.ok(!Mac.encode({...bad,query:'secret'}).includes('secret'));
  const s=Mac.decode('memory=36&reserve=14&compare=8');
  assert.equal(s.compare,14.25);
  assert.equal(Mac.compare(index,s).chart[0].n,null);
  assert.equal(Mac.decode('memory=18').compare,24);
  assert.equal(Mac.decode('memory=24').compare,32);
});
