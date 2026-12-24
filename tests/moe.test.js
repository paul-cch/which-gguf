const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {gunzipSync} = require('node:zlib');
const M = require('../docs/moe/plan.js');
const data = JSON.parse(gunzipSync(fs.readFileSync(path.join(__dirname,'../docs/moe/plans.json.gz'))));
const catalog = M.index(data);
const ink = catalog.files.get(M.key(M.initial));

test('the split list covers all routed builds and counts distinct models', () => {
  const all=M.alternatives(catalog,M.initial);
  const fits=M.filter(all,'',true);
  assert.equal(catalog.files.size,614);
  assert.equal(catalog.models.size,30);
  assert.equal(catalog.repos.size,46);
  assert.equal(fits.length,296);
  assert.equal(new Set(fits.map(r=>r.file.source.name)).size,22);
  assert.ok(M.filter(fits,'Inkling 2 IQ4_XS',false).some(r=>r.file===ink));
  assert.ok(fits.every(r=>!r.plan.warning));
});

test('Inkling uses separate byte limits and preserves a selection over budget', () => {
  const {rows,best,selected}=M.lookup(ink,M.initial);
  assert.equal(rows.length,9);
  assert.equal(selected,best);
  assert.equal(best.mib,4096);
  assert.equal(best.gpu,6457671936);
  assert.equal(best.ram,15115240576);
  assert.equal(best.gain,best.gpu-rows[0].gpu);
  assert.match(M.flags(M.initial,best),/--cpu-moe --no-repack --moe-cache-mib 4096/);
  const cfg={...M.initial,cache:4096,ram:best.ram/M.GiB,vram:best.gpu/M.GiB};
  assert.ok(M.lookup(ink,cfg).selected.fits);
  for (const pool of ['ram','vram']) {
    const row=M.lookup(ink,{...cfg,[pool]:cfg[pool]-1/M.GiB}).selected;
    assert.equal(row.fits,false);
    assert.equal(M.flags(cfg,row),'');
  }
  const over=M.lookup(ink,{...M.initial,cache:5120});
  assert.equal((over.selected.spare/M.MiB).toFixed(2),'-5.23');
  assert.equal(over.best.mib,4096);
  assert.equal(M.flags(M.initial,over.selected),'');
  assert.match(M.check(ink,M.initial,over.selected),/--moe-cache-mib 0,5120 --json/);
  const lines=M.csv(over,M.initial).trim().split('\n');
  assert.equal(lines.length,10);
  assert.ok(lines.every(row=>row.split(',').length===18));
  assert.ok(lines[6].endsWith(',,false'));
});

test('links round trip exact selections but reject unsupported files, windows and commands', () => {
  const config={...M.initial,cache:0,vram:6158.5/1024,kv:'q4_0',ram:34.125};
  assert.deepEqual(M.parse(catalog,M.encode(config)),{state:config,invalid:[]});
  const bad=M.parse(catalog,'#repo=evil&quant=echo&ctx=131072&cache=1&ram=NaN&vram=-1&kv=f16%20echo');
  assert.deepEqual(bad.state,M.initial);
  assert.deepEqual(bad.invalid,['vram','ram','ctx','kv','cache','file']);
  assert.doesNotMatch(M.check(ink,bad.state),/echo|evil/);
  assert.equal(M.lookup(ink,{...config,cache:24576}).selected,null);
  const mix=catalog.files.get('mradermacher/Mixtral-8x7B-Instruct-v0.1-GGUF:Q2_K');
  assert.equal(M.lookup(mix,{...config,ctx:65536}).selected,null);
});

test('warnings, zero gains and missing baselines withhold cache flags', () => {
  const src=catalog.files.get('unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_M');
  const cfg={...M.initial,cache:1024,vram:80,ram:512};
  const fixed=M.lookup(src,cfg).selected;
  assert.equal(fixed.warning,'partial');
  assert.ok(fixed.fits);
  assert.equal(M.flags(cfg,fixed),'');
  assert.equal(M.lookup(src,{...cfg,cache:'auto',vram:fixed.gpu/M.GiB}).selected.warning,'');
  const baseline=M.lookup(ink,M.initial).rows[0].row;
  const same=baseline.slice();
  same[1]=1024;
  assert.equal(M.describe(same,cfg,baseline).warning,'unchanged');
  assert.equal(M.describe(same,cfg).warning,'unknown');
  same[10]=1;
  assert.equal(M.describe(same,cfg,baseline).warning,'disabled');
});

test('the index rejects untrusted paths, duplicate requests and memory borrowing', () => {
  const first=data.sources[0];
  const build=first.builds[0];
  const withFile = {...first,builds:[{...build,files:[{...build.files[0],path:'../bad.gguf'}]}]};
  assert.throws(()=>M.index({...data,sources:[withFile,...data.sources.slice(1)]}));
  const g=data.groups[0], f=g.kv.f16.rows[0];
  for (const rows of [[f,f],[[...f.slice(0,8),1,0,0]]]) {
    const group={...g,kv:{...g.kv,f16:{rows}}};
    assert.throws(()=>M.index({...data,groups:[group,...data.groups.slice(1)]}));
  }
});
