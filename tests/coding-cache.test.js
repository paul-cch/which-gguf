'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const c = require('../docs/coding-models/cache/cache.js');
const data = require('../docs/coding-models/cache/logs.js');
const catalog = require('../docs/coding-models/plans.json');

test('each GGUF and precision link opens its measured plan, including default F16',()=>{
  const keys=new Map(catalog.sources.flatMap(s=>s.variants.map(b=>[s.repo+':'+b.quant,[s,b]])));
  assert.equal(keys.size,74);
  assert.equal(data.checks,592);
  for (const row of data.files) {
    const [key,rev,i,old]=row;
    const [source,item]=keys.get(key);
    assert.equal(source.revision,rev);
    assert.equal(i,item.profile);
    assert.equal(old,item.architecture==='nemochonk'?'b13464':'b13119');
    const profile=data.profiles[i];
    assert.equal(profile.architecture,item.architecture);
    assert.equal(profile.layers,item.layers);
    assert.deepEqual(profile.default,profile.f16);
    const family=c.family(profile);
    assert(family.name && family.note);
    for(const mode of c.modes) {
      const kv=mode==='default'?'f16':mode;
      const [amount,cache,state,raw]=profile[mode];
      const {found,limit}=c.parse(raw);
      assert.equal(catalog.profiles[i][kv]['262144'][0],amount);
      assert(!limit && found.length>0);
      assert(found.every(r=>r.k===kv.toUpperCase() && r.v===kv.toUpperCase()));
      assert(Math.abs(found.reduce((n,r)=>n+r.amount,0)-cache)<0.001);
      assert(cache+state-0.05<=amount/c.unit);
      assert.deepEqual(c.select('#'+c.url(row,mode),data),{row,mode});
    }
    keys.delete(key);
  }
  assert.equal(keys.size,0);
});

test('Inkling keeps full and sliding caches separate and Qwen4 has a keys-only row',()=>{
  const profile=(arch,n)=>data.profiles.find(p=>p.architecture===arch&&p.layers===n);
  const inkling=profile('inkling2_loop',48);
  assert.equal(c.family(inkling).name,'Inkling 2 Mini');
  const ink=c.parse(inkling.default[3]).found;
  assert.deepEqual(ink.map(t=>[t.layers,t.cells,t.amount]),[[8,262144,8192],[40,1280,200]]);
  assert.equal(c.gb(inkling.f16[0]),'8.80 GB');
  const qwen=c.parse(profile('qwen4exp',40).default[3]).found;
  assert.equal(qwen[1].vs,0);
  assert.equal(qwen[1].ks,1280);
  assert.equal(c.parse(profile('deepseek41',40).default[3]).ignored,2);
});

test('architecture and layer count select the explanation even when file order changes',()=>{
  const shuffled=[...data.profiles].reverse();
  const names=shuffled.map(p=>c.family(p).name);
  assert.equal(new Set(names).size,10);
  const small=shuffled.find(p=>p.architecture==='nanbeige');
  assert.match(c.family(small).name,/Nanbeige/);
  assert.equal(small.f16[0],44*1024**3);
  assert.equal(small.q8_0[0],23939.4375*c.unit);
  assert.equal(small.q4_0[0],12675.4375*c.unit);
  const qwen=shuffled.filter(p=>p.architecture==='qwen4exp');
  assert.equal(qwen.length,2);
  assert.equal(c.family(qwen.find(p=>p.layers===40)).name,'Qwen4 35B A3B');
  assert.equal(c.family(qwen.find(p=>p.layers===48)).name,'Qwen3.8 Flash Next');
  assert.throws(()=>c.family({architecture:'qwen4exp',layers:1}));
});

test('a pasted log can contain mixed formats, timestamps, color and repeated starts',()=>{
  const line='0.00.012 D \x1b[34mllama_kv_cache: size =    26.00 MiB (  4096 cells,   2 layers,  1/1 seqs), K (q8_0):   17.00 MiB, V (q4_0):  9.00 MiB\x1b[0m';
  const parsed=c.parse('prompt text\r\n'+line+'\r\n'+line);
  assert.equal(parsed.found.length,2);
  assert.deepEqual(parsed.found[0],{k:'Q8_0',v:'Q4_0',amount:26,ks:17,vs:9,cells:4096,layers:2});
  assert.equal(c.parse(line.repeat(4)).found.length,0);
  assert.equal(c.parse(line.replace('26.00','11.00')).found.length,0);
  assert.equal(c.parse(line.replace('q8_0','<script>')).found.length,0);
  assert.equal(c.parse('-ctk f16 -ctv f16').found.length,0);
  assert(c.parse((line+'\n').repeat(70)).limit);
});

test('only allowlisted file names and modes enter a share link',()=>{
  const bad=c.select('#pick=x%27%3Bsleep&kv=cat&text=private',data);
  assert.equal(bad.mode,'default');
  assert.equal(bad.row[0],'unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL');
  assert(!c.url(bad.row,bad.mode).includes('private'));
  for(const [name] of data.files) assert.match(name,/^[a-zA-Z0-9._/-]+:[a-zA-Z0-9._-]+$/);
});
