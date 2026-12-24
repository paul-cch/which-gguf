/* Check all plan links, filenames and computed amounts against the CSV. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '../..');
global.window = {};
require(path.join(root, 'docs/deepseek-v4-1-flash/plans.js'));
const Planner = require(path.join(root, 'docs/deepseek-v4-1-flash/planner.js'));
const engine = new Planner(window.ENGRAM);
const doc = JSON.parse(fs.readFileSync(path.join(__dirname,'manifest.json'),'utf8'));
const ptq = JSON.parse(fs.readFileSync(path.join(__dirname,'ptq.json'),'utf8'));
doc.tables.PTQ1_0 = ptq;
assert.equal(engine.data.plans,1584);
assert.deepEqual(engine.data.tables.PTQ1_0,ptq);
const [headers, ...rows] = fs.readFileSync(path.join(root,'data/deepseek-1214.csv'),'utf8').trim().split('\n');
const keys = headers.split(',');
let count = 0;
const unique = new Set();
for (const row of rows) {
  const values = row.split(',');
  assert.equal(values.length,keys.length);
  const x = Object.fromEntries(keys.map((k,i)=>[k,values[i]]));
  const b = doc.builds[x.quant];
  const bundled = b.table === x.engram;
  const target = doc.tables[x.engram];
  const names = b.parts.slice();
  if (!bundled) {
    names.splice(b.slot-1,1);
    names.push(target);
  }
  assert(!names.some(n=>n.sha256 === doc.tables.MXFP8.sha256 || n.sha256 === doc.builds['UD-Q8_K_XL'].parts[7].sha256));
  for (const have of [false,true]) {
    const z = {build:x.quant,table:x.engram,ctx:+x.context_tokens,kv:x.cache,have};
    const m = engine.plan(z);
    const link = engine.link(z);
    assert.deepEqual(engine.parse(new URL(link).hash),z);
    assert(!unique.has(link));
    unique.add(link);
    assert.equal(m.list,names.map(f=>f.sha256 + '  ' + f.path + '\n').join(''));
    assert.equal(m.original,+x.original_bytes);
    assert.equal(m.full,+x.download_bytes);
    assert.equal(m.need,have ? (bundled ? 0 : target.bytes) : +x.download_bytes);
    assert.equal(m.saved,+x.original_bytes - +x.download_bytes);
    assert.equal(m.all,+x.total_bytes);
    for (const [k,v] of [['weights','model_bytes'],['lazy','lazy_bytes'],['state','context_bytes'],['compute','compute_bytes']]) assert.equal(m[k],+x[v]);
    assert.equal(m.download.length,Number(!have)+Number(!bundled));
    assert.equal(m.script,[m.setup,...m.download,m.server].join(' &&\n'));
    assert(m.script.includes('-m "$dir/'+b.parts[0].path+'"'));
    assert.equal(m.script.includes('--ple '),!bundled);
    if (!bundled) {
      assert(m.script.includes('--ple "$dir/'+target.path+'"'));
      assert(m.download.at(-1).includes('"'+target.path+'"'));
    }
    if (!have) {
      assert(m.download[0].includes('--include "'+x.quant+'/*.gguf"'));
      assert.equal(m.download[0].includes('--exclude "'+b.parts[b.slot-1].path+'"'),!bundled);
    }
    if (target === ptq) {
      assert.equal(bundled,false);
      assert(m.download.at(-1).startsWith('hf download '+ptq.repo+' '));
      assert(m.download.at(-1).includes('--revision '+ptq.revision));
      assert(m.download.slice(0,-1).every(c=>c.includes('--revision '+doc.revision)));
      assert(m.tableUrl==='https://huggingface.co/'+ptq.repo+'/blob/'+ptq.revision+'/'+ptq.path);
      assert(!m.list.includes(b.parts[b.slot-1].sha256));
    } else assert(m.download.every(c=>c.includes('--revision '+doc.revision)));
    assert(m.server.includes('-c '+x.context_tokens+' -ctk '+x.cache+' -ctv '+x.cache));
    assert(m.server.includes('--host 127.0.0.1') && m.server.includes('--no-repack') && m.fit.includes('--fit-print on'));
    count++;
  }
}
assert.equal(count,engine.data.plans*2);
for (const bad of ['#build=bad','#have=true','#table=MXFP8','#ctx=1','#kv=q8_0&kv=f16','#constructor=1','#table=Q8_0%3Bbad']) {
  assert.throws(()=>engine.parse(bad));
}
assert.equal(engine.parse('#build=UD-Q8_K_XL').table,'Q8_0');
const fresh = {...engine.initial,table:'PTQ1_0'};
const want = engine.plan(fresh).need;
const exact = n => String(n / 2**30);
assert.equal(engine.disk(fresh,exact(want + 2**30),'1').remaining,0);
assert.deepEqual(engine.disk(fresh,exact(want),'').choices.map(p=>p.code),['PTQ1_0']);
assert.equal(engine.disk(fresh,exact(want-1),'').choices.length,0);
assert.equal(engine.disk(fresh,'40','0').choices.length,0);
assert.deepEqual(engine.disk({...fresh,have:true},'41','0').choices.map(p=>p.code),['Q8_0','PTQ1_0']);
assert.equal(engine.disk({...fresh,have:true},'0','0').choices[0].need,0);
assert.equal(engine.disk({...fresh,have:true},'0','1').choices.length,0);
for (const v of ['-2','0x100','1e3','1.5.0','infinity','NaN','1,024']) {
  assert.throws(()=>engine.disk(fresh,v,'0'));
  assert.throws(()=>engine.disk(fresh,'500',v));
}
console.log(count,'distinct setup links, corresponding file lists, sizes, commands and allocation values verified');
