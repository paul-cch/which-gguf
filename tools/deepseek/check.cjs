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
    assert(m.download.every(c=>c.includes('--revision '+doc.revision)));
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
console.log(count,'distinct setup links, corresponding file lists, sizes, commands and allocation values verified');
