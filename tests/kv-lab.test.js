'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const core=require('../docs/kv-lab/core.js');
const examples=require('../docs/kv-lab/examples-reader.js');
const published=JSON.parse(fs.readFileSync(path.join(__dirname,'../docs/kv-lab/examples.js'),'utf8').replace(/^window\.KV_EXAMPLES = /,'').replace(/;\s*$/,''));
const rows=examples.load(published,core);

test('the 64 inputs stay identical across all cache, runtime and weight choices',()=>{
  const text=rows.map(row=>core.tsv(row.parts)).join('');
  assert.equal(text,fs.readFileSync(path.join(__dirname,'../tools/cache_study/browser/sentences.tsv'),'utf8'));
  const models=require('../tools/cache_study/choices-models.json').models;
  for(const [i,m] of core.models.entries()){
    assert.equal(m.sha,models[i].sha256);
    assert.equal(m.url,'https://huggingface.co/'+models[i].repo+'/resolve/'+models[i].revision+'/'+models[i].path);
    assert.equal(m.bytes,models[i].bytes);
  }
  for(const row of rows)for(const run of row.byWeight){
    assert.equal(run.results.length,3);
    for(const result of run.results){
      assert.equal(core.pieces(result).map(x=>x.text).join(''),' '+row.parts[3]);
      const {gap,delta,share}=core.compare(result);
      assert(Math.abs(gap-delta.reduce((a,b)=>a+b,0))<1e-8);
      assert(share>=0 && share<=1);
    }
  }
});

test('the browser and native examples are separate measurements',()=>{
  const q4=rows.map(row=>row.byWeight[0]);
  assert.equal(q4.filter(run=>run.flags.q4).length,8);
  assert.equal(q4.filter(run=>run.flags.q8).length,4);
  assert.equal(q4.filter(run=>run.native[2].winner!==run.native[0].winner).length,10);
  assert.equal(q4.filter(run=>run.native[0].winner!==run.metrics[0].winner).length,6);
  assert.deepEqual(q4[29].metrics.map(x=>x.winner),[1,1,2]);
  assert.deepEqual(q4[39].metrics.map(x=>x.winner),[1,2,1]);
  assert.deepEqual(q4[0].metrics.map(x=>x.winner),[1,1,1]);
});

test('model input never contains a second row or a padded choice',()=>{
  assert.equal(core.tsv([' I saw ','a','the ','river.']),'I saw a\tI saw the\triver.\n');
  for(const bad of ['a\tb','\nx','x\r','a\x00c','\udfff','   ','b','x'.repeat(81)]){
    assert.throws(()=>core.tsv(['I saw',bad,'b','river.']));
  }
});

test('the worker checks each side, handles split characters and waits for totals',()=>{
  const lines=['context 3000','token 2 47 2 20e2','token 2 90 5 9883','total 2 4 2 7',
    'token 1 47 1 20e2','token 1 90 6 9883','total 1 3 2 7'];
  const r=core.parse(lines,'☃');
  assert.deepEqual(core.pieces(r),[{start:0,stop:2,text:' ☃'}]);
  assert.deepEqual(core.compare(r),{gap:0,winner:0,share:.5,delta:[1,-1]});
  for(const change of [lines.slice(1),lines.slice(0,-1),[...lines,lines[2]],
    lines.map((v,i)=>i===1?v.replace('47','74'):v),lines.map((v,i)=>i===2?v.replace(' 5 ',' NaN '):v)]){
    assert.throws(()=>core.parse(change,'☃'));
  }
  assert.throws(()=>core.parse(lines,'!'));
});

test('reject incomplete, corrupted or duplicated examples before rendering',()=>{
  for (const damage of [
    d=>d.rows.pop(),d=>d.rows[8]=d.rows[0],d=>d.sha256.reverse(),
    d=>d.rows[0].tokens[0][1]='2041',d=>d.rows[0].native[0][0][0]=NaN,
    d=>d.rows[0].browser[0][0][2][0]+=.001,d=>d.rows[0].prefix[0]=129
  ]){
    const data=structuredClone(published);
    damage(data);
    assert.throws(()=>examples.load(data,core));
  }
});
