'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {findBest} = require('../docs/kv-cache/precision.js');
const study = JSON.parse(fs.readFileSync(require.resolve('../docs/kv-cache/control-data.js'),'utf8')
  .replace(/^window.KV_CONTROLS=/,'').replace(/;\s*$/,''));

test('The smallest eligible settings agree with the study at 2% and exclude the rotation controls',()=>{
  assert.equal(study.results.length,3);
  for (const model of study.results) {
    const {smallest,rows} = findBest(model.settings,2);
    assert.deepEqual(smallest.map(r=>[r.k,r.v]),model.minimum);
    assert.equal(rows.length,14);
    assert.ok(rows.every(r=>!r.off));
    const sizes=[0,1,2,5,10].map(limit=>findBest(model.settings,limit).smallest[0].kv);
    assert.deepEqual(sizes,sizes.slice().sort((a,b)=>b-a));
  }
});

test('Compare to four decimal places, keep exact ties and ignore smaller disabled runs',()=>{
  const row=(k,ppl,kv,off=false)=>({k,v:'f16',ppl,kv,context:kv+8,off});
  const settings=[row('f16',10,40),row('q8_0',10.2,24),row('q5_0',10.2001,20),
    row('q4_0',10.1,24),row('q4_0',10,16,true)];
  const result=findBest(settings,2);
  assert.deepEqual(result.smallest.map(r=>r.k),['q4_0','q8_0']);
  assert.throws(()=>findBest(settings,-1));
  assert.throws(()=>findBest([...settings,row('q4_1',Infinity,12)],2));
});
