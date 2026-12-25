const {test} = require('node:test');
const assert = require('node:assert/strict');
const {webcrypto} = require('node:crypto');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const reg = require('../docs/recall/register.js');
const {validate} = require('../docs/recall/counts.js');
const report = require('../docs/recall/retrieval.json');
const fixed = require('../tools/puli/context/prompts.json');
const keys = report.runs.map(r => ({n:r.prompt_tokens, hash:r.prompt_sha256}));

test('fresh registers have exactly one copy of each code and no repeated IDs', () => {
  for (const n of [1536, 2048, 7680, 1000000, 1048064]) {
    const {text, count, targets, expected} = reg.make(n, webcrypto);
    const lines = text.split('\n').slice(1,count+1);
    assert.equal(new Set(lines.map(s => s.split(' ')[1])).size, count);
    assert.equal(new Set(lines.map(s => s.slice(-7,-1))).size, count);
    targets.forEach((v,i) => {
      assert.equal(lines[v], 'Record ' + reg.names[i] + ' | code ' + expected[i] + '.');
      assert.equal(text.split(expected[i]).length,2);
    });
    if (fixed[n]) {
      assert.equal(count,fixed[n].records);
      assert.deepEqual(targets,fixed[n].target_rows);
    }
  }
});

test('grade the sequence and exact text separately from isolated hits', () => {
  const values = fixed['2048'].expected;
  const [a,b,c] = values;
  assert.ok(reg.grade(' '+a+'\n'+b+'\t'+c,values).exact);
  const x = reg.grade('Codes '+values.join(', '), values);
  assert.ok(!x.exact && x.codes_in_order && x.found.every(Boolean));
  assert.deepEqual(reg.grade('1'+a+' '+b+' '+c+'9',values).found,[false,true,false]);
  assert.ok(!reg.grade(values.slice().reverse().join(' '),values).codes_in_order);
  assert.ok(!reg.grade(values.join(' ')+' '+a,values).codes_in_order);
  assert.throws(() => reg.grade('a'.repeat(65537),values));
});

test('compare counts only for the same ordered prompts, including the reply budget', () => {
  const doc = {format:'three-codes-counts-v1',slot_tokens:4096,reply_cap:512,counts:
    keys.map(({n,hash},i)=>({published_prompt:n,prompt_sha256:hash,prompt_tokens:i?n:3584,fits:!i}))};
  assert.equal(validate(doc,keys).counts[0],3584);
  for (const data of [{prompt_tokens:3585},{prompt_tokens:'3584'},{prompt_sha256:'other'},{published_prompt:1536},{fits:1}]) {
    const other=structuredClone(doc);
    Object.assign(other.counts[0],data);
    assert.throws(() => validate(other,keys));
  }
  assert.throws(() => validate({...doc,counts:doc.counts.toReversed()},keys));
  assert.throws(() => validate({...doc,slot_tokens:4095},keys));
});

test('the offline results and website reflect the same measurements', () => {
  for (const name of ['counts.csv','retrieval.csv','retrieval.json']) {
    const read = dir => readFileSync(join(__dirname,'..',dir,name));
    assert.deepEqual(read('tools/puli/context'),read('docs/recall'));
  }
  assert.deepEqual(keys.map(k=>k.n),[2048,130560,500000,1000000]);
  for (const {n,hash} of keys) assert.equal(hash,fixed[n].prompt_sha256);
});
