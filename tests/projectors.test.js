const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {join} = require('node:path');
const Projectors = require('../docs/mmproj/reuse.js');
const raw = fs.readFileSync(join(__dirname,'../docs/mmproj/files.js'),'utf8');
const data = JSON.parse(raw.slice(raw.indexOf('[['),raw.lastIndexOf(']]')+2));
const catalog = Projectors.index(data);

test('file identities remain distinct from tensor content across all pairs', () => {
  const {byKey,bySHA,examples} = catalog;
  assert.equal(byKey.size,54);
  assert.equal(new Set([...byKey.values()].map(item => item.repo)).size,53);
  assert.equal(bySHA.size,34);
  assert.equal([...byKey.values()].filter(item => item.order === 'B').length,2);
  assert.equal(Projectors.compare(...examples.main).delta,96);
  assert.equal(Projectors.compare(...examples.copy).exact,true);
  assert.equal(Projectors.compare(...examples.layout).reordered,true);
  for (const a of byKey.values()) {
    assert(a.link.endsWith('/blob/'+a.rev+'/'+a.path));
    for (const b of byKey.values()) {
      const pair = Projectors.compare(a,b);
      assert.equal(pair.exact,a.sha===b.sha);
      assert.equal(pair.reordered,a.order!==b.order);
      assert.equal(pair.delta,Math.abs(a.bytes-b.bytes));
      assert.deepEqual(catalog.decode('#'+Projectors.encode(a,b)),[a,b]);
    }
  }
});

test('reject incomplete or mismatched digests and handle ambiguous file names', () => {
  const [,b] = catalog.examples.main;
  assert.throws(() => catalog.lookup(b.sha.slice(0,-1)));
  assert.throws(() => catalog.lookup('g'.repeat(64)));
  assert.equal(catalog.lookup(' '+b.sha.toUpperCase()+' ',b.bytes).length>1,true);
  assert.equal(catalog.lookup(b.sha,b.bytes-1).length,0);
  assert.equal(catalog.lookup('0'.repeat(64)).length,0);
  assert.deepEqual(catalog.decode('#a=made-up&b=not-listed'),catalog.examples.main);
  assert.throws(() => Projectors.index([...data,data[0]]));
  const other = [...data[0]];
  other[2] = 'new.gguf';
  other[3] += 32;
  assert.throws(() => Projectors.index([...data,other]));
  other[2] = '../out.gguf';
  assert.throws(() => Projectors.index([other]));
});

test('both tensor orders have the same named tensors and fill every byte', () => {
  const csv = fs.readFileSync(join(__dirname,'../data/qwen4-projector-tensors.csv'),'utf8').trim();
  const tensors = csv.split('\n').slice(1).map(s => s.split(','));
  assert.equal(tensors.length,334);
  assert.equal(new Set(tensors.map(row => row[0])).size,334);
  for (const index of [4,5]) {
    const sorted = tensors.slice().sort((a,b) => +a[index] - +b[index]);
    let offset = 0;
    for (const row of sorted) {
      const bytes = row[2].split('x').reduce((n,v) => n*Number(v),row[1]==='BF16'?2:4);
      assert.match(row[6],/^[a-f0-9]{64}$/);
      assert.equal(offset,Number(row[index]));
      assert.equal(bytes,Number(row[3]));
      offset += bytes;
    }
    assert.equal(offset,Projectors.size);
  }
  assert.equal(tensors.filter(t => t[4]!==t[5]).length,333);
});
