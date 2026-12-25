const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {join} = require('node:path');
const view = require('../docs/kv-choices/batch/batch.js');
const dir = join(__dirname, '../docs/kv-choices/batch');
const read = file=>fs.readFileSync(join(dir,file),'utf8');
const data = JSON.parse(read('data.js').slice('const BatchData = '.length).trim().slice(0,-1));
const source = require('../data/winogrande-batching.json');

test('every cache switch gives the original gains, losses and five overlap categories',()=>{
  const keys=['opposite','batched_only','serial_only','both_gained','both_lost'];
  assert.equal(data.size,1267);
  assert.deepEqual(data.correct,[910,898,893,903,904,903]);
  assert.equal(data.changed.length,230);
  for(const [i,pair] of Object.keys(view.pairs).entries()) {
    const {all,groups,cards,overlap}=view.analyze(data,pair);
    const raw=source.overall.within_layouts[i];
    for(const [j,key] of Object.keys(groups).entries()) {
      assert.deepEqual(groups[key].map(r=>r.id),raw.overlap[keys[j]]);
    }
    for(const [j,side] of ['first','second'].entries()) {
      const expected=raw[j?'serial':'batched'];
      assert.deepEqual(all.filter(r=>r[side]>0).map(r=>r.id),expected.gained);
      assert.deepEqual(all.filter(r=>r[side]<0).map(r=>r.id),expected.lost);
      assert.equal(cards[j].before,expected.reference_correct);
      assert.equal(cards[j].after,expected.correct);
    }
    assert.equal(all.length+overlap,raw.batched.changed+raw.serial.changed);
  }
});

test('each public link reopens its pair and question, ignoring inconsistent filters',()=>{
  for(const pair of Object.keys(view.pairs)) {
    const result=view.analyze(data,pair);
    for(const row of result.all) {
      const url=view.encode({pair,key:'single',row});
      const target=view.decode(url,data);
      assert.deepEqual(target.row,row);
      assert.equal(target.key,row.key);
      assert.equal(target.pair,pair);
    }
  }
  for(const value of ['constructor','__proto__','bad','%00','<&>']) {
    assert.equal(view.encode(view.decode('#pair='+value+'&effect='+value+'&row=0',data)),
      '#pair=q4&effect=opposite&row=6');
  }
});

test('unchanged rows stay blank and all six verdicts on changed rows agree with the download',()=>{
  const csv=read('choices.csv').trim().split('\n').slice(1);
  const known=new Map(data.changed.map(([id,...r])=>[id,r.map(v=>v?'True':'False')]));
  assert.equal(csv.length,1267);
  csv.forEach((text,i)=>{
    const row=text.split(',');
    assert.equal(row.length,12);
    assert.deepEqual(row.slice(0,3),[String(i),String(i%6),known.has(i)?'True':'False']);
    assert.deepEqual(row.slice(3,9),known.has(i)?known.get(i):Array(6).fill(''));
  });
});
