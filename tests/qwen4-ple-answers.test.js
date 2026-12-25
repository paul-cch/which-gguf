'use strict';
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const test=require('node:test');
const C=require('../docs/qwen4-ple/answers/compare');
const data=require('../docs/qwen4-ple/answers/answers');
const run=require('../data/qwen4-ple/comparisons.json');
const catalog=C.models(data);
const pick=(a,b)=>C.compare(catalog.get(a),catalog.get(b));

function csv(name) {
  // All fields in these generated numeric and identifier tables are unquoted.
  const text=fs.readFileSync(path.resolve(__dirname,'../docs/qwen4-ple/answers/'+name+'.csv'),'utf8');
  assert.doesNotMatch(text,/["\r]/);
  const [header,...rows]=text.trimEnd().split('\n').map(s=>s.split(','));
  return rows.map(fields=>{
    assert.equal(fields.length,header.length);
    return Object.fromEntries(header.map((k,i)=>[k,fields[i]]));
  });
}

test('the six table-only comparisons recover every original row, in either direction',()=>{
  assert.equal(run.comparisons.length,6);
  const id=name=>data.models.find(x=>x.table===name&&x.cache==='f16'&&x.mode==='auto').id;
  for(const sample of run.comparisons) {
    const a=id(sample.reference),b=id(sample.table);
    const forward=pick(a,b),reverse=pick(b,a);
    assert.equal(forward.kind,'table');
    assert.deepEqual(forward.index.gained,sample.gained);
    assert.deepEqual(forward.index.lost,sample.lost);
    assert.deepEqual(reverse.index.lost,sample.gained);
    assert.deepEqual(reverse.index.gained,sample.lost);
    assert.equal(forward.index.changed.length,sample.changed);
  }
  const p=pick('iq4','q1');
  assert.deepEqual(C.headline(p),['8.05 GiB less on disk','214 MiB more at peak']);
  assert.deepEqual(C.blockSummary(p).map(x=>x.delta),[-6,-1,1,2,7,8]);
  assert.deepEqual([p.index.kept.length,p.index.missed.length,p.index.changed.length],[842,288,137]);
  assert.equal(p.delta,11);
});

test('each of 21 pairs reconstructs both scores, and the loading control adds no votes',()=>{
  const rows=csv('pairs'),seen=new Set();
  for(const entry of rows) {
    const p=pick(entry.from,entry.to);
    const names=[p.a.id,p.b.id].sort().join(',');
    assert.ok(!seen.has(names));
    seen.add(names);
    assert.equal(p.rows.length,1267);
    assert.equal(p.a.correct,Number(entry.from_correct));
    assert.equal(p.b.correct,Number(entry.to_correct));
    assert.equal(p.peak,Number(entry.peak_rss_delta_kib));
    assert.equal(p.disk,Number(entry.disk_delta_bytes));
    for(const k of ['changed','gained','lost']) assert.equal(p.index[k].length,Number(entry[k]));
    const blocks=C.blockSummary(p);
    assert.equal(blocks.reduce((n,x)=>n+x.delta,0),p.delta);
    assert.equal(blocks.reduce((n,x)=>n+x.count,0),1267);
  }
  assert.equal(seen.size,21);
  const same=pick('q1','q1-on');
  assert.equal(same.kind,'loading');
  assert.equal(same.peak,-585496);
  assert.equal(same.index.changed.length,0);
  assert.deepEqual(C.headline(same),['Same files','572 MiB less at peak']);
  assert.equal(pick('q1-on','ptq').kind,'table-loading');
  assert.equal(pick('ptq','ptq-q4').kind,'cache');
  assert.equal(pick('q1','ptq-q8').kind,'both');
  assert.throws(()=>pick('iq4','iq4'));
});

test('all verdicts and group assignments match the public CSV',()=>{
  const rows=csv('rows');
  assert.equal(rows.length,1267);
  let split=0,both=0,miss=0;
  for(const [i,row] of rows.entries()) {
    assert.equal(Number(row.row_id),i);
    assert.equal(Number(row.group_id),i%6);
    for(const item of data.models) {
      const field=item.id==='q1-on'?'q1':item.id.replace('-','_');
      assert.equal(row[field+'_correct'],item.bits[i]==='1'?'True':'False');
    }
    const n=data.models.slice(0,4).reduce((s,x)=>s+Number(x.bits[i]),0);
    assert.equal(row.table_disagreement,n===4||n===0?'False':'True');
    if(n===4) both++;
    else if(n===0) miss++;
    else split++;
  }
  assert.deepEqual([both,miss,split],[783,250,234]);
});

test('memory rows give the actual process peaks and preserve unavailable table counts',()=>{
  const rows=csv('memory');
  assert.equal(rows.length,42);
  for(const row of rows) {
    const m=catalog.get(row.id),block=Number(row.group_id);
    assert.equal(Number(row.peak_rss_kib),m.peak_kib[block]);
    assert.equal(row.lazy_mode,m.mode);
    assert.equal(row.table_loaded_kib,m.cache==='f16'?String(m.loaded_kib[block]):'');
    assert.equal(row.table_scored_kib,m.cache==='f16'?String(m.scored_kib[block]):'');
    assert.equal(row.items,block?'211':'212');
  }
  const reductions=data.forced.slice(0,6).map(x=>Math.round((x.auto-x.on)/1024));
  assert.deepEqual(reductions,[564,580,578,584,608,590]);
  assert.equal(data.forced[6].sequences,1);
});

test('navigation handles no changes, one outcome, and wrapping around the last match',()=>{
  const select=hash=>C.state(catalog,C.readHash(hash));
  const plain=select('');
  assert.deepEqual([plain.a,plain.b,plain.row,plain.filter],['iq4','q1',22,'changed']);
  const invalid=select('#from=q1&to=q1&filter=__proto__&row=1267');
  assert.deepEqual([invalid.a,invalid.b,invalid.filter],['q1','iq4','changed']);
  const same=select('#from=q1&to=q1-on&row=101&filter=lost');
  assert.equal(same.row,101);
  assert.equal(same.filter,'all');
  const choices=plain.pair.index.lost;
  assert.equal(C.nearby(choices,choices.at(-1),1),choices[0]);
  assert.equal(C.nearby(choices,choices[0],-1),choices.at(-1));
  assert.equal(C.nearby([75],75,1),75);
  assert.throws(()=>C.nearby([],null,1));
});

test('incorrect setup, result, link or duplicate loading control fails closed',()=>{
  for(const edit of [
    doc=>doc.models[0].bits='1',
    doc=>doc.models[0].correct++,
    doc=>doc.models[2].url='https://invalid.example/example',
    doc=>doc.models.reverse(),
    doc=>doc.models[6].mode='auto',
    doc=>doc.forced[1].on++,
    doc=>doc.models[0].loaded_kib[1]=123
  ]) {
    const copy=structuredClone(data);edit(copy);
    assert.throws(()=>C.models(copy));
  }
});
