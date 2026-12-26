'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');
const reader=require('../docs/kv-choices/reader.js');
const questions=require('../docs/kv-choices/questions.js');
const read=file=>fs.readFileSync(path.join(__dirname,'..',file));
const raw=read('docs/kv-choices/samples.js').toString('utf8');
const samples=JSON.parse(raw.replace(/^const ChoiceSamples = /,'').replace(/;\s*$/,''));
const sample=id=>samples.find(x=>x.id===id).report;
const load=id=>reader.read(sample(id));
const pairs=['q8','q4','pair'];
const copy=obj=>JSON.parse(JSON.stringify(obj));

test('examples preserve original reports, digests and every comparison',()=>{
  const keys=new Set();
  for(const entry of samples) {
    const bytes=read('data/'+entry.file);
    assert.equal(crypto.createHash('sha256').update(bytes).digest('hex'),entry.digest);
    const original=JSON.parse(bytes);
    for(const key of ['overall','blocks','serial_f16','input_sha256','binary_sha256','threads']) {
      assert.deepEqual(entry.report[key],original[key]);
    }
    if(entry.id!=='qwen4') assert.deepEqual(entry.report,original);
    const d=load(entry.id);
    assert.equal(d.standard,true);
    assert(!keys.has(entry.id));
    keys.add(entry.id);
    for(const id of pairs) {
      const pair=d.compare(id);
      const {retained,missed,turns,ref,item,net}=pair;
      assert.equal(retained+missed+turns.size,d.n);
      assert.equal(retained+item.lost.length,ref.correct);
      assert.equal(retained+item.gained.length,item.correct);
      assert.equal(net,item.gained.length-item.lost.length);
      const [to,from]=[pair.to,pair.from].map(v=>d.labels.indexOf(v));
      for(let i=0;i<d.n;i++) {
        const row=d.question(i);
        assert.equal(Number(row[to].hit)-Number(row[from].hit),turns.get(i)||0);
      }
    }
  }
  assert(keys.has('quick')&&keys.has('qwen4'));
  const summary=read('docs/kv-choices/summary.csv').toString().trim().split('\n');
  assert.equal(summary.length,1+3*samples.length);
  for(const line of summary.slice(1)) {
    const fields=line.split(',');
    const d=load(fields[0]);
    const key=fields[7]!=='f16'?'pair':fields[6].startsWith('q8_0')?'q8':'q4';
    const comp=d.compare(key);
    assert.deepEqual(fields.slice(6,8),[comp.item.cache,comp.item.reference]);
    assert.deepEqual(fields.slice(19).map(x=>x===''?undefined:Number(x)),
      [comp.toMiB,comp.fromMiB].map(x=>x===undefined?x:Number(x.toFixed(2))));
    const {item,ref,retained,missed}=d.compare(key);
    assert.deepEqual(fields.slice(8,17).map(Number),[d.n,item.correct,ref.correct,item.changed,
      item.gained.length,item.lost.length,retained,missed,item.ties.length]);
    assert.equal(fields[17],String(d.serial?.changed??''));
  }
});

test('the mixed test keeps the same model files, questions and CPU threads',()=>{
  const mixed=samples.filter(t=>t.report.schema===2&&t.report.mode==='full');
  assert.equal(mixed.length,14);
  for (const entry of mixed) {
    const peer=sample(entry.id.slice('mixed-'.length));
    assert.deepEqual(entry.report.model_sha256,peer.model_sha256);
    assert.deepEqual(entry.report.counts,peer.counts);
    assert.equal(entry.report.threads,peer.threads);
    assert.equal(entry.report.input_sha256,peer.input_sha256);
    const diff=load(entry.id).compare('pair');
    assert.equal(diff.to,'K4 V8');
    assert.equal(diff.from,'K8 V4');
    assert.equal(diff.item.correct,entry.report.overall[2].correct);
    assert.equal(diff.ref.correct,entry.report.overall[1].correct);
  }
  const larger=load('mixed-qwen4').compare('pair');
  assert.deepEqual([larger.fromMiB,larger.toMiB,larger.net],[21.56,19.06,-19]);
  const glimmer=load('mixed-glimmer').compare('pair');
  assert.deepEqual([glimmer.fromMiB,glimmer.toMiB,glimmer.net],[42.25,42.25,8]);
  const qwen=load('mixed-qwen25-05-q3').compare('pair');
  assert.deepEqual([qwen.ref.correct,qwen.item.correct,qwen.item.changed,qwen.net],[707,639,510,-68]);
  assert.deepEqual([qwen.fromMiB,qwen.toMiB],[9.75,9.75]);
  assert.equal(load('mixed-qwen35-08-q3').compare('pair').net,16);
  assert.equal(load('mixed-qwen35-08-q4').compare('pair').net,-20);
});

test('the two full studies agree where the original F16 choice is known in both',()=>{
  let small=0;
  const large={};
  for (const {id,report} of samples) {
    if(report.mode!=='full'||report.schema!==2)continue;
    const source=id.slice('mixed-'.length),original=sample(source);
    assert.deepEqual(report.overall[0],original.overall[0]);
    assert.deepEqual(report.blocks.map(b=>b[0]),original.blocks.map(b=>b[0]));
    assert.deepEqual(report.serial_f16,original.serial_f16);
    const a=load(source),b=load(id);
    let known=0;
    for(let i=0;i<a.n;i++){
      const left=a.question(i)[0].hit,right=b.question(i)[0].hit;
      if(left===null||right===null)continue;
      assert.equal(left,right);
      known++;
    }
    if(report.threads===4)large[source]=known;
    else small+=known;
  }
  assert.equal(small,2906);
  assert.deepEqual(large,{qwen4:96,glimmer:68});
});

test('serial check and paired changes reveal some answers, never assume agreement means correct',()=>{
  const d=load('qwen4');
  assert.deepEqual(d.question(0).map(v=>v.hit),[null,null,null]);
  assert.deepEqual(d.question(5).map(v=>v.hit),[false,true,true]);
  assert.deepEqual(d.question(6).map(v=>v.hit),[true,true,false]);
  assert.equal(d.serial.baseline,18);
  assert.deepEqual([d.serial.gained,d.serial.lost],[[5],[6]]);
  const a=d.compare('q4');
  const f=reader.filters(d,a);
  assert.deepEqual(f.get('serial').rows,[5,6]);
  assert.equal(f.get('lost').rows.length,64);
  assert.equal(f.get('gained').rows.length,47);
  assert.equal(f.get('stable').rows.length,1156);
  assert.equal(f.get('changed').rows.length,111);
  assert.equal(f.get('all').rows.length,1267);
  assert.deepEqual([a.retained,a.missed,a.net],[846,310,-17]);
  assert.throws(()=>d.compare('base'));
  assert.throws(()=>d.question(1267));
  assert.throws(()=>d.question(-1));
});

test('overlap accounts for every question and distinguishes opposite changes',()=>{
  const a=load('smol-135-q4'),b=load('smol-135-q3');
  const x=a.compare('q4'),y=b.compare('q4');
  const z=reader.overlap(x,y);
  assert.deepEqual([z.both.length,z.opposite.length,z.onlyA,z.onlyB,z.neither],[53,26,159,163,866]);
  const filter=reader.filters(a,x,z);
  for(const id of filter.get('same').rows) assert.equal(x.turns.get(id),y.turns.get(id));
  for(const id of filter.get('opposite').rows) assert.equal(x.turns.get(id),-y.turns.get(id));
  assert.throws(()=>reader.overlap(x,b.compare('pair')));
  assert.throws(()=>reader.overlap(x,load('quick').compare('q4')));
});

test('quick reports support optional hashes and custom scorers, including a run with no changes',()=>{
  const q=copy(sample('quick'));
  q.model_sha256=[];
  q.binary_sha256='a'.repeat(64);
  for(const row of q.overall) Object.assign(row,{correct:21,gained:[],lost:[],changed:0,ties:[2]});
  const d=reader.parse(JSON.stringify(q));
  assert(!d.full&&!d.standard&&!d.serial);
  const x=d.compare('q4');
  assert.equal(x.turns.size,0);
  assert.deepEqual([...reader.filters(d,x).keys()],['stable','ties','all']);
  assert(d.question(2).every(v=>v.hit===null&&v.tie));
});

test('all twelve small weight files have a complete paired comparison',()=>{
  const models=JSON.parse(read('tools/cache_study/choices-models.json')).models;
  const reports=samples.filter(e=>e.report.threads===2&&e.report.mode==='full'&&e.report.schema===1);
  assert.equal(reports.length,12);
  for(const model of models) {
    const found=reports.filter(e=>e.repo===model.repo&&e.quant===model.quant);
    assert.equal(found.length,1);
    const d=load(found[0].id);
    assert.deepEqual(d.hashes,[model.sha256]);
    assert.equal(d.serial.changed,0);
    assert(d.compare('q8').item.changed<d.compare('q4').item.changed);
  }
  const q=load('qwen3-06-q4').compare('q4');
  assert.deepEqual([q.ref.correct,q.item.correct,q.turns.size,q.item.gained.length,q.item.lost.length],[689,633,546,245,301]);
});

test('mixed reports retain both cache formats and separate allocation readings',()=>{
  const d=load('quick-mixed');
  const a=d.compare('pair');
  assert.deepEqual([a.from,a.to,a.ref.correct,a.item.correct,a.turns.size],['K8 V4','K4 V8',27,21,8]);
  assert.deepEqual(d.mib,[45,18.28,18.28]);
  assert.throws(()=>reader.overlap(load('quick').compare('pair'),a),/cache pair/);
  const fields=reader.csv(d).split('\r\n')[0].split(',');
  assert.deepEqual(fields.slice(1,4),['f16_correct','k8_v4_correct','k4_v8_correct']);
  assert.equal(fields[9],'k4_v8_vs_k8_v4');
  const m=copy(sample('quick-mixed'));
  m.kv_mib.f16=[7.5,15,22.5];
  m.kv_mib['q4_0:q8_0']=[14.25,8];
  m.binary_sha256=reader.scorer;
  const local=reader.read(m);
  assert(!local.standard);
  assert.deepEqual(local.mib,[45,18.28,22.25]);
  assert.equal(local.compare('q4').fromMiB,45);
  assert.equal(local.compare('q4').toMiB,22.25);
  for (const breakIt of [
    q=>delete q.kv_mib, q=>q.kv_mib.f16=[],
    q=>q.kv_mib.f16=[-1,4],q=>q.kv_mib.f16=['1'],q=>q.kv_mib.f16=[null],
    q=>q.kv_mib.f16=[0],q=>q.kv_mib.f16=[Infinity],
    q=>q.kv_mib.f16=[1e308,1e308],q=>q.kv_mib.q4_0=[4],
    q=>q.overall[1].cache='q8_0',q=>q.overall[3].reference='q4_0:q8_0',
    q=>q.schema=1,q=>q.schema=3,
  ]) {
    const v=copy(m); breakIt(v);
    assert.throws(()=>reader.read(v),String(breakIt));
  }
});

test('reject malformed, partial and internally inconsistent reports',()=>{
  for(const damage of [
    q=>q.schema++,q=>q.mode='inspect',q=>q.threads=0,q=>q.threads=257,q=>q.binary_sha256='',
    q=>q.input_sha256='a'.repeat(64),q=>q.runtime_revision='b13638',q=>q.model_sha256=[],
    q=>q.model_sha256.push(q.model_sha256[0]),q=>q.counts.decoded=0,q=>q.counts.scored++,
    q=>q.counts.longest=130,q=>q.counts.items--,q=>q.counts.vocabulary=1,q=>q.overall.pop(),
    q=>q.overall[1].ties=[1267],q=>q.overall[2].changed--,q=>q.overall[0].correct++,
    q=>q.overall[3].ties=[6],q=>q.overall[1].gained.reverse(),q=>q.overall[3].reference='f16',
    q=>q.overall[1].gained[0]=q.overall[1].gained[1],q=>q.overall[1].gained[0]=4,
    q=>q.blocks[0][1].gained[0]=79,q=>q.blocks[1][2].correct--,q=>q.blocks.reverse(),
    q=>q.serial_f16.gained=[24],q=>q.serial_f16.max_abs_margin_change=-1,
    q=>q.serial_f16.correct=24,q=>q.serial_f16.lost=[5],q=>q.serial_f16.gained=[6],
    q=>q.path='/tmp/test',q=>q.serial_f16.max_abs_margin_change=0
  ]) {
    const q=copy(sample('qwen4'));
    damage(q);
    assert.throws(()=>reader.read(q),String(damage));
  }
  const quick=copy(sample('quick'));
  quick.overall[0].ties=[5];
  quick.overall[1].ties=[5];
  assert.throws(()=>reader.read(quick));
  for(const s of ['{','null','"private"','x'.repeat(reader.limit+1),'{"schema":1,"mode":"quick"}']) {
    assert.throws(()=>reader.parse(s),e=>Boolean(e.publicMessage)&&!e.publicMessage.includes('private'));
  }
});

test('row export omits names, model identifiers and unresolved hit flags',()=>{
  const content=reader.csv(load('qwen4'));
  const rows=content.trim().split('\r\n').slice(1).map(v=>v.split(','));
  assert.equal(rows.length,1267);
  assert(rows.every((r,i)=>r.length===11&&r[0]===String(i)));
  assert.deepEqual(rows[0].slice(1,4),['','','']);
  assert.deepEqual(rows[5],['5','0','1','1','0','0','0','gained','gained','same','gained']);
  assert(rows.slice(24).every(r=>!r[10]));
  assert(!content.includes('Qwen4')&&!content.includes(reader.scorer));
  assert.equal(reader.csv(load('quick')).trim().split('\n').length,49);
});

test('only the exact pinned WinoGrande file is accepted',async ()=>{
  await assert.rejects(questions.open({size:2},reader.dataset),/original/);
  const wrong=new Uint8Array(questions.size);
  await assert.rejects(questions.decode(wrong,reader.dataset),/SHA-256/);
  const input=process.env.WINOGRANDE_CSV;
  if(input) {
    const bytes=new Uint8Array(fs.readFileSync(input));
    const result=questions.decode(bytes,reader.dataset);
    bytes.fill(0);
    const rows=await result;
    assert.equal(rows.length,1267);
    assert.equal(rows.filter(row=>row.gold===0).length,628);
    assert.equal(rows[0].gold,1);
    assert(rows.every(row=>row.options.length===2&&row.sentence.length===2));
  }
});
