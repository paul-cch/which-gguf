'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const fs=require('node:fs');
const {createHash}=require('node:crypto');
const c=require('../docs/cascade-3/check.js');
const Fit=require('../docs/engine.js');
const raw=fs.readFileSync(require.resolve('../docs/cascade-3/data.js'),'utf8').trim();
const data=JSON.parse(raw.slice('const CascadeData='.length,-1));
const source=require('../tools/cascade/sources.json');
const report=require('../data/cascade-3-prompts.json');
const byID=new Map(data.files.map(f=>[f.id,f]));
const pair=name=>c.examples[name].map(id=>byID.get(id));

test('Family searches retain the CPU budget but never infer a build from a file or a repository URL',()=>{
  for (const ctx of Fit.contexts) for (const kv of Fit.caches) {
    const setup={...Fit.defaults,ctx,kv,memory:28,reserve:2.25};
    for (const text of ['Cascade 3','Nemotron Labs Cascade 3 30B','NVIDIA-Nemotron-Labs-Cascade-3-30B-A3B-GGUF']) {
      const [guide]=Fit.familyGuides(text,setup);
      const url=new URL(guide.href);
      assert.equal(url.pathname,'/which-gguf/cascade-3/');
      assert.deepEqual(c.settings(data,url.search),{...c.initial,ctx,k:kv,v:kv,ram:28,reserve:2.25});
      const [gpu]=Fit.familyGuides(text,{...setup,device:'gpu'});
      assert.doesNotMatch(gpu.href,/ram=|reserve=/);
    }
  }
  for (const text of ['Cascade 2','cascade-3.gguf','Cascade 3@main','private/cascade3','https://hf.co/user/Cascade-3']) {
    assert.deepEqual(Fit.familyGuides(text,Fit.defaults),[]);
  }
});

test('The page reflects the pinned prompts, metadata and original file sizes',()=>{
  assert.equal(byID.size,127);
  assert.equal(new Set(data.files.map(c.owner)).size,17);
  assert.equal(new Set(data.files.map(f=>f.repo)).size,18);
  assert.equal(new Set(data.files.map(c.title)).size,127);
  assert.equal(data.files.reduce((t,f)=>t+f.bytes,0),2741379448064);
  assert.equal(new Set(data.files.map(f=>f.first+'-'+f.digest)).size,123);
  assert.equal(report.cases.length,36);
  assert.equal(new Set(report.cases.map(r=>r.sha256)).size,20);
  assert.deepEqual(data.cases,report.cases.map(r=>[r.case,r.tokens]));
  for (const [i,f] of data.files.entries()) {
    const build=source.builds[i], row=report.results[i], first=build.parts[0];
    assert.equal(f.sha,first.sha256);
    assert.equal(f.id,first.sha256.slice(0,12));
    assert.equal(f.digest,first.header_sha256);
    assert.equal(f.first,first.bytes);
    assert.equal(f.bytes,build.parts.reduce((n,p)=>n+p.bytes,0));
    assert.equal(f.changed,row.other_header_sha256);
    assert.ok(f.header===first.header_bytes && f.header<=8*2**20);
    assert.equal(c.url(f),'https://huggingface.co/'+build.repo+'/blob/'+build.revision+'/'+first.path);
    assert.equal(row.file,first.sha256);
    assert.equal(row.add_bos,true);
    assert.deepEqual(report.streams[row.original].scores,report.cases.map(r=>['extra_bos',r.with_bos_sha256]));
    assert.deepEqual(report.streams[row.override].scores,report.cases.map(r=>['match',r.sha256]));
  }
});

test('All 11,430 selections rebuild the original CSV hash independently of the Parquet exporter',()=>{
  const hash=createHash('sha256');
  hash.update('first_sha256,key_type,value_type,context,weights,state,compute\n');
  let n=0, tensors=0;
  for (const f of data.files) {
    const l=c.layout(data,f);
    assert.equal(l.all.size,f.tensors.length);
    assert.equal([...l.all.values()].reduce((s,r)=>s+r.bytes,0),f.weights);
    assert.equal([...l.types.values()].reduce((s,x)=>s+x,0),46);
    tensors+=l.all.size;
    for (const k of data.formats) for (const v of data.formats) for (const ctx of data.contexts) {
      const state={...c.initial,ram:128,k,v,ctx};
      const plan=c.plan(data,f,state);
      hash.update([f.sha,k,v,ctx,plan.weights,plan.context,plan.compute].join(',')+'\n');
      assert.equal(plan.total,plan.weights+plan.context+plan.compute);
      assert.equal(plan.free,125*2**30-plan.total);
      const cmd=c.command(data,f,state);
      assert.ok(cmd.startsWith('llama-server -m "$MODEL" --offline --jinja '+c.flag+' '));
      assert.ok(cmd.endsWith('--cache-ram 0 --ctx-checkpoints 0 -c '+ctx+' -ctk '+k+' -ctv '+v));
      assert.equal(c.command(data,f,{...state,ram:4}),null);
      n++;
    }
  }
  assert.equal(tensors,51157);
  assert.equal(n,11430);
  assert.equal(hash.digest('hex'),'3f53c54b2fc3af94cf6645276803112f34cca74ce263ca23b0dec1dafbef497d');
});

test('The twelve SSM output tensors explain the complete bartowski file size gap',()=>{
  const [a,b]=pair('original'), result=c.difference(data,a,b);
  assert.deepEqual([a.bytes,b.bytes],[33553505536,33585503488]);
  assert.equal(b.bytes-a.bytes,31997952);
  assert.deepEqual([result.same,result.formats,result.shapes,result.oneSide,result.overhead],[389,12,0,0,0]);
  for (const layout of [result.left,result.right]) {
    assert.equal(layout.expert,31210733568);
    assert.deepEqual([...layout.types],[['Q8_0',46]]);
  }
  for (const row of result.rows) {
    assert.match(row.name,/^blk\.\d+\.ssm_out\.weight$/);
    assert.deepEqual([row.x.type,row.y.type,row.delta],['Q6_K','Q8_0',2666496]);
  }
});

test('Different layouts and overhead still balance on both sides',()=>{
  for (const name of Object.keys(c.examples)) {
    const [a,b]=pair(name);
    if (name==='padded'||name==='pruned') assert.equal(name,b.layout);
    for (const [x,y] of [[a,b],[b,a]]) {
      const diff=c.difference(data,x,y);
      assert.equal(diff.rows.length,diff.formats+diff.shapes+diff.oneSide);
      assert.equal(diff.rows.reduce((n,r)=>n+r.delta,diff.overhead),y.bytes-x.bytes);
      if (name==='pruned'||name==='padded') assert.ok(diff.shapes>=46);
      if (name==='padded') assert.ok(diff.oneSide>0);
    }
  }
  assert.equal(data.files.filter(f=>f.experts===1472).length,1);
});

test('Links round-trip settings, reject unexpected inputs and cannot embed a path or a shell option',()=>{
  const state={...c.initial,k:'q8_0',v:'q4_0',ctx:131072,ram:32,reserve:2.75};
  c.choose(state,'a',state.b);
  assert.deepEqual([state.a,state.b],[c.initial.b,c.initial.a]);
  const query=c.params({...state,file:'/secret/tmp',name:'user'});
  assert.equal(query,'?a=82900b52e767&b=6e210ddf2e79&ctx=131072&k=q8_0&v=q4_0&ram=32&reserve=2.75');
  assert.deepEqual(c.settings(data,query),state);
  assert.deepEqual(c.settings(data,'?ram=8&reserve=9&a=unknown&v=q4_0%3Bexit&k=.%2Fpath&ctx=3000'),c.initial);
  assert.deepEqual(c.settings(data,'?a='+c.initial.b+'&b='+c.initial.b),{...c.initial,a:c.initial.b,b:c.initial.a});
  for (const k of ['q2','f16;ls','f16\n']) assert.throws(()=>c.command(data,data.files[0],{...state,k}));
  for (const bad of ['','2.001','-3','1e9','Hi','2049']) assert.equal(c.valid(bad,0),false);
  assert.equal(c.valid(32,32),false);
  assert.equal(c.valid('1','0'),true);
});

test('A bounded local check preserves ambiguous matches and discriminates a one-byte correction',async()=>{
  const bytes=new Uint8Array(48);
  bytes[31]=1;
  const digest=await c.digest(bytes);
  const updated=bytes.slice();
  updated[31]=0;
  const changed=await c.digest(updated);
  const item={digest,changed,header:48,first:2**35};
  const files=[{...item,id:'a'},{...item,id:'b'},{...item,first:2**36,id:'c'}];
  for (const sample of [bytes,updated]) {
    let calls=0;
    const input={size:item.first,slice(from,end) {
      assert.equal(++calls,1);
      assert.deepEqual([from,end],[0,48]);
      return new Blob([sample]);
    }};
    const {hits,bos,read}=await c.match({files},input);
    assert.deepEqual(hits.map(r=>r.id),['a','b']);
    assert.equal(bos,Boolean(sample[31]));
    assert.equal(read,48);
  }
  await assert.rejects(c.match({files}, {size:item.first,slice:()=>new Blob([bytes.slice(0,-1)])}),/changed/);
});

test('Reject empty, oversized and malformed inputs without unbounded reads',async()=>{
  await assert.rejects(c.match(data,new Blob([])),/GGUF file/);
  let largest=0;
  await assert.rejects(c.match(data,{size:123456789012,slice(start,end) {
    assert.equal(start,0);
    largest=end;
    return new Blob([new Uint8Array(end)]);
  }}),/incomplete/);
  assert.equal(largest,8*2**20);
  const word=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
  const number=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
  const head=n=>Buffer.concat([Buffer.from('GGUF'),word(3),number(100),number(n)]);
  const entry=(kind,...payload)=>Buffer.concat([number(1),Buffer.from('k'),word(kind),...payload]);
  const field=entry(7,Buffer.from([1]));
  assert.equal(await c.inspect(Buffer.concat([head(1),field])),null);
  for (const invalid of [
    head(0),head(4097),head(1),Buffer.concat([head(1),number(1n<<62n)]),
    Buffer.concat([head(2),field,field]),Buffer.concat([head(1),entry(7,Buffer.from([2]))]),
    Buffer.concat([head(1),entry(9,word(8),number(600001))]),
    Buffer.concat([head(1),entry(9,word(9),number(4))]),Buffer.concat([head(1),entry(74)])
  ]) await assert.rejects(c.inspect(invalid),/incomplete/);
});
