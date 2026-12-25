'use strict';
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const test=require('node:test');
const {createHash}=require('node:crypto');
const R=require('../docs/moe/replay/core');
const L=require('../docs/moe/replay/log');
const {expandSample}=require('../docs/moe/replay/worker');
const {samples,wasm,log}=require('../docs/moe/replay/samples');
const spec=require('../tools/moe/replay/measurements.json');
const sha=b=>createHash('sha256').update(b).digest('hex');
const bin=Buffer.from(wasm,'base64');
const bytes=Buffer.from(expandSample(samples[0]));
const t=R.parse(bytes);
const fast=R.engine(bin);
const replay=async(n,opts)=>R.replay(await fast,t,n,opts);

test('the offline engine loads only the three disabled file operations',async()=>{
  assert.equal(sha(bin),spec.wasm_sha256);
  assert.deepEqual(bin,fs.readFileSync(path.join(__dirname,'../docs/moe/replay/engine.wasm')));
  const ops=WebAssembly.Module.imports(await WebAssembly.compile(bin));
  assert.deepEqual(ops.map(x=>x.name).sort(),['fd_close','fd_seek','fd_write']);
  assert.ok(ops.every(x=>x.module==='wasi_snapshot_preview1'&&x.kind==='function'));
});

test('the packaged traces retain every lookup and the two separate Granite buckets',()=>{
  assert.equal(samples.length,spec.examples.length);
  for(const [i,s] of samples.entries()) {
    const original=expandSample(s);
    assert.equal(sha(original),spec.examples[i].sha256);
    const parsed=R.parse(original,{inkling:s.inkling});
    assert.equal(parsed.records,s.records);
    if(s.id.startsWith('granite')) continue;
    assert.equal(parsed.single,parsed.records);
    assert.equal(parsed.visits,s.inkling?48:40);
    assert.equal(parsed.records,parsed.visits*256);
    assert.equal(parsed.selections,parsed.records*8);
  }
  assert.equal(t.headerBytes,272);
  assert.equal(t.devices,1);
  assert.equal(t.physical,24);
  assert.equal(t.records,2304);
  assert.equal(t.single,2281);
  assert.equal(t.peak,30);
  assert.equal(t.selections,2281*8+23*240);
  assert.equal(sha(bytes.subarray(272)),spec.runs[0].lookups_sha256);
  assert.deepEqual(log,spec.runs[0].observed);
});

test('a different cache size predicts the held-out llama.cpp counters exactly',async()=>{
  assert.equal(spec.runs[0].lookups_sha256,spec.runs[1].lookups_sha256);
  assert.equal(spec.runs[0].stdout_sha256,spec.runs[1].stdout_sha256);
  for(const run of spec.runs.slice(0,2)) {
    const result=await replay(run.mib);
    const actual=L.parse(run.observed.join('\n'));
    assert.equal(actual.rows.length,2);
    assert.equal(result.total.skipped,0);
    assert.deepEqual(result.plan.groups.map(x=>x.slots),run.slot_counts);
    for(const line of actual.rows) {
      const row=result[line.bucket];
      for(const field of ['hits','misses','copies','cpu']) assert.equal(row[field],line[field]);
      assert.ok(Math.abs(row.uploaded/2**20-line.uploaded)<=.005001);
    }
  }
  const h=await replay(384),l=await replay(256);
  assert.deepEqual([h.small.hits,h.small.misses,h.small.uploaded],[14634,3614,3209232384]);
  assert.deepEqual([l.small.hits,l.small.misses,l.small.uploaded],[9703,8545,7591460864]);
  assert.deepEqual(h.large,l.large);
  assert.equal(h.large.copies,698);
  assert.ok(h.total.hits+h.total.misses<t.selections);
});

test('bypasses stay separate, including microbatches that can’t use a group',async()=>{
  assert.deepEqual(R.limits(t),{complete:224,full:658});
  assert.deepEqual(R.limits(t,.5),{complete:279,full:713});
  const none=await replay(1),almost=await replay(223),full=await replay(658,{warm:true});
  assert.equal(none.plan.slots,0);
  assert.equal(none.total.skipped,t.records);
  assert.equal(none.total.skippedIds,t.selections);
  assert.equal(none.total.hits+none.total.misses,0);
  assert.ok(almost.large.skipped>0);
  assert.equal(almost.small.skipped,0);
  assert.equal((await replay(224)).total.skipped,0);
  assert.equal((await replay(278,{share:.25})).large.skipped,almost.large.skipped);
  assert.equal(full.plan.preload,t.host);
  assert.equal(full.total.misses,0);
  assert.equal(full.total.uploaded,0);
  assert.ok((await replay(658)).total.uploaded>0);
});

test('CPU work, preloading and slot reservations are distinct',async()=>{
  const base=await replay(384);
  for(const warm of [false,true]) {
    const half=await replay(384,{share:.5,warm});
    assert.deepEqual(half.plan.groups.map(g=>g.slots),[47,387]);
    assert.ok(half.total.cpu>0&&half.total.cpuBytes>0);
    assert.equal(half.total.misses,half.total.cpu+half.total.copies);
    assert.ok(half.total.uploaded<base.total.uploaded);
    assert.equal((await replay(384,{warm,share:.5,cpuMax:0})).total.cpu,0);
    assert.equal((await replay(384,{warm,share:.5,cpuMax:1})).large.cpu,0);
    // Each token needs a distinct zero slot for each CPU expert. Some
    // selections span many tokens, so even a 100% request can leave copies.
    const all=await replay(384,{warm,share:1});
    assert.equal(all.small.uploaded,0);
    assert.equal(all.large.copies,warm?60:513);
  }
  assert.deepEqual(await replay(384),base);
});

test('the 50% share and preloaded cache match both buckets in a third run',async()=>{
  const ex=samples.find(s=>s.id==='granite-half');
  const actual=spec.runs[2];
  const b=Buffer.from(expandSample(ex));
  assert.equal(sha(b),actual.trace_sha256);
  assert.notDeepEqual(b.subarray(272),bytes.subarray(272,b.length));
  const trace=R.parse(b);
  const x=R.replay(await fast,trace,384,{warm:true,share:.5});
  const logged=L.parse(actual.observed.join('\n'));
  assert.equal(logged.rows.length,2);
  assert.deepEqual(x.plan.groups.map(g=>g.slots),[47,387]);
  for(const obs of logged.rows) {
    const row=x[obs.bucket];
    assert.equal(row.hits,obs.hits);
    assert.equal(row.misses,obs.misses);
    assert.equal(row.cpu,obs.cpu);
    assert.ok(Math.abs(row.uploaded/2**20-obs.uploaded)<=.005001);
  }
  assert.equal(x.small.cpu,711);
  assert.equal(x.large.cpu,138);
});

test('a repeated physical layer shares the same experts without resetting its clock',async()=>{
  const src=samples.find(s=>s.id==='inkling-map');
  assert.ok(src);
  const raw=Buffer.from(expandSample(src));
  assert.throws(()=>R.parse(raw),/scale/);
  const a=R.parse(raw,{inkling:true});
  assert.equal(a.physical,24);
  assert.equal(a.host,14035472384);
  for(let i=24;i<48;i++) assert.equal(a.owner.get(i),a.owner.get(6+(i-24)%12));
  const plan=R.allocation(a,4096);
  assert.deepEqual(plan.groups.map(g=>g.slots),[782,77,38,38]);
  assert.equal(plan.bytes,4289870080);
  const lookup=Buffer.from(raw.subarray(400+44*6,400+44*7));
  const repeated=Buffer.from(lookup);repeated.writeUInt32LE(24);
  const pair=R.parse(Buffer.concat([raw.subarray(0,400),lookup,repeated]),{inkling:true});
  const check=R.replay(await fast,pair,4096);
  assert.equal(check.total.uploaded,8*(2985984+1492992+8));
  assert.equal(check.total.hits,8);
  assert.equal(check.total.misses,8);
});

test('the Qwen4 table change keeps all three expert groups',()=>{
  const src=samples.find(s=>s.id==='qwen4-tides');
  assert.ok(src);
  const a=R.parse(expandSample(src));
  const plan=R.allocation(a,4096);
  assert.deepEqual([a.layers,a.physical,a.top,a.groups.length],[41,40,8,3]);
  assert.deepEqual([plan.slots,plan.total],[4718,10240]);
  assert.equal(a.host,9311354880);
});

test('bounded input rejects truncated files and invalid structure before replay',()=>{
  const fail=(offset,value,regex)=>{
    const b=Buffer.from(bytes);
    b.writeUInt32LE(value,offset);
    assert.throws(()=>R.parse(b),regex);
  };
  fail(0,0,/MCT1/);
  for(const n of [16,42,270,273,286,bytes.length-1]) assert.throws(()=>R.parse(bytes.subarray(0,n)),/ends inside/);
  assert.throws(()=>R.parse(bytes.subarray(0,272)),/no lookups/);
  assert.throws(()=>R.parse(bytes,{headerOnly:true}),/just a trace header/);
  assert.throws(()=>R.parse(bytes,{inkling:true}),/48-layer/);
  assert.throws(()=>R.parse(new Uint8Array(R.limit+1)),/16 MiB/);
  fail(4,8192,/group/);
  fail(8,0,/group/);
  fail(12,4500,/group/);
  fail(20,0xffffffff,/group/);
  fail(24,4097,/group/);
  fail(32,bytes.readUInt32LE(28),/group/);
  fail(272,99,/physical/);
  fail(276,0,/microbatch/);
  fail(280,33*8,/microbatch/);
  fail(284,32,/ID/);
  for(const n of [NaN,0,1.1,2**21]) assert.throws(()=>R.allocation(t,n),/whole/);
  for(const n of [NaN,-.01,1.01]) assert.throws(()=>R.allocation(t,128,n),/share/);
});

test('log reader treats each context separately and validates its printed percentage',()=>{
  const x=L.parse(['first','\x1b[32m'+log[0]+'\x1b[0m',log[1],JSON.stringify({message:log[0]}),
    'llama_moe_cache: large batches: 1 experts copied from the cache, 1.00 MiB',
    log[0].replace('80.20','89.20'),log[1].replace('0 on the CPU','700 on the CPU')].join('\r\n'));
  assert.equal(x.rows.length,3);
  assert.equal(x.rows[2].hits,14634);
  assert.equal(x.rows[1].line,3);
  assert.equal(x.rows[0].bucket,'small');
  assert.equal(x.skipped,2);
  assert.equal(x.largeCopies,1);
  const old=L.parse(log[0].replace(' (0 on the CPU)','')).rows[0];
  assert.equal(old.cpu,null);assert.equal(old.copies,null);
  assert.throws(()=>L.parse('x'.repeat(L.limit+1)),/2 MiB/);
  assert.throws(()=>L.parse(log[0].repeat(500)),/No valid/);
  assert.throws(()=>L.parse('unrelated'),/No cache/);
  assert.throws(()=>L.parse(Array(129).fill(log[0]).join('\n')),/128/);
});

test('CSV export has aggregate numbers only',async()=>{
  const csv=R.csv([await replay(384),await replay(256)]);
  const lines=csv.trim().split('\r\n');
  assert.equal(lines.length,7);
  for(const line of lines.slice(1)) {
    assert.equal(line.split(',').length,lines[0].split(',').length);
    assert.match(line,/^[0-9.,]+(?:small|large|total)[0-9.,]+$/);
  }
  assert.doesNotMatch(csv,/filename|path|expert_id|url|layer|prompt|trace/i);
});
