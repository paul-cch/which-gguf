'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const T=require('../docs/expert-cpu/bench.js');
const raw=fs.readFileSync(path.join(__dirname,'../docs/expert-cpu/timings.csv'),'utf8');
const report=require('../data/expert-cpu.json');
const digest=require('node:crypto').createHash('sha256').update(raw).digest('hex');
const parsed=T.parse(raw);
test('each browser figure agrees with the independent Python calculation',()=>{
  assert.equal(digest,report.timing_sha256);
  assert.equal(parsed.zeros,64);
  assert.equal(parsed.major,1);
  for(const shape of T.shapes)for(const mode of ['cpu','wall']){
    const rows=T.compare(parsed,shape,mode,'Q3_K');
    assert.equal(rows.length,9);
    for(const r of rows){
      const x=report.results.find(v=>v.shape===shape&&v.storage_type===r.format);
      const match=(n,k)=>assert.ok(Math.abs(n-x[k])<.000000501,k+' '+n+' vs '+x[k]);
      assert.equal(r.bytes,x.bytes);
      assert.equal(r.zeros,x.zeros);
      assert.equal(r.major,x.major_faults);
      assert.equal(r.values.length,36);
      match(r.median,mode+'_median_ms');
      if(mode==='cpu'){
        match(r.low,'cpu_q25_ms');match(r.high,'cpu_q75_ms');
        match(r.ratio,'median_paired_cpu_ratio_to_q3_k');
        assert.equal(r.faster,x.faster_than_q3_k);
      }
    }
  }
});
test('all references have ratio one, balanced observations and consistent comparisons',()=>{
  for(const shape of T.shapes)for(const mode of ['cpu','wall'])for(const ref of T.formats){
    const rows=T.compare(parsed,shape,mode,ref),own=rows.find(x=>x.format===ref);
    assert.deepEqual([own.ratio,own.faster,own.slower],[1,0,0]);
    for(const a of rows){
      const b=T.compare(parsed,shape,mode,a.format).find(x=>x.format===ref);
      assert.equal(a.faster,b.slower);
      assert.ok(a.low<=a.median&&a.median<=a.high);
    }
  }
});
test('the packaged runner produced a complete second series',()=>{
  const csv=fs.readFileSync(path.join(__dirname,'../docs/expert-cpu/runner.csv'),'utf8');
  const replay=require('../data/expert-runner.json'),rows=T.parse(csv);
  assert.equal(require('node:crypto').createHash('sha256').update(csv).digest('hex'),replay.timing_sha256);
  assert.deepEqual([rows.zeros,rows.major],[0,0]);
  for(const shape of T.shapes)for(const mode of ['cpu','wall']){
    for(const row of T.compare(rows,shape,mode,'Q3_K')){
      const x=replay.results.find(r=>r.shape===shape&&r.storage_type===row.format);
      assert.ok(Math.abs(row.median-x[mode+'_median_ms'])<.000000501);
      if(mode==='cpu')assert.ok(Math.abs(row.ratio-x.median_paired_cpu_ratio_to_q3_k)<.000000501);
    }
  }
});
test('reject truncated, reordered, unsafe and incorrectly sized input before rendering',()=>{
  const [header,line,line2,...rest]=raw.trim().split('\n');
  const malformed=[raw.slice(0,100),[header,line2,line,...rest].join('\n'),raw.replace('mxfp4','<img>'),raw.replace('37601280','37601281'),raw.replace(line,line.slice(0,-1)+'=1'),raw+'\n'+line,'a'.repeat(2**21+1)];
  for(const t of malformed)assert.throws(()=>T.parse(t));
  assert.deepEqual(T.parse(raw.replaceAll('\n','\r\n')),parsed);
});
