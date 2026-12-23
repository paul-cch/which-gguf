const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const N = require('../docs/mistral-5-nano/nano.js');
const checks = require('../docs/mistral-5-nano/checks.json');
const plans = require('../docs/mistral-5-nano/plans.json');
const initial = N.parse(checks,plans,'');
const measure = s=>N.measure(checks,plans,s);
const cmd = s=>N.commands(checks,plans,s);
function csv(file) {
  // These generated numeric and identifier columns contain no escaped delimiters.
  const text=fs.readFileSync(path.join(__dirname,'..','data',file),'utf8').trimEnd();
  assert.ok(!text.includes('"'));
  const [head,...lines]=text.split('\n');
  const keys=head.split(',');
  return lines.map(line=>{
    const values=line.split(',');
    assert.equal(values.length,keys.length);
    return Object.fromEntries(keys.map((k,i)=>[k,values[i]]));
  });
}

test('replay all 4,200 text plans and their commands',()=>{
  const rows=csv('nemo-plans.csv');
  assert.equal(rows.length,4200);
  const seen=new Set();
  for(const r of rows) {
    const i=checks.builds.findIndex(b=>b.repo===r.repo_id && b.revision===r.revision && b.quant===r.quant);
    const option=plans.models[i].findIndex(x=>x.mode===r.mode && (x.file?.path||'')===r.draft);
    const s={...initial,i,option,max:Number(r.draft_max)||2,ctx:Number(r.context_tokens),kv:r.kv_type};
    const route=N.encode(checks,s);
    assert.deepEqual(N.parse(checks,plans,route),s);
    seen.add(route);
    const item=measure(s);
    assert.equal(item.total,Number(r.total_bytes));
    assert.equal(item.total,item.weights+item.state+item.compute+item.draft);
    assert.equal(item.disk,Number(r.file_bytes)+(plans.models[i][option].file?.bytes||0));
    const {files,cmd:launch}=cmd(s);
    assert.ok(launch.includes(' -c '+s.ctx+' -ctk '+s.kv+' -ctv '+s.kv+' '));
    assert.equal(launch.includes(' --chat-template-file '),!checks.builds[i].template);
    assert.equal(launch.includes(' -md '),!!r.draft);
    assert.equal(launch.includes(' --spec-type draft-mtp '),!!Number(r.draft_max));
    assert.equal(files.length,checks.builds[i].parts.length+Number(!!r.draft));
    assert.ok(files.every(f=>f.download.includes('--revision '+r.revision)));
    assert.ok(launch.includes(' --offline --host 127.0.0.1 '));
  }
  assert.equal(seen.size,4200);
});

test('all original links still select the same encoder alongside the new mixed file',()=>{
  const rows=csv('nemo-vision.csv');
  assert.equal(rows.length,42);
  for (const row of rows) {
    const vision=plans.vision.findIndex(x=>x.sha256===row.sha256);
    assert.ok(vision>=0 && vision<7);
    const s={...initial,vision,cap:Number(row.limit)};
    assert.equal(measure(s).total-measure(initial).total,Number(row.total_bytes));
    assert.ok(cmd(s).cmd.includes(' --mmproj '));
    assert.equal(cmd(s).cmd.includes(' --image-max-tokens '),!!s.cap);
    assert.equal(cmd(s).files.at(-1).sha256,row.sha256);
    assert.deepEqual(N.parse(checks,plans,N.encode(checks,s)),s);
  }
  assert.equal(measure({...initial,ctx:2048,cap:0,vision:2}).imageOK,false);
});

test('Nano image comparisons agree with all measured allocations and patch cosines',()=>{
  const {indices,images}=plans.comparison;
  assert.equal(indices.fit,7);
  assert.equal(plans.vision.length,8);
  for (const row of csv('nemo-fit-plans.csv')) {
    const vision=indices[row.variant];
    const s={...initial,vision,cap:Number(row.limit)};
    assert.equal(measure(s).total-measure(initial).total,Number(row.total_bytes));
    assert.equal(cmd(s).files.at(-1).sha256,row.sha256);
    assert.equal(cmd(s).files.at(-1).bytes,Number(row.file_bytes));
    assert.deepEqual(N.parse(checks,plans,N.encode(checks,s)),s);
  }
  assert.equal(N.precision(plans.vision[indices.fit]),'Mixed');
  const rows=csv('nemo-features.csv');
  assert.equal(rows.length,56);
  for (const [i,v] of images.entries()) {
    const pair=rows.filter(r=>r.image===v.image);
    assert.equal(pair.length,2);
    const result=N.evidence(plans,'one-'+i);
    assert.equal(result.patches,Number(pair[0].tokens));
    for (const row of pair) assert.equal(result[row.variant],Number(row.mean_cosine));
  }
  for(const [which,n] of [['charts',24],['photos',4],['all',28]]) {
    const e=N.evidence(plans,which);
    assert.equal(e.count,n);
    for(const key of ['fit','q8']) {
      const selected=rows.filter(r=>r.variant===key && (which==='all' || (r.group==='ChartQA')===(which==='charts')));
      assert.equal(e[key],selected.reduce((sum,r)=>sum+Number(r.mean_cosine),0)/n);
    }
  }
  assert.throws(()=>N.evidence(plans,'one-28'),/Unknown image/);
});

test('invalid plans and incompatible builds do not generate commands',()=>{
  assert.equal(plans.models.filter(m=>!m.length).length,3);
  assert.equal(N.parse(checks,plans,'?build=unknown'),null);
  for(const query of ['?draft=99','?ctx=12','?kv=q4_0%3B','?ram=NaN','?reserve=-1','?vision=8']) {
    assert.equal(N.parse(checks,plans,query),null);
  }
  for(const [i,b] of checks.builds.entries()) {
    if(N.publisher(b)!=='magnitudedev') continue;
    assert.equal(measure({...initial,i}),null);
    assert.equal(cmd({...initial,i}),null);
  }
  const bad=structuredClone(checks);
  bad.builds[initial.i].parts[0].path='../hidden.gguf';
  assert.throws(()=>N.commands(bad,plans,initial),/Unsafe/);
  const total=measure(initial).total;
  assert.ok(measure({...initial,ram:total/N.gi,reserve:0}).fits);
  assert.ok(!measure({...initial,ram:(total-1)/N.gi,reserve:0}).fits);
});

test('local inspection reads one bounded prefix, with no guesses by name',async()=>{
  const a=Uint8Array.of(71,71,85,70);
  const h=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a)),x=>x.toString(16).padStart(2,'0')).join('');
  const b={parts:[{bytes:50e9}],header_sha256:h,header_bytes:4};
  let reads=0;
  const file={
    get name(){throw Error('file name accessed');},
    size:50e9,
    slice(start,stop) {reads++;assert.equal(start,0);assert.equal(stop,4);return new Blob([a]);},
  };
  assert.deepEqual(await N.identify(file,[b,b]),[b,b]);
  assert.equal(reads,1);
  assert.deepEqual(await N.identify({size:1},[b]),[]);
  await assert.rejects(N.identify(file,[{...b,header_bytes:129e6}]),/length/);
  assert.equal(reads,1);
  assert.deepEqual(await N.identify(file,[{...b,header_sha256:'other'}]),[]);
});
