const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const g = require('../docs/muse-glimmer/plan.js');
const data = require('../docs/muse-glimmer/plans.json');
const report = require('../docs/device/report.js');
const repo = require('../docs/catalog.json');
const csv = name => {
  const [head,...lines] = fs.readFileSync(path.join(__dirname,'..','data',name),'utf8').trim().split('\n');
  const columns = head.split(',');
  return lines.map(line => {
    const values = line.split(',');
    assert.equal(values.length,columns.length);
    return Object.fromEntries(columns.map((key,i)=>[key,values[i]]));
  });
};
const base = g.defaults(data);

test('all Glimmer plans reproduce the raw CPU measurements, including the shared compute allocation',()=>{
  const models = new Map(data.builds.map(b=>[b.repo+'#'+b.quant,b]));
  const keys = new Set();
  for (const row of csv('glimmer-plans.csv')) {
    const build = models.get(row.repo+'#'+row.quant);
    assert.equal(build.revision,row.revision);
    const kv = row.k===row.v ? row.k : row.k+'/'+row.v;
    const ctx = +row.tokens;
    const s = {...base,build,kv,ctx,draft:row.mode==='dflash2',vision:'off'};
    const p = data.plans[row.mode][kv][ctx];
    assert.equal(build.model,+row.model);
    assert.equal(build.repacked,+row.repacked);
    assert.equal(p.extra+build.model,+row.total);
    for(const k of ['context','compute','draft_model','draft_context','draft_compute','draft_repacked','shared']) {
      assert.equal(p[k],+row[k]);
    }
    if(row.mode!=='fit') assert.equal(g.plan(data,s).total,+row.total);
    else {
      const original=repo.sources.find(x=>x.repo===row.repo)?.variants.find(x=>x.quant===row.quant);
      const values=original&&repo.profiles[original.profile][kv]?.[ctx];
      if(values) {
        assert.equal(original.model_bytes,build.model);
        assert.deepEqual(values,[p.context,p.compute]);
      }
    }
    keys.add([g.id(build),kv,ctx,row.mode].join(' '));
  }
  assert.equal(keys.size,59*4*10*3);
});

test('each of the six vision files adds the measured weights and scratch once',()=>{
  const rows = csv('glimmer-vision.csv');
  assert.equal(rows.length,42);
  for (const r of rows) {
    const file = data.vision[r.variant];
    assert.equal(+r.file_bytes,file.bytes);
    assert.equal(file.total[r.image_tokens],+r.total);
    assert.equal(file.weights+Number(r.scratch),+r.total);
    for (const draft of [true,false]) {
      const s={...base,vision:r.variant,draft,cap:+r.image_tokens};
      const off=g.plan(data,{...s,vision:'off'}),on=g.plan(data,s);
      assert.equal(on.total-off.total,+r.total);
      assert.equal(on.disk-off.disk,+r.file_bytes);
    }
  }
  assert.ok(data.vision.compact.total[256]<g.GiB && data.vision.compact.total[512]>g.GiB);
  assert.equal(g.plan(data,{...base,cap:4096,ctx:4096}).fits,false);
});

test('cache slopes, capacity boundaries and saved links use binary units',()=>{
  assert.deepEqual(data.caches.map(k=>g.slope(data,k)),[13,6.90625,5.28125,3.65625]);
  assert.equal(g.longest(data,base),262144);
  assert.equal(g.longest(data,{...base,ram:1}),0);
  assert.equal(g.longest(data,{...base,ram:80}),1048576);
  assert.equal(g.plan(data,base).total,21096995360);
  assert.equal(g.plan(data,base).cache-g.plan(data,{...base,kv:'q8_0/q4_0'}).cache,2122358784);
  const x={...base,kv:'q8_0/q4_0',vision:'compact',draft:true,ram:23.5,reserve:2.5,ctx:1048576};
  assert.deepEqual(g.parse(data,'?'+g.encode(x)),x);
  assert.deepEqual(g.parse(data,'?vision=__proto__&ctx=0&kv=shell&model=q&draft=2&reserve=-1&ram=Infinity'),base);
});

test('the run command pins all shards, selects the first and never passes through URL text',()=>{
  const ids=new Set();
  for(const build of data.builds) {
    const s = {...base,build,vision:'wide',draft:true,kv:'q8_0/q4_0'};
    const {download,checks,files,run} = g.launch(data,s);
    ids.add(g.id(build));
    assert.equal(files.length,build.files.length+2);
    assert.equal(checks.trim().split('\n').length,files.length);
    assert.ok(files.every(f=>download.includes('--revision '+f.revision)&&checks.includes(f.file.sha256)));
    assert.ok(run.includes(files[0].path)&&run.includes('-ctk q8_0 -ctv q4_0'));
    assert.ok(!run.includes('00002-of-00002') && run.includes('draft-dflash2'));
    assert.equal(g.parse(data,g.encode(s)).build,build);
  }
  assert.equal(ids.size,59);
  const unsafe=path=>({...base,build:{...base.build,files:[{...base.build.files[0],path}]}});
  assert.throws(()=>g.launch(data,unsafe('../escape.gguf')));
  assert.throws(()=>g.launch(data,unsafe('x;run.gguf')));
  const off=g.launch(data,{...base,vision:'off'});
  assert.ok(!off.run.includes('--mmproj')&&!off.run.includes('--spec-'));
});

test('a mixed cache device report keeps the K and V formats separate',()=>{
  const local={schema:'which-gguf-device/1',unit:'MiB',context_tokens:1048576,kv_type:'q8_0/q4_0',
    runs:[{gpu_layers:'all',rows:[{kind:'host',name:'Host',model:100,compute:30,context:10,self:140}]}]};
  const parsed=report.parse(JSON.stringify(local));
  assert.equal(parsed.kv,'q8_0/q4_0');
  assert.equal(parsed.ctx,1048576);
});

test('Glimmer comparison links and tiles reproduce all paired results in both directions',()=>{
  const scores = require('../docs/muse-glimmer/scores.json');
  const views = new Set();
  for (const pair of csv('glimmer-pairs.csv')) {
    const {file,reference,metric,group} = pair;
    for (const reversed of [false,true]) {
      const [a,b] = reversed ? [reference,file] : [file,reference];
      const choice = {a,b,metric,group};
      const query = g.answerQuery(choice);
      assert.deepEqual(g.answerView('?'+query),choice);
      views.add(query);
      const {rows,counts,result} = g.answerPairs(scores,choice);
      assert.equal(rows.length,+pair.questions);
      assert.deepEqual(counts,{
        same:+pair.questions-pair.changed,
        gain:+(reversed ? pair.lost : pair.gained),
        loss:+(reversed ? pair.gained : pair.lost),
        other:+pair.changed_same_score
      });
      assert.equal(rows.filter((r,i)=>result[i]!=='same' && !r[a].length_limit &&
        !r[b].length_limit).length,+pair.changed_below_limit);
      assert.equal(rows.filter(r=>r[a][metric]).length,
        +(reversed ? pair.reference_correct : pair.file_correct));
    }
  }
  assert.equal(views.size,180);
  assert.deepEqual(g.answerView('?a=__proto__&b=compact&group=all&metric=other'),
    {a:'compact',b:'int4',group:'all',metric:'exact'});
  assert.deepEqual(g.answerView('a=int4&b=int4'),{a:'int4',b:'compact',group:'all',metric:'exact'});
});

test('the six Glimmer score records use the same files and image budget as the calculator',()=>{
  const scores = require('../docs/muse-glimmer/scores.json');
  assert.equal(scores.image_limit,256);
  assert.equal(scores.cases.length,100);
  for (const [key,memory] of Object.entries(scores.memory)) {
    assert.equal(memory.vision_bytes,data.vision[key].total[256]);
    assert.equal(memory.file_bytes,data.vision[key].bytes);
  }
  assert.equal(scores.memory.q4.file_bytes-scores.memory.int4.file_bytes,64);
  assert.notEqual(data.vision.q4.sha256,data.vision.int4.sha256);
});
