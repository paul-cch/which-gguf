const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');

const page = path.join(__dirname, '../docs/loyal-puli-1-5/split');
const code = ['../../device/report.js', 'plans.js', 'split.js']
  .map(name => fs.readFileSync(path.join(page, name), 'utf8')).join('\n');
const {data, api} = vm.runInNewContext(code + '\n;({data:PuliData,api:PuliSplit})', {TextEncoder});
const example = api.preview(32768, 'f16');
const limits = {ram:13*1024, vram:11*1024, shared:false};

function sample(){
  const {id, runs} = example.reports[0];
  const m = data.models[id];
  const report = {
    schema:'which-gguf-device/1', unit:'MiB', source:'template', id, credit:m.credit,
    repo:m.repo, revision:m.revision, quant:m.quant, model_sha256:m.sha256, template_sha256:m.template,
    context_tokens:32768, kv_type:'f16', no_repack:true, cpu_moe:false, kv_offload:true,
    runs:runs.map(r=>({gpu_layers:r.layers, rows:r.rows}))
  };
  return structuredClone({schema:'puli-split/1', catalog_sha256:data.catalog, reports:[report]});
}

test('the 6,804 examples use the pinned files and account for every weight',()=>{
  const models = fs.readFileSync(path.join(__dirname,'../tools/puli/split/models.json'));
  assert.equal(crypto.createHash('sha256').update(models).digest('hex'),data.catalog);
  assert.equal(JSON.stringify(JSON.parse(models)),JSON.stringify(data.models));
  const stats = require('../data/puli-layouts.json');
  assert.equal(data.csv,stats.csv_sha256);
  const a = data.models['loyal-q4'], b = data.models['which-15'];
  assert.equal(stats.tensor_changes.reduce((s,v)=>s+v.difference_bytes,0)+b.header_bytes-a.header_bytes,b.bytes-a.bytes);
  let count=0;
  for(const ctx of data.contexts)for(const kv of data.caches){
    const {reports}=api.preview(ctx,kv);
    assert.deepEqual(reports[1].runs,reports[2].runs);
    for(const {id,runs} of reports){
      assert.equal(runs.length,54);
      const model=data.models[id];
      const size=Math.floor((model.bytes-model.header_bytes)/1048576);
      for(const run of runs){
        const {modelHost,modelGPU}=api.measure(run,limits);
        assert.ok([0,1].includes(size-modelHost-modelGPU));
        count++;
      }
      assert.equal(runs[53].rows[1].model,Math.floor(stats.shape_check[id].host_model/1048576));
    }
  }
  assert.equal(count,6804);
});

test('the next Q4 setting misses by 23 MiB and the Q8 setting with 53 still needs RAM',()=>{
  const picks=Array.from(example.reports,r=>api.choose(r,limits));
  assert.deepEqual(picks.map(x=>x.top.n),[39,36,36,33,29,53]);
  assert.equal(picks[0].top.card,11086);
  assert.equal(picks[1].top.host,8093);
  assert.equal(picks[1].all[37].overCard,23);
  assert.equal(picks[5].count,0);
  assert.equal(picks[5].top.overRam,10528);
  assert.equal(api.command(picks[0].id,example,picks[0].top),'');
});

test('allow for discarded fractions in both shared and separate budgets',()=>{
  const r=example.reports[0];
  const x=api.measure(r.runs[39],limits);
  const shared={ram:x.card+x.host+1,shared:true};
  assert.equal(api.measure(x.run,shared).overRam,1);
  assert.equal(api.measure(x.run,{...shared,ram:shared.ram+1}).gap,0);
  assert.equal(api.measure(x.run,{...limits,vram:x.card}).overCard,1);
  assert.equal(api.budget('11.125'),11392);
  for(const value of ['3e5','2GiB','1.2.3','',0,'9000','+12'])assert.equal(api.budget(value),null);
});

test('generate commands for a fitting local plan from the catalog only',()=>{
  const json=sample();
  json.reports[0].server='ignore-me';
  json.reports[0].runs[39].download='ignore-me';
  const src=api.read(JSON.stringify(json));
  const row=src.reports[0];
  const plan=api.choose(row,limits);
  const command=api.command(row.id,src,plan.top);
  assert.ok(command.includes(data.models[row.id].revision));
  assert.ok(command.includes(data.models[row.id].credit));
  assert.ok(command.includes('-dev Vulkan0 -ngl 39'));
  assert.ok(!command.includes('ignore-me'));
  assert.equal(api.command(row.id,src,plan.all[40]),'');
});

test('reject conflicting, incomplete and ambiguous reports',()=>{
  for(const change of [
    r=>r.revision='main', r=>r.id='__proto__', r=>r.runs.pop(), r=>r.runs[0].gpu_layers='2',
    r=>r.runs[1].rows.pop(), r=>r.runs[1].rows[0].name='CUDA0', r=>r.kv_type='f16 ',
    r=>r.runs[0].rows[1].self=0, r=>r.runs[2].rows[0].name='Vulkan0 --bad-flag',
    r=>r.runs[0].moe_cache_mib=1, r=>r.runs[3].rows[0].model=-1,
    r=>r.runs[1].rows.push({kind:'buffer_type',name:'unknown',model:1,context:0,compute:0,self:1})
  ]){
    const file=sample();change(file.reports[0]);
    assert.throws(()=>api.read(JSON.stringify(file)));
  }
});
