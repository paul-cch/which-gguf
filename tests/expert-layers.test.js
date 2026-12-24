const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const api = require('../docs/moe/layers/layers.js');
const reader = require('../docs/device/report.js');
const js = fs.readFileSync(path.join(__dirname,'../docs/moe/layers/plans.js'),'utf8');
const data = JSON.parse(js.match(/^const ExpertData = (.+);\n$/)[1]);
const builds = data.builds;
const demo=builds.find(b=>api.id(b)===api.id(api.defaults));
const example=JSON.parse(fs.readFileSync(path.join(__dirname,'../data/qwen4-metal.json')));

test('paired planner checks cover every single-layer step and the public Mac example',()=>{
  let varying=0,mtl=0,vk=0,drafts=0;
  const outcomes={same:0,partial:0,none:0};
  assert.equal(data.commit,'7b923e60af99239b876f33c192b736623ab573cf');
  assert.equal(new Set(builds.map(api.id)).size,55);
  for (const b of builds) {
    const {main,draft}=api.blocks(b);
    if (draft) drafts++;
    assert.equal(main.length,40);
    if (new Set(main.map(x=>x.mib)).size>1) varying++;
    const metal=api.series(b.metal),vulkan=api.series(b.vulkan);
    assert.deepEqual([...metal.keys()],api.counts);
    assert.deepEqual([...vulkan.keys()],api.counts);
    mtl+=b.metal.length;
    vk+=b.vulkan.length;
    for (const n of api.counts) {
      const expected=api.span(main,0,n).mib;
      const a=api.compare(metal,0,n),v=api.compare(vulkan,0,n);
      assert.equal(a.model,expected);
      assert.equal(a.a.hostModel+expected,a.b.hostModel);
      assert.ok(v.model<=expected && v.model>=0);
      assert.equal(v.device+v.host,v.total);
      assert.equal(a.device+a.host,a.total);
      if (n===40) outcomes[v.model===expected?'same':v.model>0?'partial':'none']++;
    }
    for (const ctx of api.windows) for (const at of api.snapshots) {
      const rows=api.apple(b.metal,at,ctx);
      assert.ok(rows[0].total>rows[1].total && rows[1].total>rows[2].total);
    }
    for (const row of b.vulkan) assert.ok(row[1]<=131072);
    assert.equal(api.csv(b).trim().split('\n').length,83);
    assert.ok(api.command(b).endsWith('--n-cpu-moe 0..40 --json'));
  }
  assert.deepEqual([varying,mtl,vk,drafts],[35,3613,3080,51]);
  assert.deepEqual(outcomes,{same:10,partial:12,none:33});
});

test('moving an override is different from reducing the combined allocation',()=>{
  const {main,draft}=api.blocks(demo);
  assert.deepEqual(main[14].weights.map(w=>w.bytes/api.MiB),[136,136,144]);
  assert.equal(draft.mib,528);
  assert.equal(api.span(main,0,40).mib,16640);
  assert.equal(api.span(main,14,16).mib,832);
  assert.equal(api.span(main,14,14).mib,0);
  assert.equal(api.span(main,16,14).direction,-1);
  const a=api.compare(api.series(demo.metal),14,16),v=api.compare(api.series(demo.vulkan),14,16);
  assert.deepEqual([a.a.device,a.b.device,a.a.total,a.b.total],[13494,12662,30653,30653]);
  assert.deepEqual([a.device,a.host,v.device,v.host],[832,-832,0,0]);
  assert.equal(api.compare(api.series(demo.metal),16,14).device,-832);
  assert.equal(api.compare(api.series(demo.metal),0,1).device,383);
  assert.deepEqual(api.apple(demo.metal,14,262144).map(x=>x.total),[36810,33815,32215]);
  assert.deepEqual(api.first(14,1024,n=>api.span(main,14,n).mib),{n:17,mib:1248});
  assert.equal(api.first(39,1024,n=>api.span(main,39,n).mib),null);
  assert.equal(api.first(40,1,()=>1),null);
});

test('use the first cumulative crossing even in mixed-precision blocks',()=>{
  let count=0;
  for (const b of builds) {
    const {main}=api.blocks(b);
    for (const from of api.counts) for (const target of api.gains) {
      const match=api.first(from,target,n=>api.span(main,from,n).mib);
      let left=target,n=from;
      while (n<40 && left>0) left-=main[n++].mib;
      if (left>0) assert.equal(match,null);
      else assert.deepEqual(match,{n,mib:target-left});
      count++;
    }
  }
  assert.equal(count,20295);
});

test('only matching reports are overlaid and no personal fields reach links or CSV',()=>{
  const report={...example,path:'/private/report',description:'private',runs:[...example.runs].reverse()};
  const local=api.local(JSON.stringify(report),demo,reader);
  assert.equal(local.name,'MTL0');
  assert.equal(local.points.size,41);
  assert.equal(api.compare(local.points,14,16).device,832);
  assert.equal(api.csv(demo,local).trim().split('\n').length,124);
  assert.ok(!api.csv(demo,local).includes('private'));
  assert.ok(!api.encode({...api.defaults,...report}).includes('private'));
  for (const bad of [{revision:'other'},{quant:'IQ4_XS'},{repo:'unknown'},{kv_type:'f16'},
    {context_tokens:8192},{source:'local'},{kv_offload:false},{runs:report.runs.slice(0,40)}])
    assert.throws(()=>api.local(JSON.stringify({...report,...bad}),demo,reader));
  const other=structuredClone(report);
  other.runs[1].rows.push({...other.runs[1].rows[0],name:'CUDA1'});
  assert.throws(()=>api.local(JSON.stringify(other),demo,reader));
});

test('share links round-trip known values and reject unlisted files or settings',()=>{
  for (const b of builds) {
    const s={...api.defaults,repo:b.repo,quant:b.quant,from:40,to:0,gain:8192,ctx:131072,at:0};
    assert.deepEqual(api.parse(builds,api.encode(s)),{settings:s,invalid:false});
  }
  for (const hash of ['#from=-1','#to=41','#from=2.2','#at=1','#ctx=32K','#gain=foo','#quant=%3Cimg%3E','#repo=unsloth'])
    assert.deepEqual(api.parse(builds,hash),{settings:api.defaults,invalid:true});
  assert.throws(()=>api.command({...demo,quant:'unsafe; token'}));
});

test('the 120 locations per build reproduce all 41 model allocations on the reference driver',()=>{
  const text=fs.readFileSync(path.join(__dirname,'../docs/moe/layers/locations.js'),'utf8');
  const locations=JSON.parse(text.match(/^const VulkanLocations = (.+);\n$/)[1]);
  assert.equal(Object.keys(locations.masks).length,55);
  let onDevice=0,onHost=0;
  for (const b of builds) {
    const series=api.series(b.vulkan);
    for (const block of api.blocks(b).main) {
      const row=api.location(b,block,locations);
      assert.equal(row.device.length+row.host.length,3);
      onDevice+=row.device.length;
      onHost+=row.host.length;
      const start=series.get(block.index),end=series.get(block.index+1);
      assert.equal(row.mib,start.deviceModel-end.deviceModel);
      assert.equal(row.mib,end.hostModel-start.hostModel);
    }
  }
  assert.equal(onDevice,2270);
  assert.equal(onHost,4330);
  assert.throws(()=>api.location(demo,api.blocks(demo).main[0],{...locations,masks:{}}));
});
