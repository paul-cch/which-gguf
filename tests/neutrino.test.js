'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const plans=require('../docs/neutrino-2/plan.js');
const samples=require('../docs/neutrino-2/samples.js');
const read=name=>fs.readFileSync(path.join(__dirname,'..','data','neutrino-2',name),'utf8');
const copy=name=>JSON.parse(read(name+'.json'));

test('all examples preserve their source tables, including the 24/25 plateau on Metal',()=>{
  let found=0;
  for (const [k,p] of Object.entries(samples.plans)) {
    assert.deepEqual(p,copy(k));
    found+=p.runs.length;
    const d=plans.example(k);
    for(const [i,r] of d.runs.entries()) {
      assert.equal(plans.sum(r),p.runs[i].rows.reduce((n,x)=>n+x.self,0));
      assert.equal(plans.deviceMiB(r),p.runs[i].rows[0].model);
    }
  }
  assert.equal(found,51);
  const mac=plans.example('mac').runs;
  assert.deepEqual(mac.slice(1,4).map(x=>[x.layers,plans.deviceMiB(x)]),[['24',467],['25',467],['26',1164]]);
  assert.equal(plans.sum(mac.at(-1)),18538);
  const experts=plans.example('macExperts').runs;
  assert.equal(plans.deviceMiB(experts[0])-plans.deviceMiB(experts.at(-1)),16038);
});

test('all 63 CPU plans preserve the full-file CLI figures and exact component floors',()=>{
  const header='tokens,key,value,model_MiB,context_MiB,compute_MiB,self_MiB';
  const lines=read('cpu-fit.csv').trimEnd().split('\n');
  const bytes=read('cpu-one-output.csv').trimEnd().split('\n').slice(1);
  assert.equal(lines.shift(),header);
  assert.equal(lines.length,63);
  const actual=[];
  for(const k of plans.kinds) for(const v of plans.kinds) {
    const d=plans.example('cpu',k,v);
    assert.deepEqual(d.runs.map(r=>r.tokens),[2048,4096,8192,16384,32768,65536,131072]);
    actual.push(...plans.exportRows(d).trimEnd().split('\n').slice(1));
    for (const r of d.runs) {
      assert.ok(plans.flags(d,r).includes('-ngl 0 -c '+r.tokens+' -ctk '+k+' -ctv '+v));
      assert.equal(plans.deviceMiB(r),0);
    }
  }
  assert.deepEqual(actual.sort(),[...lines].sort());
  for(const line of bytes) {
    const [k,v,t,m,c,compute,total]=line.split(',');
    const row=lines.find(x=>x.startsWith([t,k,v].join(',')+',')).split(',');
    assert.equal(+row[3],Math.floor(m/2**20));
    assert.equal(+row[4],Math.floor(c/2**20));
    assert.equal(+m + +c + +compute,+total);
  }
  assert.throws(()=>plans.example('cpu','q5_0'));
});

test('a budget accounts for each truncated row in the right pool',()=>{
  const x=plans.example('mac').runs[1];
  assert.equal(plans.estimate(x,true,18852/1024).state,'over');
  const {pools,state}=plans.estimate(x,true,18855/1024);
  assert.equal(state,'within');
  assert.equal(pools[0].remaining,0);
  assert.equal(plans.estimate(x,true,NaN).state,'invalid');
  const z=plans.example('vkCache').runs[2];
  const split=plans.estimate(z,false,20,4);
  assert.equal(split.state,'over');
  assert.deepEqual(split.pools.map(p=>[p.self,p.remaining]),[[5398,-1303],[17169,3310]]);
  assert.equal(plans.estimate(z,true,24).state,'within');
  assert.equal(plans.estimate(z,false,20,6).state,'within');
  assert.equal(plans.estimate(z,false,20,0).state,'invalid');
  const extra=copy('mac');extra.runs[1].rows[2].name='mystery';
  const r=plans.fromFile(JSON.stringify(extra)).runs[1];
  assert.equal(plans.estimate(r,true,22).state,'unknown');
});

test('local reports cannot substitute another GGUF or misstate the planning mode',()=>{
  for (const [key,value] of [['header_sha256','a'.repeat(64)],['template_sha256','b'.repeat(64)],
    ['model','other'],['source','local'],['unit','MB'],['kv_type','q8'],['context_tokens',131328],
    ['context_tokens',513],['cpu_moe',true],['kv_offload',null],['no_repack',true]]) {
    assert.throws(()=>plans.fromFile(JSON.stringify({...copy('mac'),[key]:value})),key);
  }
  const a=copy('macExperts');a.runs[0].n_cpu_moe=25;
  const b=copy('vkCache');b.runs[1].moe_cache_mib=16039;
  const c=copy('mac');c.runs[0].rows.pop();
  const d=copy('mac');d.runs.push(d.runs[0]);
  const e=copy('mac');e.runs[1].rows[0].kind='host';
  const f=copy('mac');f.runs[0].gpu_layers='24; false';
  for(const x of [a,b,c,d,e,f,{},null,[]]) assert.throws(()=>plans.fromFile(JSON.stringify(x)));
  assert.throws(()=>plans.fromFile('invalid'));
});

test('commands use only the selected flags and sanitized device names',()=>{
  const mac=plans.example('macExperts'), vk=plans.example('vkCache');
  const cpu=plans.example('cpu');
  const cmd=plans.command(mac,mac.runs[3]);
  assert.match(cmd,/-dev MTL0 -ngl all .*--no-repack -ncmoe 8 /);
  assert.ok(cmd.includes(`--reasoning off --chat-template-kwargs '{"add_generation_prompt":false}'`));
  assert.match(plans.command(vk,vk.runs[2]),/--cpu-moe --no-repack --moe-cache-mib 4096/);
  assert.match(plans.command(cpu,cpu.runs[0]),/-dev none -ngl 0 -c 2048/);
  const bad=copy('mac');
  for(const row of bad.runs) row.rows[0].name='$(private)'+String.fromCharCode(10)+'=formula()';
  bad.local_path='/private/test';
  const data=plans.fromFile(JSON.stringify(bad));
  assert.equal(plans.command(data,data.runs[0]),'');
  assert.doesNotMatch(plans.exportRows(data),/private|formula/);
  const multi=copy('mac');
  for(const row of multi.runs) row.rows.push({name:'CUDA1',kind:'device',model:1,context:0,compute:0,self:1});
  const m=plans.fromFile(JSON.stringify(multi));
  assert.equal(plans.command(m,m.runs[0]),'');
  assert.equal(plans.estimate(m.runs[0],false,24,1).pools.length,3);
});
