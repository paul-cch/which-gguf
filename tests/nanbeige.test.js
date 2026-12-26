const test = require('node:test');
const assert = require('node:assert/strict');
const api = require('../docs/nanbeige/core.js');
const data = require('../docs/nanbeige/plans.js');
const reader = require('../docs/device/report.js');
const mb = bytes => Math.floor(bytes / api.MiB);
const start = api.fromHash('');

test('every link identifies one measured plan, including all 45 layer counts plus zero', () => {
  let total=0;
  for (const q of api.labels) for (const mode of ['cpu','host','default']) {
    for (const ctx of api.contexts(mode)) for (const kv of api.formats(q)) {
      const s={...start,q,mode,ctx,kv,ngl:0};
      const rows=api.series(data,s);
      assert.equal(rows.length,mode==='cpu'?1:46);
      for (let ngl=0;ngl<rows.length;ngl++) {
        const sample={...s,ngl};
        assert.deepEqual(api.fromHash(api.hash(sample)),sample);
        const row=rows[ngl];
        assert.equal(row.gpu.weights+row.host.weights,data.models[q].file.payload_bytes);
        if (mode!=='default') assert.equal(row.gpu.context,0);
        const {plan,run}=api.commands(sample,true);
        const [k,v=k]=kv.split('/');
        assert.ok(plan.includes(' --kv '+kv+' --gpu-layers '+(mode==='cpu'?'0':'0..45')));
        assert.ok(run.includes('-ngl '+ngl+' -c '+ctx+' -ctk '+k+' -ctv '+v));
        assert.equal(run.includes('--no-kv-offload'),mode==='host');
        assert.equal(run.includes('--device none'),mode==='cpu');
        assert.ok(plan.includes('/blob/'+data.revision+'/'+data.models[q].file.path));
        total++;
      }
    }
  }
  assert.equal(total,4690);
  assert.equal(api.allCsv(data).trim().split('\n').length,4691);
});

test('the first 23 requests move only the output norm and part of the cache on software Vulkan', () => {
  for (const q of api.labels) {
    const rows=api.series(data,{...start,q,kv:'f16'});
    assert.equal(rows[0].gpu.weights,0);
    for (let n=1;n<24;n++) assert.equal(rows[n].gpu.weights,12288);
    assert.equal(rows[23].gpu.context,rows[23].host.context);
    assert.ok(rows[24].gpu.weights>80*api.MiB);
    assert.equal(rows[45].host.context,0);
    const cpu=api.series(data,{...start,q,kv:'f16',mode:'cpu',ctx:131072,ngl:0});
    assert.equal(cpu[0].host.context,22*api.GiB);
  }
  const rows=api.series(data,start);
  assert.equal(mb(rows[45].gpu.total),3478);
  assert.equal(mb(rows[45].host.total),882);
  assert.equal(api.best(rows,{...start,vram:3}),41);
  assert.equal(api.best(rows,start),45);
  assert.equal(api.best(rows,{...start,vram:0}),null);
  assert.equal(api.best(rows,{...start,ram:0}),null);
  assert.equal(api.fits(rows[45],{...start,ram:NaN}),null);
});

test('unknown fragment values and shell metacharacters never enter generated commands', () => {
  const frag='#q=oops&ctx=204&kv=bad&ngl=46&vram=1e10&mode=foo&ram=Infinity';
  assert.deepEqual(api.fromHash(frag),start);
  for (const [k,v] of [['ctx',2049],['ngl',46],['kv','q5_1 --help'],['q','../a'],['mode','gpu;exit']]) {
    assert.throws(()=>api.commands({...start,[k]:v}));
  }
  assert.throws(()=>api.link({...start,q:'constructor'}));
});

function report() {
  const file=data.models[start.q].file;
  const row=(kind, name, size) => ({kind,name,self:size,model:size,context:0,compute:0,description:'PRIVATE'});
  return {schema:'which-gguf-device/1',unit:'MiB',source:'hub',repo:data.repo,revision:data.revision,
    files:[{...file,private:'PRIVATE'}],quant:start.q,context_tokens:start.ctx,kv_type:start.kv,
    cpu_moe:false,kv_offload:true,no_repack:true,runs:Array.from({length:46},(_,i)=>({
      gpu_layers:String(i),rows:[row('device','CUDA0',i*40),row('host','Host',3000-i*40)]
    }))};
}
const read=doc=>api.readLocal(JSON.stringify(doc),data,reader);

test('one pinned local plan gets a rounding allowance and carries no filenames or hardware descriptions', () => {
  const local=read(report());
  assert.equal(local.label,'CUDA0');
  assert.equal(local.rows.length,46);
  assert.equal(api.best(local.rows,{...start,vram:1800/1024}),44);
  assert.equal(api.best(local.rows,{...start,vram:1801/1024}),45);
  assert.ok(!JSON.stringify(local).includes('PRIVATE'));
  const cpu=report();
  cpu.runs=cpu.runs.slice(0,1);
  cpu.runs[0].rows.shift();
  const result=read(cpu);
  assert.equal(result.config.mode,'cpu');
  assert.equal(result.rows[0].gpu.upper,0);
});

test('a different file, extra device or missing layer cannot stand in for the requested report', () => {
  for (const change of [
    d=>d.revision='main', d=>d.files[0].hub_sha256='0'.repeat(64), d=>d.files.push({}),
    d=>d.runs.pop(),d=>d.runs.reverse(),d=>d.runs[5].rows.pop(),
    d=>d.runs[6].rows.push({...d.runs[6].rows[0],name:'CUDA1'}),
    d=>d.runs[7].rows[0].name='CUDA1',d=>d.runs[3].gpu_layers='4',
    d=>d.kv_type='q8_0/q5_1',d=>d.context_tokens=8193,d=>d.no_repack=false,
    d=>d.quant='BF16',d=>d.source='local',d=>d.cpu_moe=true,
  ]) {
    const damaged=report();
    change(damaged);
    assert.throws(()=>read(damaged));
  }
});
