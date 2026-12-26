const test = require('node:test');
const assert = require('node:assert/strict');
const Report = require('../docs/device/report.js');

const heading = 'common_memory_breakdown_print: | memory breakdown [MiB] | total free self model context compute unaccounted |';
const a = '|   - Host               |                  994 =   463 +     448 +      82                |';
const b = '|   - CPU_REPACK         |                  596 =   596 +       0 +       0                |';
const gpu = '| - Vulkan0 (private device) | 4776 = 3496 + ( 133 = 63 + 45 + 25) + 1146 |';
const host = {kind:'host',name:'Host',model:63,context:45,compute:2,self:110};
const device = {kind:'device',name:'Vulkan0',description:'private',free:3496,total:4776,
  model:63,context:45,compute:25,self:133};
test('use the last table, include CPU_REPACK and keep self independent of rounded columns', () => {
  const x = Report.parse([heading,gpu,a,'unrelated output',heading,a,b].join('\n'));
  const {budgets,extra} = Report.pools(x.runs[0]);
  assert.equal(extra.length,0);
  assert.deepEqual(budgets,[{kind:'host',name:'System RAM',model:1059,context:448,compute:82,self:1590}]);
  assert.equal(Report.csv(x).trim().split('\n').length,3);
  assert.throws(() => Report.parse([heading,a,b,heading,gpu].join('\n')));
});
test('keep discrete devices separate and show a combined budget only when selected', () => {
  const x = Report.parse([heading,gpu,a,b].join('\n'));
  assert.deepEqual(Report.pools(x.runs[0]).budgets.map(b=>b.self),[133,1590]);
  assert.equal(Report.pools(x.runs[0],true).budgets[0].self,1723);
  assert.ok(!JSON.stringify(x).includes('private'));
  assert.ok(!Report.csv(x).includes('private'));
});
test('accept CLI and llama.cpp events, exclude arbitrary labels and unknown pools', () => {
  const extra={...host,kind:'buffer_type',name:'=external()'};
  const data={unit:'MiB',rows:[host,device,extra]};
  const evt=JSON.stringify({type:'fit_memory_breakdown',data});
  const direct=Report.parse('secret=irrelevant\n'+evt+'\nHost 63 45 2');
  const app=Report.parse(JSON.stringify({schema:'which-gguf-device/1',unit:'MiB',
    repo:'private',runs:[{gpu_layers:'all',rows:data.rows}]}));
  assert.deepEqual(direct.runs[0].rows,app.runs[0].rows);
  assert.ok(!JSON.stringify(app).includes('private'));
  assert.ok(!Report.csv(app).includes('=external'));
  assert.equal(Report.pools(app.runs[0]).extra.length,1);
  assert.equal(Report.pools(app.runs[0]).budgets[1].self,110);
});
test('reject incomplete or inconsistent values and refuse raw Host-only summaries', () => {
  for (const raw of ['Host 83 102 38',heading,heading+'\n'+b,[heading,a,a].join('\n'),
    [heading,a.replace('994','1100')].join('\n'),[heading,a,b.slice(0,40)].join('\n'),
    'x'.repeat(Report.maxBytes+1)]) assert.throws(() => Report.parse(raw));
  for (const bad of [{self:0},{model:-1},{compute:'2'},{kind:'log'},{self:null},{context:1.2}]) {
    assert.throws(()=>Report.parse(JSON.stringify({type:'fit_memory_breakdown',data:{
      unit:'MiB',rows:[{...host,...bad}]}})));
  }
});

test('expert cache comparisons distinguish repeated all-layer plans and retain only numeric settings', () => {
  const report = require('../data/inkling-moe.json');
  const x = Report.parse(JSON.stringify(report));
  assert.deepEqual(x.runs.map(r=>r.expertMiB),[0,1024,2048,3072,4096,5120,6144]);
  assert.deepEqual(Report.pools(x.runs[4]).budgets.map(b=>b.self),[6158,14415]);
  assert.equal(Report.pools(x.runs[5]).budgets[0].self - 7*1024,5);
  assert.match(Report.csv(x),/^moe_cache_mib,gpu_layers,kind/);
  assert.match(Report.csv(x),/4096,all,device,Vulkan0,776,5318,63,6158/);
  for (const key of ['cpu_moe','no_repack']) {
    assert.throws(()=>Report.parse(JSON.stringify({...report,[key]:false})));
  }
  for (const value of [-1,0,'=1+1',undefined,1.2,131073]) {
    const runs = report.runs.map((r,i) => i===1 ? {...r,moe_cache_mib:value} : r);
    assert.throws(()=>Report.parse(JSON.stringify({...report,runs})));
  }
});

test('Nanbeige ranges accept 46 layer requests, preserve Q5_1 and keep the input private', () => {
  const request = {schema:'which-gguf-device/1',unit:'MiB',kv_type:'q8_0/q5_1',no_repack:true,
    files:['private.gguf'],runs:Array.from({length:46},(_,i)=>({gpu_layers:String(i),rows:[device,host]}))};
  const report = Report.parse(JSON.stringify(request));
  assert.equal(report.kv,'q8_0/q5_1');
  assert.equal(report.noRepack,true);
  assert.equal(Report.chooseSetting(report,1,1).best.layers,'45');
  assert.equal(Report.csv(report).trim().split('\n').length,93);
  assert.ok(!JSON.stringify(report).includes('private'));
  request.kv_type = 'q5_1';
  assert.equal(Report.parse(JSON.stringify(request)).kv,'q5_1');
  request.runs=Array.from({length:130},(_,i)=>({gpu_layers:String(i),rows:[device,host]}));
  assert.throws(()=>Report.parse(JSON.stringify(request)));
});

test('single requests use a fresh budget and ignore every uploaded command', () => {
  const request = {schema:'which-gguf-device/1',unit:'MiB',
    selection:{state:'fit',index:0,server:['private-command'],download:['private-download']},
    runs:[{gpu_layers:'all',rows:[device,host]}]};
  const read=()=>Report.parse(JSON.stringify(request));
  let report=read();
  assert.ok(!JSON.stringify(report).includes('private'));
  assert.equal(Report.chooseSetting(report,111/1024,133/1024).state,'none');
  assert.equal(Report.chooseSetting(report,111/1024,134/1024).best.layers,'all');
  assert.equal(Report.chooseSetting(report,244/1024,1,true).state,'none');
  assert.equal(Report.chooseSetting(report,245/1024,1,true).fits,1);
  request.runs[0]={gpu_layers:'0',rows:[host]};
  report=read();
  assert.equal(Report.chooseSetting(report,110/1024,NaN).state,'none');
  assert.equal(Report.chooseSetting(report,111/1024,NaN).fits,1);
  assert.equal(Report.chooseSetting(Report.parse([heading,a,b].join('\n')),2,1),null);
});

function split(choices) {
  const buffer = (r,model) => ({...r,model,context:0,compute:0,self:model});
  return {schema:'which-gguf-device/1',unit:'MiB',cpu_moe:false,no_repack:true,
    runs:choices.map(([n_cpu_moe,g,h])=>({
      gpu_layers:'all',n_cpu_moe,rows:[buffer(device,g),buffer(host,h)],
    }))};
}

test('expert layer counts, cache sizes and whole layers stay distinct', () => {
  const ok=split(Array.from({length:41},(_,i)=>[i,12000-i*200,6000+i*200]));
  ok.runs[0].rows[0].name='MTL0';
  const report=Report.parse(JSON.stringify(ok));
  assert.equal(report.runs[0].rows[0].name,'MTL0');
  assert.equal(report.runs[0].cpuExperts,0);
  assert.equal(report.runs[40].cpuExperts,40);
  assert.match(Report.csv(report),/^n_cpu_moe,gpu_layers,kind/);
  assert.match(Report.csv(report),/0,all,device,MTL0,12000,0,0,12000/);
  assert.ok(!JSON.stringify(report).includes('private'));
  for (const bad of [{n_cpu_moe:-1},{n_cpu_moe:'14'},{n_cpu_moe:129},{n_cpu_moe:0},
    {n_cpu_moe:undefined},{n_cpu_moe:2.1},{gpu_layers:'3'},{moe_cache_mib:1},{rows:[host]}]) {
    const runs=ok.runs.map((r,i)=>i===1 ? {...r,...bad}:r);
    assert.throws(()=>Report.parse(JSON.stringify({...ok,runs})));
  }
  for (const bad of [{cpu_moe:true},{no_repack:false},{runs:Array(130).fill(ok.runs[0])}])
    assert.throws(()=>Report.parse(JSON.stringify({...ok,...bad})));
});

test('the smallest tested split must clear both budgets and rounding in every row', () => {
  const x=Report.parse(JSON.stringify(split([[18,6000,13000],[0,9000,10000],[14,7000,12000],[16,6700,12300]])));
  assert.equal(Report.chooseExperts(x,13,7).best.cpuExperts,14);
  assert.equal(Report.chooseExperts(x,13,7).fits,3);
  assert.equal(Report.chooseExperts(x,13,7000/1024).best.cpuExperts,16);
  assert.equal(Report.chooseExperts(x,13,7001/1024).best.cpuExperts,14);
  assert.equal(Report.chooseExperts(x,11,7).state,'none');
  assert.equal(Report.chooseExperts(x,19001/1024,0,true).state,'none');
  assert.equal(Report.chooseExperts(x,19002/1024,0,true).best.cpuExperts,0);
  assert.equal(Report.chooseExperts(x,NaN,7).state,'invalid');
  x.runs[1].rows.push({...host,kind:'buffer_type',name:'Extra 4'});
  assert.equal(Report.chooseExperts(x,16,10).state,'unknown');
});

test('multiple devices each need room and CPU buffers count against the host', () => {
  const data=split([[0,500,700]]);
  data.runs[0].rows.push({...device,name:'CUDA1',model:450,compute:110,context:40,self:600});
  data.runs[0].rows.push({...host,name:'CPU_Mapped',kind:'buffer_type',model:200,compute:0,context:0,self:200});
  const x=Report.parse(JSON.stringify(data));
  assert.equal(Report.chooseExperts(x,902/1024,600/1024).state,'none');
  assert.equal(Report.chooseExperts(x,901/1024,601/1024).state,'none');
  assert.equal(Report.chooseExperts(x,902/1024,601/1024).state,'fit');
  assert.equal(Report.chooseExperts(x,2003/1024,0,true).state,'none');
  assert.equal(Report.chooseExperts(x,2004/1024,0,true).state,'fit');
});

test('all nine cache settings retain key/value order without exposing other input', () => {
  const view = kv_type => Report.parse(JSON.stringify({
    schema:'which-gguf-device/1',unit:'MiB',kv_type,context_tokens:32768,
    runs:[{gpu_layers:'all',rows:[host,device]}],kv_offload:false,
  }));
  const types = ['f16','q8_0','q4_0'];
  for (const k of types) for (const v of types) {
    const pair = k === v ? k : k + '/' + v;
    const parsed = view(pair);
    assert.equal(parsed.kv,pair);
    assert.equal(parsed.noKV,true);
  }
  for (const k of ['q8_0/private','private/f16','q4_0/f16/q8_0','f16\\n',['f16'],null]) {
    assert.equal(view(k).kv,null);
  }
});

test('GPU layer advice compares measured rows without assuming a linear split', () => {
  const x = split([['all',8000,400],[20,6400,2600],[0,30,9600],[10,3000,5800]]);
  x.runs = x.runs.map(({rows,n_cpu_moe})=>({rows,gpu_layers:String(n_cpu_moe)}));
  const report = Report.parse(JSON.stringify(x));
  assert.equal(Report.chooseExperts(report,7,7),null);
  assert.equal(Report.chooseSetting(report,7,7).best.layers,'20');
  assert.equal(Report.chooseSetting(report,7,7).fits,2);
  assert.equal(Report.chooseSetting(report,7,6400/1024).best.layers,'10');
  assert.equal(Report.chooseSetting(report,8,8).best.layers,'all');
  assert.equal(Report.chooseSetting(report,10,1).best.layers,'0');
  assert.equal(Report.chooseSetting(report,8,0,true).state,'none');
  assert.equal(Report.chooseSetting(report,9,0,true).best.layers,'all');
  report.runs[1].rows = report.runs[1].rows.filter(r=>r.kind!=='device');
  assert.equal(Report.chooseSetting(report,7,7).state,'unknown');
  for (const run of report.runs) run.rows = run.rows.filter(r=>r.kind!=='device');
  assert.equal(Report.chooseSetting(report,7,7),null);
});

test('expert cache advice picks the largest requested size within both budgets', () => {
  const x = split([[4096,6158,14415],[6144,8201,14415],[0,2067,14415],[2048,4106,14415]]);
  x.cpu_moe = true;
  x.runs = x.runs.map(({n_cpu_moe,...r})=>({...r,moe_cache_mib:n_cpu_moe}));
  const report = Report.parse(JSON.stringify(x));
  assert.equal(Report.chooseSetting(report,20,7).best.expertMiB,4096);
  assert.equal(Report.chooseSetting(report,20,7).fits,3);
  assert.equal(Report.chooseSetting(report,20,6).best.expertMiB,2048);
  assert.equal(Report.chooseSetting(report,13,9).state,'none');
  assert.equal(Report.chooseSetting(report,20,3).best.expertMiB,0);
});
