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
