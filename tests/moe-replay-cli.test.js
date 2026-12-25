'use strict';
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');
const assert=require('node:assert/strict');
const test=require('node:test');
const {spawnSync}=require('node:child_process');
const {expandSample}=require('../docs/moe/replay/worker');
const {samples}=require('../docs/moe/replay/samples');
const exe=process.env.MOE_REPLAY_CLI||path.resolve(__dirname,'../tools/moe/replay/replay.cjs');
const run=(...opts)=>spawnSync(process.execPath,[exe,...opts],{encoding:'utf8',timeout:15000});

test('the default cache settings depend on the chosen example',()=>{
  const warm=run('--example','granite-half','--format','json');
  assert.equal(warm.status,0,warm.stderr);
  const x=JSON.parse(warm.stdout).rows;
  assert.equal(x[1].plan.share,.5);
  assert.equal(x[1].warm,true);
  assert.equal(x[1].small.hits,4527);
  assert.equal(x[1].large.cpu,138);
  const cold=run('--example','granite-half','--preload','0','--share','0','--mib','384');
  assert.equal(cold.status,0,cold.stderr);
  assert.ok(cold.stdout.includes('384,0,0,31,450,401735680,0,small,'));
  const check=run('--example','granite','--mib','128,384','--format','json');
  assert.equal(check.status,0);
  assert.match(check.stderr,/Partial coverage/);
  const [a,b]=JSON.parse(check.stdout).rows;
  assert.ok(a.total.skipped>0);
  assert.equal(b.total.skipped,0);
  assert.equal(b.small.hits,14634);
  assert.equal(b.small.uploaded,3209232384);
});

test('a private trace produces the same aggregates without the name or routes',()=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'moe-replay-'));
  const f=path.join(dir,'private-1987.mct');
  try {
    fs.writeFileSync(f,expandSample(samples.find(s=>s.id==='inkling-map')),{mode:0o600,flag:'wx'});
    const args=['--file',f,'--mib','4096','--format','json'];
    const bad=run(...args);
    assert.equal(bad.status,1);
    assert.match(bad.stderr,/scale/);
    const ok=run(...args,'--inkling');
    assert.equal(ok.status,0,ok.stderr);
    assert.equal(ok.stdout,run('--example','inkling-map','--format','json','--mib','4096').stdout);
    assert.equal(JSON.parse(ok.stdout).rows[0].total.uploaded,46292616720);
    assert.doesNotMatch(ok.stdout+bad.stderr,/private-1987|offsets|headerBytes|positions|ids|layers/);
    fs.truncateSync(f,16*2**20+1);
    assert.equal(run(...args,'--inkling').status,1);
  } finally {
    fs.rmSync(f,{force:true});
    fs.rmdirSync(dir);
  }
});

test('invalid inputs do not produce a partial export',()=>{
  const base=['--example','granite'];
  for(const args of [[],['--example','no'],['--file','private-1987.mct'],[...base,'--inkling'],
    [...base,'--mib','01'],[...base,'--mib','1,1'],[...base,'--share','NaN'],
    [...base,'--cutoff','33'],[...base,'--preload','false'],[...base,'--file','private-1987.mct']]) {
    const result=run(...args);
    assert.equal(result.status,1);
    assert.equal(result.stdout,'');
    assert.doesNotMatch(result.stderr,/private-1987/);
  }
});
