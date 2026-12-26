'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const fit = require('../docs/moe/auto/reader.js');
const {examples, builds, hardware} = require('../docs/moe/auto/samples.js');
const read = name => fs.readFileSync(path.join(__dirname, '../data/moe-auto', name), 'utf8');
const mib = 2 ** 20;
const selected = 'common_moe_cache_fit: same as: --moe-cache-mib 36 --moe-cache-cpu-share 0.00 -lm auto -t 2 -tb 2 -ub 2048';

test('Inkling keeps host experts even when the initial device allocation fits', () => {
  const x = fit.parse(examples.inkling), initial = fit.parse(examples.unplaced);
  assert.deepEqual(x.runs.map(r => [r.ctx, r.after.cache]), [[8192,1199],[32768,932],[65536,379]]);
  const r = x.runs[0];
  assert.deepEqual([r.before.ubatch, r.after.ubatch], [512,1024]);
  assert.equal(r.after.device.total-r.before.device.total,1407);
  assert.equal(r.after.host.model,14216);
  assert.equal(initial.runs[0].status,'fits');
  assert.equal(initial.runs[0].after.host.model,14216);
  assert.equal(initial.runs[0].after.cacheBytes,0);
  assert.match(fit.csv(x), /^8192,picked,after,1199,1024,2628,15801,776,1502,350,14216$/m);
  assert.match(fit.flags(x,r), /-ctk q8_0 -ctv q8_0 .* --cpu-moe --moe-cache-fit$/);
  assert.doesNotMatch(fit.flags(x,r), /--moe-cache-mib|-ub /);
  const fixed = fit.parse(examples.nemo);
  assert.equal(fixed.runs[0].status,'no_room');
  assert.match(fit.flags(fixed, fixed.runs[0]),/-ub 512 --moe-cache-fit$/);
});

test('server JSONL uses the table after the decision, never intermediate trials', () => {
  const lines=examples.fixture.trim().split('\n');
  const log = fit.parse(examples.fixture);
  const [r] = log.runs;
  assert.equal(r.cache,36);
  assert.deepEqual(r.budget,{free:3200,model:1,context:6,compute:68,margin:256,extra:72,cap:36});
  assert.equal(r.memory.device.total,108);
  assert.equal(r.memory.host.total,78);
  assert.equal(r.software,true);
  assert.equal(fit.parse(lines.slice(0,-1).join('\n')).runs[0].memory,null);
  const broken=fit.parse(examples.fixture+'{"type":"fit_memory_breakdown","data":{"unit":"MiB","rows":[]}}');
  assert.equal(broken.runs[0].memory,null);
  assert.equal(broken.runs[0].incomplete,true);
  const checks=JSON.parse(read('server-checks.json'));
  assert.equal(checks.cases.length,8);
  assert.equal(checks.cases.reduce((v,c)=>v+c.trial_rows_mib.length,0),20);
  assert.ok(checks.cases.every(c => c.health===200 && !c.exit && c.trials_match &&
    c.standalone_matches_before_with_and_without_flag));
  assert.equal(checks.cases[0].server_final_mib[0][3],r.memory.device.total);
  assert.equal(checks.cases[0].trial_rows_mib.at(-1)[0][3],111);
});

test('plain text can include timestamps, a user cache, draft and extra CPU rows', () => {
  const header='common_memory_breakdown_print: | memory breakdown [MiB] | total free self model context compute unaccounted |';
  const lines=[
    '0.00.092.066 I common_moe_cache_fit: --moe-cache-mib  : 36, kept as given',
    '\x1b[32m0.00.092.069 I '+selected.replace('--moe-cache-mib','-cmoe --moe-cache-mib')
      .replace('0.00 -lm auto','0.25 -lm dio')+' -b 4096 --spec-draft-n-ubatch 512\x1b[0m',
    header,
    '| - CUDA0 (private card) | 4776 = 3496 + ( 133 = 63 + 45 + 25) + 1146 |',
    '| - Host | 994 = 463 + 448 + 82 |',
    '| - CPU_REPACK | 596 = 596 + 0 + 0 |',
  ];
  const [r]=fit.parse(lines.join('\r\n')).runs;
  assert.deepEqual([r.kept,r.moved,r.share,r.mode,r.batch,r.draft],[true,true,.25,'dio',4096,512]);
  assert.deepEqual([r.memory.device.total,r.memory.host.total,r.memory.extra],[133,1590,1]);
  const [partial]=fit.parse(lines.slice(0,4).join('\n')).runs;
  assert.equal(partial.incomplete,true);
  assert.equal(partial.memory,null);
});

test('a skipped cache is distinct from an incomplete invocation or concatenated runs', () => {
  const skip={
    fits:'the model fits in the device memory (59 of 2935 MiB free)',
    no_room:'the devices have no room for a MoE cache',
    no_offload:'the model does not fit in the device memory without its experts either',
    no_layer:'no layer keeps all of its experts in the CPU',
    failed:'failed to measure the memory use',
    no_device:'no device to offload to',
    no_experts:'the model has no experts',
    tensor:'the MoE cache does not support tensor parallelism',
  };
  for (const [status,s] of Object.entries(skip)) {
    const [r]=fit.parse('0.00.122.709 W common_moe_cache_fit: '+s+', nothing is changed').runs;
    assert.equal(r.status,status);
    assert.equal(r.cache,null);
  }
  assert.throws(()=>fit.parse('llama_fit_params: loading a model'),/skips automatic/);
  assert.throws(()=>fit.parse('common_moe_cache_fit: --moe-cache-mib : 17'),/final/);
  assert.throws(()=>fit.parse('common_moe_cache_fit: --moe-cache-mib : 17\n'+selected),/disagree/);
  assert.throws(()=>fit.parse(selected+'\n'+selected),/one server start/);
  assert.throws(()=>fit.parse(examples.fixture+examples.fixture),/one server start/);
  assert.throws(()=>fit.parse(selected+' -ngl 4'),/incomplete/);
  assert.throws(()=>fit.parse(selected.replace('0.00','1.25')));
  assert.throws(()=>fit.parse('🪶'.repeat(fit.maxBytes/4+1)),/5 MiB/);
});

test('ignore private content, arbitrary strings and spreadsheet formulas', () => {
  const secret='=HYPERLINK("file:///private/abc")';
  const data=JSON.parse(examples.qwen);
  data.extra=secret;
  data.probes[0].after.rows[0].description=secret;
  data.kv_type='q4_0/q8_0';
  const mixed=fit.parse(JSON.stringify(data));
  assert.match(fit.flags(mixed,mixed.runs[0]),/-ctk q4_0 -ctv q8_0 /);
  const log=fit.parse(secret+'\n'+examples.fixture.replaceAll('Vulkan0','private')+'\n'+
    JSON.stringify({type:'request',msg:selected}));
  for (const result of [mixed,log]) {
    assert.doesNotMatch(JSON.stringify(result)+fit.csv(result),/HYPERLINK|private|file:|description/);
    assert.ok(fit.csv(result).trim().split('\n').every(row=>row.split(',').length===11));
  }
  assert.throws(()=>fit.parse(JSON.stringify({msg:selected,type:'request'})));
  assert.throws(()=>fit.parse('prompt: '+selected));
  assert.throws(()=>fit.parse(selected+' && echo private'));
});

test('reject inconsistent or unsafe preview fields before producing launch flags', () => {
  for (const change of [
    d=>d.device='CUDA0', d=>d.device='Vulkan0 && id', d=>d.build='../../file:Q4', d=>d.kv_type='f16 --arg',
    d=>d.revision='private', d=>d.threads=-1, d=>d.fixed_ubatch=256, d=>d.cpu_moe=false,
    d=>d.probes.push(d.probes[0]), d=>d.probes[0].after.rows.pop(),
    d=>d.probes[0].after.rows[0].free_mib=2**31, d=>d.probes[0].before.cache_bytes=123,
    d=>d.probes[0].context_tokens=1025, d=>d.probes[0].after.rows[0].compute=1.5,
    d=>d.probes[0].after.batch=128, d=>d.probes[0].status='fits',
  ]) {
    const record=JSON.parse(examples.inkling);
    change(record);
    assert.throws(()=>fit.parse(JSON.stringify(record)));
  }
});

test('published builds, examples and reports agree with the source files', () => {
  for (const [name,text] of Object.entries(examples)) {
    assert.equal(text,read(name+(name==='fixture'?'.jsonl':'.json')));
    fit.parse(text);
  }
  assert.deepEqual(hardware,JSON.parse(read('field-reports.json')));
  assert.equal(new Set(hardware.map(h=>h.source)).size,8);
  const [header,...lines]=read('plans.csv').trim().split('\n');
  const names=header.split(',');
  const indexed=new Map(builds.map(([repo,quant,...rest])=>[repo+':'+quant,rest]));
  assert.equal(lines.length,614);
  assert.equal(indexed.size,614);
  assert.equal(new Set(builds.map(x=>x[0])).size,46);
  assert.equal(new Set(builds.map(x=>x[3])).size,17);
  let picked=0, changed=0, visible=0, largest=0;
  for (const line of lines) {
    const fields=line.split(',');
    assert.equal(fields.length,names.length);
    const r=Object.fromEntries(names.map((n,i)=>[n,fields[i]]));
    const [,arch,bytes,exact,rounded]=indexed.get(r.build);
    assert.deepEqual([arch,bytes,exact,rounded],[r.architecture,Number(r.request_bytes)||null,
      Number(r.after_device_context_bytes), Number(r.rounded_device_context_bytes)||null]);
    indexed.delete(r.build);
    for (const pool of ['device','host']) for (const part of ['model','context','compute']) {
      const field=pool+'_'+part;
      assert.equal(Math.floor(r['before_'+field+'_bytes']/mib), Number(r['flag_'+field+'_mib']));
      if (bytes===null) continue;
      assert.equal(Math.floor(r['rounded_'+field+'_bytes']/mib),Number(r['manual_'+field+'_mib']));
      if (field!=='device_context') assert.equal(r['after_'+field+'_bytes'],r['rounded_'+field+'_bytes']);
    }
    if (bytes===null) {
      assert.equal(r.status,'no_room');
      assert.equal(r.changed_bytes+r.changed_printed_mib+r.context_delta_bytes,'');
      continue;
    }
    picked++;
    assert.equal(r.status,'picked');
    assert.equal(Math.floor(bytes/mib),Number(r.printed_mib));
    assert.equal(exact-rounded,Number(r.context_delta_bytes));
    assert.ok(exact>=rounded);
    assert.equal(exact!==rounded,r.changed_bytes==='1');
    assert.equal(Math.floor(exact/mib)!==Math.floor(rounded/mib),r.changed_printed_mib==='1');
    if (exact!==rounded) changed++;
    if (r.changed_printed_mib==='1') visible++;
    largest=Math.max(largest,exact-rounded);
  }
  assert.equal(indexed.size,0);
  assert.deepEqual([picked,changed,visible,largest],[482,73,70,11698176]);
});
