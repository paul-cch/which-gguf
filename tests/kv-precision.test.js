'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {createHash} = require('node:crypto');
const S = require('../docs/kv-precision/study.js');
const W = require('../docs/kv-precision/choices.js');
const read = file => fs.readFileSync(path.resolve(__dirname, '..', file));
const hash = file => createHash('sha256').update(read('data/'+file)).digest('hex');
function loadFile(file, variable) {
  const script = read('docs/kv-precision/'+file+'.js').toString('utf8').trim();
  const prefix = 'window.'+variable+' = ';
  assert(script.startsWith(prefix) && script.endsWith(';'));
  return JSON.parse(script.slice(prefix.length, -1));
}
const data = loadFile('data','kvStudy');
const answers = loadFile('winogrande','winoStudy');
const index = S.load(data);
const choices = doc => W.load(doc, data.models.qwen4, data.runtime);
const quiz = choices(answers);
const close = (x,y) => assert(Math.abs(x-y)<1e-10, x+' vs '+y);

test('the viewer uses the complete reports and pinned weight files', () => {
  assert.equal(hash('matched-report.json'), data.reference);
  assert.equal(hash('uniform-report.json'), data.extra.qwen4);
  assert.equal(hash('uniform-glimmer-report.json'), data.extra.glimmer);
  assert.equal(hash('winogrande-cache.json'), answers.report_sha256);
  const manifest = JSON.parse(read('tools/cache_study/large_inputs.json'));
  for (const [model, info] of Object.entries(data.models)) {
    for (const field of ['repo_id','quant','revision','files']) {
      assert.deepEqual(info[field], manifest.models[model][field]);
    }
  }
  assert.equal(data.settings.length,20);
  assert.equal(data.settings.reduce((n,r)=>n+r.predictions,0),81840);
});

test('each setting points to the right baseline, flags and decomposed counts', () => {
  for (const row of data.settings) {
    const {model,context_tokens:ctx} = row;
    const code = S.name(row), state = {model,code,ctx};
    assert.deepEqual(index.decode('#'+S.encode(state)),state);
    const d = index.summary(state);
    assert.equal(d.active,row);
    assert.equal(d.base,index.get(model,ctx,'f16'));
    assert.equal(d.saved,d.base.context_bytes-row.context_bytes);
    assert.equal(d.compactSaved,d.base.compact_context_bytes-row.compact_context_bytes);
    assert.equal(d.all.length,5);
    assert.equal(d.different+row.gained+row.lost,row.changed);
    assert.equal(row.correct,d.base.correct+row.gained-row.lost);
    assert(d.different>=0 && row.correct+d.different+row.lost<=4092);
    close(d.delta,100*(row.ppl/d.base.ppl-1));
    assert.equal(d.flags,'-c '+ctx+' -ctk '+row.key_type+' -ctv '+row.value_type+
      ' -fa on -b 512 -ub 128 -ngl 0 -t 4 -tb 4 --no-repack'+(model==='glimmer'?' --swa-full':''));
  }
});

test('every passage ratio and its window comparison match the original reports', () => {
  assert.equal(data.swaps.length,10);
  assert.equal(data.comparisons.length,20);
  for (const r of [...data.swaps,...data.comparisons]) {
    const code = r.cache===undefined?'q8k':r.cache==='q8_0'?'q8':'q4';
    const state = {model:r.model,ctx:16384,code};
    const i = r.passage||0;
    const item = index.summary(state).chart[i];
    assert.equal(item.passage,i);
    close(item.before,r.short);
    close(item.after,r.long);
    close(item.ratio,r.ratio);
    if (code==='q8k') {
      const reverse = index.summary({...state,code:'q8v'}).chart[i];
      for (const f of ['before','after','ratio']) close(reverse[f]*item[f],1);
    }
  }
});

test('only the 16K Glimmer CLI default saves sliding-window space', () => {
  for (const r of data.settings) {
    const difference = r.context_bytes-r.compact_context_bytes;
    const short = r.model==='glimmer' && r.context_tokens===16384;
    assert.equal(difference, short ? r.kv_bytes*39*(16384-2304)/(52*16384) : 0);
  }
  const d = index.summary({model:'glimmer',ctx:16384,code:'q8k'});
  assert.equal(d.base.context_bytes/S.mib,832);
  assert.equal(d.base.compact_context_bytes/S.mib,295.75);
  assert.equal(d.active.context_bytes/S.mib,342.0625);
  assert.equal(d.active.compact_context_bytes/S.mib,124.2109375);
  assert.equal(d.compactSaved/S.mib,171.5390625);
  assert.equal(index.summary({model:'qwen4',ctx:16384,code:'q4'}).saved/S.mib,282.34375);
});

test('fragments select only known views and never enter flags or outbound links', () => {
  const input = '#model=__proto__&cache=q4%20-v&ctx=4096&answers=constructor&token=secret';
  const state = index.decode(input);
  assert.equal(S.encode(state),'model=qwen4&cache=q4&ctx=16384');
  assert.equal(quiz.decode(input),'q4');
  assert.throws(()=>quiz.compare('__proto__'));
  assert.doesNotMatch(index.summary(state).flags,/secret|proto| -v/);
  assert.equal(quiz.decode('#answers=pair&token=secret'),'pair');
  const link = new URL(W.source+quiz.compare('pair').row.gained[0]);
  assert.equal(link.origin,'https://huggingface.co');
  assert.equal(link.pathname,'/datasets/allenai/winogrande/viewer/winogrande_xl/validation');
  assert.equal([...link.searchParams].length,1);
});

test('WinoGrande gains, losses and the independent serial control remain separate', () => {
  assert.deepEqual(quiz.readings.map(r=>r.correct),[910,898,893]);
  for (const [key,changes,wins,losses] of [['q4',111,47,64],['q8',100,44,56],['pair',95,45,50]]) {
    const d = quiz.compare(key);
    assert.deepEqual([d.row.changed,d.row.gained.length,d.row.lost.length],[changes,wins,losses]);
    assert.equal(d.bothCorrect+d.bothWrong+changes,1267);
    assert.equal(d.net,wins-losses);
    for (const field of ['gained','lost']) {
      assert.deepEqual(d.groups.flatMap((part,i)=>{
        assert(part[field].every(id=>id%6===i));
        return part[field];
      }).sort((a,b)=>a-b),d.row[field]);
    }
  }
  assert.deepEqual([quiz.serial.items,quiz.serial.changed,quiz.serial.correct,quiz.serial.reference_correct],[24,2,18,18]);
});

test('rejects missing data, duplicated settings, mixed allocations and unpaired scores', () => {
  for (const change of [
    d=>d.settings.pop(),
    d=>d.settings.push(d.settings[0]),
    d=>d.settings[0].swa_full=false,
    d=>d.settings.at(-1).compact_context_bytes++,
    d=>d.settings.at(-1).key_bytes++,
    d=>d.settings.at(-1).passages[1].correct++,
    d=>d.settings.at(-1).ratio_to_f16*=1.1,
    d=>d.models.glimmer.repo_id='../wrong/owner',
    d=>d.runtime='old',
  ]) {
    const doc = structuredClone(data);
    change(doc);
    assert.throws(()=>S.load(doc));
  }
});

test('rejects inconsistent answers even with unchanged aggregate accuracy', () => {
  for (const change of [
    d=>d.overall[3].gained[0]++,
    d=>d.groups[1][2].gained[0]=0,
    d=>d.overall[1].lost.pop(),
    d=>d.serial_f16.lost[0]=d.serial_f16.gained[0],
    d=>d.serial_f16.changed=0,
    d=>d.serial_f16.max_abs_margin_change=-1,
    d=>d.revision='old',
    d=>d.groups.pop(),
  ]) {
    const doc = structuredClone(answers);
    change(doc);
    assert.throws(()=>choices(doc));
  }
});
