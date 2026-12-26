'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {join}=require('node:path');
const B=require('../docs/llama-bench/bench.js');
const T=require('../docs/llama-bench/tasks.js');
const C=require('../docs/coding-models/ranking.js');
const example=require('../docs/llama-bench/example.json');

test('recompute rates from individual repetitions, keep prompt and generation separate',()=>{
  const text=JSON.stringify(example);
  const a=B.parse(text);
  assert.deepEqual(B.parse(example.map(x=>JSON.stringify(x)).join('\r\n')).series,a.series);
  assert.equal(a.series.length,2);
  for (const [i,g]of a.series.entries()){
    assert.deepEqual(g.points.map(r=>r.depth),[0,1024,3072]);
    assert.ok(g.points.every(r=>r.repeats===3 && B.title(r)===(i?'tg128':'pp512')));
    for (const r of g.points){
      const samples=example.find(x=>x.n_gen===r.tg && x.n_depth===r.depth).samples_ns;
      const expected=samples.reduce((sum,n)=>sum+1e9*(r.pp+r.tg)/n,0)/3;
      assert.ok(Math.abs(expected-r.rate)<1e-6);
    }
  }
  assert.equal(a.series[1].points[0].rate.toFixed(2),'47.82');
  const corrupt=JSON.parse(text);
  corrupt[0].samples_ns[0]*=2;
  assert.throws(()=>B.parse(JSON.stringify(corrupt)),/disagree/);
  const first=example[0];
  const variants=['type_k','n_threads','n_gpu_layers','model_filename','cpu_info','build_commit'].map(k=>({...first,[k]:'changed'}));
  assert.equal(B.parse(JSON.stringify([first,...variants])).series.length,7);
});

test('parse quoted CSV and the default Markdown table including mixed tests',()=>{
  const csv='model_filename,n_prompt,n_gen,n_depth,avg_ts,stddev_ts\r\n'+
    '"a, ""test""",128,0,0,812.22,5.1\r\n"a, ""test""",0,16,128,95.3,1.3\r\n';
  const parsed=B.parse(csv);
  assert.equal(parsed.series[0].name,'a, "test"');
  assert.equal(parsed.series[1].points[0].depth,128);
  const md='| model | test | t/s |\n| :--- | ---: | ---: |\n'+
    '| Model | pp512 | 812.00 ± 5.2 |\n| Model | tg128 @ d256 | 88.67 ± 0.1 |\n'+
    '| Model | pp64+tg8 @ d1000 | 256.75 ± 1.8 |\n\nbuild: cbe12fcef (13638)\n';
  const rows=B.parse(md).series.map(s=>s.points[0]);
  assert.deepEqual(rows.map(B.kind),['prompt','generation','combined']);
  assert.deepEqual(rows.map(B.title),['pp512','tg128','pp64+tg8']);
  assert.deepEqual(rows.map(r=>r.depth),[0,256,1000]);
  assert.equal(rows[2].rate,256.75);
  const old=B.parse('{"n_gen":16,"n_prompt":0,"avg_ts":3}');
  assert.equal(old.series[0].points[0].depth,null);
});

test('shared text has no private paths, device strings, extra keys or editable HTML',()=>{
  const raw=example.map(v=>({...v,model_filename:'/private/secret.gguf',gpu_info:'private GPU',test_time:'private time'}));
  const result=B.parse(JSON.stringify(raw));
  const rows=result.series[1].points;
  const link=B.share(rows);
  assert.match(link,/^#bench=1&pp=0&tg=128&data=[\d.,_]+$/);
  assert.doesNotMatch(link,/secret|private|GPU|gguf/);
  assert.deepEqual(B.shared(link).series[0].points,rows.map(({pp,tg,depth,rate,sd})=>({pp,tg,depth,rate,sd})));
  for(const hash of [link+'&extra=private',link+'&tg=1',link.replace('tg=128','tg=0'),
    link.replace('tg=128','tg=1%3Csvg%3E'),link+'_',link.replace('0,','-1,')])
    assert.throws(()=>B.shared(hash));
  assert.throws(()=>B.share([rows[0],result.series[0].points[0]]));
  assert.throws(()=>B.share(Array(21).fill(rows[0])));
});

test('malformed, incomplete and oversized input is rejected',()=>{
  for(const patch of [{n_prompt:-1},{avg_ts:0},{n_depth:0.1},{samples_ns:[]},
    {samples_ts:[1]},{stddev_ts:-1},{embeddings:true},{n_prompt:0,n_gen:0}]){
    assert.throws(()=>B.parse(JSON.stringify([{...example[0],...patch}])));
  }
  for(const data of ['[]','null','[{}]','[1','\n','n_prompt,n_gen,avg_ts,avg_ts\n0,128,12,12',
    'n_prompt,n_gen,avg_ts\n0,128','🙂'.repeat(B.byteLimit/4+1)])
    assert.throws(()=>B.parse(data));
  assert.throws(()=>B.parse(JSON.stringify(Array(2001).fill({n_prompt:1,n_gen:0,avg_ts:1}))));
});

test('the time calculator accepts a fixed generation rate and an independent time budget',()=>{
  assert.deepEqual(B.timing(600,2,1.5),{seconds:300,required:600/90,budget:180});
  for (const input of [[Infinity,2,3],[0,2,3],[512,0,1],[512,-2,3],[12,3,NaN],[512,5,-2]])
    assert.throws(()=>B.timing(...input));
  assert.match(C.hashes['speed.json'],/^[0-9a-f]{64}$/);
  assert.match(C.hashes['results.json'],/^[0-9a-f]{64}$/);
  assert.ok(fs.readFileSync(join(__dirname,'../docs/llama-bench/index.html'),'utf8').includes(C.snapshot));
});

test('never substitute the output length of another agent or a later retry',()=>{
  const x={model:'One',key:'x',deepswe_model:'One (Pi)',deepswe_harness:'Pi',index:60,status:'official'};
  for (const [k,n] of [['deepswe',113],['tb21',88]]) Object.assign(x,{
    [k]:60,[k+'_total']:n,[k+'_graded_tasks']:n,[k+'_scored']:n,[k+'_unscored_tasks']:0,
    [k+'_attempt_scored']:[n,0,0],[k+'_attempt_scores']:[60,null,null],[k+'_attempts']:1
  });
  for (const k of ['index','deepswe','tb21']) {x[k+'_ci_low']=50;x[k+'_ci_high']=70;}
  const t={model:'One',harness:'Pi',engine:'llama.cpp',repo:'a/b',org:'a',quant:'q',
    tb21_status:'done',deepswe_model:x.deepswe_model,tb21_scored:88,tb21_score:60,tb21_runs:['r1']};
  const r={...x,tok_s_runs:['r1'],tb21_trials:88,deepswe_trials:113,tok_s:11,tok_s_p10:8,
    tok_s_p90:21,tok_s_responses:200,tb21_timeouts:0,deepswe_timeouts:2};
  const d={...t,model:x.deepswe_model,total:113,pass_rate:60,graded_tasks:113,
    output_tokens_per_task:103,reasoning_tokens_per_task:53,answer_tokens_per_task:50};
  const call=(detail,rate=r)=>T.combine(['a/b:q'],[t],{rows:[x]},[detail],[rate]).get('a/b:q');
  assert.equal(call(d).total,103);
  const {repo,...missing}=d;
  assert.equal(call(missing).total,103);
  assert.equal(call({...d,repo:null}).total,103);
  for (const repo of ['',false,'a/c','c/b']) assert.throws(()=>call({...d,repo}));
  assert.equal(call({...d,model:'One (terminus-2)'}).total,null);
  for(const patch of [{harness:'elsewhere'},{org:'b'},{pass_rate:61},{quant:'x'},{graded_tasks:112},
    {answer_tokens_per_task:1}])assert.throws(()=>call({...d,...patch}));
  assert.throws(()=>call(d,{...r,tok_s_runs:['retry']}));
  assert.throws(()=>call(d,{...r,tok_s_p10:12}));
});
