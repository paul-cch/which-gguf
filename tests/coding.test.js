const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {join} = require('node:path');
const Fit = require('../docs/engine.js');
const Coding = require('../docs/coding-models/ranking.js');
const catalog = Fit.catalog(require('../docs/coding-models/plans.json'));

test('all CPU plans and file references line up with the independent 32K CLI check', () => {
  const csv = fs.readFileSync(join(__dirname,'../data/coding-fit-print.csv'),'utf8').trim();
  const checked = new Map(csv.split('\n').slice(1).map(line => {
    const [repo,quant,...values] = line.split(',');
    return [repo+':'+quant,values.map(Number)];
  }));
  assert.equal(checked.size,74);
  assert.equal(catalog.keys.size,74);
  let count = 0, tables = 0;
  for (const [key,item] of catalog.keys) {
    const {source,build} = item;
    const s = Coding.decode('',catalog);
    const plan = catalog.plan(build,s);
    const columns = [build.model_bytes-build.repacked_bytes,plan.state,plan.work];
    assert.deepEqual(columns.map(n => Math.floor(n / 2**20)),checked.get(key));
    const command = Coding.command(item,s);
    assert.ok(command.includes('--revision '+source.revision));
    assert.ok(command.includes(' -ngl 0'));
    for (const f of build.files) assert.ok(command.includes(f.path));
    if (source.repo === 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF') {
      assert.match(command,/ --ple gguf-[a-f0-9]{8}\/ngram\/Qwen4-35B-A3B-ngram-BF16.gguf /);
      assert.equal(build.files[1].bytes,40960917696);
      tables++;
    } else if (source.repo === 'ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF') {
      const table = 'DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf';
      assert.equal(build.files.length,6);
      assert.equal(build.files[5].bytes,110595290720);
      assert.equal(build.files[5].path,table);
      assert.deepEqual(build.files.slice(0,5).map(f => f.path),[1,2,3,4,5].map(i =>
        'DeepSeek-V4.1-Flash-1214-GSQ-RCO-'+build.quant+'-0000'+i+'-of-00005.gguf'));
      assert.ok(command.includes(' --ple gguf-'+source.revision.slice(0,8)+'/'+table+' '));
      assert.equal(command.split(table).length,3);
      for (const ple of [table+';echo',build.files[0].path,'missing.gguf']) {
        assert.throws(() => Coding.command({source,build:{...build,ple}},s));
      }
      tables++;
    } else assert.ok(!command.includes('--ple'));
    for (const kv of Fit.caches) for (const ctx of Fit.contexts) {
      const row = catalog.plan(build,{...s,kv,ctx});
      assert.equal(row.total,build.model_bytes + row.state + row.work);
      assert.equal(row.spare,29 * Fit.GiB - row.total);
      count++;
    }
  }
  assert.equal(tables,11);
  assert.equal(count,1776);
});

function sample() {
  // Synthetic scores only. The site fetches the original score files at run time.
  const terminal = [], combined = [];
  let i = 0;
  for (const {source,build} of catalog.keys.values()) {
    const model = 'fixture-'+i;
    const tb21 = 30 + i % 45, deepswe = 70 - i % 25;
    const tb21_scored = i % 5 === 0 ? 87 : 88;
    const status = 'official';
    const meta = {model, tb21_scored, deepswe_model:model};
    terminal.push({...meta,engine:'llama.cpp',repo:source.repo,quant:build.quant,
      harness:'Pi',tb21_status:'done',tb21_score:tb21});
    const row = {...meta, status, deepswe_harness:'Pi',
      tb21,tb21_total:88,deepswe,deepswe_total:113,deepswe_scored:113,index:(deepswe+tb21)/2};
    Object.assign(row,{rank:i+1,base_model:'same-test-base'});
    for (const key of ['deepswe','tb21']) {
      const n = row[key+'_scored'];
      row[key+'_graded_tasks'] = n;
      row[key+'_unscored_tasks'] = row[key+'_total'] - n;
      row[key+'_attempts'] = 1;
      row[key+'_attempt_scored'] = [n,0,0];
      row[key+'_attempt_scores'] = [row[key],null,null];
    }
    for (const key of ['index','deepswe','tb21']) {
      row[key+'_ci_low'] = row[key] - 4;
      row[key+'_ci_high'] = row[key] + 4;
    }
    combined.push(row);
    i++;
  }
  return {terminal,combined};
}

test('decimal bits per weight labels and the two NemoChonk variants keep their actual files', () => {
  const {terminal,combined} = sample();
  const repo = 'ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF';
  const gsq = terminal.filter(row => row.repo === repo);
  assert.deepEqual(gsq.map(t => t.quant).sort(),['IQ2_XXS','IQ3_S']);
  for (const t of gsq) t.quant = 'GSQ-RCO ' + t.quant;
  const rows = Coding.match(catalog,terminal,combined);
  const key = 'oracomputing/Qwen4-35B-A3B-Ora-GGUF:2.6bpw';
  assert.ok(rows.has(key));
  const command = Coding.command(catalog.keys.get(key),Coding.decode('',catalog));
  for (const part of [1,2]) assert.ok(command.includes('Ora-2.6bpw-0000'+part+'-of-00002.gguf'));
  gsq[0].quant = 'GSQ-RCO IQ4_NL';
  assert.throws(() => Coding.match(catalog,terminal,combined));
  const data = require('../docs/coding-models/plans.json');
  const source = data.sources.find(s => s.repo === key.split(':')[0]);
  for (const quant of ['2.6.1bpw','2.6bpw --flag','../foo','2.6','2.bpw',null,42]) {
    const variants = [{...source.variants[0],quant}];
    assert.throws(() => Fit.catalog({...data,sources:[{...source,variants}]}));
  }
});

test('do not conflate duplicate, renamed or incomplete benchmark rows', () => {
  const {terminal,combined} = sample();
  const match = rows => Coding.match(catalog,terminal,rows);
  assert.equal(match(combined.slice().reverse()).size,74);
  assert.throws(() => match([...combined,combined[0]]));
  assert.throws(() => match(combined.slice(1)));
  combined[0].tb21 = 50;
  assert.throws(() => match(combined));
  combined[0].tb21 = terminal[0].tb21_score;
  terminal[0].repo = 'wrong/repo';
  assert.throws(() => match(combined));
});

test('memory eligibility, coverage, score gains, fallback and link parsing', () => {
  const {terminal,combined} = sample();
  const scores = Coding.match(catalog,terminal,combined);
  const state = Coding.decode('#memory=32&reserve=3&metric=deepswe&coverage=complete',catalog);
  const first = Coding.rank(catalog,scores,state);
  assert.ok(first.visible.every(x => x.row.status === 'official' && x.row.tb21_scored === 88));
  assert.equal(first.pick.points,Math.max(...first.fits.map(x => x.row.deepswe)));
  assert.ok(first.visible.every(x => x.total <= 29 * Fit.GiB));
  const all = Coding.rank(catalog,scores,{...state,coverage:'all',showAll:true});
  assert.equal(all.visible.length,74);
  const frontier = Coding.rank(catalog,scores,{...state,frontier:true});
  for (const item of frontier.visible) {
    assert.ok(!first.fits.some(other => other.total < item.total && other.points >= item.points));
  }
  const offline = Coding.rank(catalog,null,{...state,frontier:true});
  assert.equal(offline.options.length,74);
  assert.equal(offline.pick.total,Math.min(...offline.options.map(x => x.total)));
  const tooSmall = Coding.rank(catalog,scores,{...state,memory:2,reserve:1.75});
  assert.equal(tooSmall.fits.length,0);
  assert.ok(tooSmall.pick.spare < 0);
  const shared = {...state,focus:first.pick.key,query:'GGUF',frontier:true};
  assert.deepEqual(Coding.decode('#'+Coding.encode(shared),catalog),shared);
  const bad = Coding.decode('#kv=q8_0%3Bbad&metric=constructor&pick=x&memory=NaN',catalog);
  assert.equal(bad.metric,'index');
  assert.equal(bad.kv,'f16');
  assert.equal(bad.focus,'');
  assert.equal(bad.memory,32);
});

test('match the exact run, distinguish missing scores from zero and keep distinct denominators', () => {
  const {terminal,combined} = sample();
  const base = Coding.match(catalog,terminal,combined);
  const tb = (i,value,scored=50,running=false) => ({
    ...terminal[i], tb41_score:value, tb41_total:50, tb41_scored:scored, tb41_graded_tasks:scored,
    tb41_status:value == null ? 'running':'done', tb41_scored_r1:scored,
    tb41_scored_r2:12, tb41_attempts:2, tb41_r2_running:running,
    tb41_ci_low:0, tb41_ci_high:45
  });
  const a = tb(1,0), other = {...tb(1,33),model:'fixture-1, max'};
  const latest = [other,a,tb(2,null),tb(3,30,49),tb(4,23,50,true)];
  const scores = Coding.extend(base,'tb41',latest);
  const state = Coding.decode('#metric=tb41&all=1',catalog);
  const count = coverage => Coding.rank(catalog,scores,{...state,coverage}).options.length;
  assert.equal(count('all'),3);
  assert.equal(count('official'),2);
  assert.equal(count('complete'),1);
  assert.equal(Coding.rank(catalog,scores,state).pick.points,0);
  assert.throws(() => Coding.extend(base,'tb41',[a,a]));
  assert.throws(() => Coding.extend(base,'tb41',[{...a,repo:'other/name'}]));
  assert.throws(() => Coding.extend(base,'tb41',[{...a,tb41_total:49}]));
  assert.throws(() => Coding.extend(base,'tb41',[{...a,tb41_ci_low:1}]));
  assert.throws(() => Coding.extend(base,'tb41',[{...a,tb41_scored_r2:51}]));
  const engineering = (i,n) => ({
    model:terminal[i].model,ple_score:15,ple_scored:n,ple_total:29,ple_ci_low:8,ple_ci_high:22,
    ple_run:'ple-'+terminal[i].repo.replace('/','-')+'-'+terminal[i].quant
  });
  const first = engineering(1,29);
  assert.throws(() => Coding.extend(base,'ple',[{...first,ple_run:'wrong-build'}]));
  assert.throws(() => Coding.extend(base,'ple',[{...first,ple_scored:26}]));
  const both = Coding.extend(scores,'ple',[first,engineering(3,28),engineering(4,29)]);
  const ple = Coding.decode('#metric=ple&all=1',catalog);
  assert.equal(Coding.rank(catalog,both,ple).options.length,2);
  assert.equal(Coding.rank(catalog,both,{...ple,coverage:'all'}).options.length,3);
  for (const metric of Object.keys(Coding.labels)) {
    const common = Coding.decode('#metric='+metric+'&common=1&all=1',catalog);
    const list = Coding.rank(catalog,both,common);
    assert.deepEqual(list.options.map(x => x.row.model),['fixture-1']);
    assert.equal(Coding.decode('#'+Coding.encode(common),catalog).common,true);
  }
  assert.equal(Coding.rank(catalog,null,{...ple,common:true}).options.length,74);
});

test('use the joint estimate for retries and count distinct graded tasks for coverage', () => {
  const {terminal,combined} = sample();
  const r = combined[1];
  Object.assign(r,{tb21_attempts:2,tb21_attempt_scored:[88,87,0],
    tb21_attempt_scores:[r.tb21,r.tb21+2,null],tb21:r.tb21+1,
    deepswe_scored:111,deepswe_graded_tasks:112,deepswe_unscored_tasks:1,
    deepswe_attempts:2,deepswe_attempt_scored:[111,110,0]});
  const read = () => Coding.match(catalog,terminal,combined);
  const x = [...read().values()][1];
  assert.equal(x.tb21,terminal[1].tb21_score+1);
  assert.equal(Coding.eligible(x,'index','complete'),false);
  assert.equal(Coding.eligible(x,'index','official'),true);
  assert.equal(Coding.eligible({...x,deepswe_graded_tasks:113},'index','complete'),true);
  r.tb21_attempts = 3;
  assert.throws(read);
  r.tb21_attempts = 2;
  r.tb21_attempt_scores[0] += 1;
  assert.throws(read);
});

test('paired gaps come from the published adjacent pair, even when a third build is filtered out', () => {
  const {terminal,combined} = sample();
  const scores = Coding.match(catalog,terminal,combined);
  const keys = [...scores.keys()];
  const rows = combined.map((r,i) => ({...r,vs_next_same_base:i === combined.length-1 ? null :
    {model:combined[i+1].model,diff:-.12,ci_low:-2,ci_high:1.5,verdict:'tied',provisional:false}}));
  const read = () => Coding.paired(scores,rows);
  const got = read();
  assert.equal(got.get(keys[0]).pair.second,keys[1]);
  assert.equal(got.get(keys[0]).pair.diff,-.12);
  assert.equal(scores.get(keys[0]).pair,undefined);
  assert.equal(got.get(keys.at(-1)).pair,undefined);
  const s = Coding.decode('#pair='+encodeURIComponent(keys[0]),catalog);
  assert.equal(Coding.decode('#'+Coding.encode(s),catalog).pair,keys[0]);
  assert.equal(Coding.decode('#pair=untrusted',catalog).pair,'');
  const alt = new Map(scores);
  alt.delete(keys[1]);
  assert.equal(Coding.paired(alt,rows).get(keys[0]).pair,undefined);
  rows[0].vs_next_same_base.verdict = 'ahead';
  assert.throws(read);
  Object.assign(rows[0].vs_next_same_base,{diff:.9,ci_low:.1});
  assert.equal(read().get(keys[0]).pair.verdict,'ahead');
  rows[0].vs_next_same_base.model = rows[2].model;
  assert.throws(read);
});

test('only skip absent scores explicitly listed as incomplete for the same run', () => {
  const {terminal,combined} = sample();
  const extra = {...terminal[0],model:'unfinished',repo:'other/name',quant:'test'};
  const partial = {...combined[0],model:extra.model,status:'incomplete'};
  const read = rows => Coding.match(catalog,[...terminal,extra],combined,rows);
  assert.equal(read([partial]).size,catalog.keys.size);
  assert.throws(() => read([]));
  assert.throws(() => read([partial,partial]));
  assert.throws(() => read([partial,combined[0]]));
  assert.throws(() => read([{...partial,status:'official'}]));
  assert.throws(() => read([{...partial,tb21_scored:1}]));
  assert.throws(() => read([{...partial,tb21_attempt_scores:[100,0,0]}]));
  assert.throws(() => Coding.match(catalog,terminal,combined.slice(1),[{...combined[0],status:'incomplete'}]));
});

test('two DeepSeek commands share one file only at the same verified destination', () => {
  const key = 'ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:';
  const a = catalog.keys.get(key+'IQ1_M'), b = catalog.keys.get(key+'IQ1_S');
  assert.deepEqual(Coding.transfer(a,b),{shared:[a.build.files[5]],saved:110595290720,
    addA:121039698661,addB:103840430821,both:335475420202});
  assert.equal(Coding.transfer(b,a).addA,103840430821);
  for (const change of [{path:'other.gguf'},{sha256:'0'.repeat(64)},{bytes:2}]) {
    const edited = structuredClone(b);
    Object.assign(edited.build.files[5],change);
    assert.equal(Coding.transfer(a,edited).saved,0);
  }
  for (const change of [{revision:'a'.repeat(40)},{repo:'different/repo'}]) {
    assert.equal(Coding.transfer(a,{...b,source:{...b.source,...change}}).saved,0);
  }
});

test('only allow the verified local DeepSeek presets and request the five remaining files', () => {
  const sources = ['standalone','UD-IQ1_S','UD-IQ1_M'];
  const prefix = 'ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:';
  const evidence = JSON.parse(fs.readFileSync(join(__dirname,'../data/deepseek-iq4-payload.json')));
  const reference = JSON.parse(fs.readFileSync(join(__dirname,'../tools/deepseek/manifest.json')));
  const sha = evidence.header['ISTA-DASLab'].file_sha256;
  const cases = [...catalog.keys.values()].filter(Coding.canReuse);
  assert.deepEqual(cases.map(item => item.build.quant).sort(),['IQ1_M','IQ1_S','IQ2_XXS']);
  for (const [k,item] of catalog.keys) {
    for (const table of sources) {
      const state = Coding.decode('#table='+table,catalog);
      const cmd = Coding.command(item,state);
      const {build,bytes,local} = Coding.download(item,state);
      if (!k.startsWith(prefix)) {
        assert.equal(cmd,Coding.command(item,Coding.decode('',catalog)));
        assert.equal(local,undefined);
        continue;
      }
      assert.equal(Coding.decode('#'+Coding.encode(state),catalog).table,table);
      assert.equal(build.files.length,5);
      assert.equal(item.build.files[5].sha256,sha);
      assert.equal(bytes,Fit.size(item.build)-evidence.header['ISTA-DASLab'].file_bytes);
      const info = table === 'standalone' ? reference.tables.IQ4_NL : reference.builds[table].parts[4];
      assert.deepEqual(local,{repo:reference.repo,revision:reference.revision,path:info.path,
        bytes:info.bytes,sha256:info.sha256});
      assert.ok(cmd.includes("table='./"+local.path+"'"));
      assert.ok(cmd.includes("'"+local.sha256+"'"));
      assert.ok(cmd.includes('--ple "$table" --offline'));
      assert.ok(cmd.includes('sha256sum --check - &&\nhf download '));
      assert.ok(!cmd.includes(item.build.ple));
      assert.ok(build.files.every(f => cmd.includes(f.path)));
    }
  }
  for (const bad of ['__proto__','standalone;touch','./local','UD-IQ1_S\n']) {
    assert.equal(Coding.decode('#table='+encodeURIComponent(bad),catalog).table,'');
    assert.throws(() => Coding.command(cases[0],{...Coding.decode('',catalog),table:bad}));
  }
  for (const prop of ['sha256','path','bytes']) {
    const changed = structuredClone(cases[0]);
    changed.build.files.at(-1)[prop] = 'bad';
    assert.throws(() => Coding.command(changed,Coding.decode('#table=standalone',catalog)));
  }
  const other = structuredClone(cases[0]);
  other.source.revision='0'.repeat(40);
  assert.throws(() => Coding.command(other,Coding.decode('#table=standalone',catalog)));
});
