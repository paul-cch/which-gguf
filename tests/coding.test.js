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
  assert.equal(checked.size,55);
  assert.equal(catalog.keys.size,55);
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
    if (source.repo.startsWith('ISTA-DASLab/')) {
      assert.match(command,/ --ple gguf-[a-f0-9]{8}\/ngram\/Qwen4-35B-A3B-ngram-BF16.gguf /);
      assert.equal(build.files[1].bytes,40960917696);
      tables++;
    } else assert.ok(!command.includes('--ple'));
    for (const kv of Fit.caches) for (const ctx of Fit.contexts) {
      const row = catalog.plan(build,{...s,kv,ctx});
      assert.equal(row.total,build.model_bytes + row.state + row.work);
      assert.equal(row.spare,29 * Fit.GiB - row.total);
      count++;
    }
  }
  assert.equal(tables,8);
  assert.equal(count,1320);
});

function sample() {
  // Synthetic scores only. The site fetches the original score files at run time.
  const terminal = [], combined = [];
  let i = 0;
  for (const {source,build} of catalog.keys.values()) {
    const model = 'fixture-'+i;
    const tb21 = 30 + i % 45, deepswe = 70 - i % 25;
    const tb21_scored = i % 5 === 0 ? 87 : 88;
    const status = i % 3 === 0 ? 'provisional':'official';
    const meta = {model, tb21_scored, deepswe_model:model};
    terminal.push({...meta,engine:'llama.cpp',repo:source.repo,quant:build.quant,
      harness:'Pi',tb21_status:'done',tb21_score:tb21});
    const row = {...meta, status, deepswe_harness:status === 'official' ? 'Pi':'terminus-2',
      tb21,tb21_total:88,deepswe,deepswe_total:113,deepswe_scored:113,index:(deepswe+tb21)/2};
    for (const key of ['index','deepswe','tb21']) {
      row[key+'_ci_low'] = row[key] - 4;
      row[key+'_ci_high'] = row[key] + 4;
    }
    combined.push(row);
    i++;
  }
  return {terminal,combined};
}

test('do not conflate duplicate, renamed or incomplete benchmark rows', () => {
  const {terminal,combined} = sample();
  const match = rows => Coding.match(catalog,terminal,rows);
  assert.equal(match(combined.slice().reverse()).size,55);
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
  const state = Coding.decode('#memory=32&reserve=3&metric=deepswe',catalog);
  const first = Coding.rank(catalog,scores,state);
  assert.ok(first.visible.every(x => x.row.status === 'official' && x.row.tb21_scored === 88));
  assert.equal(first.pick.points,Math.max(...first.fits.map(x => x.row.deepswe)));
  assert.ok(first.visible.every(x => x.total <= 29 * Fit.GiB));
  const all = Coding.rank(catalog,scores,{...state,coverage:'all',showAll:true});
  assert.equal(all.visible.length,55);
  const frontier = Coding.rank(catalog,scores,{...state,frontier:true});
  for (const item of frontier.visible) {
    assert.ok(!first.fits.some(other => other.total < item.total && other.points >= item.points));
  }
  const offline = Coding.rank(catalog,null,{...state,frontier:true});
  assert.equal(offline.options.length,55);
  assert.equal(offline.pick.total,Math.min(...offline.options.map(x => x.total)));
  const tooSmall = Coding.rank(catalog,scores,{...state,memory:4,reserve:2});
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
    ...terminal[i], tb41_score:value, tb41_total:50, tb41_scored:scored,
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
  assert.equal(Coding.rank(catalog,null,{...ple,common:true}).options.length,55);
});
