'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const {join} = require('node:path');
const crypto = require('node:crypto');
const Fit = require('../docs/engine.js');
const Split = require('../docs/coding-models/split/split.js');
const catalog = Fit.catalog(require('../docs/coding-models/plans.json'));
const gzip = require('node:zlib');
const unpack = dir => gzip.gunzipSync(fs.readFileSync(join(dir,'placements.json.gz')));
const data = JSON.parse(unpack(join(__dirname,'../docs/coding-models/split')));
const models = Split.validate(catalog,data);
const state = Split.settings('',catalog);
const mi = 2 ** 20;

test('all 70 file sets have the expected placement grid and checked data digests', () => {
  const page = join(__dirname,'../docs/coding-models/split');
  const app = fs.readFileSync(join(page,'app.js'),'utf8');
  for (const raw of [fs.readFileSync(join(page,'../plans.json')),unpack(page)]) {
    const hash = crypto.createHash('sha256').update(raw).digest('hex');
    assert.ok(app.includes("'"+hash+"'"));
  }
  assert.equal(models.size,70);
  let rows = 0, tables = 0;
  for (const model of models.values()) {
    const hasTable = !!(model.build.ple || model.build.files.at(-1).local_name);
    tables += Number(hasTable);
    assert.ok(model.places.includes('all'));
    assert.equal(model.places.includes('experts'),model.experts > 1);
    for (const kv of Split.caches) for (const ctx of Split.contexts) {
      const points = model.points(kv,ctx);
      const limits = Split.budgets(state);
      const {choices,pick,fits} = Split.best(points,limits);
      assert.equal(choices.length,model.places.length);
      assert.ok(choices.every(p => p.fits === (p.hostPlan.spare >= 0 && p.gpuPlan.spare >= 0)));
      const within = choices.filter(p => p.fits);
      assert.equal(within.length,fits);
      if (fits) {
        assert.ok(pick.fits);
        assert.equal(pick.gpu[0],Math.max(...within.map(p => p.gpu[0])));
      } else {
        assert.equal(pick.over,Math.min(...choices.map(p => p.over)));
      }
      const cmd = Split.command(model,{...state,ctx,kv},pick.place);
      assert.ok(cmd.includes(' --no-repack ') && cmd.includes(' -dev CUDA0 -ngl '));
      assert.ok(cmd.includes(' -c '+ctx+' ') && cmd.includes(' -ctk '+kv+' -ctv '+kv+' '));
      assert.equal(cmd.includes(' --ple '),hasTable);
      assert.equal(cmd.includes(' --cpu-moe'),pick.place === 'experts');
      rows += choices.length;
    }
  }
  assert.equal(rows,57942);
  assert.equal(tables,11);
});

test('each of the 280 stock CLI checks matches both pools to the reported MiB', () => {
  const csv = fs.readFileSync(join(__dirname,'../data/coding-offload-checks.csv'),'utf8');
  const counts = new Map(), checks = new Set();
  for (const line of csv.trim().split('\n').slice(1)) {
    const [repo,quant,rev,ngl,experts,kv,ctx,...expected] = line.split(',');
    const key = repo+':'+quant;
    const model = models.get(key);
    assert.equal(model.source.revision,rev);
    const place = experts === 'True' ? 'experts' : ngl;
    const point = model.points(kv,Number(ctx)).find(p => p.place === place);
    const components = [point.gpu,point.host].flatMap(a => [...a,a[0]+a[1]+a[2]]);
    assert.deepEqual(components.map(n => Math.floor(n/mi)),expected.map(Number));
    counts.set(key,(counts.get(key)||0)+1);
    checks.add([key,place,kv,ctx].join('/'));
  }
  assert.equal(checks.size,280);
  assert.equal(counts.size,70);
  assert.ok([...counts.values()].every(count => count === 4));
});

test('the first byte over either limit is a miss, even if the other pool has space', () => {
  const limits = {gpu:100,host:60};
  const point = (a,b) => ({gpu:[a,1,1],host:[b,1,1]});
  const result = Split.best([point(99,1),point(98,58),point(95,59)],limits);
  assert.equal(result.fits,1);
  assert.equal(result.pick.gpu[0],98);
  assert.equal(result.choices[0].over,1);
  assert.equal(result.choices[2].over,1);
  const none = Split.best([point(101,58),point(98,60),point(100,59)],limits);
  assert.equal(none.fits,0);
  assert.equal(none.pick.hostPlan.short,2);
  assert.equal(none.pick.gpuPlan.short,0);
  for (const memory of [NaN,Infinity,-2,0,3,7.99,2049])
    assert.throws(() => Split.budgets({...state,memory}));
  assert.throws(() => Split.budgets({...state,vfree:state.vram}));
});

test('private reports use conservative MiB rounding and reject inconsistent identity or shape', () => {
  const model = [...models.values()].find(m => m.experts > 1);
  const side = (name,kind) => ({name,kind,model:80,context:20,compute:4,self:105});
  const line = {gpu:side('CUDA1','device'),host:side('Host','host'),placement:'experts'};
  const report = {schema:'coding-fit/1',snapshot:data.snapshot,templates:data.templates,
    model:model.key,revision:model.source.revision,device:'CUDA1',context:8192,kv:'q4_0',unit:'MiB',
    results:[line]};
  const parsed = Split.parseLocal(report,models);
  const local = {...state,ctx:8192,kv:'q4_0',target:'CUDA1',query:'does-not-match'};
  const rank = Split.rank(models,null,local,parsed);
  assert.equal(rank.item.key,model.key);
  assert.equal(rank.choice.hostPlan.amount,106*mi-1);
  assert.equal(rank.choice.gpuPlan.amount,106*mi-1);
  assert.equal(rank.visible.length,1);
  assert.throws(() => Split.rank(models,null,state,parsed));
  for (const patch of [{revision:'a'.repeat(40)},{templates:'0'.repeat(64)},{device:'Vulkan0'},
    {unit:'MB'},{context:100000},{model:'unlisted'},{results:[]},{results:[line,line]},
    {results:[{...line,placement:'all --bad'}]},{results:[{...line,gpu:{...line.gpu,self:107}}]}])
    assert.throws(() => Split.parseLocal({...report,...patch},models));
});

test('v1.0 reports still load for exactly the 67 unchanged template sets', () => {
  const snapshot = '3ce8399426540a00c5fd41dffc4987623eae7579';
  const templates = '4296a4927bafde52ed94d815a6651d9b3cf0fc8264fafe79c11d38efa2525527';
  const side = (name,kind) => ({name,kind,model:25,context:2,compute:5,self:32});
  const result = {gpu:side('CUDA0','device'),host:side('Host','host'),placement:'1'};
  let reused = 0;
  for (const [key,item] of models) {
    const report = {schema:'coding-fit/1',snapshot,templates,model:key,revision:item.source.revision,
      device:'CUDA0',context:8192,kv:'f16',unit:'MiB',results:[result]};
    assert.throws(() => Split.parseLocal({...report,templates:data.templates},models));
    assert.throws(() => Split.parseLocal({...report,snapshot:data.snapshot},models));
    if (/^ISTA-DASLab\/Muse-Glimmer.*:(IQ2_XS|IQ2_S|IQ3_XXS)$/.test(key))
      assert.throws(() => Split.parseLocal(report,models));
    else {
      assert.equal(Split.parseLocal(report,models).points.length,1);
      reused++;
    }
  }
  assert.equal(reused,67);
});

test('links preserve choices and commands accept only known flags', () => {
  const pick = [...models.values()].find(m => m.build.ple);
  const requested = {...state,focus:pick.key,showAll:true,vram:16.5,vfree:1.75,place:'experts',
    target:'Vulkan0',table:'UD-IQ1_S',ctx:4096,kv:'q8_0'};
  const reloaded = Split.settings(Split.link(requested),catalog);
  assert.deepEqual(reloaded,requested);
  const result = Split.rank(models,null,reloaded);
  assert.equal(result.choice.place,'experts');
  const command = Split.command(pick,reloaded,'experts');
  assert.match(command,/sha256sum --check/);
  assert.match(command,/ --ple "\$table" /);
  assert.ok(command.endsWith('-dev Vulkan0 -ngl all --cpu-moe'));
  for (const target of ['CUDA0;date','/tmp/card','two cards',null,'','CUDA0\n'])
    assert.throws(() => Split.check(pick,{...state,target}));
  assert.throws(() => Split.command(pick,state,'1 && false'));
  assert.throws(() => Split.validate(catalog,{...data,count:data.count-1}));
  assert.throws(() => Split.validate(catalog,{...data,profiles:[]}));
  assert.equal(Split.settings('#coverage=all&target=CUDA0%3Bbad',catalog).coverage,'official');
});


test('VRAM shortlist counts both sides of the all request, even with no scores', () => {
  for (const [vram,memory,matching,kept] of [[8,16,25,5],[12,32,40,13],[16,32,40,20],[24,64,62,30],[48,128,64,47]]) {
    const s = {...state,vram,memory};
    const mixed = Split.rank(models,null,s);
    assert.equal(mixed.fitting.length,matching);
    assert.equal(mixed.room,kept);
    const reloaded = Split.settings(Split.link({...s,resident:true}),catalog);
    assert.deepEqual(reloaded,{...s,resident:true});
    const result = Split.rank(models,null,reloaded);
    assert.equal(result.visible.length,kept);
    assert.equal(result.matched,70);
    for (const row of result.visible) {
      const full = row.choices.find(c => c.place === 'all');
      assert.ok(full.total <= result.limits.gpu && full.fits);
      const cmd = Split.check(row,s,row.pick.place);
      assert.ok(cmd.endsWith('--layers '+row.pick.place+' --json > fit.json'));
      assert.throws(() => Split.check(row,s,'--unsafe'));
    }
  }
});
