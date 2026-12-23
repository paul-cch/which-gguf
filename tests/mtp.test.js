const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const crypto = require('node:crypto');
const m = require('../docs/mtp/plan.js');
const data = require('../docs/mtp/plans.json');
const read = file=>fs.readFileSync(path.join(__dirname,'..',file));

test('every context, cache and draft limit reproduces its native CPU row', () => {
  const csv=zlib.gunzipSync(read('data/mtp-plans.csv.gz')).toString('utf8').trimEnd();
  assert.ok(!csv.includes('"'), 'read using a CSV parser if names contain commas');
  const [header,...lines]=csv.split('\n'), fields=header.split(',');
  assert.equal(lines.length,data.counts.plans);
  const keys=new Set();
  const lookup=new Map();
  let expected=0;
  for (const src of data.sources) for (const b of src.builds) for (const o of b.plans) {
    const key=[src.repo,src.revision,b.quant,o.path].join(',');
    assert.ok(!lookup.has(key));
    lookup.set(key,{...m.choose(data,src,b),option:o});
    expected+=m.windows(data,b).length * data.caches.length * data.limits.length;
  }
  assert.equal(expected,lines.length);
  for (const line of lines) {
    const parts=line.split(',');
    assert.equal(parts.length,fields.length);
    const r=Object.fromEntries(fields.map((f,i)=>[f,parts[i]]));
    const key=[r.repo_id,r.revision,r.quant,r.draft_file].join(',');
    const s={...lookup.get(key),ctx:+r.context_tokens,kv:r.kv_type,limit:+r.draft_max};
    const p=m.plan(data,s);
    assert.equal(p.model+p.head,+r.model_bytes + +r.draft_model_bytes);
    assert.equal(p.total,+r.total_bytes);
    assert.equal(p.total-m.plan(data,s,0).total,+r.overhead_bytes);
    assert.equal(p.state,+r.target_context_bytes);
    assert.equal(p.draftState,+r.draft_context_bytes);
    assert.equal(p.rollback,+r.rollback_rows);
    assert.equal(p.compute,+r.target_compute_bytes + +r.draft_compute_bytes - r.shared_compute_bytes);
    assert.equal(p.disk,s.build.bytes+(r.draft_file && s.limit ? m.draft(s).bytes : 0));
    const setting=[key,s.ctx,s.kv,s.limit].join(',');
    assert.ok(!keys.has(setting));
    keys.add(setting);
  }
  assert.equal(keys.size,expected);
});

test('pinned targets and draft commands never point at rejected files or forget a shard',()=>{
  assert.equal(data.catalog_sha256,crypto.createHash('sha256').update(read('docs/catalog.json')).digest('hex'));
  assert.equal(data.counts.builds,2185);
  assert.equal(data.counts.embedded,169);
  assert.equal(data.counts.separate,199);
  const cat=require('../docs/catalog.json');
  const plain=cat.sources.flatMap(src=>src.variants.map(b=>[src.repo,src.revision,b.quant,b.files]));
  const joined=[];
  for(const src of data.sources)for(const b of src.builds){
    joined.push([src.repo,src.revision,b.quant,b.files]);
    const s=m.choose(data,src,b);
    const restored=m.parse(data,m.encode(s));
    assert.equal(restored.build,b);
    if (!b.plans.length) {
      assert.equal(m.plan(data,s),null);
      assert.equal(m.commands(data,s),null);
      continue;
    }
    for (const option of b.plans) {
      s.option=option;
      const commands=m.commands(data,s);
      const bench=m.benchmark(data,s);
      assert.equal(bench.max,Math.max(...[0,1,2,4].map(n=>m.plan(data,{...s,kv:'f16',ctx:2048},n).total)));
      assert.ok(bench.command.includes((option.path?'--plain ':'--embedded ')+commands.files[0].path+' '));
      assert.equal(bench.command.includes(' --draft '),!!option.path);
      if (option.path) assert.ok(bench.command.includes('--draft '+commands.files.at(-1).path+' '));
      assert.equal(m.parse(data,m.encode(s)).option,option);
      assert.equal(commands.files.length,b.files.length+Number(!!option.path));
      for (const file of commands.files) {
        assert.ok(commands.download.includes(file.name));
        assert.ok(file.download.includes('--revision '+src.revision));
        assert.ok(!file.name.includes('-shared-'));
      }
      assert.ok(commands.run.includes('-m '+commands.files[0].path+' '));
      assert.equal(commands.run.includes(' -md '),!!option.path);
      if (option.path) assert.ok(commands.run.includes('-md '+commands.files.at(-1).path+' '));
      assert.ok(commands.run.includes('--spec-draft-n-max 2'));
      assert.ok(commands.run.includes('--no-repack'));
      const off=m.commands(data,s,false);
      assert.equal(off.files.length,b.files.length);
      assert.doesNotMatch(off.run,/ -md |--spec-type/);
    }
  }
  assert.deepEqual(joined,plain);
});

test('one repository can have several answers and a wrong revision fails closed',()=>{
  const base=m.parse(data,'');
  const [repo]=m.demo;
  const byQuant=q=>m.parse(data,'#repo='+repo+'&quant='+q);
  assert.equal(byQuant('Q4_0').build.route,'unconfirmed');
  assert.equal(byQuant('BF16').build.route,'embedded');
  assert.equal(m.delta(data,base).ram,89953088);
  assert.equal(m.delta(data,base).disk,0);
  assert.equal(m.parse(data,'#repo='+repo+'&revision='+'a'.repeat(40)+'&quant=Q8_0'),null);
  assert.equal(m.parse(data,'#repo='+repo+'&file=unknown.gguf'),null);
  assert.equal(m.parse(data,'#repo='+repo+'&quant=Q8_0&draft=forged.gguf'),null);
  const bad=m.parse(data,'#max=99&kv=bogus&ram=NaN&reserve=-1');
  assert.deepEqual([bad.limit,bad.kv,bad.ram,bad.reserve],[2,'f16',16,3]);
  assert.throws(()=>m.commands(data,{...base,limit:'1; echo bad'}));
  const link='https://huggingface.co/'+repo+'/blob/'+base.src.revision+'/'+base.build.files[0].path;
  assert.equal(m.find(data,link)[0].builds[0],base.build);
  assert.equal(m.find(data,link.replace('/blob/','/resolve/')+'?download=true')[0].builds[0],base.build);
  assert.equal(m.find(data,link.replace(base.src.revision,'main'))[0].builds[0],base.build);
  for (const other of [link.replace(base.src.revision,'a'.repeat(40)),link.replace(base.src.revision,'new-tag'),
    link.replace('/blob/', '/tree/'),link.replace(repo,repo.slice(0,-2)),link.replace('huggingface.co','example.org'),
    link.replace('.gguf',''),link+'%FF']) assert.deepEqual(m.find(data,other),[]);
  assert.equal(m.find(data,'Qwen3.5-0.8B','separate').length,0);
});

test('Gemma 4 uses the server sliding window and shares KV with its assistant',()=>{
  const g=m.parse(data,'#repo=ggml-org/gemma-4-E2B-it-GGUF&quant=Q4_0');
  assert.equal(m.delta(data,g).ram,43583616);
  assert.equal(m.plan(data,g).total,3108071712);
  assert.equal(m.plan(data,{...g,ctx:131072}).total,3737807136);
  const q=m.plan(data,{...g,kv:'q8_0',ctx:8192,limit:4});
  assert.deepEqual([q.state,q.draftState,q.compute,q.total],[38289408,1900544,21789760,2931094816]);
  const b=m.parse(data,'#repo=unsloth/gemma-4-31B-it-GGUF&quant=UD-IQ2_XXS&ctx=262144');
  assert.equal(m.plan(data,b,0).state,21480*m.MiB);
  assert.doesNotMatch(m.commands(data,b).run,/--swa-full/);
});

test('Gemma 4 shares cache and Qwen4 needs different downloads by publisher',()=>{
  const g=m.parse(data,'#repo=ggml-org/gemma-4-E2B-it-GGUF&quant=Q4_0');
  assert.equal(m.plan(data,g).draftState,0);
  assert.equal(m.delta(data,g).disk,59235872);
  assert.equal(m.windows(data,g.build).at(-1),131072);
  const a=m.parse(data,'#repo=ggml-org/Qwen4-35B-A3B-GGUF&quant=Q4_K_M');
  const b=m.parse(data,'#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q4_K_M');
  assert.equal(m.delta(data,a).ram,1165407840);
  assert.equal(m.delta(data,b).ram,683054688);
  assert.equal(m.commands(data,a).files.length,4);
  assert.equal(m.commands(data,b).files.length,2);
});

test('a draft URL, alias or digest retrieves only its own tested main files',()=>{
  let aliases=0, planned=0, rejected=0, pairs=0;
  for (const src of data.sources) for (const file of src.drafts) {
    const url='https://huggingface.co/'+src.repo+'/resolve/'+src.revision+'/';
    const paths=[file.path,...file.aliases.split('|').filter(Boolean)];
    aliases+=paths.length-1;
    if (file.status!=='planned') {
      rejected++;
      assert.deepEqual(m.find(data,url+file.path),[]);
      assert.equal(m.matchingDrafts(data,url+file.path)[0].file,file);
      continue;
    }
    planned++;
    const expected=src.builds.filter(b=>b.plans.some(p=>p.path===file.path));
    pairs+=expected.length;
    for (const name of paths) {
      const groups=m.find(data,url+name+'?download=true');
      assert.equal(groups.length,1);
      assert.equal(groups[0].src,src);
      assert.equal(groups[0].request,file);
      assert.deepEqual(groups[0].builds,expected);
      assert.ok(m.find(data,name.split('/').at(-1)).some(g=>g.request===file));
    }
    assert.ok(m.find(data,'sha256:'+file.sha256.toUpperCase()).some(g=>g.request===file));
    assert.deepEqual(m.find(data,url.replace(src.revision,'1'.repeat(40))+file.path),[]);
    assert.deepEqual(m.find(data,url+file.path,'embedded'),[]);
  }
  assert.deepEqual([planned,rejected,aliases,pairs],[74,3,11,557]);
  const b=m.parse(data,'#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q4_K_M').build;
  assert.ok(m.find(data,b.files[1].sha256).some(g=>g.builds.includes(b)));
});
