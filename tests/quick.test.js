'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {gunzipSync} = require('node:zlib');
const quick = require('../docs/quick/matrix.js');
const fit = require('../docs/engine.js');
const index = quick.catalog(require('../docs/catalog.json'), require('../docs/quick/loyal.js'));
index.attachMetal(JSON.parse(gunzipSync(fs.readFileSync(require.resolve('../docs/apple-metal.json.gz')))));
const fromTab = raw => quick.resolve(index, quick.base, raw, true);
const parse = raw => quick.resolve(index, quick.base, raw);
const qwen = quick.open(index, '');
const repo = 'https://huggingface.co/' + qwen.source.repo;

test('a model page starts with a build example and never changes the selected quant to meet the budget', () => {
  const match = fromTab(repo + '?source=private#fragment');
  assert.equal(match.build.quant,'Q4_K_M');
  assert.equal(match.source, qwen.source);
  assert.equal(fromTab(repo + '/tree/main/').build, match.build);
  assert.equal(parse('-hf ' + qwen.source.repo + ':Q8_0').build.quant,'Q8_0');
  assert.equal(parse('Qwen/Qwen3-4B-Instruct-2507').kind,'base');
  assert.equal(quick.resolve(index,{...quick.base,memory:4},repo,true).build,match.build);
  const c = quick.plan(index, match, quick.base);
  assert.deepEqual(c.max,[65536,131072,262144]);
  assert.deepEqual(c.grid[6].map(v=>quick.gib(v.bytes)),['20.43','12.00','7.50']);
  assert.equal(c.selected.status,'over');
  assert.ok(!JSON.stringify(c).includes('private'));
  assert.ok(!JSON.stringify(c).includes('fragment'));
});

test('both main and pinned links to every indexed file, including later shards, keep the full build', () => {
  let files = 0, multi = 0, artifacts = 0;
  for (const {source,build} of index.keys.values()) {
    const card = quick.plan(index,{source,build},quick.base);
    assert.deepEqual(card.files.map(f=>f.sha256),build.files.map(f=>f.sha256));
    assert.equal(card.size,build.files.reduce((n,f)=>n+f.bytes,0));
    if (card.files.length > 1) multi++;
    for (const f of card.files) {
      files++;
      const head = 'https://hf.co/'+source.repo+'/resolve/main/'+f.path+'?download=true&token=omit#omitted';
      for (const raw of [head,f.href]) {
        const match = fromTab(raw);
        assert.equal(match.source, source);
        assert.equal(match.build, build);
        assert.equal(match.kind,'file');
        artifacts++;
      }
    }
  }
  assert.deepEqual([index.repos.size,index.keys.size,files,multi,artifacts],[165,2196,2656,201,5312]);
});

test('private, foreign and unmatched links neither pick a build nor fall back to another revision', () => {
  for (const raw of [
    '',undefined,null,42,'file:///tmp/first.gguf','data:text/html,test','javascript:void(0)',
    qwen.source.repo, '-hf '+qwen.source.repo, qwen.build.files[0].path,
    'https://example.com/'+qwen.source.repo+'?q='+repo,'https://hf.co.example.com/'+qwen.source.repo,
    repo.replace('https:','http:'),repo.replace('https://','https://user:pass@'),
    repo.replace('.co/','.co:8443/'),repo.replace('.co/','.co/secret/../'),
    repo+'/tree/'+'b'.repeat(40),repo+'/resolve/main/missing.gguf',repo+'/tree/main/missing',
    'https://hf.co/someone/private-gguf',repo+'/discussions/1',repo+'/%ZZ',
    'https://huggingface.co/spaces/paulccg/which-gguf','https://huggingface.co/datasets/paulccg/which-gguf',
    repo + ' '.repeat(4100), repo+'\nother',repo+'?ignored\n',
    'https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/not-saved.gguf'
  ]) assert.equal(fromTab(raw),null, String(raw).slice(0,120));
  assert.equal(parse(qwen.source.repo+':NO_SUCH_BUILD'),null);
  assert.equal(parse('Loyal-Puli-1.5-30B-Q4_K_M.gguf'),null);
  assert.equal(parse('Loyal-Puli-30B-Q4_K_M.gguf').build.files[0].bytes,19246215936);
  for (const [owner,size] of [['LoyalAI',16935315872],['paulccg',19246222336]]) {
    const hit = fromTab('https://hf.co/'+owner+'/Loyal-Puli-1.5-30B-GGUF/blob/main/Loyal-Puli-1.5-30B-Q4_K_M.gguf');
    assert.equal(hit.source.repo.split('/')[0],owner);
    assert.equal(hit.build.files[0].bytes,size);
  }
});

test('saved links keep the settings and immutable public revision for every build and backend', () => {
  let cpu = 0,mac = 0;
  for (const item of index.keys.values()) for (const device of ['cpu','mac']) {
    const s = {device,kv:'q8_0',memory:20.75,reserve:3.25,ctx:2048};
    const card = quick.plan(index,item,s);
    if (item.source.guide && device === 'mac') {
      assert.deepEqual(card.max,[0,0,0]);
      assert.equal(card.detail,null);
      assert.equal(card.selected,null);
      continue;
    }
    const match = quick.open(index,new URL(card.url).hash);
    assert.equal(match.build,item.build);
    assert.equal(match.source,item.source);
    assert.deepEqual(match.setup,s);
    const copy = quick.plan(index,match,s);
    assert.equal(copy.url,card.url);
    assert.equal(copy.detail,card.detail);
    assert.equal(quick.embed(card).match(/src="([^"]+)"/)[1].replaceAll('&amp;','&'),card.url);
    assert.ok(card.detail.startsWith('https://'));
    if (!item.source.guide) {
      const open = new URLSearchParams(new URL(card.detail).hash.slice(1)).get('open');
      assert.equal(fromTab(open).build,item.build);
      assert.equal(open,card.files[0].href);
    }
    if (device==='mac') mac++; else cpu++;
  }
  assert.deepEqual([cpu,mac],[2196,2185]);
});

test('unknown, repeated and out-of-range settings do not turn into a plausible chart', () => {
  const {hash} = new URL(quick.plan(index,qwen,quick.base).url);
  for (const [key,value] of [
    ['device','gpu'],['device',''],['repo',''],['rev','main'],['quant','made-up'],['ctx','0'],['ctx','9999'],
    ['kv','auto'],['kv','f16:q4_0'],['memory','16x'],['memory','015'],['memory','0.25'],['memory','2048.25'],
    ['memory','0x10'],['memory','16.01'],['reserve','16'],['reserve','-1'],['reserve','Infinity'],['unsafe','value']
  ]) {
    const p = new URLSearchParams(hash.slice(1));
    p.set(key,value);
    assert.throws(()=>quick.open(index,p.toString()));
    p.delete('repo');
    assert.throws(()=>quick.open(index,p.toString()));
  }
  assert.throws(()=>quick.open(index,hash+'&device=cpu'));
  assert.throws(()=>quick.embed({url:quick.page+'#x" onload="bad'}));
  for (const value of [NaN,null,'4',-1,4.1,Infinity,false]) {
    assert.equal(quick.budget({...quick.base,memory:value}),false);
  }
});

test('the highest listed context comes from integer totals, even near a rounded boundary', () => {
  let count=0,tight=0,rounded=0;
  for (const item of index.keys.values()) for (const device of ['cpu','mac']) {
    const cfg={...quick.base,device};
    const plan=quick.plan(index,item,cfg);
    for (let j=0;j<3;j++) {
      const cells = plan.grid.map(r=>r[j]).filter(Boolean);
      for (const cell of cells) {
        count++;
        const total = cell.bytes, usable = Math.floor(total/fit.GiB*4)/4;
        if (usable < .25 || usable > 2047) continue;
        const state = {...cfg,memory:usable+1,reserve:1};
        const exact=index.plan(item.build,{...state,kv:cell.kv},cell.ctx);
        assert.equal(exact.status==='over',total>usable*fit.GiB);
        if (Number(quick.gib(total))===usable && exact.status==='over') rounded++;
        if (cell.status==='tight') tight++;
      }
      assert.equal(plan.max[j],Math.max(0,...cells.filter(x=>x.bytes<=13*fit.GiB).map(x=>x.ctx)));
    }
  }
  assert.equal(count,92304);
  assert.ok(tight>0 && rounded>0);
  assert.equal(quick.gap(1),'<0.01');
  assert.equal(quick.gap(-1),'<0.01');
});

const share = require('../docs/quick/share.js');
const cpuGuide = require('../docs/neutrino-cpu/cpu.js');
const neutrinoRows = require('../docs/neutrino-cpu/rows.js');

test('both Neutrino files keep the exact settings, allowance and build in their paired guide', () => {
  for (const [file,build,label] of [['packed','Trellis','Custom AVX2'],['stock','Q5_0','Stock llama.cpp']]) {
    const target = cpuGuide.versions[file];
    const hit = fromTab('https://huggingface.co/paulccg/'+target.repo+'/blob/main/'+target.file+'?token=omit');
    assert.equal(hit.build.quant,build);
    assert.equal(hit.build.files[0].path,target.file);
    assert.equal(quick.plan(index,hit,{...quick.base,device:'mac'}).detail,null);
    const rows = neutrinoRows[file].filter(row=>row.key===row.value);
    assert.equal(rows.length,21);
    for (const row of rows) {
      const setup = {...quick.base,memory:8,reserve:2,ctx:row.tokens,kv:row.key};
      const card = quick.plan(index,hit,setup);
      const data = share.describe(index,hit,setup);
      assert.equal(card.selected.bytes,(row.self+1)*2**20);
      assert.equal(card.selected.state,row.context*2**20);
      assert.equal(card.selected.model,row.model*2**20);
      assert.equal(data.rows.length,7);
      assert.equal(data.budget,6);
      assert.ok(data.runtime.startsWith(label));
      assert.ok(share.markdown(data).includes('Powered by Neutrino, Fermion Research'));
      assert.ok(!JSON.stringify(data).includes('omit'));
      const args = cpuGuide.parse(new URL(card.detail).hash);
      assert.deepEqual(args,{ram:'6',ctx:String(row.tokens),key:row.key,val:row.key,file});
      assert.equal(cpuGuide.share(args),card.detail);
    }
  }
});

test('each exported Markdown table reflects the exact device and revision, with no imported query', () => {
  let total=0,cellCount=0;
  for (const hit of index.keys.values()) for (const device of ['cpu','mac']) {
    const setup = {...quick.base,device,ctx:2048};
    const card = quick.plan(index,hit,setup);
    if (!card.selected) {
      assert.throws(()=>share.describe(index,hit,setup),/Select a context/);
      continue;
    }
    const data = share.describe(index,hit,setup);
    const md = share.markdown(data);
    assert.ok(md.includes('/tree/'+hit.source.revision+')') && md.includes('('+card.url+')'));
    assert.equal(data.device,device==='mac'?'Apple M3':'CPU');
    assert.equal(data.rows.flatMap(row=>row.cells).filter(c=>c?.selected).length,1);
    assert.ok(/^[A-Za-z0-9._-]+\.png$/.test(data.filename));
    assert.equal(data.rows.length,card.grid.filter(row=>row.some(Boolean)).length);
    const lines=md.split('\n').filter(line=>/^\| \d+K \|/.test(line));
    assert.equal(lines.length,data.rows.length);
    for (const [i,row] of data.rows.entries()) {
      const grid=card.grid[fit.contexts.indexOf(parseInt(row.label,10)*1024)];
      const expected=grid.map(c=>c?(c.bytes/2**30).toFixed(2):'—');
      assert.equal(lines[i],'| '+[row.label,...expected].join(' | ')+' |');
      cellCount+=grid.filter(Boolean).length;
    }
    total++;
  }
  assert.deepEqual([total,cellCount],[4381,92304]);
});
