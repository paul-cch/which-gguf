const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const zlib = require('node:zlib');
const path = require('node:path');
const Fit = require('../docs/engine.js');
const Input = require('../docs/inspect-core.js');
const Card = require('../docs/memory-card.js');

const index = Fit.catalog(require('../docs/catalog.json'));
const metal = zlib.gunzipSync(fs.readFileSync(path.join(__dirname,'../docs/apple-metal.json.gz')));
index.attachMetal(JSON.parse(metal));
const first = 'unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M';
const second = 'unsloth/Qwen3.5-4B-GGUF:Q4_K_M';
const setup = index.decode('#repo=' + first.split(':')[0] + '&quant=Q4_K_M&ctx=131072&pin=' + first + '&pin=' + second);
const gib = n => (n / Fit.GiB).toFixed(2);

test('one file, the selected comparison and all indexed builds have separate links', () => {
  const compared = Card.indexed(index, setup, 'compare');
  assert.deepEqual(compared.rows.map(r => r.label), [first,second]);
  assert.deepEqual(compared.rows.map(r => r.cells), [
    ['2.33','3.53','6.91','20.43'], ['2.55','2.97','3.72','6.75']
  ]);
  assert.deepEqual(index.decode(new URL(compared.url).hash).pins,setup.pins);
  const selected = Card.indexed(index,setup,'file');
  assert.equal(selected.rows[0].label,'Q4_K_M');
  assert.equal(selected.rows.length,1);
  assert.equal(Card.indexed(index,setup,'repo').rows.length,26);
  assert.doesNotMatch(selected.markdown,/pin=|Qwen3\.5/);
  const privateState = {...setup,memory:172.5,reserve:15.25,search:'private',repo:'unsloth/Qwen4-35B-A3B-GGUF',quant:'UD-IQ1_S'};
  assert.deepEqual(Card.indexed(index,privateState,'compare'),compared);
  assert.doesNotMatch(compared.markdown,/memory=|reserve=|private/);
});

test('all CPU and M3 tables link to pinned builds, count every part and match planner bytes', () => {
  let plans = 0;
  let splits = 0;
  for (const device of ['cpu','mac']) for (const kv of Fit.caches) for (const source of index.repos.values()) {
    const s = {...setup,repo:source.repo,quant:source.variants[0].quant,device,kv};
    const t = Card.indexed(index,s,'repo');
    assert.equal(t.repo,source.repo);
    assert.equal(t.rows.length,source.variants.length);
    assert.match(t.title,device === 'cpu' ? /CPU RAM/ : /Apple M3 unified memory/);
    const decoded = index.decode(new URL(t.url).hash);
    for (const name of ['repo','quant','ctx','kv','device']) assert.equal(decoded[name],s[name]);
    assert.deepEqual(decoded.pins,[]);
    for (const [j,b] of source.variants.entries()) {
      const row = t.rows[j];
      assert.equal(row.parts,b.files.length);
      assert.equal(row.label,b.quant);
      assert.equal(row.cells[0],gib(b.files.reduce((n,f) => n + f.bytes,0)));
      const {repo,revision,path} = Input.parseLink(row.file);
      assert.deepEqual([repo,revision,path],[source.repo,source.revision,b.files[0].path]);
      if (row.parts > 1) {
        splits++;
        assert.ok(t.markdown.includes('(' + row.parts + ' parts)'));
        assert.match(t.note,/include all parts/);
      }
      for (const [i,label] of t.headers.slice(2).entries()) {
        const p = index.plan(b,s,parseInt(label,10)*1024);
        assert.equal(row.cells[i+1],p ? gib(p.total) : '—');
        plans += Number(!!p);
      }
    }
  }
  assert.equal(splits,199 * 6);
  assert.ok(plans > 28000);
});

test('an unusual context stays in the table and a GPU proxy is labelled as CPU RAM', () => {
  const t = Card.indexed(index,{...setup,device:'gpu',ctx:4096,kv:'q8_0'},'compare');
  assert.deepEqual(t.headers,['GGUF','Disk','4K','8K','32K','128K']);
  assert.match(t.markdown,/Estimated CPU RAM · Q8_0/);
  assert.doesNotMatch(t.markdown,/VRAM|device=gpu/);
  assert.equal(index.decode(new URL(t.url).hash).device,'cpu');
  const short = [...index.keys.values()].find(x => !index.plan(x.build,setup,8192) && index.plan(x.build,setup,2048));
  const pins = [first,Fit.choiceKey(short.source,short.build)];
  const mixed = Card.indexed(index,{...setup,pins},'compare');
  assert.match(mixed.markdown,/A dash means no plan/);
  assert.ok(mixed.rows[1].cells.slice(1).some(value => value !== '—'));
  assert.ok(mixed.rows[1].cells.includes('—'));
});

test('the public inspector keeps mixed key and value types and the selected planner', () => {
  const {source,build} = index.keys.get(first);
  const remote = {repo:source.repo,revision:source.revision,files:build.files};
  const plans = [{ctx:2048,kv:'f16',total:11*Fit.GiB},{ctx:2048,kv:'q4_0:q8_0',total:7*Fit.GiB}];
  const t = Card.inspected(remote,plans,plans[1],'linux');
  assert.match(t.title,/Linux CPU RAM · Q4_0 keys, Q8_0 values/);
  assert.equal(t.rows[0].label,build.files[0].path);
  assert.deepEqual(t.rows[0].cells,['2.33','7.00']);
  const u = new URL(t.url);
  const p = new URLSearchParams(u.hash.slice(1));
  assert.equal(u.host,'paul-cch.github.io');
  assert.equal(p.get('planner'),'linux');
  assert.equal(p.get('url'),t.rows[0].file);
  assert.equal(p.get('kv'),'q4_0:q8_0');
  assert.equal(p.get('ctx'),'2048');
  assert.doesNotMatch(t.markdown,/memory=|reserve=/);
  const base = Card.inspected(remote,plans,plans[0],'wasm');
  assert.match(base.title,/browser plan/);
  assert.equal(new URL(base.url).host,'paulccg-which-gguf.static.hf.space');
});

test('no markdown for a local file, moving revision, invalid link or unverified selection', () => {
  const {source,build} = index.keys.get(first);
  const r = {repo:source.repo,revision:source.revision,files:build.files};
  const plans = [{ctx:2048,kv:'f16',total:5*Fit.GiB}];
  for (const x of [null,{...r,revision:'main'},{...r,repo:'a/b](_)'},{...r,repo:'spaces/space'},
    {...r,files:[{path:'../private.gguf',bytes:513}]}, {...r,files:[{path:'a\n|x.gguf',bytes:5000}]}]) {
    assert.throws(() => Card.inspected(x,plans,plans[0],'wasm'));
  }
  assert.throws(() => Card.inspected(r,plans,{...plans[0]},'wasm'));
  assert.throws(() => Card.indexed(index,{...setup,pins:['a','b']},'compare'));
  assert.throws(() => Card.indexed(index,{...setup,quant:'missing'},'repo'));
});
