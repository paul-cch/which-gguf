const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const Fit = require('../docs/engine.js');
const index = Fit.catalog(require('../docs/catalog.json'));
const Glimmer = require('../docs/muse-glimmer/plan.js');
const glimmer = require('../docs/muse-glimmer/plans.json');
const Nano = require('../docs/mistral-5-nano/nano.js');
const checks = require('../docs/mistral-5-nano/checks.json');
const nano = require('../docs/mistral-5-nano/plans.json');
const Engram = require('../docs/deepseek-v4-1-flash/planner.js');
const raw = fs.readFileSync(require.resolve('../docs/deepseek-v4-1-flash/plans.js'), 'utf8');
const deep = new Engram(JSON.parse(raw.trim().replace(/^window\.ENGRAM=/, '').replace(/;$/, '')));

test('family searches preserve supported settings without sending search terms or guessing a file', () => {
  const Dory = require('../docs/nemotron-dory-2/planner.js');
  const planner = new Dory(require('../docs/nemotron-dory-2/plans.js'));
  const loyal = require('../docs/loyal-6gb/memory.json').plans;
  const draft = require('../docs/loyal-6gb/mtp-memory.json');
  const puli = require('../docs/loyal-puli-30b/results.json').plans;
  for (const ctx of Fit.contexts) for (const kv of Fit.caches) {
    const s = {...Fit.defaults,ctx,kv,memory:12.5,reserve:1.75};
    const [d] = Fit.familyGuides('NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF',s);
    const u = new URL(d.href);
    assert.equal(u.pathname,'/which-gguf/nemotron-dory-2/');
    assert.deepEqual(planner.parse(u.search),{state:{...planner.initial,ctx,kv,ram:12.5,reserve:1.75},invalid:[]});
    const [l,p] = Fit.familyGuides('Loyal AI',s);
    const options = new URL(l.href).searchParams;
    assert.ok(loyal[options.get('kv')][options.get('ctx')]);
    assert.ok(draft[options.get('mtp_kv')][options.get('mtp_ctx')]);
    const settings = new URLSearchParams(new URL(p.href).hash.slice(1));
    assert.equal(+settings.get('ctx'),Math.min(ctx,131072));
    assert.equal(p.text.includes('128K'),ctx > 131072);
    assert.ok(puli[settings.get('kv')][settings.get('ctx')]);
    for (const device of ['gpu','mac']) for (const term of ['Dory','Puli 30B']) {
      const [guide] = Fit.familyGuides(term,{...s,device});
      assert.doesNotMatch(guide.href,/ram=|reserve=/);
    }
  }
  for (const term of ['dory.gguf','dory.gguf?x=1','https://hf.co/user/dory','foo/Puli','Dory@dev','dory3','loyal-6gb.gguf/1']) {
    assert.deepEqual(Fit.familyGuides(term,Fit.defaults),[]);
  }
  assert.match(Fit.familyGuides('Loyal 6GB MTP',Fit.defaults)[0].href,/#mtp$/);
  assert.match(Fit.familyGuides('ollama list',Fit.defaults)[0].href,/\/identify\/$/);
});

test('the Neutrino CPU guide carries the available RAM, context and KV format',()=>{
  const cpu = require('../docs/neutrino-cpu/cpu.js');
  const setup={...Fit.defaults,ctx:262144,memory:12.5,reserve:1.75,kv:'q8_0'};
  for (const [term,file] of [['Neutrino-2','packed'],['Neutrino-2-Trellis','packed'],['Neutrino-2-GGUF','stock']]) {
    const [main,image,split]=Fit.familyGuides(term,setup);
    const u=new URL(main.href);
    assert.deepEqual(cpu.parse(u.hash), {ram:'10.75',ctx:'131072',key:'q8_0',val:'q8_0',file});
    assert.match(image.href,/neutrino-cpu\/vision\/$/);
    assert.match(split.href,/neutrino-2\/$/);
    assert.doesNotMatch(Fit.familyGuides(term,{...setup,device:'gpu'})[0].href,/ram=/);
  }
  assert.deepEqual(Fit.familyGuides('neutrino-2.gguf',setup),[]);
});

test('specialist calculators open the exact selected files, context and cache', () => {
  let total = 0;
  const digests = parts => parts.map(f => f.sha256);
  for (const {source, build} of index.keys.values()) {
    if (!Fit.guide(source, build, Fit.defaults)) continue;
    for (const ctx of Fit.contexts) for (const kv of Fit.caches) {
      const setup = {...Fit.defaults,ctx,kv,memory:48,reserve:2.5};
      const {href,text} = Fit.guide(source, build, setup);
      const u = new URL(href);
      assert.equal(u.origin,'https://paul-cch.github.io');
      if (u.pathname === '/which-gguf/deepseek-v4-1-flash/') {
        const state = deep.parse(u.hash);
        const plan = deep.plan(state);
        assert.equal(plan.bundled,true);
        assert.equal(state.ctx,Math.max(ctx,8192));
        assert.equal(text.includes('8K'),ctx < 8192);
        assert.equal(state.kv,kv);
        assert.deepEqual(digests(plan.b.parts),digests(build.files));
      } else {
        const muse = u.pathname === '/which-gguf/muse-glimmer/';
        if (!muse) assert.equal(u.pathname,'/which-gguf/mistral-5-nano/');
        const state = muse ? Glimmer.parse(glimmer,u.search) : Nano.parse(checks,nano,u.search);
        assert.equal(state.ctx,ctx);
        assert.equal(state.kv,kv);
        assert.equal(state.ram,48);
        assert.equal(state.reserve,2.5);
        if (muse) assert.equal(state.vision,'off');
        assert.deepEqual(digests(muse ? state.build.files : checks.builds[state.i].parts),digests(build.files));
        const other = new URL(Fit.guide(source,build,{...setup,device:'gpu'}).href);
        assert.ok(!other.searchParams.has('ram') && !other.searchParams.has('reserve'));
      }
      total++;
    }
  }
  assert.equal(total, (10 + 21 + 8) * Fit.contexts.length * Fit.caches.length);
});
