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
