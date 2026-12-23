const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {createHash} = require('node:crypto');
const Fit = require('../docs/engine.js');
const Vision = require('../docs/vision-core.js');
const data = require('../docs/vision.json');
const catalog = require('../docs/catalog.json');
const index = Fit.catalog(catalog);
const picker = Vision.catalog(index, data);

test('the default budget crosses the limit when just the Qwen4 projector changes', () => {
  const s = picker.decode('');
  const p = picker.plan(s);
  assert.equal(s.repo, Vision.featured);
  assert.equal(p.status, 'tight');
  assert.equal(p.total, 32181144608);
  assert.equal(p.extra, 751997184);
  assert.equal(p.spare, 31110112);
  assert.equal(p.disk, 31372876608);
  const {files, build, source, file} = picker.selection(s);
  assert.equal(files.length, 5);
  const alt = {...s, vision:files.find(f => f.repo.startsWith('ggml-org/')).sha256};
  assert.equal(picker.plan(alt).status, 'over');
  assert.equal(picker.plan({...alt,cap:256}).status, 'tight');
  const cmd = picker.command(s);
  for (const part of build.files) assert.ok(cmd.includes(' ' + part.path + ' '));
  for (const parent of [source,file]) assert.ok(cmd.includes(' --revision ' + parent.revision + ' '));
  assert.ok(cmd.includes(' --mmproj gguf-' + file.revision.slice(0,8) + '/' + file.path));
  assert.ok(!cmd.includes('--image-max-tokens'));
});

test('each combined plan uses the correct cache, batch and projector exactly once', () => {
  const hash = createHash('sha256').update(fs.readFileSync(require.resolve('../docs/catalog.json'))).digest('hex');
  assert.equal(data.catalog_sha256, hash);
  assert.equal(picker.byRepo.size, data.counts.text_repositories);
  assert.equal(data.files.length, data.counts.files);
  assert.equal(new Set(data.files.map(f => f.sha256)).size, data.counts.distinct_files);
  let rows = 0, builds = 0, largerBatches = 0, companions = 0;
  for (const [repo, files] of picker.byRepo) {
    const source = index.repos.get(repo);
    builds += source.variants.length;
    for (const file of files) {
      companions += Object.keys(file.choices).length;
      for (const build of source.variants) {
        for (const [key, [limit, total, ub]] of Object.entries(file.choices)) {
          const s = {...Fit.defaults, repo, quant:build.quant, vision:file.sha256, cap:Number(key), pins:[]};
          assert.deepEqual(picker.decode(Vision.encode(s)), s);
          if (file.non_causal) assert.ok(ub >= limit && ub >= 512);
          else assert.equal(ub, 128);
          if (build.architecture === 'gemma4') assert.ok(s.cap <= 1120);
          for (const kv of Fit.caches) {
            for (const ctx of Fit.contexts) {
              const settings = {...s, kv, ctx};
              const base = index.plan(build, settings);
              const plan = picker.plan(settings);
              if (!base) {
                assert.equal(plan, null);
                continue;
              }
              const [state, work] = ub === 128 ? [base.state,base.work] : data.batches[build.profile][ub][kv][ctx];
              assert.equal(plan.total, build.model_bytes + state + work + total);
              assert.equal(plan.extra, plan.total - base.total);
              assert.equal(plan.visionWork + file.weight_bytes, total);
              assert.equal(plan.disk, Fit.size(build) + file.bytes);
              assert.equal(plan.batch, Math.max(512, ub));
              if (plan.delta > 0) largerBatches++;
              rows++;
            }
          }
        }
      }
    }
  }
  assert.equal(builds, data.counts.builds);
  assert.equal(rows, data.counts.combined_plans);
  assert.ok(largerBatches > 0);
  // One standard Qwen4 file also matches the Unsloth text snapshot.
  assert.equal(companions - data.counts.in_picker, 5);
});

test('shared URLs never inject switches and cannot pair unrelated files', () => {
  const start = picker.decode('');
  const text = '#repo=unsloth/gemma-4-26B-A4B-it-GGUF&device=gpu&memory=8&cap=1024' +
    '&vision=' + start.vision + '&kv=f16%20--evil&quant=Q2_0%3Bexit';
  const s = picker.decode(text);
  assert.notEqual(s.vision, start.vision);
  assert.equal(s.device, 'cpu');
  assert.equal(s.memory, Fit.defaults.memory);
  assert.equal(s.kv, 'f16');
  const cmd = picker.command(s);
  assert.match(cmd, / -b 1024 -ub 1024 /);
  assert.match(cmd, / --image-max-tokens 1024 /);
  assert.doesNotMatch(cmd, /evil|exit/);
  assert.equal(picker.decode(text + '00').quant, s.quant);
  assert.throws(() => picker.command({...s, vision:start.vision}));
  assert.throws(() => picker.command({...s, cap:'1024 --evil'}));
  assert.throws(() => picker.command({...s, kv:'q4_0 && false'}));
  for (const path of ['--option.gguf', '../outside.gguf', 'a;b.gguf', '$(pwd).gguf']) {
    assert.throws(() => Vision.catalog(index, {...data, files:[{...data.files[0], path}]}));
  }
});
