const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {webcrypto, createHash} = require('node:crypto');
const {spawnSync} = require('node:child_process');
const P = require('../docs/loyal-puli-1-5/plan.js');
const data = require('../docs/loyal-puli-1-5/results.json');
const Fit = require('../docs/engine.js');

test('Puli 1.5 uses exact bytes from the planner and caps the picker at 131072', () => {
  const csv = fs.readFileSync(require.resolve('../data/puli-1.5-memory.csv'),'utf8');
  let cases = 0;
  for (const line of csv.trim().split('\n').slice(1)) {
    const [kv,ctx,weights,cache,compute,,total] = line.split(',');
    const s = {...P.defaults,layout:'gguf',kv,ctx:Number(ctx)};
    if (+ctx > 131072) {
      assert.throws(()=>P.command(s,data));
      continue;
    }
    const b = P.budget(s,data);
    assert.deepEqual([b.weights,b.kv,b.compute,b.plan],[+weights,+cache,+compute,+total]);
    const exact = {...s,ram:b.plan/P.unit+s.reserve};
    assert.equal(P.budget(exact,data).margin,0);
    assert.equal(P.budget({...exact,ram:exact.ram-1/P.unit},data).margin,-1);
    assert.equal(P.parse('#'+new URLSearchParams(exact)).state.ram,exact.ram);
    cases++;
  }
  assert.equal(cases,21);
  assert.equal(P.budget({...P.defaults,ram:11},data).margin,0);
});

test('commands use pinned sources, print credit and respect existing files', () => {
  const run = (s)=>P.command({...P.defaults,...s},data);
  for (const layout of ['packed','gguf']) {
    for (const files of ['download','folder','cache']) {
      if (files === 'cache' && layout === 'gguf') continue;
      for (const mode of ['chat','check']) {
        const cmd = run({layout,files,run:mode});
        assert.equal(spawnSync('bash',['-n'],{input:cmd}).status,0);
        assert.equal(/hf download|--download/.test(cmd),files==='download');
        if (layout === 'gguf') {
          assert.ok(cmd.includes(data.gguf));
          assert.equal(/--revision v1.0 /.test(cmd),files==='download');
          assert.equal(cmd.includes('llama-cli'),mode==='chat');
          assert.equal(cmd.includes('Based on Loyal Puli 1.5 by Loyal'),mode==='chat');
          assert.equal(cmd.includes('"reasoning_effort":"low"'),mode==='chat');
        } else {
          assert.match(cmd,/\.whl#sha256=[a-f0-9]{64}'/);
          assert.match(cmd,/puli-cpu --release 1\.5/);
          assert.equal(cmd.includes('--model-dir'),files==='folder');
          assert.equal(cmd.includes('--check'),mode==='check');
          assert.equal(cmd.includes('--compact -i'),mode==='chat');
        }
      }
    }
  }
  for (const arg of ['kv=evil','ctx=256','layout=a%0Ab','kv=q4_0&kv=f16','ctx=2%3Bls','ram=','reserve=Infinity','files=cache&layout=gguf']) {
    const {state,invalid} = P.parse('#'+arg);
    assert.ok(invalid.length);
    assert.doesNotMatch(P.command(state,data),/evil|;ls/);
  }
  assert.throws(()=>run({layout:'gguf',kv:'q4_0;echo'}));
  assert.throws(()=>run({files:'constructor'}));
  assert.throws(()=>run({reserve:16}));
  assert.throws(()=>P.command({...P.defaults,layout:'gguf'},{gguf:"'"}));
});

test('identification needs the size and digest, reads at most 64 KiB and never reads a name', async () => {
  const bytes = Buffer.alloc(65536,36);
  const digest = createHash('sha256').update(bytes).digest('hex');
  const size = 19246222336;
  const sample = {signatures:[[size,digest,'1.5','gguf','GGUF prefix']]};
  const calls = [];
  const file = {
    size, get name() { throw Error('Name must be ignored'); },
    slice(a,b) { calls.push([a,b]);return new Blob([bytes.subarray(a,b)]); }
  };
  assert.deepEqual(await P.identify(file,sample,webcrypto),{release:'1.5',layout:'gguf',kind:'GGUF prefix',prefixOnly:true});
  assert.equal(await P.identify({size:0},sample,webcrypto),null);
  assert.equal(await P.identify({size:size-1},sample,webcrypto),null);
  bytes[bytes.length-1] ^= 1;
  assert.equal(await P.identify(file,sample,webcrypto),null);
  assert.deepEqual(calls,[[0,65536],[0,65536]]);
  await assert.rejects(P.identify(file,sample,{}));
  await assert.rejects(P.identify({size,slice:()=>new Blob(['x'])},sample,webcrypto));
});

test('1.5 navigation preserves CPU budgets, respects explicit version and ignores filenames', () => {
  for (const ctx of Fit.contexts) for (const kv of Fit.caches) {
    const [link] = Fit.familyGuides('Loyal-Puli-1.5-30B-GGUF',{...Fit.defaults,ctx,kv,memory:27.5,reserve:2});
    const u = new URL(link.href);
    assert.equal(u.pathname,'/which-gguf/loyal-puli-1-5/');
    assert.deepEqual(P.parse(u.hash), {state:{...P.defaults,layout:'gguf',ram:27.5,reserve:2,ctx:Math.min(ctx,131072),kv},invalid:[]});
  }
  assert.match(Fit.familyGuides('Puli 1.5',Fit.defaults)[0].href,/layout=packed/);
  assert.equal(Fit.familyGuides('Puli 30B',Fit.defaults).length,1);
  assert.equal(Fit.familyGuides('Puli',Fit.defaults).length,2);
  assert.deepEqual(Fit.familyGuides('puli-1.5.gguf',Fit.defaults),[]);
  assert.deepEqual(Fit.familyGuides('LoyalAI/Loyal-Puli-1.5-30B',Fit.defaults),[]);
  assert.doesNotMatch(Fit.familyGuides('Puli 1.5',{...Fit.defaults,device:'gpu'})[0].href,/[?&#]ram=/);
});
