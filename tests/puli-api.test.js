const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {spawnSync} = require('node:child_process');
const Plan = require('../docs/loyal-puli-1-5/plan.js');
const data = require('../docs/loyal-puli-1-5/results.json');

test('local Puli 1.5 API commands use a checked program and honor the selected source', () => {
  const sources = ['download','folder','cache'];
  for (const layout of ['packed','gguf']) {
    for (const files of sources) {
      const state = {...Plan.defaults,layout,files,run:'api'};
      if (layout === 'gguf' && files === 'cache') {
        assert.throws(()=>Plan.command(state,data));
        continue;
      }
      const cmd = Plan.command(state,data);
      assert.equal(spawnSync('bash',['-n'],{input:cmd}).status,0);
      assert.equal(cmd.includes('--download') || cmd.includes('hf download'),files==='download');
      const [fetch,check,...rest] = cmd.split(' &&\n');
      assert.match(fetch,/puli-api-v0\.2\.0\/puli-server\.pyz -o puli-server-0\.2\.0\.pyz/);
      assert.match(check,/b27d7733580cb7452b165b67a8d9902bf60a702de79f28b87f89689cefdcba9f  puli-server-0\.2\.0\.pyz' \| sha256sum --check -$/);
      assert.match(rest.at(-1),/python3 -I puli-server-0\.2\.0\.pyz --release 1\.5 /);
      if (layout === 'gguf') {
        assert.match(cmd,/--gguf "Puli-GGUF\/Loyal-Puli-1\.5-30B-Q4_K_M\.gguf"/);
        assert.doesNotMatch(cmd,/--compact|--model-dir|llama-cli|--mapped/);
        assert.equal(Plan.budget(state,data).target,data.plans.f16[2048].reduce((a,b)=>a+b));
      } else {
        assert.match(cmd,/which_gguf_puli_cpu-0\.3\.1-cp312-cp312-linux_x86_64\.whl#sha256=90c86902c953bf9de97eb8170aa449920af0368569511dba93b557b905a46c4d/);
        assert.equal(cmd.includes('--model-dir ./Puli1.5'),files==='folder');
        assert.ok(cmd.endsWith('--compact'));
        assert.equal(Plan.budget({...state,ram:13},data).margin,0);
        assert.equal(Plan.budget({...state,ram:13-1/Plan.unit},data).margin,-1);
      }
    }
  }
});

test('GGUF API links cannot override fixed context settings or inject a command', () => {
  const {state,invalid} = Plan.parse('#layout=gguf&run=api&ctx=131072&kv=q4_0&files=folder&port=9999&args=extra');
  assert.deepEqual(invalid,['ctx','kv']);
  assert.deepEqual(state,{...Plan.defaults,layout:'gguf',run:'api',files:'folder'});
  assert.doesNotMatch(Plan.command(state,data),/131072|q4_0|9999|extra/);
  assert.throws(()=>Plan.command({...state,ctx:4096},data));
  assert.throws(()=>Plan.command({...state,kv:'q8_0'},data));
  const html = fs.readFileSync(require.resolve('../docs/loyal-puli-1-5/index.html'),'utf8');
  assert.ok(html.includes('http://127.0.0.1:8123/v1/chat/completions'));
  const client = JSON.parse(html.match(/-d '(\{.*\})'/)[1]);
  assert.equal(client.model,'loyal-puli-1.5-30b');
  assert.equal(client.stream,true);
});

test('Puli 1.0 detection covers original, current and prepared checksum lists', () => {
  const manifests = data.signatures.filter(x=>x[2]==='1.0' && x[4]==='SHA256SUMS');
  const files = fs.readFileSync(require.resolve('../puli-cpu/puli_cpu/files.py'),'utf8');
  assert.equal(new Set(manifests.map(x=>x[1])).size,3);
  assert.ok(manifests.every(([length,sha])=>length<65536 && files.includes('= "'+sha+'"')));
});
