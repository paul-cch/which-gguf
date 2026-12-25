const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {webcrypto, createHash} = require('node:crypto');
const {spawnSync} = require('node:child_process');
const P = require('../docs/loyal-puli-1-5/plan.js');
const data = require('../docs/loyal-puli-1-5/results.json');
const Fit = require('../docs/engine.js');

test('packed CUDA cache matches the first prefill step with the pinned Puli 1.5 files', () => {
  const proof = require('../tools/puli/context/results.json');
  const model = proof.cases.find(x => x.release === '1.5');
  assert.equal(model.results.length,5);
  for (const row of model.results) {
    const b = P.cuda(model.prompt_tokens,row.reply_cap);
    assert.equal(b.positions,row.total_positions);
    assert.equal(b.bytes,row.full_kv_bytes);
    assert.equal(b.bytes+b.saved,13*2**30);
    assert.equal(b.above,row.total_positions>131072);
  }
  const clipped = P.cuda(1048575,512);
  assert.equal(clipped.clipped,true);
  assert.equal(clipped.reply,1);
  assert.equal(P.cuda(131071,1).above,false);
  for (const [n,cap] of [[0,1],[1,-1],[157,0],[1048576,1],[1,1048577],[1,1.5],[1.5,2],[1,NaN],[1,Infinity],[1,'1;echo'],['2',1]]) {
    assert.throws(()=>P.cudaCommand(n,cap));
  }
});

test('CUDA example only offers a capped command within the advertised window', () => {
  for (const [n,cap] of [[157,512],[157,130915],[100,4096],[131071,1]]) {
    const cmd = P.cudaCommand(n,cap);
    assert.equal(spawnSync('bash',['-n'],{input:cmd}).status,0);
    assert.match(cmd,/Powered by Loyal Puli 1\.5 by Loyal/);
    assert.ok(cmd.endsWith(' --max-tokens '+cap));
    assert.equal(cmd.includes('--file prompt.txt'),n!==157);
    assert.equal(cmd.includes('Why does ice float?'),n===157);
  }
  for (const n of [512,2048,130560]) {
    for (const step of [128,1024,2048]) {
      const cmd = P.cudaCommand(n,512,step,true);
      assert.ok(cmd.endsWith('--file puli-'+n+'.txt --strength low --prefill '+step+' --max-tokens 512'));
      assert.equal(spawnSync('bash',['-n'],{input:cmd}).status,0);
    }
  }
  for(const params of [[512,1,'128',true],[512,1,1.5,true],[512,1,1024,'x'],[513,1,1024,true]]) {
    assert.throws(()=>P.cudaCommand(...params));
  }
  for (const [n,cap] of [[157,null],[157,130916],[1048575,1]]) {
    assert.equal(P.cudaCommand(n,cap),'');
  }
});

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

test('chunk replay matches actual Stream.advance calls for exact-length prompts', () => {
  const traces = require('../tools/puli/context/trace-results.json');
  const keys = require('../tools/puli/context/prompts.json');
  let layers = 0, checks = 0;
  for (const trace of traces) {
    const n = trace.prompt_tokens;
    if (keys[n]) assert.equal(keys[n].prompt_sha256,trace.prompt_sha256);
    if (n === 1048576) {
      assert.equal(trace.cuda_reply_tokens,0);
      assert.throws(()=>P.prefill(n,2048));
      continue;
    }
    const plan = P.cuda(n,512);
    assert.equal(plan.reply,trace.cuda_reply_tokens);
    assert.equal(trace.mlx_reply_tokens,Math.min(512,Math.max(131072-n,0)));
    if (trace.meta_trace) {
      assert.equal(trace.meta_trace.full_kv_bytes,plan.bytes);
      assert.equal(trace.meta_trace.layers,52);
      layers++;
    }
    for (const measured of trace.chunk_trace) {
      assert.equal(P.prefill(n,measured.prefill),measured.step_tokens);
      checks++;
    }
  }
  assert.equal(layers,6);
  assert.equal(checks,27);
  for (const n of [1,128,1023,1024,1025,2047,2048,2049,4095,4096,4097,1048575]) {
    for (const step of [128,1024,2048]) {
      let total = 0;
      for(let pos=0;pos<n;pos+=step) total += pos%2048+Math.min(step,n-pos);
      assert.equal(P.prefill(n,step),total);
    }
  }
  for(const arg of [[0,1024],[-1,128],[513.1,128],[1000000,256],[512,'128']]) {
    assert.throws(()=>P.prefill(...arg));
  }
});

test('each Loyal build uses its own measured budgets, folder, credit and immutable download', () => {
  const src = require('../data/puli-1.5-loyal.json');
  assert.equal(data.revision,src.revision);
  const known = src.files.filter(item=>item.kind !== 'TQ1_G');
  assert.deepEqual(P.official,known.map(item=>item.kind));
  const csv = fs.readFileSync(require.resolve('../data/puli-1.5-loyal-memory.csv'),'utf8');
  const rows = csv.trim().split('\n').slice(1);
  assert.equal(rows.length,84);
  for (const line of rows) {
    const [layout,kv,ctx,weights,cache,compute,,total] = line.split(',');
    const s = {...P.defaults,layout,kv,ctx:Number(ctx)};
    const b = P.budget(s,data);
    assert.deepEqual([b.weights,b.kv,b.compute,b.plan],[+weights,+cache,+compute,+total]);
    const exact = {...s,ram:b.plan/P.unit+s.reserve};
    assert.equal(P.budget(exact,data).margin,0);
    assert.equal(P.budget({...exact,ram:exact.ram-1/P.unit},data).margin,-1);
    assert.deepEqual(P.parse('#'+new URLSearchParams(exact)),{state:exact,invalid:[]});
    const cmd = P.command(s,data);
    const ref = known.find(item=>item.kind===layout);
    assert.ok(cmd.includes('hf download '+src.repo+' '+ref.path+' --revision '+src.revision+' --local-dir Loyal-GGUF'));
    assert.ok(cmd.includes(ref.sha256+'  Loyal-GGUF/'+ref.path));
    assert.ok(cmd.includes('llama-cli -m Loyal-GGUF/'+ref.path));
    assert.ok(cmd.includes('Powered by Loyal Puli 1.5 by Loyal'));
    assert.ok(cmd.includes('-c '+ctx+' -fa on'));
    assert.ok(cmd.includes('-ctk '+kv+' -ctv '+kv));
    assert.doesNotMatch(cmd,/Puli-GGUF|paulccg|puli-server|undefined/);
  }
  for (const item of known) {
    const layout = item.kind;
    for (const files of ['download','folder']) for (const run of ['chat','check']) {
      const flags = {...P.defaults,layout,files,run};
      const cmd = P.command(flags,data);
      assert.equal(spawnSync('bash',['-n'],{input:cmd}).status,0);
      assert.equal(cmd.includes('hf download'),files==='download');
      assert.equal(cmd.includes('llama-cli'),run==='chat');
      assert.equal(cmd.includes(item.sha256),true);
      assert.throws(()=>P.command(flags,{...data,revision:"'"}));
    }
    assert.throws(()=>P.command({...P.defaults,layout,run:'api'},data));
    assert.throws(()=>P.command({...P.defaults,layout,files:'cache'},data));
    const s=P.parse('#layout='+layout+'&files=cache&run=api');
    assert.equal(s.state.run,'check');
    assert.equal(s.state.files,'folder');
    assert.equal(s.invalid.length,2);
  }
  assert.equal(new Set(src.files.map(f=>f.prefix_sha256)).size,3);
  assert.equal(new Set(data.signatures.map(t=>t[0]+' '+t[1])).size,18);
});

test('identification distinguishes three equal GGUF prefixes by file size', async () => {
  const sample = require('../data/puli-1.5-loyal.json').files.slice(1,4);
  const digest = Buffer.from(sample[0].prefix_sha256,'hex');
  const mock = {subtle:{async digest(alg,buf) {
    assert.equal(alg,'SHA-256');
    assert.equal(buf.byteLength,65536);
    return digest;
  }}};
  for (const item of sample) {
    const file = {size:item.bytes,slice:()=>new Blob([Buffer.alloc(65536)])};
    assert.deepEqual(await P.identify(file,data,mock),
      {release:'1.5',layout:'loyal',kind:item.kind,prefixOnly:true});
  }
});

test('TQ1_G uses all 63 chat estimates, including mixed KV, and preserves them in links', () => {
  const csv = fs.readFileSync(require.resolve('../tools/puli/ternary/memory.csv'),'utf8');
  const seen = new Set();
  for (const row of csv.trim().split('\n').slice(1)) {
    const [k,v,ctx,w,c,tmp,total,fit,second] = row.split(',');
    const kv = k === v ? k : k+':'+v;
    const s = {...P.defaults,layout:'TQ1_G',kv,ctx:Number(ctx),run:'api'};
    seen.add(kv+'-'+ctx);
    assert.deepEqual(P.parse('#'+new URLSearchParams(s)),{state:s,invalid:[]});
    const b = P.budget(s,data);
    assert.deepEqual([b.weights,b.kv,b.compute,b.plan,b.target],[+w,+c,+tmp,+total,+total]);
    assert.equal(+w + +c + +fit,+second);
    const exact = {...s,ram:b.plan/P.unit+s.reserve};
    assert.equal(P.budget(exact,data).margin,0);
    assert.equal(P.budget({...exact,ram:exact.ram-1/P.unit},data).margin,-1);
    const cmd = P.command(s,data);
    assert.ok(cmd.includes('CTX='+ctx+' KV='+kv+' python3 -I'));
    assert.ok(cmd.includes('CTX='+ctx+' KV='+kv+' PORT=8123 MODEL='));
    assert.ok(cmd.endsWith('/puli --server'));
    if (k !== v) for (const layout of ['packed','gguf',...P.official]) {
      const bad = {...s,layout,run:'chat'};
      assert.throws(()=>P.command(bad,data));
      const parsed = P.parse('#'+new URLSearchParams(bad));
      assert.deepEqual(parsed.invalid,['kv']);
      assert.equal(parsed.state.kv,'f16');
    }
  }
  assert.equal(seen.size,63);
  assert.equal(P.mixed.length,6);
});

test('TQ1_G pins the installer, GGUF, archive and notebook, and keeps previously downloaded files', () => {
  const setup = fs.readFileSync(require.resolve('../tools/puli/ternary/setup_puli.py'));
  const book = JSON.parse(fs.readFileSync(require.resolve('../tools/puli/ternary/quickstart.ipynb'),'utf8'));
  const ref = require('../data/puli-1.5-loyal.json').files.find(i=>i.kind==='TQ1_G');
  const digest = createHash('sha256').update(setup).digest('hex');
  assert.equal(data.installer,digest);
  assert.equal(data.official.TQ1_G.sha256,ref.sha256);
  for (const value of [ref.sha256,ref.path,data.revision,'puli-tq1g-v1.0.0','puli-tq1g-linux-avx2']) {
    assert.ok(setup.includes(value),value);
  }
  const installer = setup.toString().split('def main():')[0].split('\n').slice(1).join('\n')
    .replace('import argparse\n','').replace('import urllib.error\n','');
  assert.ok(book.cells.some(c=>c.source.join('').includes(installer)));
  assert.ok(book.cells.filter(c=>c.cell_type==='code').every(c=>!c.outputs.length&&c.execution_count===null));
  for (const files of ['download','folder']) for (const run of ['chat','api','check']) {
    const s = {...P.defaults,layout:'TQ1_G',ctx:4096,kv:'q8_0:q4_0',files,run};
    const cmd = P.command(s,data);
    assert.equal(spawnSync('bash',['-n'],{input:cmd}).status,0);
    assert.equal(cmd.includes('--weights'),files==='download');
    assert.equal(cmd.includes('--existing ./Loyal-GGUF/'+ref.path),files==='folder');
    assert.equal(cmd.includes('MODEL='),run!=='check');
    assert.equal(cmd.includes(' --server'),run==='api');
    assert.equal(cmd.includes('PORT=8123'),run==='api');
    assert.ok(cmd.includes(digest+'  setup-puli-1.0.0.py'));
    assert.ok(cmd.includes('puli-tq1g-v1.0.0/setup_puli.py'));
    assert.doesNotMatch(cmd,/hf download|llama-cli|puli-server|undefined/);
    for (const name of ['installer','revision']) assert.throws(()=>P.command(s,{...data,[name]:'0'.repeat(64)}));
    assert.throws(()=>P.command(s,{...data,official:{TQ1_G:{sha256:"'"}}}));
  }
  for (const entry of ['kv=q8_0:q8_0','kv=q4_0%3Bpwd','ctx=1000000','files=cache','run=api&run=chat','kv=q4_0%0A','ctx=4096%20%26']) {
    const parsed=P.parse('#layout=TQ1_G&'+entry);
    assert.equal(parsed.invalid.length,1,entry);
    assert.ok(P.validate(parsed.state));
    assert.doesNotMatch(P.command(parsed.state,data),/pwd/);
  }
});

test('TQ1_G can check the CPU and print a plan with no weights', () => {
  for (const files of ['folder','download']) {
    const s = {...P.defaults,files,layout:'TQ1_G',run:'plan',ctx:131072,kv:'q8_0:f16'};
    const cmd = P.command(s,data);
    assert.deepEqual(P.parse('#'+new URLSearchParams(s)),{state:s,invalid:[]});
    assert.match(cmd,/CTX=131072 KV=q8_0:f16 python3 -I setup-puli-1\.0\.0\.py$/);
    assert.doesNotMatch(cmd,/--weights|--existing|\.gguf|--server|MODEL=/);
    assert.equal(spawnSync('bash',['-n'],{input:cmd}).status,0);
    for (const layout of ['packed','gguf',...P.official]) {
      assert.throws(()=>P.command({...s,layout,kv:'f16'},data));
      assert.equal(P.parse('#layout='+layout+'&run=plan').state.run,'check');
    }
  }
});
