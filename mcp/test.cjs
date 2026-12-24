'use strict';

const {test,before,after}=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path');
const fs=require('node:fs');
const {Client}=require('@modelcontextprotocol/sdk/client/index.js');
const {StdioClientTransport}=require('@modelcontextprotocol/sdk/client/stdio.js');
const manifest=require('./manifest.json');
const client=new Client({name:'which-gguf-test',version:'1.0.0'});
const entry=process.env.MCP_TEST_FILE || path.resolve(__dirname,'../dist/which-gguf-mcp.cjs');
const serverArgs=Number(process.versions.node.split('.')[0])>=24 ?
  ['--permission','--allow-fs-read='+entry,entry] : [entry];
const transport=new StdioClientTransport({command:process.execPath,args:serverArgs,env:{NODE_ENV:'production'}});
const budget={memory:16,reserve:3,ctx:131072};
const first={repo:'unsloth/Qwen3-4B-Instruct-2507-GGUF',quant:'Q4_K_M'};
const second={repo:'unsloth/Qwen3.5-4B-GGUF',quant:'Q4_K_M'};
const call=(name,args)=>client.callTool({name,arguments:args});
const result=async (name,args) => {
  const response=await call(name,args);
  assert.ok(!response.isError,response.content[0].text);
  assert.deepEqual(JSON.parse(response.content[0].text),response.structuredContent);
  return response.structuredContent;
};

before(async () => {await client.connect(transport);});
after(async () => {await client.close();});
test('the offline bundle includes notices for each embedded package', () => {
  const bundle=fs.readFileSync(entry,'utf8');
  const imports=new Set([...bundle.matchAll(/^\/\/ (?:.*\/)?node_modules\/((?:@[^/]+\/)?[^/]+)\//gm)].map(m=>m[1]));
  for (const n of Object.keys(require('./package.json').dependencies)) assert.ok(imports.has(n),n);
  for (const name of imports) {
    const dir=path.join(__dirname,'node_modules',name);
    const pkg=JSON.parse(fs.readFileSync(path.join(dir,'package.json'),'utf8'));
    const license=fs.readFileSync(path.join(dir,'LICENSE'),'utf8');
    assert.ok(bundle.includes((name+'@'+pkg.version+'\n'+license).replace(/^/gm,'// ')),name);
  }
});
test('the offline bundle registers the same read-only tools as the manifest',async () => {
  assert.equal(client.getServerVersion().version,manifest.version);
  const {tools}=await client.listTools();
  assert.deepEqual(tools.map(t=>t.name),manifest.tools.map(t=>t.name));
  for (const t of tools) {
    assert.equal(t.annotations.readOnlyHint,true);
    assert.equal(t.annotations.openWorldHint,false);
    assert.equal(t.annotations.destructiveHint,false);
    assert.equal(t.inputSchema.type,'object');
  }
});
test('search returns a real build per distinct model and honors an exact file filter',async () => {
  const search=await result('search_gguf',{...budget,ctx:32768,query:'Qwen3.5 9B',quant:'q4_k_m'});
  assert.ok(search.matching_models>=1);
  assert.equal(search.results[0].quant,'Q4_K_M');
  assert.equal(new Set(search.results.map(r=>r.model)).size,search.results.length);
  assert.ok(search.results.every(r=>r.spare_bytes>=0));
  const none=await result('search_gguf',{...budget,query:'absent-model-xyz'});
  assert.equal(none.matching_models,0);
});
test('check both sides of the memory limit and give a reproducible shared setup',async () => {
  const response=await result('compare_gguf',{...budget,builds:[first,second]});
  const [a,b]=response.results;
  assert.equal(a.planned,'20.43 GiB');
  assert.equal(a.status,'over');
  assert.equal(a.command,null);
  assert.ok(a.total_bytes_by_cache.q8_0<response.available_bytes);
  assert.equal(a.longest_fit_tokens,65536);
  assert.equal(b.planned,'6.75 GiB');
  assert.equal(b.status,'fits');
  assert.ok(b.command.includes('--revision '+b.revision));
  assert.deepEqual(new URLSearchParams(new URL(response.url).hash.slice(1)).getAll('pin'),
    [first,second].map(r=>r.repo+':'+r.quant));
  const switched=await result('compare_gguf',{...budget,kv:'q8_0',builds:[first]});
  assert.equal(switched.results[0].planned,'12.00 GiB');
  assert.equal(switched.results[0].total_bytes,a.total_bytes_by_cache.q8_0);
});
test('check all shards, distinguish unavailable context, and describe mixed encodings',async () => {
  const split={repo:'unsloth/Qwen4-35B-A3B-GGUF',quant:'UD-Q4_K_M'};
  const r=await result('compare_gguf',{...budget,ctx:32768,memory:96,builds:[split]});
  assert.equal(r.results[0].files.length,2);
  assert.ok(r.results[0].files.every(f=>r.results[0].command.includes(f.path)));
  const mix=await result('gguf_tensor_types',split);
  assert.ok(mix.storage.some(x=>x.encoding==='IQ4_NL'));
  assert.equal(mix.storage.reduce((n,r)=>n+r.bytes,0)+mix.header_and_padding_bytes,r.results[0].file_bytes);
  const unavailable=await result('compare_gguf',{...budget,ctx:262144,builds:[{...first,repo:'Qwen/Qwen2.5-1.5B-Instruct-GGUF'}]});
  assert.equal(unavailable.results[0].status,'unavailable');
  assert.equal(unavailable.results[0].command,null);
});
test('invalid budgets, windows, duplicates and unknown repositories fail explicitly',async () => {
  for (const invalid of [{reserve:16},{ctx:129000},{kv:'invalid'},{builds:[first,first]},
    {builds:[{repo:'nobody/missing',quant:'Q4_K_M'}]},{builds:[{...first,quant:'bad;command'}]}]) {
    const response=await call('compare_gguf',{...budget,builds:[first],...invalid});
    assert.equal(response.isError,true);
  }
});
test('the offline vision tool checks all projectors and pins both publishers',async () => {
  const args={memory:32,reserve:2,ctx:32768,repo:'unsloth/Qwen4-35B-A3B-GGUF',quant:'UD-Q3_K_XL'};
  const data=await result('compare_gguf_vision',args);
  assert.equal(data.files.length,2);
  assert.equal(data.results.length,5);
  const [a,b]=data.results;
  assert.equal(a.total_bytes,32181144608);
  assert.equal(a.vision_delta_bytes,751997184);
  assert.equal(a.status,'tight');
  assert.equal(b.status,'over');
  assert.equal(b.command,null);
  assert.ok(a.command.includes('--revision '+a.projector.revision));
  assert.ok(a.command.includes('--revision '+data.revision));
  assert.ok(a.url.includes('vision.html#'));
  assert.ok(a.url.includes(a.projector.sha256));
  const smaller=await result('compare_gguf_vision',{...args,image_max_tokens:256});
  assert.equal(smaller.results[1].status,'tight');
  assert.ok(smaller.results[1].command.includes('--image-max-tokens 256'));
  for (const invalid of [{device:'gpu'},{image_max_tokens:1000},first]) {
    const response=await call('compare_gguf_vision',{...args,...invalid});
    assert.equal(response.isError,true);
  }
});
test('MTP distinguishes one missing block, one embedded block and three separate drafts',async () => {
  const name='compare_gguf_mtp';
  const q={...budget,ctx:32768,repo:'ggml-org/Qwen3.5-0.8B-GGUF',quant:'Q8_0'};
  const embedded=await result(name,q);
  assert.equal(embedded.mtp,'embedded');
  const [one]=embedded.results;
  assert.equal(one.mtp_delta_bytes,89953088);
  assert.equal(one.extra_download_bytes,0);
  assert.equal(one.draft,null);
  assert.doesNotMatch(one.command,/ -md /);
  assert.match(one.command,/--spec-type draft-mtp/);
  const missing=await result(name,{...q,quant:'Q4_0'});
  assert.equal(missing.mtp,'unconfirmed');
  assert.deepEqual(missing.results,[]);
  const g={...q,repo:'ggml-org/gemma-4-E2B-it-GGUF',quant:'Q4_0'};
  const pairs=await result(name,g);
  assert.equal(pairs.mtp,'separate');
  assert.equal(pairs.results.length,3);
  assert.equal(pairs.results[0].mtp_delta_bytes,43583616);
  assert.equal(pairs.results[0].total_bytes,3108071712);
  const large=await result(name,{...g,ctx:131072});
  assert.equal(large.results[0].total_bytes,3737807136);
  for (const p of pairs.results) {
    assert.ok(p.command.includes(' -md ') && p.command.includes(p.draft.path));
    assert.equal(p.command.split('--revision '+pairs.revision).length,3);
    assert.equal(p.total_bytes,p.model_bytes+p.context_bytes+p.compute_bytes);
    assert.equal(p.total_bytes,p.mtp_off_bytes+p.mtp_delta_bytes);
    const hash=new URLSearchParams(new URL(p.url).hash.slice(1));
    assert.equal(hash.get('draft'),p.draft.path);
    assert.equal(hash.get('ctx'),'32768');
  }
  const exact=await result(name,{...g,draft_file:pairs.results[1].draft.sha256,draft_max:4});
  assert.equal(exact.results.length,1);
  assert.match(exact.results[0].command,/--spec-draft-n-max 4/);
  const over=await result(name,{...g,memory:4,reserve:2});
  assert.ok(over.results.every(r=>r.command===null && r.status==='over'));
  for (const invalid of [{draft_file:'absent.gguf'},{draft_max:3},{ctx:262144},{device:'gpu'},{reserve:16}]) {
    assert.equal((await call(name,{...g,...invalid})).isError,true);
  }
});

test('context limits scan all cache pairs and preserve the requested length',async () => {
  const name='gguf_context_limit';
  const base={repo:'unsloth/Muse-Glimmer-1.5-30B-GGUF',quant:'UD-IQ3_XXS',memory:16,reserve:3};
  const all=await result(name,base);
  assert.equal(all.requested_tokens,null);
  assert.equal(all.grid_max_tokens,262144);
  assert.equal(all.file_limit_tokens,1048576);
  assert.equal(all.results.length,9);
  assert.equal(all.results[0].max_tokens,51968);
  assert.equal(all.results[0].context_tokens,51968);
  assert.equal(new URLSearchParams(new URL(all.url).hash.slice(1)).has('ctx'),false);
  for (const row of all.results) {
    assert.equal(row.total_bytes,all.model_bytes+row.context_bytes+row.compute_bytes+row.output_bytes);
    assert.equal(row.spare_bytes,all.available_bytes-row.total_bytes);
    assert.equal(row.fits,true);
    assert.equal(row.command.includes(' -c '+row.max_tokens+' '),true);
  }
  const opts={...base,kv:'q8_0:q4_0',ctx:6321};
  const chat=await result(name,opts);
  assert.equal(chat.results.length,1);
  const [a]=chat.results;
  assert.equal(chat.requested_tokens,6321);
  assert.equal(a.context_tokens,6400);
  assert.equal(a.total_bytes,13238286112);
  assert.equal(a.max_tokens,133376);
  assert.equal(a.context_bytes_per_token,5408);
  assert.deepEqual(a.slope_interval,[6400,6656]);
  assert.match(a.command,/^llama-cli --offline .* -c 6400 .* -ctk q8_0 -ctv q4_0 -np 1$/);
  const params=new URLSearchParams(new URL(chat.url).hash.slice(1));
  assert.equal(params.get('pair'),opts.kv);
  assert.equal(params.get('ctx'),'6400');
  assert.equal(params.get('repo'),opts.repo);
  const [lib]=(await result(name,{...opts,mode:'library'})).results;
  assert.equal(lib.max_tokens,120832);
  assert.equal(lib.total_bytes,13310256128);
  assert.equal(lib.output_bytes,0);
  assert.equal(lib.copied_logits_bytes,0);
  assert.equal(lib.command,null);
  assert.equal(a.output_bytes,808192);
  assert.equal(a.min_corpus_tokens,null);
  const [tooBig]=(await result(name,{...opts,mode:'batch'})).results;
  assert.equal(tooBig.max_tokens,null);
  assert.equal(tooBig.command,null);
  const batch=await result(name,{...opts,mode:'batch',memory:20});
  const [b]=batch.results;
  assert.equal(b.max_tokens,11008);
  assert.equal(b.context_bytes,a.context_bytes);
  assert.equal(batch.vocab_tokens,202048);
  assert.equal(b.output_bytes,413794304);
  assert.equal(b.min_corpus_tokens,12800);
  assert.equal(b.copied_logits_bytes,2586214400);
  assert.equal(b.logits_capacity_bytes,5172428800);
  assert.equal(b.total_bytes,16310264832);
  assert.match(b.command,/^llama-perplexity --offline .* -f "\$CORPUS" --chunks 1$/);
  const over=await result(name,{...opts,ctx:133633});
  assert.equal(over.results[0].max_tokens,133376);
  assert.equal(over.results[0].fits,false);
  assert.equal(over.results[0].command,null);
});
test('context limits handle all-over, split builds, restricted pairs and invalid inputs',async () => {
  const name='gguf_context_limit';
  const split={memory:32,reserve:3,repo:'unsloth/Qwen4-35B-A3B-GGUF',quant:'UD-Q4_K_M'};
  const none=await result(name,split);
  assert.equal(none.files.length,2);
  assert.ok(none.results.every(r=>!r.fits && r.spare_bytes<0 && r.command===null && r.max_tokens===null));
  assert.equal(none.results[0].context_tokens,2048);
  const enough=await result(name,{...split,memory:48,ctx:32769});
  assert.ok(enough.results[0].command.includes(enough.files[0].path.split('/').at(-1)));
  assert.equal(enough.results[0].context_tokens,33024);
  const glm={...split,repo:'unsloth/GLM-4.7-Flash-GGUF',quant:'UD-TQ1_0'};
  assert.equal((await result(name,glm)).results.length,3);
  for (const bad of [{ctx:202753},{ctx:2047},{ctx:2048.5},{memory:4.125},{reserve:32},{device:'gpu'},
      {mode:'server'},{kv:'invalid'},{kv:'q4_0:f16'},{repo:'unknown/absent'}]) {
    assert.equal((await call(name,{...glm,...bad})).isError,true);
  }
});

test('separate chat allocations follow the complete build digest',async () => {
  for (const [owner,quant,compute] of [['ggml-org','Q8_0',15808576],['ggml-org','BF16',15808576],['unsloth','Q8_0',10491968]]) {
    const input={repo:owner+'/Qwen3.5-0.8B-GGUF',quant,memory:12,reserve:3,kv:'f16',ctx:2048};
    for (const mode of ['chat','batch','library']) {
      const out=await result('gguf_context_limit',{...input,mode});
      assert.equal(out.build_specific,owner==='ggml-org');
      const [row]=out.results;
      assert.equal(row.context_bytes,45367296);
      assert.equal(row.compute_bytes,mode==='chat'?compute:130292256);
    }
  }
});

const ink={vram:7,ram:20,repo:'unsloth/Inkling-2-Mini-GGUF',quant:'UD-IQ4_XS'};
test('offload checks use two budgets, the measured GPU delta and exact user settings',async()=>{
  const report=await result('gguf_moe_split',ink);
  const x=report.results[0];
  assert.equal(report.within_budgets,1);
  assert.equal(x.requests.length,9);
  assert.equal(x.largest_clean_fit_mib,4096);
  assert.equal(x.selected.device_bytes,6457671936);
  assert.equal(x.selected.host_bytes,15115240576);
  assert.match(x.flags,/--cpu-moe --no-repack --moe-cache-mib 4096/);
  assert.match(x.check_command,/--moe-cache-mib 0,4096 --json/);
  assert.match(x.url,/moe\/index.html#repo=unsloth\/Inkling-2-Mini-GGUF&quant=UD-IQ4_XS/);
  assert.equal(x.selected.device_change_bytes,x.selected.device_bytes-x.requests[0].device_bytes);
  const fixed=await result('gguf_moe_split',{...ink,cache_mib:5120});
  assert.equal(fixed.within_budgets,0);
  assert.equal(fixed.results[0].flags,null);
  assert.ok(fixed.results[0].selected.spare_vram_bytes<0);
  const small=await result('gguf_moe_split',{...ink,ram:10});
  assert.equal(small.within_budgets,0);
  assert.equal(small.results[0].largest_clean_fit_mib,null);
  assert.ok(small.results[0].selected.spare_ram_bytes<0);
});
test('expert search rejects non-MoE files, ambiguous requests and unsupported settings',async()=>{
  for (const extra of [{...first},{query:'test'},{kv:'q2'},{ctx:131072},{cache_mib:127},{ram:-1},{repo:undefined}]) {
    const bad=await call('gguf_moe_split',{...ink,...extra});
    assert.equal(bad.isError,true);
  }
  const search=await result('gguf_moe_split',{vram:7,ram:20,limit:8});
  assert.equal(search.within_budgets,296);
  assert.equal(search.results.length,8);
  assert.ok(search.results.every(r=>r.selected.within_budgets && !r.requests));
  const other=await result('gguf_moe_split',{vram:7,ram:20,query:'Inkling 2 IQ4_XS'});
  assert.ok(other.results.some(r=>r.quant===ink.quant));
});
test('the Mac comparison adds both pools and handles both reference versions offline',async () => {
  const target={repo:'ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF',quant:'MXFP4'};
  const s={memory:54,reserve:4,ctx:32768,kv:'q8_0',device:'mac'};
  const r=await result('compare_gguf',{...s,builds:[target,first]});
  assert.equal(r.llama_cpp,null);
  assert.match(r.estimate,/Apple M3/);
  const [big,small]=r.results;
  assert.equal(big.llama_build,13638);
  assert.equal(small.llama_build,13368);
  assert.equal(big.total_bytes,51290*2**20);
  assert.equal(big.status,'over');
  assert.equal(big.command,null);
  for (const p of r.results) {
    assert.equal(p.total_bytes,p.model_bytes+p.context_bytes+p.compute_bytes+p.rounding_bytes);
    assert.equal(p.total_bytes,p.metal_bytes+p.host_bytes+2*2**20);
    assert.ok(p.total_bytes > p.plan_bytes && p.total_bytes - p.plan_bytes <= 2*2**20);
    assert.equal(p.plan_minus_chat_bytes,p.plan_bytes-p.chat_bytes);
    assert.equal(p.spare_bytes,50*2**30-p.total_bytes);
    assert.ok(p.llama_cpp.length===40 && p.cpu_total_bytes>0);
  }
  const fine=await result('compare_gguf',{...s,memory:54.25,builds:[target]});
  assert.equal(fine.results[0].status,'tight');
  assert.ok(fine.results[0].command.endsWith('-ngl all -dev MTL0 -t 2'));
});
