'use strict';

const {test,before,after}=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path');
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
