'use strict';

// The bundled inputs are the public browser snapshot. No shell, model access or HTTP transport.
const { McpServer } = require('@modelcontextprotocol/sdk/server/mcp.js');
const { StdioServerTransport } = require('@modelcontextprotocol/sdk/server/stdio.js');
const { z } = require('zod');
const Fit = require('../docs/engine.js');
const index = Fit.catalog(require('../docs/catalog.json'));
const metal = typeof METAL_ARCHIVE === 'string' ? Buffer.from(METAL_ARCHIVE,'base64') :
  require('node:fs').readFileSync(__dirname+'/../docs/apple-metal.json.gz');
index.attachMetal(JSON.parse(require('node:zlib').gunzipSync(metal)));
const types = require('../docs/tensor-types.json');
const { version } = require('./package.json');
const server = new McpServer({name:'which-gguf',version});
const base = 'https://paulccg-which-gguf.static.hf.space/';
const annotations = {readOnlyHint:true,destructiveHint:false,idempotentHint:true,openWorldHint:false};
const repo = z.string().regex(/^[\w.-]+\/[\w.-]+$/).max(160).describe('Publisher/repository, including the GGUF suffix.');
const quant = z.string().regex(/^[\w-]+$/).max(36).describe('Exact file label, e.g. Q4_K_M or UD-Q4_K_M.');
const budget = {
  memory: z.number().min(1).max(2048).multipleOf(0.25).describe('Total GiB in ONE memory pool.'),
  reserve: z.number().min(0).max(2047.75).multipleOf(0.25).describe('GiB reserved for OS, other apps and overhead.'),
  ctx: z.union(Fit.contexts.map(n => z.literal(n))).describe('Context tokens, e.g. 32768 for 32K.'),
  kv: z.enum(Fit.caches).default('f16').describe('K and V cache encoding. Compression can affect quality.'),
  device: z.enum(Fit.devices).default('cpu').describe('Memory pool. Mac uses an Apple M3 Metal plan. GPU estimates use CPU buffers.'),
};
const normalize = s => s.toLowerCase().replace(/[-_ /.:]/g,'');
const byRepo = new Map([...index.repos].map(([name,s]) => [name.toLowerCase(),s]));
const gib = n => (n / Fit.GiB).toFixed(2) + ' GiB';
const error = text => ({isError:true,content:[{type:'text',text}]});
const reply = data => ({
  content:[{type:'text',text:JSON.stringify(data)}],
  structuredContent:data,
});
function lookup(ref) {
  const source = byRepo.get(ref.repo.toLowerCase());
  if (!source) return {issue:'Unknown repository. Use search_gguf to find an indexed name.'};
  const build = source.variants.find(b => b.quant === ref.quant.toUpperCase());
  if (!build) return {issue:'Choose a file label for ' + source.repo + ' from ' +
    source.variants.map(b => b.quant).join(', ') + '.'};
  return {source,build};
}
function options(s) {
  if (s.reserve >= s.memory) return null;
  return {memory:s.memory,reserve:s.reserve,ctx:s.ctx,kv:s.kv,device:s.device};
}
function setup(source,build,s) {
  const plan=index.plan(build,s);
  const choice={repo:source.repo,quant:build.quant};
  const result={
    ...choice, model:source.name, status:plan?.status || 'unavailable', file_bytes:Fit.size(build),
    ctx_limit:build.context_limit, parts:build.files.length, url:base+'#'+Fit.encode({...s,...choice}),
  };
  if (plan) Object.assign(result,{
    planned:gib(plan.total), total_bytes:plan.total, spare_bytes:plan.spare,
    model_bytes:plan.model ?? build.model_bytes, context_bytes:plan.state, compute_bytes:plan.work,
  });
  if (plan?.version) Object.assign(result,{
    reference:'Apple M3', llama_build:plan.version, llama_cpp:plan.commit, metal_bytes:plan.metal,
    plan_bytes:plan.planBytes, chat_bytes:plan.chatBytes, plan_minus_chat_bytes:plan.planBytes-plan.chatBytes,
    host_bytes:plan.host, rounding_bytes:plan.rounding, cpu_total_bytes:index.plan(build,{...s,device:'cpu'}).total,
  });
  return result;
}
function meta(s) {
  return {
    snapshot:index.data.snapshot, llama_cpp:s.device === 'mac' ? null : index.data.llama_cpp, ...s,
    available_bytes:Fit.available(s),
    estimate:s.device==='cpu' ? 'Planned CPU buffers. Peak RSS can differ.' :
      s.device==='mac' ? 'Apple M3. Add Metal and host totals plus 2 MiB for rounding. Check the llama.cpp revision on each row. Peak use can differ.' :
      'Rough estimate using CPU buffers. Check the actual offload backend and peak use separately.',
    limits:'One text sequence. No adapters, vision or draft models. The index does not score quality or speed.',
  };
}
server.registerTool('search_gguf',{
  title:'Find GGUF files that fit',
  description:'Search offline for models that fit one memory budget at a context length. Returns one common 4-bit or larger build per model by default, ordered by snapshot popularity.',
  inputSchema:{
    ...budget,
    query:z.string().max(120).default('').describe('Model or publisher, e.g. Qwen3.5-9B. Empty matches all.'),
    quant:quant.optional(),
    allow_sub4:z.boolean().default(false).describe('Include files below 4 bits. An exact label overrides this filter.'),
    limit:z.number().int().min(1).max(15).default(5),
  },annotations,
}, async args => {
  const s=options(args);
  if (!s) return error('Reserve must be less than the size of the memory pool.');
  const words=args.query.trim().split(/\s+/).map(normalize);
  const matches=[];
  for (const model of index.models) {
    const sources=model.sources.filter(r => words.every(term => normalize(model.name+' '+r.repo).includes(term)))
      .map(r => ({...r,variants:r.variants.filter(b => args.quant ?
        b.quant===args.quant.toUpperCase() : args.allow_sub4 || Fit.bitDepth(b.quant)>=4)}));
    const pick=index.summary(sources,s).recommended;
    if (pick) matches.push(setup(pick.source,pick.build,s));
  }
  return reply({...meta(s),matching_models:matches.length,results:matches.slice(0,args.limit)});
});
server.registerTool('compare_gguf',{
  title:'Check one to four GGUF builds',
  description:'Check exact GGUF builds, including over-budget files. Compare cache sizes and longest sampled context that fits. Returns pinned file hashes and a setup link. No downloads or commands run.',
  inputSchema:{...budget,builds:z.array(z.object({repo,quant})).min(1).max(4)},annotations,
},async args => {
  const s=options(args);
  if (!s) return error('Reserve must be less than the size of the memory pool.');
  const results=[], pins=[];
  for (const ref of args.builds) {
    const {source,build,issue}=lookup(ref);
    if (issue) return error(issue);
    const key=Fit.choiceKey(source,build);
    if (pins.includes(key)) return error('Choose distinct repository and weight label pairs.');
    pins.push(key);
    const row=setup(source,build,s);
    const alternatives=Fit.caches.map(kv => [kv,index.plan(build,{...s,kv})?.total ?? null]);
    const windows=Fit.contexts.filter(ctx => index.plan(build,s,ctx)?.spare>=0);
    results.push({...row,revision:source.revision,license_tag:source.license || null,files:build.files,
      total_bytes_by_cache:Object.fromEntries(alternatives),longest_fit_tokens:windows.at(-1) ?? null,
      command:row.spare_bytes>=0 ? Fit.command(source,build,s,true) : null,
    });
  }
  const {repo,quant}=results[0];
  return reply({...meta(s),results,url:base+'#'+Fit.encode({...s,repo,quant,pins}),
    command_note:'Commands are suggestions only. Running one downloads all listed shards and starts inference. Check model terms first.'});
});
server.registerTool('gguf_tensor_types',{
  title:'Inspect actual GGUF storage types',
  description:'Look up tensor types and byte shares for an exact indexed GGUF. Identify mixed precision behind a quantization label. Counts include all shards.',
  inputSchema:{repo,quant},annotations,
},async args => {
  const {source,build,issue}=lookup(args);
  if (issue) return error(issue);
  const {rows,bytes,count,overhead}=Fit.tensorSummary(types,source,build);
  return reply({
    snapshot:index.data.snapshot,repo:source.repo,revision:source.revision,quant:build.quant,
    tensor_bytes:bytes,tensors:count,file_bytes:Fit.size(build),header_and_padding_bytes:overhead,
    storage:rows.map(([encoding,size,elements,tensors])=>({
      encoding,bytes:size,elements,tensors,percent_of_tensor_bytes:Number((100*size/bytes).toFixed(4)),
    })),
    source:'https://huggingface.co/'+source.repo+'/tree/'+source.revision,
  });
});

const Vision = require('../docs/vision-core.js');
const vision = Vision.catalog(index,require('../docs/vision.json'));
server.registerTool('compare_gguf_vision',{
  title:'Compare vision files for a text GGUF',
  description:'Check a text build plus its matching mmproj files on CPU. Compare memory, added image buffers, disk space and pinned commands. Does not read images or run models.',
  inputSchema:{
    ...budget,device:z.literal('cpu').default('cpu'),repo,quant,
    image_max_tokens:z.union([0,256,512,1024,2048].map(n=>z.literal(n))).default(0)
      .describe('Maximum tokens per image. Zero keeps each model default. Only supported choices are returned.'),
  },annotations,
},async args => {
  const s=options(args);
  if (!s) return error('Reserve must be less than the size of the memory pool.');
  const {source,build,issue}=lookup(args);
  if (issue) return error(issue);
  const files=vision.byRepo.get(source.repo);
  if (!files) return error('No matching vision files are indexed for this text model.');
  const results=[];
  for (const f of files) {
    const cap=args.image_max_tokens===f.choices[0][0] ? 0 : args.image_max_tokens;
    if (!Object.hasOwn(f.choices,cap)) continue;
    const selection={...s,repo:source.repo,quant:build.quant,vision:f.sha256,cap};
    const p=vision.plan(selection);
    if (!p) continue;
    results.push({
      projector:{repo:f.repo,revision:f.revision,path:f.path,sha256:f.sha256,bytes:f.bytes},
      image_max_tokens:p.limit, image_max_override:cap, image_may_fill_context:p.nearLimit,
      batch:p.batch,microbatch:p.ub,
      planned:gib(p.total),status:p.status,total_bytes:p.total,spare_bytes:p.spare,
      file_bytes:p.disk,text_only_bytes:p.text,vision_delta_bytes:p.extra,
      projector_bytes:p.vision,model_bytes:build.model_bytes,context_bytes:p.state,compute_bytes:p.work,
      url:base+'vision.html#'+Vision.encode(selection),
      command:p.spare>=0 ? vision.command(selection) : null,
    });
  }
  if (!results.length) return error('No combined plan for this context, cache and image limit. Try the default limit or a shorter context.');
  results.sort((a,b)=>a.total_bytes-b.total_bytes);
  return reply({
    ...meta(s),repo:source.repo,revision:source.revision,quant:build.quant,files:build.files,
    mtmd:vision.data.mtmd,results,
    limits:'One CPU sequence. Image tokens use the text context. A matching width alone does not establish accuracy or backend support.',
    command_note:'Commands download all listed files and run inference. Review model terms and replace ./photo.jpg with your own image first.',
  });
});

const MTP = require('../docs/mtp/plan.js');
const mtp = require('../docs/mtp/plans.json');
if (mtp.schema!==1 || mtp.snapshot!==index.data.snapshot || mtp.llama_cpp!==index.data.llama_cpp) {
  throw Error('MTP and text snapshots differ.');
}
server.registerTool('compare_gguf_mtp',{
  title:'Check a GGUF for multi-token prediction',
  description:'Check a main GGUF for an embedded MTP block or a same-revision draft. Compare CPU RAM with drafting on and off and get a pinned llama-server command. Does not measure speed.',
  inputSchema:{
    ...budget,device:z.literal('cpu').default('cpu'),repo,quant,
    draft_max:z.union([1,2,4,8].map(n=>z.literal(n))).default(2).describe('Maximum draft tokens per step.'),
    draft_file:z.string().min(1).max(512).optional().describe('Select a separate draft by exact path or full SHA-256.'),
  },annotations,
},async args => {
  const s=options(args);
  if (!s) return error('Reserve must be less than the size of the memory pool.');
  const {source,build,issue}=lookup(args);
  if (issue) return error(issue);
  const src=mtp.sources.find(x=>x.repo===source.repo && x.revision===source.revision);
  const b=src?.builds.find(x=>x.quant===build.quant);
  if (!b) return error('Missing MTP inventory for this build.');
  const setup=MTP.choose(mtp,src,b,{...s,ram:s.memory,limit:args.draft_max});
  const url=selected=>base+'mtp/index.html#'+MTP.encode(selected);
  const response={
    ...meta(s),repo:src.repo,revision:src.revision,quant:b.quant,files:b.files,
    mtp:b.route,block_tensors:b.tensors,draft_max:args.draft_max,
    runtime:'llama-server b13638',
    limits:'One CPU slot, no repacking, text only. A successful memory plan does not establish speed, accuracy or weight compatibility.',
    command_note:'Review the model terms before running commands. They download files to a fresh folder and start a local server.',
  };
  if (!b.plans.length) {
    if (args.draft_file) return error('No matching separate draft in the indexed revision.');
    return reply({...response,results:[],url:url(setup),
      note:'No embedded NextN block or matching draft here. Other revisions or separate draft repositories may exist.'});
  }
  if (setup.ctx!==s.ctx) return error('No MTP plan at this context. Choose a shorter window.');
  const results=[];
  for (const option of b.plans) {
    const selected={...setup,option};
    const draft=MTP.draft(selected);
    if (args.draft_file && (!draft || ![draft.path,draft.sha256,...draft.aliases.split('|')].includes(args.draft_file))) continue;
    const d=MTP.delta(mtp,selected);
    const p=d.on;
    const launch=MTP.commands(mtp,selected);
    results.push({
      draft:draft ? {path:draft.path,sha256:draft.sha256,bytes:draft.bytes} : null,
      planned:gib(p.total),status:p.left<0?'over':p.left<Fit.GiB/2?'tight':'fits',
      total_bytes:p.total,spare_bytes:p.left,file_bytes:p.disk,mtp_off_bytes:d.off.total,
      mtp_delta_bytes:d.ram,mtp_weights_bytes:d.weights,extra_download_bytes:d.disk,
      model_bytes:p.model+p.head,context_bytes:p.state+p.draftState,compute_bytes:p.compute,
      url:url(selected),command:p.left<0 ? null : launch.download.split('\n').concat(launch.run).join(' && '),
    });
  }
  if (!results.length) return error('No matching separate draft in the indexed revision.');
  results.sort((a,b)=>a.total_bytes-b.total_bytes);
  return reply({...response,results});
});

const Context = require('../docs/context-length/context.js');
const contextPlans = Context.open(index.data,require('../docs/context-length/plans.json'));
server.registerTool('gguf_context_limit',{
  title:'Find the longest CPU context for one GGUF',
  description:'Find the largest llama.cpp context within a RAM budget, comparing every planned 256-token step for up to nine K/V cache pairs. Optionally check a specific length. Uses local CPU plans for one sequence.',
  inputSchema:{
    repo,quant,memory:budget.memory,reserve:budget.reserve,device:z.literal('cpu').default('cpu'),
    mode:z.enum(['chat','batch','library']).default('chat').describe('One chat output, batch scoring with stock llama-perplexity b13638, or library buffers alone.'),
    ctx:z.number().int().min(Context.first).max(Context.last).optional()
      .describe('Tokens to check, rounded up to 256. Omit for each pair’s longest fit.'),
    kv:z.enum(Context.order).optional().describe('Keys:values, e.g. q8_0:q4_0. A single format sets both. Omit to compare.'),
  },annotations,
},async args => {
  if (args.reserve>=args.memory) return error('Reserve must be less than the size of the memory pool.');
  const {source,build,issue}=lookup(args);
  if (issue) return error(issue);
  const {mode,ctx,kv,memory,reserve}=args;
  const rows=contextPlans(build,mode).filter(r=>!kv || r.kv===kv);
  if (!rows.length) return error('This model requires matching key and value formats.');
  const cap=rows[0].cap;
  if (ctx>cap) return error('This file has plans through '+cap+' tokens.');
  const n=ctx && Math.ceil(ctx/Context.step)*Context.step;
  const available=Fit.available(args);
  const file=build.files[0].path.split('/').at(-1);
  const results=rows.map(row=>{
    const {max,cheapest,gap}=Context.scan(row,available);
    const m=Context.at(row,n??max??cheapest);
    const fits=m.total<=available;
    const [key,value=key]=row.kv.split(':');
    return {
      key_type:key,value_type:value,max_tokens:max,noncontiguous_fit:gap,
      context_tokens:m.n,context_bytes:m.state,compute_bytes:m.compute,total_bytes:m.total,
      min_corpus_tokens:mode==='batch'?2*m.n:null,
      output_bytes:m.output,copied_logits_bytes:m.copied,logits_capacity_bytes:m.capacity,
      spare_bytes:available-m.total,fits,context_bytes_per_token:m.slope,slope_interval:m.interval,
      command:fits && mode!=='library' ? Context.command(file,row.kv,m.n,mode) : null,
    };
  });
  const url=Context.share(source,build,{ram:memory,keep:reserve,mode,kv:kv??'f16',n});
  return reply({
    repo:source.repo,revision:source.revision,quant:build.quant,model_bytes:build.model_bytes,files:build.files,
    mode,memory_gib:memory,reserve_gib:reserve,available_bytes:available,requested_tokens:ctx??null,
    build_specific:rows[0].specific,grid_max_tokens:cap,file_limit_tokens:build.context_limit,vocab_tokens:rows[0].vocab,results,url,
    snapshot:index.data.snapshot,llama_cpp:index.data.llama_cpp,
    limits:'CPU buffers for one text sequence. Actual peak RAM and answer quality can vary. A null maximum means no length fits. Without a requested length that row shows the smallest memory plan.',
    command_note:mode==='library'?'Excludes output and scoring memory. Use chat or batch for launch commands.' :
      'Run from the folder with all shards.'+(mode==='batch'?' Set CORPUS to a file with at least twice the selected context in tokens. The copied scores are counted once. Virtual capacity is twice as large.':''),
  });
});

// Load the embedded data on the first split request. The packaged server has
// no access to the filesystem beyond its own entry point.
const MoE = require('../docs/moe/plan.js');
let expertIndex;
function experts() {
  if (!expertIndex) {
    const raw = typeof MOE_ARCHIVE === 'string' ? Buffer.from(MOE_ARCHIVE,'base64') :
      require('node:fs').readFileSync(__dirname+'/../docs/moe/plans.json.gz');
    expertIndex = MoE.index(JSON.parse(require('node:zlib').gunzipSync(raw)));
  }
  return expertIndex;
}
function compactPlan(p) {
  if (!p) return null;
  return {requested_mib:p.mib, device_bytes:p.gpu, host_bytes:p.ram, spare_vram_bytes:p.spare,
    spare_ram_bytes:p.free, device_change_bytes:p.gain, within_budgets:p.fits, warning:p.warning||null};
}
server.registerTool('gguf_moe_split',{
  title:'Split an MoE model across VRAM and RAM',
  description:'Search offline for GGUF builds with routed experts in RAM. Provide available VRAM and RAM after reserves. Use repo and quant together for every tested cache size for one file, including over-budget rows.',
  inputSchema:{
    vram:z.number().min(0).max(4096).describe('Available GiB on one discrete GPU after reserves.'),
    ram:z.number().min(0).max(4096).describe('Available GiB of system RAM after reserves.'),
    ctx:z.union(MoE.contexts.map(n=>z.literal(n))).default(32768),
    kv:z.enum(MoE.types).default('f16'),
    cache_mib:z.union([z.literal('auto'),...MoE.sizes.map(n=>z.literal(n))]).default('auto')
      .describe('Expert cache request in MiB. Auto picks the largest fit without a cache warning.'),
    query:z.string().max(120).optional().describe('Search by name, publisher or file label.'),
    repo:repo.optional(), quant:quant.optional(),
    limit:z.number().int().min(1).max(20).default(5),
  },annotations,
},async args=>{
  const catalog=experts();
  const exact=!!args.repo;
  if (exact!==!!args.quant || (exact && args.query)) return error('Choose a search query or both repo and quant.');
  const s={ctx:args.ctx,kv:args.kv,ram:args.ram,vram:args.vram,cache:args.cache_mib};
  let files;
  if (exact) {
    const {source,build,issue}=lookup(args);
    if (issue) return error(issue);
    const file=catalog.files.get(Fit.choiceKey(source,build));
    if (!file) return error('This build has no indexed routed expert tensors. Use compare_gguf for its memory plan.');
    files=[file];
  } else {
    files=MoE.filter(MoE.alternatives(catalog,s),args.query||'',true).map(r=>r.file);
  }
  const results=files.slice(0,args.limit).map(file=>{
    const {source,build}=file;
    const {selected,best,rows}=MoE.lookup(file,s);
    const out={
      repo:source.repo,quant:build.quant,model:source.name,revision:source.revision,
      download_bytes:build.bytes,parts:build.files.length,selected:compactPlan(selected),
      largest_clean_fit_mib:best?.mib??null,flags:MoE.flags(s,selected)||null,
      url:base+'moe/index.html'+MoE.encode({...s,repo:source.repo,quant:build.quant}),
    };
    if (exact) {
      out.requests=rows.map(compactPlan);
      out.files=build.files;
      out.check_command=args.ctx<=file.group.limit ? MoE.check(file,s,selected) : null;
    }
    return out;
  });
  return reply({
    available_vram_gib:s.vram,available_ram_gib:s.ram,context_tokens:s.ctx,kv:s.kv,cache_mib:s.cache,
    limits:'One software Vulkan device in llama.cpp b13638. The expert weights remain in RAM. Check actual device use locally. No speed or peak usage claim.',
    within_budgets:exact?Number(!!results[0]?.selected?.within_budgets):files.length,
    results,
  });
});

server.connect(new StdioServerTransport()).catch(() => {
  process.stderr.write('Could not open the MCP stdio transport.\n');
  process.exitCode=1;
});
