/* Decode rounded llama-fit-params reports and keep all file handling local. */
const PuliSplit = ((data, reader) => {
  'use strict';
  const format = Object.freeze({
    'loyal-q4':'Loyal Q4_K_M', 'which-15':'Which GGUF? Q4_K_M',
    'which-10':'Which GGUF? Q4_K_M', 'loyal-q5':'Loyal Q5_K_M',
    'loyal-q6':'Loyal Q6_K', 'loyal-q8':'Loyal Q8_0'
  });
  const decimal = n => (n/1e9).toFixed(2) + ' GB';
  const label = id => (id==='which-10'?'1.0':'1.5') + ' · ' + format[id];
  const mib = (bytes) => Math.floor(bytes / 1048576);
  function budget(text) {
    if (!/^\d{1,4}(?:\.\d{1,6})?$/.test(text)) return null;
    const [main,fraction=''] = String(text).split('.');
    const micro = Number(main)*1e6 + Number(fraction.padEnd(6,'0'));
    const limit = Math.floor(micro*1024 / 1e6);
    return limit >= 1 && limit <= 4096*1024 ? limit : null;
  }
  function preview(context,cache) {
    const k=data.caches.indexOf(cache), c=data.contexts.indexOf(context);
    if(k<0 || c<0) throw Error('Choose a listed context and cache.');
    const first=(k*data.contexts.length+c)*54*3;
    const reports=data.files.map(id=>{
      const runs=Array.from({length:54},(_,n)=>{
        const start=first+n*3;
        const pairs=data.plans[id].slice(start,start+3).map(i=>data.pairs[i]);
        const rows=['device','host'].map((kind,j)=>{
          const [model,ctx,compute]=pairs.map(r=>r[j]);
          return {kind, name:j?'Host':'Vulkan0', model:mib(model), context:mib(ctx),
            compute:mib(compute), self:mib(model+ctx+compute)};
        });
        return {layers:String(n),rows};
      });
      return {id,runs};
    });
    return {reports,context,cache,local:false,device:'Vulkan0'};
  }
  function read(text) {
    const fail=()=>{throw Error('Use an unmodified JSON file from puli-fit.pyz v1.0.0.');};
    if (typeof text!=='string' || text.length>reader.maxBytes ||
        new TextEncoder().encode(text).length>reader.maxBytes) fail();
    let raw;
    try {raw=JSON.parse(text);} catch {fail();}
    if (raw?.schema!=='puli-split/1' || raw.catalog_sha256!==data.catalog ||
        !Array.isArray(raw.reports) || raw.reports.length<1 || raw.reports.length>data.files.length) fail();
    const seen=new Set(), devices=new Set();
    let cache,context,cpu;
    const reports=raw.reports.map(row=>{
      const id=row?.id;
      if (!data.files.includes(id) || seen.has(id)) fail();
      seen.add(id);
      const meta=data.models[id];
      if(row.source!=='template'||row.repo!==meta.repo||row.revision!==meta.revision||
          row.quant!==meta.quant||row.model_sha256!==meta.sha256||row.template_sha256!==meta.template||
          row.credit!==meta.credit||row.no_repack!==true||row.cpu_moe!==false||row.kv_offload!==true||
          !data.contexts.includes(row.context_tokens)||!data.caches.includes(row.kv_type)) fail();
      if(!Array.isArray(row.runs) || ![1,54].includes(row.runs.length)) fail();
      if(context===undefined) {
        cache=row.kv_type; context=row.context_tokens; cpu=row.runs.length===1;
      }
      if(cache!==row.kv_type || context!==row.context_tokens || cpu!==(row.runs.length===1)) fail();
      if(!row.runs.every((run,i)=>run?.gpu_layers===String(i) &&
          !Object.hasOwn(run,'moe_cache_mib') && !Object.hasOwn(run,'n_cpu_moe'))) fail();
      const {runs}=reader.parse(JSON.stringify(row));
      for(const run of runs){
        const {extra}=reader.pools(run), gpu=run.rows.filter(x=>x.kind==='device');
        if(extra.length || gpu.length>1 || (cpu ? gpu.length : run.layers!=='0' && !gpu.length)) fail();
        if(gpu.length){
          const name=gpu[0].name;
          if(!/^(?:CUDA|Vulkan|ROCm|Metal|MTL|OpenCL|CANN|HIP|SYCL|MUSA|WebGPU)\d{0,3}$/i.test(name)) fail();
          devices.add(name);
        }
        const weights=run.rows.reduce((s,x)=>s+x.model,0);
        if(weights<1 || weights>65536 || !run.rows.some(x=>x.context) ||
            !run.rows.some(x=>x.compute) || run.rows.some(x=>x.self>1048576)) fail();
      }
      return {id,runs};
    });
    if(devices.size!==(cpu?0:1)) fail();
    return {reports,context,cache,local:true,device:cpu?'none':[...devices][0]};
  }
  function measure(run,limits) {
    const gpu=run.rows.find(r=>r.kind==='device');
    const ram=run.rows.filter(r=>r.kind!=='device');
    const host=ram.reduce((n,x)=>n+x.self,0), card=gpu?.self||0;
    const needCard=card+(gpu?1:0);
    const needRam=host+ram.length+(limits.shared?needCard:0);
    const overRam=Math.max(0,needRam-limits.ram);
    const overCard=limits.shared?0:Math.max(0,needCard-limits.vram);
    return {run,n:Number(run.layers),card,host,needCard,needRam,overRam,overCard,gap:overRam+overCard,
      modelGPU:gpu?.model||0,modelHost:ram.reduce((n,x)=>n+x.model,0)};
  }
  function choose(report,limits) {
    const all=report.runs.map(r=>measure(r,limits));
    const top=all.reduce((a,b)=>a.gap<b.gap?a:b);
    return {id:report.id,top,all,count:all.filter(x=>!x.gap).length};
  }
  function command(id,source,item) {
    // All interpolated file metadata comes from the embedded catalog. Never
    // use paths, URLs, commands or credit strings from a dropped report.
    if(!source.local || item.gap || !source.reports.some(r=>r.id===id&&r.runs.includes(item.run))) return '';
    const m=data.models[id], dir='puli-'+id;
    const get='hf download '+m.repo+' '+m.path+' --revision '+m.revision+' --local-dir '+dir;
    const server='llama-server -m '+dir+'/'+m.path+' --offline --no-mmproj --fit off -dev '+source.device+
      ' -ngl '+item.n+' -c '+source.context+' -np 1 -ctk '+source.cache+' -ctv '+source.cache+
      ' -fa on -b 512 -ub 128 -t 2 --no-repack';
    return get+" &&\nprintf '%s\\n' '"+m.credit+"' >&2 &&\n"+server;
  }
  return {budget,preview,read,measure,choose,command,label,decimal};
})(PuliData,DeviceReport);
