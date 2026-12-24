/* Pure comparisons of recorded llama.cpp allocations. All sizes in the CLI rows are whole MiB. */
const ExpertLayers = (() => {
  'use strict';
  const MiB = 2 ** 20;
  const repo = 'unsloth/Qwen4-35B-A3B-GGUF';
  const defaults = {repo,quant:'UD-IQ4_XS',from:14,to:16,ctx:262144,at:14,gain:1024};
  const gains = [256,512,1024,1536,2048,3072,4096,6144,8192];
  const windows = [32768,131072,262144];
  const counts = Array.from({length:41},(_,i)=>i);
  const formats = ['f16','q8_0','q4_0'];
  const snapshots = [0,14,40];
  const projections = ['Gate','Up','Down'];
  const id = b => b.repo + ':' + b.quant;
  const owner = b => b.repo.split('/')[0];
  const need = (condition,error='Check the Qwen4 data file.') => { if (!condition) throw Error(error); };
  function parse(data,hash) {
    const p = new URLSearchParams(hash.replace(/^#/,''));
    const values = {...defaults};
    let invalid = false;
    for (const [k,choices] of Object.entries({from:counts,to:counts,ctx:windows,at:snapshots,gain:gains})) {
      if (!p.has(k)) continue;
      const x = choices.find(n => String(n)===p.get(k));
      if (x===undefined) invalid=true;
      else values[k]=x;
    }
    const key = (p.get('repo') || defaults.repo) + ':' + (p.get('quant') || defaults.quant);
    const build = data.find(b => id(b)===key);
    if (!build) invalid=true;
    else { values.repo = build.repo; values.quant = build.quant; }
    return {invalid,settings:invalid ? {...defaults} : values};
  }
  function encode(s) {
    const params = new URLSearchParams();
    for (const k of Object.keys(defaults)) params.set(k,s[k]);
    return '#' + params.toString().replace(/%2F/g,'/');
  }
  function blocks(b) {
    need(b.tensors.length===120 || b.tensors.length===123);
    const groups = [];
    for (let i=0;i<b.tensors.length;i+=3) {
      const weights = b.tensors.slice(i,i+3).map((name,j)=>{
        const bytes=b.sizes[name];
        need(Number.isSafeInteger(bytes) && bytes>0 && bytes%MiB===0);
        return {part:projections[j],name,bytes};
      });
      groups.push({index:i/3,weights,mib:weights.reduce((v,w)=>v+w.bytes,0)/MiB});
    }
    return {main:groups.slice(0,40),draft:groups[40]};
  }
  function location(build,block,locations) {
    const mask = locations?.masks?.[id(build)];
    need(locations?.commit === 'cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4' &&
      typeof mask === 'string' && /^[01]{120}$/.test(mask) && counts.includes(block.index) && block.index < 40);
    const device = [], host = [];
    let mib = 0;
    for (const [j,w] of block.weights.entries()) {
      if (mask[3*block.index+j]==='1') {
        device.push(w.part);
        mib += w.bytes / MiB;
      } else host.push(w.part);
    }
    return {device,host,mib};
  }
  function span(main,from,to) {
    need(counts.includes(from) && counts.includes(to) && main.length===40);
    const low=Math.min(from,to),high=Math.max(from,to);
    const bytes=main.slice(low,high).reduce((s,b)=>s+b.mib*MiB,0);
    return {low,high,bytes,mib:bytes/MiB,direction:Math.sign(to-from)};
  }
  function point(values) {
    need(values.length===8 && values.every(x=>Number.isSafeInteger(x) && x>=0));
    const [deviceModel,deviceContext,deviceCompute,device,hostModel,hostContext,hostCompute,host]=values;
    return {deviceModel,deviceContext,deviceCompute,device,hostModel,hostContext,hostCompute,host,total:device+host};
  }
  function series(rows,kv='q8_0',ctx=32768) {
    const plans=new Map();
    for (const [kind,tokens,n,...values] of rows) if (kind===kv && tokens===ctx) {
      need(counts.includes(n) && !plans.has(n));
      plans.set(n,point(values));
    }
    return plans;
  }
  function compare(plans,from,to) {
    const a=plans.get(from),b=plans.get(to);
    need(a && b);
    return {a,b,model:a.deviceModel-b.deviceModel,device:a.device-b.device,
      host:a.host-b.host,total:a.total-b.total};
  }
  function first(from,target,change) {
    need(counts.includes(from) && Number.isFinite(target) && target>0);
    for (let n=from+1;n<=40;n++) {
      const mib=change(n);
      if (mib>=target) return {n,mib};
    }
    return null;
  }
  function apple(rows,at,ctx) {
    need(snapshots.includes(at) && windows.includes(ctx));
    return formats.map(kv => {
      const plan=series(rows,kv,ctx).get(at);
      need(plan);
      return {kv,...plan};
    });
  }
  function local(text,b,reader) {
    const report=reader.parse(text);
    need(report.format==='device' && report.runs.length===41 && report.ctx===32768 &&
      report.kv==='q8_0' && report.runs.every(r=>counts.includes(r.cpuExperts)),
      'Use all 41 settings at 32K with Q8_0. The device viewer accepts other reports.');
    const raw=JSON.parse(text);
    need(raw.source==='template' && raw.revision===b.revision && raw.repo===b.repo &&
      raw.quant===b.quant && raw.kv_offload===true,
      'Choose the exact file and revision used here, with KV offload on. Or open the report in the device viewer.');
    const points=new Map();
    let name;
    for (const run of report.runs) {
      const {budgets,extra}=reader.pools(run,false);
      need(budgets.length===2 && !extra.length && budgets[0].kind==='device' &&
        (!name || name===budgets[0].name),
        'Compare one device here. The device viewer supports multiple GPUs and extra buffers.');
      name=budgets[0].name;
      points.set(run.cpuExperts,point(budgets.flatMap(p=>[p.model,p.context,p.compute,p.self])));
    }
    need(points.size===41);
    // Retain numbers and a standardized label only, never the source file, free RAM or hardware descriptions.
    return {points,name};
  }
  function command(b) {
    need(/^[\w.-]+\/Qwen4-35B-A3B-GGUF$/.test(b.repo) && /^[\w.-]+$/.test(b.quant));
    return 'uv run --no-project https://raw.githubusercontent.com/paul-cch/which-gguf/40228380b551e9e52b3d4609c6df6863775c4de5/which_gguf_device.py ' +
      b.repo + ' --quant ' + b.quant + ' --context 32k --kv q8_0 --gpu-layers all --n-cpu-moe 0..40 --json';
  }
  function csv(b,local) {
    const header=['repo_id','quant','revision','backend','n_cpu_moe','device_model_mib',
      'device_context_mib','device_compute_mib','device_total_mib','host_model_mib',
      'host_context_mib','host_compute_mib','host_total_mib','combined_mib'];
    const table=[header.join(',')];
    const sources=[['MTL0_b13368',series(b.metal)],['Vulkan0_b13368',series(b.vulkan)]];
    if (local) sources.push(['local',local.points]);
    for (const [backend,points] of sources) for (const n of counts) {
      const x=points.get(n);
      table.push([b.repo,b.quant,b.revision,backend,n,x.deviceModel,x.deviceContext,x.deviceCompute,
        x.device,x.hostModel,x.hostContext,x.hostCompute,x.host,x.total].join(','));
    }
    return table.join('\n')+'\n';
  }
  return {MiB,defaults,gains,windows,counts,formats,snapshots,id,owner,parse,encode,
    blocks,location,span,series,compare,first,apple,local,command,csv};
})();
if (typeof module!=='undefined') module.exports=ExpertLayers;
