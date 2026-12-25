/* Use the planner's full MiB totals. Never evaluate text from a local report. */
const N2 = ((device, samples) => {
  'use strict';
  const header = '806171aabf08166a2ae5381b6682a63d1fc94da0aafdb22113eab878f8b0eec6';
  const template = '9a3168b6b489bad7da1cc1d7a53a26e9246faf5db26a24f63a4a56b01b3d8dfa';
  const kinds = ['f16','q8_0','q4_0'];
  const given = ['mac','macExperts','macLong','cpu','vk','vkExperts','vkCache'];
  const validDevice = /^(?:MTL|Metal|CUDA|Vulkan|ROCm|OpenCL|CANN|HIP|SYCL|MUSA|BLAS|WebGPU)[0-9]{0,3}$/i;
  const labels = r => r.cpuExperts !== undefined ? '-ncmoe '+r.cpuExperts :
    r.expertMiB !== undefined ? r.expertMiB+' MiB' : '-ngl '+r.layers;
  const deviceRows = r => r.rows.filter(x => x.kind === 'device');
  const deviceMiB = r => deviceRows(r).reduce((n,x) => n+x.model,0);
  const sum = (r,k='self') => r.rows.reduce((n,x) => n+x[k],0);
  function require(test, message) {
    if (!test) throw Error(message || 'Choose a complete report from neutrino-fit.pyz --json.');
  }
  function fromFile(text) {
    require(typeof text === 'string' && text.length <= device.maxBytes);
    let obj;
    try { obj=JSON.parse(text); } catch { throw Error('This file is not JSON. Use --json and save the output to a new file.'); }
    require(obj?.model === 'Neutrino-2 Q5_0' && obj.source === 'template' &&
      obj.template_sha256 === template && obj.header_sha256 === header,
      'This report belongs to a different file or tool. Use neutrino-fit.pyz for Neutrino-2 Q5_0.');
    const data=device.parse(text);
    require(data.format === 'device' && data.ctx >= 512 && data.ctx <= 131072 && data.ctx % 256 === 0 &&
      data.kv && typeof obj.cpu_moe === 'boolean' && typeof obj.kv_offload === 'boolean');
    const first=data.runs[0], cache=first.expertMiB !== undefined, split=first.cpuExperts !== undefined;
    require(!(cache && split) && data.cpuMoe === cache && (cache || split ? obj.no_repack === true : obj.no_repack === undefined));
    const graph = r => deviceRows(r).map(x=>x.name).join(',');
    for (const [i,r] of data.runs.entries()) {
      require(typeof obj.runs[i].gpu_layers === 'string' && /^(?:0|[1-9]\d{0,2}|all)$/.test(r.layers));
      require((r.cpuExperts ?? 0)<=24 && (r.expertMiB ?? 0)<=16038 && (!cache || data.runs.length<=32));
      require(graph(r)===graph(first) && new Set(deviceRows(r).map(x=>x.name)).size===deviceRows(r).length);
      // The GGUF has about 17,773 MiB of tensor payload, before padding and repacks.
      // CLI rows round down. A partial table must never yield a "fits" result.
      require(sum(r,'model') + r.rows.length >= 18636080448/1048576 && sum(r,'context') && sum(r,'compute'),
        'A buffer row appears to be missing. Generate a fresh report with every row included.');
    }
    return data;
  }
  function example(name,k='f16',v='f16') {
    require(given.includes(name));
    if (name!=='cpu') return fromFile(JSON.stringify(samples.plans[name]));
    require(kinds.includes(k) && kinds.includes(v));
    const runs = samples.cpu.filter(x=>x.key===k && x.value===v)
      .map(({tokens,model,context,compute,self})=>({layers:'0',tokens,rows:[{kind:'host',name:'Host',model,context,compute,self}]}));
    return {runs,kv:k===v?k:k+'/'+v,format:'cpu',cpuMoe:false,noKV:false};
  }
  function estimate(r, shared, ram, vram) {
    const {budgets,extra} = device.pools(r,shared);
    const total=sum(r);
    const pools=budgets.map(b => {
      const isDevice=b.kind==='device';
      const n=shared?r.rows.length:isDevice?1:r.rows.length-deviceRows(r).length;
      const limit=isDevice?vram:ram;
      const available=Number.isFinite(limit) && limit>0 && limit<=4096 ? Math.floor(limit*1024) : null;
      // Each reported row has <1 MiB more than shown. Leave a whole MiB per row.
      return {...b,available,guard:n,remaining:available===null?null:available-b.self-n};
    });
    const state=extra.length ? 'unknown' : pools.some(p=>p.remaining===null) ? 'invalid' :
      pools.some(p=>p.remaining<0)?'over':'within';
    return {pools,extra,state,total};
  }
  function flags(data,r) {
    const [k,v=k] = data.kv.split('/');
    const devices=deviceRows(r);
    if (devices.length>1 || devices.some(x=>!validDevice.test(x.name))) return null;
    const name=devices.length?devices[0].name:'none';
    const out=['-dev',name,'-ngl',r.layers,'-c',r.tokens??data.ctx,'-ctk',k,'-ctv',v,
               '-fa','on','-b',512,'-ub',128,'-t',2];
    if (r.cpuExperts !== undefined) out.push('--no-repack','-ncmoe',r.cpuExperts);
    if (r.expertMiB !== undefined) out.push('--cpu-moe','--no-repack','--moe-cache-mib',r.expertMiB);
    if (data.noKV) out.push('--no-kv-offload');
    return out.join(' ');
  }
  function command(data, r) {
    const args=flags(data,r);
    if (!args) return '';
    return 'llama-cli --offline -m ./Neutrino-2-Q5_0.gguf '+args+
      ' --fit off -np 1 --no-warmup --load-mode mmap --reasoning off'+
      ` --chat-template-kwargs '{"add_generation_prompt":false}' -n 128`;
  }
  function exportRows(data) {
    if (data.format !== 'cpu') return device.csv(data);
    return 'tokens,key,value,model_MiB,context_MiB,compute_MiB,self_MiB\n'+data.runs.map(r=>{
      const [k,v=k]=data.kv.split('/');
      const {model,context,compute,self}=r.rows[0];
      return [r.tokens,k,v,model,context,compute,self].join(',');
    }).join('\n')+'\n';
  }
  return {fromFile,example,given,kinds,labels,deviceRows,deviceMiB,sum,estimate,flags,command,exportRows};
})(typeof module !== 'undefined'?require('../device/report.js'):DeviceReport,
   typeof module !== 'undefined'?require('./samples.js'):FitExamples);
if (typeof module !== 'undefined') module.exports = N2;
