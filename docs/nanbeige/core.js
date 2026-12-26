/* Pure functions shared by the browser and the offline checks. */
const Nanbeige = (() => {
  'use strict';
  const MiB = 1024**2, GiB = 1024**3;
  const labels = ['Q4_K_M','Q6_K','Q8_0','BF16'];
  const repo = 'Nanbeige/Nanbeige4.3-3B-GGUF', revision = 'fe50591c889c2beeb957f0bc39a9bec23783846f';
  const formats = q => q === 'Q4_K_M' ? ['f16','q8_0','q5_1'] :
    q === 'Q6_K' ? ['f16','q8_0','q8_0/q5_1'] : ['f16','q8_0'];
  const contexts = mode => [4096,8192,16384,24576,32768,...(mode==='cpu' ? [65536,131072,262144,524288] : [])];
  const natural = (x,limit) => Number.isInteger(x) && x>=0 && x<=limit;
  const budget = x => Number.isFinite(x) && x>=0 && x<=4096;
  function setting(s) {
    if (!labels.includes(s.q) || !formats(s.q).includes(s.kv) ||
        !['default','host','cpu'].includes(s.mode) || !contexts(s.mode).includes(s.ctx) ||
        !natural(s.ngl,s.mode==='cpu' ? 0 : 45)) throw Error('Choose a listed file, context, cache and layer count.');
    return s;
  }
  function fromHash(hash) {
    const p = new URLSearchParams(hash.replace(/^#/,'').slice(0,512));
    const q = labels.includes(p.get('q')) ? p.get('q') : labels[0];
    const kv = formats(q).includes(p.get('kv')) ? p.get('kv') : formats(q).at(-1);
    const mode = ['default','host','cpu'].includes(p.get('mode')) ? p.get('mode') : 'default';
    const number = (name,check,fallback) => {
      const field = p.get(name);
      return field && /^\d+(?:\.\d+)?$/.test(field) && check(Number(field)) ? Number(field) : fallback;
    };
    return setting({q,kv,mode,ctx:number('ctx',x=>contexts(mode).includes(x),24576),
      ngl:mode==='cpu' ? 0 : number('ngl',x=>natural(x,45),45),
      ram:number('ram',budget,7),vram:number('vram',budget,3.5)});
  }
  function hash(s) {
    const {q,kv,mode,ctx,ngl,ram,vram} = setting(s);
    if (!budget(ram) || !budget(vram)) throw Error('Enter valid budgets.');
    return '#'+new URLSearchParams({q,kv,mode,ctx,ngl,ram,vram});
  }
  function convert(columns) {
    const [gm,gk,gc,hm,hk,hc] = columns;
    const pool = (weights,context,compute) => {
      const total = weights+context+compute;
      return {weights,context,compute,total,upper:total};
    };
    return {gpu:pool(gm,gk,gc),host:pool(hm,hk,hc)};
  }
  function series(table,s) {
    const {q,ctx,kv,mode} = setting(s);
    const match = table.models[q].series.find(([n,k,m])=>n===ctx && k===kv && m===mode);
    if (!match) throw Error('No matching plans. Check the version of the data file.');
    return match[3].map(convert);
  }
  function fits(row,s) {
    if (!budget(s.ram) || (s.mode!=='cpu' && !budget(s.vram))) return null;
    return row.host.upper<=s.ram*GiB && (s.mode==='cpu' || row.gpu.upper<=s.vram*GiB);
  }
  function best(rows,s) {
    for (let i=rows.length-1;i>=0;i--) if (fits(rows[i],s)) return i;
    return null;
  }
  function link(s) {
    setting(s);
    return 'https://huggingface.co/'+repo+'/blob/'+revision+'/Nanbeige4.3-3B-'+s.q+'.gguf';
  }
  function commands(s,standalone=false) {
    const {q,ctx,kv,mode,ngl} = setting(s);
    const [key,value=key] = kv.split('/');
    const place = mode==='host' ? ' --no-kv-offload' : mode==='cpu' ? ' --device none' : '';
    const match = place+' --no-repack';
    const prefix = standalone ? 'python3 -I which-gguf-device.pyz' : 'hf gguf fit';
    const plan = prefix+' --hub '+link(s)+' -c '+ctx+' --kv '+kv+' --gpu-layers '+
      (mode==='cpu' ? '0' : '0..45')+match+' --save fit.json';
    const run = 'llama-cli -m ./Nanbeige4.3-3B-'+q+'.gguf --fit off -ngl '+ngl+' -c '+ctx+
      ' -ctk '+key+' -ctv '+value+' -fa on -t 2 -b 512 -ub 128'+match;
    return {plan,run};
  }
  function allCsv(table) {
    const rows = [['quant','device','gpu_layers','context_tokens','key','value','cache',...table.fields]];
    for (const q of labels) for (const [n,fmt,mode,records] of table.models[q].series) {
      const [k,v=k] = fmt.split('/');
      records.forEach((cols,i) => rows.push([q,mode==='cpu' ? 'none' : 'Vulkan0',i,n,k,v,mode,...cols]));
    }
    return rows.map(fields=>fields.join(',')).join('\n')+'\n';
  }
  function readLocal(text,table,reader) {
    // Limit this comparison to a matching pinned file and the exact options
    // generated here. The general device viewer accepts other report layouts.
    const reject = () => { throw Error('Use fit.json from the plan command below. Other models, multiple GPUs and unified memory are supported in the general report reader.'); };
    if (typeof text!=='string' || text.length>reader.maxBytes) reject();
    let raw,report;
    try {
      raw=JSON.parse(text);
      report=reader.parse(text);
    } catch { reject(); }
    const q=raw.quant;
    if (report.format!=='device' || raw.source!=='hub' || raw.repo!==repo || raw.revision!==revision ||
        !labels.includes(q) || !Array.isArray(raw.files) || raw.files.length!==1 ||
        raw.cpu_moe!==false || raw.no_repack!==true || typeof raw.kv_offload!=='boolean') reject();
    const file=table.models[q].file;
    for (const key of ['path','bytes','hub_sha256','header_sha256','template']) {
      if (raw.files[0]?.[key]!==file[key]) reject();
    }
    const cpu=report.runs.length===1 && report.runs[0].layers==='0';
    if (cpu && !raw.kv_offload || !cpu && report.runs.length!==46) reject();
    const mode=cpu ? 'cpu' : raw.kv_offload ? 'default' : 'host';
    const config={q,mode,ctx:report.ctx,kv:report.kv,ngl:cpu ? 0 : 45};
    try { setting(config); } catch { reject(); }
    let label=null;
    const upper=row=>({weights:row.model*MiB,context:row.context*MiB,compute:row.compute*MiB,
      total:row.self*MiB,upper:(row.self+1)*MiB});
    const rows=report.runs.map((r,i)=>{
      if (r.layers!==String(i) || r.cpuExperts!==undefined || r.expertMiB!==undefined ||
          r.rows.length!==(cpu ? 1 : 2)) reject();
      const host=r.rows.find(x=>x.kind==='host');
      const gpu=r.rows.find(x=>x.kind==='device');
      if (!host || (!cpu && (!gpu || !/^(?:Vulkan|CUDA|HIP|ROCm|SYCL)\d{0,3}$/i.test(gpu.name)))) reject();
      if (i===0) label=cpu ? 'CPU' : gpu.name;
      if (!cpu && gpu.name!==label) reject();
      return {host:upper(host),gpu:cpu ? convert([0,0,0,0,0,0]).gpu : upper(gpu)};
    });
    if (!cpu && !rows.some(r=>r.gpu.total>0)) reject();
    return {label,config,rows};
  }
  return {MiB,GiB,labels,formats,contexts,budget,fromHash,hash,series,fits,best,link,commands,allCsv,readLocal};
})();
if (typeof module !== 'undefined') module.exports = Nanbeige;
