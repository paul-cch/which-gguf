/* Keep only memory columns. Paths, prompts, device descriptions and unrelated log fields stay out. */
const DeviceReport = (() => {
  const maxBytes = 5 * 1024 * 1024;
  const keys = ['model','context','compute','self'];
  const count = n => Number.isSafeInteger(n) && n >= 0 && n < 2**30;
  const reject = () => { throw Error('Paste a complete llama.cpp memory table, including its Host row, or a device-check JSON report.'); };
  function row(raw,i) {
    const kind = raw?.kind;
    if (!['host','device','buffer_type'].includes(kind) || typeof raw.name !== 'string') reject();
    const [model,context,compute,self] = keys.map(k => raw[k]);
    if (![model,context,compute,self].every(count) || self < model+context+compute ||
        self > model+context+compute+2) reject();
    let name = kind === 'host' ? 'Host' : (kind === 'device' ? 'Device ' : 'Extra ') + (i+1);
    // Explicit allowlist for exports, including rows copied from untrusted logs.
    if (kind === 'device' && /^(?:CUDA|Vulkan|ROCm|Metal|MTL|OpenCL|CANN|HIP|SYCL|MUSA|BLAS|WebGPU)\d{0,3}$/i.test(raw.name)) name = raw.name;
    if (kind === 'buffer_type' && /^(?:CPU_REPACK|CPU_AMX|AMX|CPU_Mapped|CPU_HBM|CPU|Vulkan_Host|CUDA_Host)$/.test(raw.name)) name = raw.name;
    return {kind,name,model,context,compute,self};
  }
  function run(rows,layers = null) {
    if (!Array.isArray(rows) || !rows.length || rows.length > 64 ||
        rows.filter(r => r?.kind === 'host').length !== 1) reject();
    if (layers !== null && !/^(?:\d{1,3}|all)$/.test(String(layers))) reject();
    return {layers:layers === null ? null : String(layers),rows:rows.map(row)};
  }
  function normalized(report) {
    if (report?.schema !== 'which-gguf-device/1' || report.unit !== 'MiB' ||
        !Array.isArray(report.runs) || !report.runs.length || report.runs.length>129) reject();
    const isCache = report.runs.some(r => r && Object.hasOwn(r,'moe_cache_mib'));
    const split = report.runs.some(r => r && Object.hasOwn(r,'n_cpu_moe'));
    if (isCache && report.runs.length>32) reject();
    if (split && (isCache || report.cpu_moe !== false || report.no_repack !== true)) reject();
    if (isCache && (report.cpu_moe !== true || report.no_repack !== true)) reject();
    const runs = report.runs.map(r => {
      if (!r) reject();
      const result = run(r.rows,r.gpu_layers);
      if (split) {
        if (result.layers !== 'all' || !count(r.n_cpu_moe) || r.n_cpu_moe>128 ||
            !result.rows.some(x => x.kind === 'device' && x.self)) reject();
        result.cpuExperts = r.n_cpu_moe;
      }
      if (isCache) {
        if (result.layers !== 'all' || !count(r.moe_cache_mib) || r.moe_cache_mib > 131072 ||
            !result.rows.some(x => x.kind === 'device' && x.self)) reject();
        result.expertMiB = r.moe_cache_mib;
      }
      return result;
    });
    if (new Set(runs.map(r => r.cpuExperts ?? r.expertMiB ?? r.layers)).size !== runs.length) reject();
    return {
      format:'device',runs,
      ctx:count(report.context_tokens) ? report.context_tokens : null,
      kv:typeof report.kv_type === 'string' && /^(?:f16|q8_0|q5_1|q4_0)(?:\/(?:f16|q8_0|q5_1|q4_0))?$/.test(report.kv_type)
        ? report.kv_type : null,
      cpuMoe:report.cpu_moe === true,noKV:report.kv_offload === false,noRepack:report.no_repack === true,
    };
  }
  function lineRow(line) {
    const match = line.match(/\|\s*-\s+([^|]+?)\s*\|\s*([^|]+)\|/);
    if (!match) return null;
    const label = match[1].trim().split(/\s+/)[0];
    const numbers = match[2].trim();
    const device = numbers.includes('(');
    const parts = device ?
      numbers.match(/^\d+\s*=\s*\d+\s*\+\s*\(\s*(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)\s*\)\s*\+\s*-?\d+$/) :
      numbers.match(/^(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)$/);
    if (!parts) reject();
    const [self,model,context,compute] = parts.slice(1).map(Number);
    return {name:label,kind:device ? 'device' : label === 'Host' ? 'host' : 'buffer_type',self,model,context,compute};
  }
  function parse(text) {
    if (typeof text !== 'string' || text.length>maxBytes) throw Error('Use a log excerpt under 5 MiB.');
    if (new TextEncoder().encode(text).length>maxBytes) throw Error('Use a log excerpt under 5 MiB.');
    const input = text.trim();
    if (!input) reject();
    let obj;
    if (input.startsWith('{') && input.endsWith('}')) {
      try { obj=JSON.parse(input); } catch { /* JSONL can contain several events. */ }
      if (obj?.schema) return normalized(obj);
      if (obj?.type === 'fit_memory_breakdown' && obj.data?.unit === 'MiB') {
        return {format:'event',runs:[run(obj.data.rows)]};
      }
    }
    let table = null, event = null;
    for (const raw of input.split('\n')) {
      if (raw.length > 32768) continue;
      const line = raw.replace(/\x1b\[[0-9;]*m/g,'').trim();
      if (line.startsWith('{') && line.includes('fit_memory_breakdown')) {
        let item;
        try { item=JSON.parse(line); } catch { continue; }
        if (item?.type==='fit_memory_breakdown' && item.data?.unit==='MiB') {
          event=run(item.data.rows);table=null;continue;
        }
      }
      if (line.length>1024) continue;
      if (/\|\s*memory breakdown \[MiB\]\s*\|\s*total\s+free\s+self\s+model\s+context\s+compute\b/.test(line)) {
        table=[];event=null;continue;
      }
      if (table && line.includes('|')) {
        const r = lineRow(line);
        if (r) table.push(r);
        else if (/\|\s*-\s+/.test(line)) throw Error('A memory row is incomplete. Include every column through the final | character.');
        else if (table.length) { event=run(table);table=null; }
      }
    }
    if (event) return {format:'event',runs:[event]};
    if (table) return {format:'log',runs:[run(table)]};
    reject();
  }

  function sum(rows) {
    return Object.fromEntries(keys.map(k => [k,rows.reduce((n,r) => n+r[k],0)]));
  }
  function pools(r,shared=false) {
    const host=r.rows.filter(x => x.kind==='host' || x.name.startsWith('CPU') || x.name==='AMX' || x.name.endsWith('_Host'));
    const devices=r.rows.filter(x => x.kind==='device');
    const extra=r.rows.filter(x => !host.includes(x) && !devices.includes(x));
    const named=(name,kind,rows) => ({name,kind,...sum(rows)});
    const budgets=shared ? [named('Unified memory','shared',[...host,...devices])] :
      [...devices,named('System RAM','host',host)];
    return {budgets,extra};
  }
  // llama-fit-params floors each total to MiB. Allow for the discarded fraction
  // in every buffer row. This is separate from the user's reserve for runtime use.
  function chooseSetting(report,ram,vram,shared=false) {
    const experts = report.runs.every(r => count(r.cpuExperts));
    const cache = report.runs.every(r => count(r.expertMiB));
    // Even a single test can answer a budget question. Recompute from
    // allocations only. Never read a saved command or trust its selection.
    const hostOnly = report.runs.length === 1 && report.runs[0].layers === '0' &&
      !report.runs[0].rows.some(v=>v.kind==='device');
    if (!experts && !hostOnly && (!report.runs.every(r => r.layers !== null) ||
        !report.runs.some(r => r.rows.some(v=>v.kind==='device')))) return null;
    // Rank the request, never the expected speed. At -ngl all the backend
    // can still place specific weights or operations in system RAM.
    const rank = r => experts ? -r.cpuExperts : cache ? r.expertMiB :
      r.layers === 'all' ? Infinity : Number(r.layers);
    if (!(shared || hostOnly ? [ram] : [ram,vram]).every(x=>Number.isFinite(x) && x>=0 && x<=4096))
      return {state:'invalid'};
    let best=null, fits=0;
    for (const r of report.runs) {
      const {budgets,extra} = pools(r,shared);
      const deviceCount = r.rows.filter(x=>x.kind==='device').length;
      if (extra.length || (!deviceCount && r.layers !== '0')) return {state:'unknown'};
      const inside = budgets.every(b => {
        const rows = shared ? r.rows.length : b.kind === 'device' ? 1 : r.rows.length-deviceCount;
        const limit = (b.kind === 'device' ? vram : ram) * 1024;
        return b.self + rows <= limit;
      });
      if (inside) {
        fits++;
        if (!best || rank(r)>rank(best)) best=r;
      }
    }
    return {state:fits ? 'fit' : 'none',best,fits};
  }
  function chooseExperts(report,ram,vram,shared=false) {
    return report.runs.every(r => count(r.cpuExperts)) ? chooseSetting(report,ram,vram,shared) : null;
  }
  function csv(report) {
    const isCache = report.runs[0].expertMiB !== undefined;
    const split = report.runs[0].cpuExperts !== undefined;
    const table=[(isCache ? 'moe_cache_mib,' : split ? 'n_cpu_moe,' : '') +
      'gpu_layers,kind,buffer,model_mib,context_mib,compute_mib,total_mib'];
    for (const r of report.runs) for (const x of r.rows) {
      const fields = [r.layers ?? '',x.kind,x.name,...keys.map(k=>x[k])];
      if (isCache) fields.unshift(r.expertMiB);
      if (split) fields.unshift(r.cpuExperts);
      table.push(fields.join(','));
    }
    return table.join('\n')+'\n';
  }
  return {parse,pools,csv,chooseExperts,chooseSetting,maxBytes};
})();
if (typeof module !== 'undefined') module.exports=DeviceReport;
