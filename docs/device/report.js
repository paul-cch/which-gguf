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
    if (kind === 'device' && /^(?:CUDA|Vulkan|ROCm|Metal|OpenCL|CANN|HIP|SYCL|MUSA|BLAS|WebGPU)\d{0,3}$/i.test(raw.name)) name = raw.name;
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
        !Array.isArray(report.runs) || !report.runs.length || report.runs.length>32) reject();
    const isCache = report.runs.some(r => r && Object.hasOwn(r,'moe_cache_mib'));
    if (isCache && (report.cpu_moe !== true || report.no_repack !== true)) reject();
    const runs = report.runs.map(r => {
      if (!r) reject();
      const result = run(r.rows,r.gpu_layers);
      if (isCache) {
        if (result.layers !== 'all' || !count(r.moe_cache_mib) || r.moe_cache_mib > 131072 ||
            !result.rows.some(x => x.kind === 'device' && x.self)) reject();
        result.expertMiB = r.moe_cache_mib;
      }
      return result;
    });
    if (new Set(runs.map(r => r.expertMiB ?? r.layers)).size !== runs.length) reject();
    return {
      format:'device',runs,
      ctx:count(report.context_tokens) ? report.context_tokens : null,
      kv:['f16','q8_0','q8_0/q4_0','q4_0'].includes(report.kv_type) ? report.kv_type : null,
      cpuMoe:report.cpu_moe === true,noKV:report.kv_offload === false,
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
  function csv(report) {
    const isCache = report.runs[0].expertMiB !== undefined;
    const table=[(isCache ? 'moe_cache_mib,' : '') +
      'gpu_layers,kind,buffer,model_mib,context_mib,compute_mib,total_mib'];
    for (const r of report.runs) for (const x of r.rows) {
      const fields = [r.layers ?? '',x.kind,x.name,...keys.map(k=>x[k])];
      if (isCache) fields.unshift(r.expertMiB);
      table.push(fields.join(','));
    }
    return table.join('\n')+'\n';
  }
  return {parse,pools,csv,maxBytes};
})();
if (typeof module !== 'undefined') module.exports=DeviceReport;
