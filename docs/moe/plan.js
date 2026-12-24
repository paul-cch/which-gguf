/* Integer byte budgets for single-device llama.cpp plans with the experts on the host. */
const MoeFit = (() => {
  'use strict';
  const MiB = 2 ** 20, GiB = 2 ** 30;
  const contexts = [2048,4096,8192,16384,32768,65536];
  const types = ['f16','q8_0','q4_0'];
  const sizes = [0,1024,2048,3072,4096,5120,6144,8192,12288,16384,24576];
  const initial = {
    repo:'unsloth/Inkling-2-Mini-GGUF', quant:'UD-IQ4_XS', ctx:32768, kv:'f16',
    vram:7, ram:20, cache:'auto',
  };
  const pathOK = x => typeof x === 'string' && x.length <= 512 &&
    x.split('/').every(p => /^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/.test(p));
  const sizeOK = x => Number.isSafeInteger(x) && x >= 0 && x <= 2 ** 44;
  const budgetOK = n => Number.isFinite(n) && n >= 0 && n <= 4096;
  const exact = (a,b) => Array.isArray(a) && a.length === b.length && a.every((v,i)=>v===b[i]);
  const key = s => s.repo + ':' + s.quant;
  const limit = amount => Math.floor(amount * GiB);
  const sum = (r,start) => r[start] + r[start+1] + r[start+2];
  const device = r => sum(r,2), host = r => sum(r,5);
  const reject = () => { throw Error('Check the split planner data and version.'); };

  function index(data) {
    if (data.schema !== 'which-gguf-moe/1' || !exact(data.contexts,contexts) || !exact(data.kv,types) ||
        !exact(data.requests,sizes) || data.groups.length !== data.counts.groups ||
        data.sources.length !== data.counts.repos || data.counts.builds > 10000) reject();
    const grids = data.groups.map(g => {
      if (!Number.isSafeInteger(g.limit) || g.limit < 2048 || !sizeOK(g.lazy)) reject();
      const grid = {};
      for (const kv of types) {
        const byContext = new Map(contexts.map(n=>[n,[]]));
        for (const r of g.kv[kv].rows) {
          if (!Array.isArray(r) || r.length !== 11 || !r.every(sizeOK) || !byContext.has(r[0]) ||
              r[0] > g.limit || !sizes.includes(r[1]) || !r[2] || !r[4] || !r[5] ||
              r[8] || r[9] > 1 || r[10] > 1) reject();
          const rows = byContext.get(r[0]);
          if (rows.length && r[1] <= rows.at(-1)[1]) reject();
          rows.push(r);
        }
        grid[kv] = byContext;
      }
      return grid;
    });
    const files = new Map(), models = new Map(), repos = new Map();
    for (const s of data.sources) {
      if (!pathOK(s.repo) || s.repo.split('/').length !== 2 || !/^[0-9a-f]{40}$/.test(s.revision) ||
          !s.builds.length || !s.name || repos.has(s.repo)) reject();
      repos.set(s.repo,s);
      if (!models.has(s.name)) models.set(s.name,[]);
      models.get(s.name).push(s);
      for (const b of s.builds) {
        const id = s.repo + ':' + b.quant;
        const g = data.groups[b.group];
        if (!g || files.has(id) || !/^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/.test(b.quant) ||
            !b.files.length || !sizeOK(b.routed) || !b.routed || b.routed > b.bytes ||
            b.files.some(f=>!pathOK(f.path) || !/\.gguf$/i.test(f.path) ||
              !/^[a-f0-9]{64}$/.test(f.sha256) || !sizeOK(f.bytes)) ||
            b.files.reduce((a,f)=>a+f.bytes,0) !== b.bytes) reject();
        files.set(id,{id,source:s,build:b,group:g,grid:grids[b.group]});
      }
    }
    if (files.size !== data.counts.builds || models.size !== data.counts.models || !files.has(key(initial))) reject();
    return {models,repos,files,counts:data.counts};
  }

  function parse(catalog, hash) {
    const params = new URLSearchParams(hash.replace(/^[#?]/,''));
    const state = {...initial}, invalid = [];
    for (const name of ['vram','ram','ctx','kv','cache']) {
      if (!params.has(name)) continue;
      const raw = params.get(name);
      const n = /^(0|[1-9]\d*)(\.\d+)?(e[-+]?\d+)?$/i.test(raw) ? Number(raw) : NaN;
      if ((name === 'ram' || name === 'vram') && budgetOK(n)) state[name] = n;
      else if (name === 'kv' && types.includes(raw)) state.kv = raw;
      else if (name === 'ctx' && contexts.includes(n)) state.ctx = n;
      else if (name === 'cache' && (raw === 'auto' || sizes.includes(n))) state.cache = raw === 'auto' ? raw : n;
      else invalid.push(name);
    }
    if (params.has('repo') || params.has('quant')) {
      const repo = params.get('repo'), quant = params.get('quant');
      if (catalog.files.has(key({repo,quant}))) Object.assign(state,{repo,quant});
      else invalid.push('file');
    }
    return {state,invalid};
  }
  function encode(s) {
    const p = new URLSearchParams();
    for (const k of Object.keys(initial)) p.set(k,s[k]);
    return '#' + p.toString().replaceAll('%2F','/');
  }
  function describe(row,s,base) {
    const gpu = device(row), ram = host(row);
    const spare = limit(s.vram) - gpu, free = limit(s.ram) - ram;
    const gain = base ? gpu - device(base) : null;
    const warning = row[10] ? 'disabled' : row[9] ? 'partial' :
      !row[1] ? '' : !base ? 'unknown' : gain <= 0 ? 'unchanged' : '';
    return {row,mib:row[1],gpu,ram,spare,free,gain,warning,fits:spare >= 0 && free >= 0};
  }

  // Auto uses observed requests only. A 0 MiB row still keeps experts in RAM.
  function lookup(file,s) {
    const series = file.grid[s.kv].get(s.ctx);
    const base = series.find(r=>r[1]===0);
    const rows = series.map(r=>describe(r,s,base));
    let best = null;
    for (const r of rows) if (r.fits && !r.warning) best = r;
    const selected = s.cache === 'auto' ? best || rows.find(r=>r.mib===0) :
      rows.find(r=>r.mib===s.cache);
    return {file,rows,best,selected:selected || null};
  }
  function alternatives(catalog,s) {
    const matches = [];
    for (const file of catalog.files.values()) {
      const {selected} = lookup(file,s);
      if (selected) matches.push({file,plan:selected});
    }
    return matches;
  }
  function check(file,s,plan) {
    const chosen = plan?.mib ?? s.cache;
    const list = chosen === 'auto' ? [0,1024,2048,4096] : chosen ? [0,chosen] : [0];
    return 'uvx --from git+https://github.com/paul-cch/which-gguf.git@v1.7.0 which-gguf-device ' +
      file.source.repo + ' --quant ' + file.build.quant + ' --context ' + s.ctx / 1024 + 'k --kv ' +
      s.kv + ' --gpu-layers all --moe-cache-mib ' + list.join(',') + ' --json';
  }
  function flags(s,plan) {
    if (!plan || !plan.fits || plan.warning) return '';
    return '-ngl all --cpu-moe --no-repack --moe-cache-mib ' + plan.mib +
      ' -c ' + s.ctx + ' -fa on -ctk ' + s.kv + ' -ctv ' + s.kv + ' -b 512 -ub 128 -t 2';
  }
  function filter(rows,query,onlyFits) {
    const clean = t => t.toLowerCase().replace(/[^a-z0-9]+/g,'');
    const words = query.slice(0,200).split(/\s+/).filter(Boolean).map(clean);
    return rows.filter(({file,plan}) => {
      if (onlyFits && !plan.fits) return false;
      const label = clean(file.source.name + file.id + file.build.files[0].path);
      return words.every(w=>label.includes(w));
    });
  }
  function csv(result,s) {
    const lines = ['repo,quant,revision,context_tokens,kv,requested_mib,device_bytes,host_bytes,' +
      'spare_vram_bytes,spare_ram_bytes,device_model_bytes,device_context_bytes,device_compute_bytes,' +
      'host_model_bytes,host_context_bytes,host_compute_bytes,warning,within_both_budgets'];
    // File labels have already been checked. Never include pasted search terms.
    for (const p of result.rows) {
      const {source,build} = result.file;
      lines.push([source.repo,build.quant,source.revision,s.ctx,s.kv,p.mib,p.gpu,p.ram,p.spare,p.free,
        ...p.row.slice(2,8),p.warning,p.fits].join(','));
    }
    return lines.join('\n') + '\n';
  }
  return {MiB,GiB,types,contexts,sizes,initial,index,key,parse,encode,lookup,alternatives,filter,
    describe,check,flags,csv,budgetOK};
})();
if (typeof module !== 'undefined') module.exports = MoeFit;
