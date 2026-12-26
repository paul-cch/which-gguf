/* Allocation arithmetic and file selection. The two budgets are independent. */
'use strict';

const Split = ((fit, coding) => {
  const GiB = 2 ** 30, MiB = 2 ** 20;
  const layerContexts = [2048,4096,8192,16384,32768,65536];
  const contexts = [...layerContexts,131072,262144];
  const caches = ['f16','q8_0','q4_0'];
  const version = 'cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4';
  const templates = '0e358a9e65794baccdcbae5adafbc0c7128349d6d62f59dcca73d468557c53a2';
  const isDevice = name => typeof name === 'string' &&
    /^(?:CUDA|Vulkan|ROCm|Metal|MTL|OpenCL|CANN|HIP|SYCL|MUSA|BLAS|WebGPU)[0-9]{0,3}$/i.test(name);
  const bytes = n => Number.isSafeInteger(n) && n >= 0 && n < 2 ** 44;
  const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
  const total = a => a.reduce((x,y) => x + y, 0);
  const nonnegative = n => Math.max(0,n);
  const side = (amount,limit) => ({
    amount, limit, spare:limit-amount, short:nonnegative(amount-limit)
  });

  function validate(catalog, data) {
    const slots = (layerContexts.length + contexts.length) * caches.length;
    if (data.schema !== 2 || !same(data.layer_contexts,layerContexts) || data.templates !== templates || data.llama !== version ||
        data.snapshot !== coding.snapshot || !same(data.contexts,contexts) || !same(data.caches,caches) ||
        Object.keys(data.builds).length !== catalog.keys.size ||
        !Array.isArray(data.profiles) || data.profiles.some(p => !Array.isArray(p) ||
          p.length !== 4 * slots || !p.every(bytes) ||
          p.some((n,i) => (i%4 === 1 && !n) ||
            (i >= layerContexts.length*caches.length*4 && ((i%4 === 0 && n) || (i%4 === 2 && !n)))))) {
      throw Error('Wrong placement snapshot');
    }
    const index = new Map(), used = new Set();
    let count = 0;
    for (const [key,item] of catalog.keys) {
      const [revision, extra, experts, values] = data.builds[key] || [];
      const {build,source} = item;
      if (revision !== source.revision || ![0,1].includes(extra) ||
          !Number.isInteger(experts) || experts < 0 || experts > 1024 ||
          !Number.isInteger(build.layers) || build.layers < 1 || build.layers > 512) {
        throw Error('Model layout mismatch');
      }
      const places = Array.from({length:build.layers+extra+1}, (_,i) => String(i));
      places.push('all');
      if (experts > 1) places.push('experts');
      if (values?.length !== places.length || values.some((row,i) => {
        if (row?.length !== 3 || !row.every(bytes) || (row[0] === 0) !== (i === 0) || !row[1] ||
            !data.profiles[row[2]]) return true;
        used.add(row[2]);
        return false;
      })) throw Error('Incomplete placement table');
      const points = (kv,ctx,kvram=false) => {
        const sizes = kvram ? contexts : layerContexts;
        if (!caches.includes(kv) || !sizes.includes(ctx)) throw Error('No plan for this KV placement and context');
        const skip = kvram ? caches.length*layerContexts.length : 0;
        const offset = (skip + caches.indexOf(kv)*sizes.length + sizes.indexOf(ctx))*4;
        return values.map(([gpu,host,id],i) => {
          const p = data.profiles[id];
          return {place:places[i], gpu:[gpu,p[offset],p[offset+1]], host:[host,p[offset+2],p[offset+3]]};
        });
      };
      count += places.length * slots;
      index.set(key,{...item,key,extra,experts,places,points});
    }
    if (used.size !== data.profiles.length || data.count !== count) throw Error('Missing plans');
    return index;
  }

  function settings(hash, catalog) {
    const params = new URLSearchParams(hash.replace(/^[?#]/,''));
    const state = coding.decode(hash,catalog);
    if (state.coverage === 'all' && state.metric !== 'ple') state.coverage = 'official';
    state.vram = fit.parseNum(params.get('vram'),12,1,2048);
    state.vfree = fit.parseNum(params.get('vfree'),1,0,state.vram-.25);
    if (!contexts.includes(state.ctx)) state.ctx = 32768;
    state.kvram = params.get('kvram') === '1' || !layerContexts.includes(state.ctx);
    const target = params.get('target');
    state.target = isDevice(target) ? target : 'CUDA0';
    const place = params.get('place');
    state.place = /^(?:all|experts|0|[1-9]\d{0,2})$/.test(place || '') ? place : '';
    state.resident = params.get("room") === "1";
    state.pair = '';
    state.frontier = false;
    state.common = false;
    return state;
  }

  function link(state) {
    const p = new URLSearchParams(coding.encode(state));
    for (const field of ['vram','vfree','target']) p.set(field,state[field]);
    if (state.focus && state.place) p.set('place',state.place);
    if (state.resident) p.set('room','1');
    if (state.kvram) p.set('kvram','1');
    return p.toString().replaceAll('%2F','/').replaceAll('%3A',':');
  }

  function budgets(s) {
    if (![s.memory,s.vram,s.reserve,s.vfree].every(n => Number.isFinite(n) &&
        n >= 0 && n <= 2048 && Number.isInteger(n*4)) ||
        s.memory < 1 || s.vram < 1 || s.reserve >= s.memory || s.vfree >= s.vram) {
      throw Error('Use quarter GiB steps and keep each reserve below its capacity.');
    }
    return {gpu:(s.vram-s.vfree)*GiB,host:(s.memory-s.reserve)*GiB};
  }

  function evaluate(p,limits) {
    const gpu = side(p.gpuTotal ?? total(p.gpu),limits.gpu);
    const host = side(p.hostTotal ?? total(p.host),limits.host);
    const over = gpu.short + host.short;
    return {...p,gpuPlan:gpu,hostPlan:host,over, fits:over === 0,
      total:gpu.amount + host.amount};
  }

  // First minimize the additional bytes needed to fit both pools. Within
  // a budget, prefer GPU weight bytes, then smaller combined allocation.
  function compare(a,b) {
    return a.over - b.over || b.gpu[0] - a.gpu[0] || a.total - b.total ||
      a.gpuPlan.amount - b.gpuPlan.amount;
  }

  function best(points, limits) {
    if (!points.length) throw Error('No placements to compare');
    const choices = points.map(row => evaluate(row,limits));
    const pick = choices.reduce((first,next) => compare(first,next) > 0 ? next : first);
    return {choices,pick,fits:choices.filter(p => p.fits).length};
  }

  // Both older archives have identical revisions, file lists and sizing
  // templates for the builds they contain. Refuse later additions or a mixed pair of hashes.
  const newIn12 = new Set([
    'ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ2_XXS',
    'ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_S',
    'Nanbeige/Nanbeige4.3-3B-GGUF:Q8_0',
    'oracomputing/Qwen4-35B-A3B-Ora-GGUF:2.6bpw',
  ]);
  const newIn11 = new Set([
    'ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ2_S',
    'ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ2_XS',
    'ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS',
  ]);
  function compatibleReport(data,model) {
    if (data.schema === 'coding-fit/2') {
      return data.snapshot === coding.snapshot && data.templates === templates &&
        typeof data.no_kv_offload === 'boolean';
    }
    if (data.schema !== 'coding-fit/1' || data.no_kv_offload !== undefined ||
        !layerContexts.includes(data.context) || newIn12.has(model.key)) return false;
    if (data.snapshot === '6ca3737ca4a200ab81e12c73b8a3595c32f9812a') {
      return data.templates === '18eae03a9ece29a593f950575b3854d8ac2db18b5a80b89e661bb5ce9fa13c8b';
    }
    return data.snapshot === '3ce8399426540a00c5fd41dffc4987623eae7579' &&
      data.templates === '4296a4927bafde52ed94d815a6651d9b3cf0fc8264fafe79c11d38efa2525527' && !newIn11.has(model.key);
  }

  function parseLocal(data, models) {
    const model = models.get(data?.model);
    if (!model || !compatibleReport(data,model) ||
        data.revision !== model.source.revision ||
        !isDevice(data.device) || !contexts.includes(data.context) ||
        !caches.includes(data.kv) || data.unit !== 'MiB' ||
        !Array.isArray(data.results) || !data.results.length || data.results.length > model.places.length) {
      throw Error('Use a coding-fit JSON report for this snapshot.');
    }
    function read(row, kind, expected) {
      if (row?.kind !== kind || row.name !== expected ||
          ![row.model,row.context,row.compute,row.self].every(n => Number.isInteger(n) && n >= 0 && n < 2**24) ||
          !row.self) throw Error('Invalid planner row.');
      const parts = [row.model,row.context,row.compute];
      if (row.self < total(parts) || row.self - total(parts) > 2)
        throw Error('Inconsistent memory totals.');
      return parts.map(n => n * MiB);
    }
    const seen = new Set();
    const points = data.results.map(r => {
      if (!model.places.includes(r.placement) || seen.has(r.placement))
        throw Error('Unknown or repeated layer count.');
      seen.add(r.placement);
      const gpu = read(r.gpu,'device',data.device), host = read(r.host,'host','Host');
      // A positive -ngl can still show 0 MiB of weights after truncation.
      if ((r.placement === '0' && (data.schema === 'coding-fit/1' || gpu[0])) ||
          (data.no_kv_offload && gpu[1])) throw Error('Inconsistent weight or KV placement.');
      // --fit-print truncates the total in each pool. Use the inclusive upper bound.
      return {place:r.placement,gpu,host,gpuTotal:(r.gpu.self+1)*MiB-1,hostTotal:(r.host.self+1)*MiB-1};
    });
    return {key:model.key,target:data.device,ctx:data.context,kv:data.kv,kvram:!!data.no_kv_offload,points};
  }

  function rank(models, scores, s, local = null) {
    const limits = budgets(s);
    const norm = t => t.toLowerCase().replace(/[-_ /.:]/g,'');
    const terms = s.query.trim().split(/\s+/).map(norm);
    const options = [];
    let room = 0, matched = 0;
    if (local && (s.ctx !== local.ctx || s.kv !== local.kv || s.target !== local.target || s.kvram !== local.kvram))
      throw Error('The local check uses different settings.');
    for (const item of models.values()) {
      if (local && item.key !== local.key) continue;
      const row = scores?.get(item.key);
      if (!local && scores && (!row || !coding.eligible(row,s.metric,s.coverage))) continue;
      const name = norm(item.key + ' ' + item.source.name);
      if (!local && !terms.every(term => name.includes(term))) continue;
      const found = best(local ? local.points : item.points(s.kv,s.ctx,s.kvram),limits);
      matched++;
      // A conservative shortlist, independent of the currently chosen layer count.
      // Check the full-offload request including every byte still on the host.
      if (!local) {
        const all = found.choices.find(p => p.place === 'all');
        if (all.fits && all.total <= limits.gpu) room++;
        else if (s.resident) continue;
      }
      const scored = row && coding.eligible(row,s.metric,s.coverage);
      options.push({...item, ...found, row:scored ? row : null, points:scored ? row[s.metric] : null});
    }
    const order = (a,b) => (b.points ?? 0)-(a.points ?? 0) || a.pick.total-b.pick.total || a.key.localeCompare(b.key);
    const fitting = options.filter(o => o.pick.fits).sort(order);
    const misses = options.filter(o => !o.pick.fits).sort((a,b) => a.pick.over-b.pick.over || order(a,b));
    const visible = s.showAll || !fitting.length ? [...fitting,...misses] : fitting;
    const item = visible.find(x => x.key === s.focus) || visible[0];
    const choice = item?.key === s.focus && item.choices.find(x => x.place === s.place) || item?.pick;
    return {fitting,misses,visible,item,choice,limits,room,matched};
  }

  function command(item, state, place) {
    if (!isDevice(state.target) || !item.places.includes(place) ||
        !contexts.includes(state.ctx) || !caches.includes(state.kv)) throw Error('Unsupported settings');
    const text = coding.command(item,{...state,device:'cpu'});
    const flags = (place === 'experts' ? 'all --cpu-moe' : place) +
      (state.kvram ? ' --no-kv-offload' : '');
    if (!text.endsWith(' -ngl 0') || !text.includes(' --repack ')) throw Error('Unexpected base command');
    return text.replace(' --repack ',' --no-repack ').replace(/ -ngl 0$/, ' -dev '+state.target+' -ngl '+flags);
  }

  function check(item,s,place = 'scan') {
    if (place !== 'scan' && !item.places.includes(place)) throw Error('Invalid placement');
    if (!isDevice(s.target) || !contexts.includes(s.ctx) || !caches.includes(s.kv) ||
        !/^[\w.-]+\/[\w.-]+:(?:[\w-]+|\d+\.\d+bpw)$/.test(item.key)) throw Error('Invalid device or model');
    return 'python3 -I coding-fit.pyz '+item.key+' --device '+s.target+' -c '+s.ctx+
      ' --kv '+s.kv+(s.kvram ? ' --no-kv-offload' : '')+' --layers '+place+' --json > fit.json';
  }
  return {version,templates,contexts,layerContexts,caches,isDevice,validate,settings,link,budgets,evaluate,compare,best,parseLocal,rank,command,check};
})(typeof module === 'undefined' ? Fit : require('../../engine.js'),
   typeof module === 'undefined' ? Coding : require('../ranking.js'));
if (typeof module !== 'undefined') module.exports = Split;
