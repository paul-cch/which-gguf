/* CPU plans use integer bytes. Metal reports use whole MiB with an allowance for truncation. */
const Fit = (() => {
  const GiB = 2 ** 30;
  const contexts = Array.from({length: 8}, (_, i) => 2048 << i);
  const caches = ['f16', 'q8_0', 'q4_0'];
  const devices = ['cpu', 'mac', 'gpu'];
  const defaults = {device: 'cpu', memory: 16, reserve: 3, ctx: 32768, kv: 'f16',
    repo: 'unsloth/Qwen3.5-9B-GGUF', quant: '', pins: []};
  const common = ['Q4_K_M', 'UD-Q4_K_M', 'UD-Q4_K_XL', 'Q4_K', 'INT4-Q4_K', 'Q4_0',
    'QAD-Q4_0', 'MXFP4', 'MXFP4_MOE', 'NVFP4', 'IQ4_XS', 'IQ4_NL',
    'Q5_K_M', 'UD-Q5_K_XL', 'UD-Q5_K_M', 'Q6_K', 'UD-Q6_K', 'UD-Q6_K_XL', 'Q8_0',
    'UD-Q8_K_XL', 'Q3_K_M', 'UD-Q3_K_XL', 'Q2_K', 'UD-Q2_K_XL'];
  // Every build of these models has routed tensors in data/moe-builds.csv.
  // tests/engine.test.js checks both directions against every catalog build.
  const mixtures = new Set([
    'DeepSeek-V4.1-Flash-1214',
    'GLM-4.7-Flash',
    'GLM-5.3-Flash',
    'Inkling-2-Mini',
    'Inkling-2-Small',
    'LFM2.5-24B-A2B',
    'LFM2.5-8B-A1B',
    'Mixtral-8x7B-Instruct-v0.1',
    'NVIDIA-Nemotron-3.5-Bolt-74B-A9B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B',
    'NemoChonk-Nano-95B-A7B-Preview',
    'Nemotron-3-Nano-30B-A3B',
    'Ornith-1.5-122B',
    'Qwen3-30B-A3B',
    'Qwen3-30B-A3B-Instruct-2507',
    'Qwen3-Coder-30B-A3B-Instruct',
    'Qwen3-Coder-Next',
    'Qwen3-Next-80B-A3B-Instruct',
    'Qwen3-VL-30B-A3B-Instruct',
    'Qwen3.5-122B-A10B',
    'Qwen3.5-35B-A3B',
    'Qwen3.6-35B-A3B',
    'Qwen3.8-Flash-Next',
    'Qwen4-35B-A3B',
    'gemma-4-26B-A4B-it',
    'gemma-4-26B-A4B-it-qat',
    'gpt-oss-120b',
    'gpt-oss-20b',
    'granite-4.0-h-small',
    'granite-4.0-h-tiny',
  ]);
  const hasExperts = source => mixtures.has(source.name);
  const rank = q => {
    const i = common.indexOf(q);
    return i < 0 ? 100 : i;
  };
  const pathOK = path => typeof path === 'string' && path.split('/').every(part => /^[\w][\w.-]*$/.test(part));
  const size = build => build.files.reduce((n, file) => n + file.bytes, 0);
  const bitDepth = q => Number(q.match(/(?:[IT]?Q|FP|BF|F)(\d+)/)?.[1] || 0);
  const available = s => Math.round((s.memory - s.reserve) * GiB);
  const reserveFor = (device, memory) => Math.min(Math.floor(memory * 2) / 4, device === 'gpu' ? 1 : device === 'mac' ? 4 : 3);
  const choiceKey = (source, build) => source.repo + ':' + build.quant;
  const memoryState = (total, s) => {
    if (total == null) return 'unavailable';
    const spare = available(s) - total;
    return spare < 0 ? 'over' : spare < GiB / 2 ? 'tight' : 'fits';
  };
  const parseNum = (value, fallback, min, max) => {
    if (value == null || value === '' || !Number.isFinite(Number(value))) return fallback;
    return Math.max(min, Math.min(max, Math.round(Number(value) * 4) / 4));
  };
  function catalog(data) {
    if (data.schema !== 1 || !data.sources?.length || !data.profiles?.length) throw Error('Unsupported memory index');
    const repos = new Map(), models = new Map(), keys = new Map();
    for (const source of data.sources) {
      if (!pathOK(source.repo) || source.repo.split('/').length !== 2 ||
          !/^[a-f0-9]{40}$/.test(source.revision) || !source.variants?.length) throw Error('Invalid source');
      repos.set(source.repo, source);
      if (!models.has(source.name)) models.set(source.name, {name: source.name, sources: []});
      models.get(source.name).sources.push(source);
      for (const build of source.variants) {
        if (typeof build.quant !== 'string' || !/^(?:[\w-]+|\d+\.\d+bpw)$/.test(build.quant) ||
            !build.files.length || !data.profiles[build.profile] ||
            !build.files.every(f => pathOK(f.path) && f.path.endsWith('.gguf') && /^[a-f0-9]{64}$/.test(f.sha256))) {
          throw Error('Invalid file metadata');
        }
        keys.set(choiceKey(source, build), {source, build});
      }
    }
    // A Mac uses one pool. Each planner row truncates its total once, so the
    // sum of the two totals plus 2 MiB bounds the reported allocations.
    let metal;
    function attachMetal(pack) {
      const expected = ['model','context','compute','self'];
      const columns = ['metal','host'].flatMap(pool => expected.map(k => pool + '_' + k + '_mib'));
      columns.push('plan_bytes','chat_bytes');
      if (pack?.schema !== 1 || pack.device !== 'Apple M3' ||
          pack.catalog_sha256 !== '305815088bd9d4238961e9e04bcb4b797db9a8fbd60a016f5d90638f853e7be8' ||
          pack.snapshot !== data.snapshot || pack.rows !== data.counts.plans ||
          JSON.stringify(pack.columns) !== JSON.stringify(columns) ||
          Object.keys(pack.builds).length !== keys.size) throw Error('Wrong Metal snapshot');
      const map = new WeakMap();
      let count = 0;
      for (const [name,{build}] of keys) {
        const [version, id] = pack.builds[name] || [];
        const profile = pack.profiles[id];
        if (!Number.isInteger(id) || !profile || version !== (build.architecture === 'nemochonk' ? 13638 : 13368)) {
          throw Error('Missing Metal build');
        }
        for (const kv of caches) {
          const base = data.profiles[build.profile][kv];
          if (Object.keys(profile[kv]).length !== Object.keys(base).length) throw Error('Missing Metal context');
          for (const size of Object.keys(base)) {
            const row = profile[kv][size];
            if (!Array.isArray(row) || row.length !== columns.length || !row[0] ||
                !row.every(v => Number.isSafeInteger(v) && v >= 0) ||
                !row.slice(0,8).every(v => v < 2 ** 25) ||
                row[8] < (row[3] + row[7]) * 2**20 || row[8] >= (row[3] + row[7] + 2) * 2**20 ||
                row[9] < (row[0] + row[1] + row[4] + row[5]) * 2**20 ||
                ![0,4].every(i => [0,1,2].includes(row[i+3] - row[i] - row[i+1] - row[i+2]))) {
              throw Error('Invalid Metal memory report');
            }
            count++;
          }
        }
        const commit = pack.versions[version];
        if (!/^[a-f0-9]{40}$/.test(commit)) throw Error('Missing Metal revision');
        map.set(build,{profile,version,commit});
      }
      if (count !== pack.rows) throw Error('Incomplete Metal snapshot');
      metal = map;
    }
    function plan(build, s, ctx = s.ctx) {
      if (s.device === 'mac') {
        const match = metal?.get(build);
        const row = match?.profile[s.kv]?.[ctx];
        if (!row) return null;
        const mib = 2 ** 20;
        const model = (row[0] + row[4]) * mib;
        const state = (row[1] + row[5]) * mib;
        const work = (row[2] + row[6]) * mib;
        const total = (row[3] + row[7] + 2) * mib;
        return {model, state, work, total, rounding:total-model-state-work, metal:row[3]*mib, host:row[7]*mib,
          planBytes:row[8], chatBytes:row[9], version:match.version, commit:match.commit, status:memoryState(total,s), spare:available(s) - total};
      }
      const pair = data.profiles[build.profile][s.kv]?.[ctx];
      if (!pair) return null;
      const [state, work] = pair;
      const total = build.model_bytes + state + work;
      return {state, work, total, status: memoryState(total, s), spare: available(s) - total};
    }
    function summary(sources, s) {
      const options = [];
      for (const source of sources) {
        for (const build of source.variants) {
          const p = plan(build, s);
          if (p) options.push({source, build, ...p});
        }
      }
      const fitting = options.filter(o => o.spare >= 0);
      // Prefer a widely available four-bit file. If those don't fit, take
      // the largest remaining file below four bits. No quality scores implied.
      const standard = fitting.filter(o => bitDepth(o.build.quant) >= 4);
      const recommended = standard.length ?
        standard.sort((a,b) => rank(a.build.quant) - rank(b.build.quant) || a.total - b.total)[0] :
        fitting.sort((a,b) => b.total - a.total)[0];
      const smallest = options.sort((a,b) => a.total - b.total)[0];
      return {recommended, smallest, count: fitting.length, standard: standard.length > 0};
    }
    function choose(source, s) {
      const result = summary([source], s);
      return result.recommended?.build ?? result.smallest?.build ??
        [...source.variants].sort((a,b) => rank(a.quant) - rank(b.quant))[0];
    }
    function decode(text) {
      const params = new URLSearchParams(text.replace(/^[?#]/, ''));
      const s = {...defaults};
      for (const [k, list] of [['device', devices], ['kv', caches]]) {
        if (list.includes(params.get(k))) s[k] = params.get(k);
      }
      s.memory = parseNum(params.get('memory'), s.memory, 1, 2048);
      s.reserve = parseNum(params.get('reserve'), reserveFor(s.device, s.memory), 0, s.memory - 0.25);
      if (contexts.includes(Number(params.get('ctx')))) s.ctx = Number(params.get('ctx'));
      const source = repos.get(params.get('repo')) || repos.get(s.repo) || data.sources[0];
      s.repo = source.repo;
      s.quant = source.variants.find(v => v.quant === params.get('quant'))?.quant || choose(source, s).quant;
      s.pins = [...new Set(params.getAll('pin').filter(k => keys.has(k)))].slice(0,4);
      return s;
    }
    return {data, repos, models:[...models.values()], keys, plan, summary, choose, decode, attachMetal};
  }
  function encode(s) {
    const p = new URLSearchParams();
    for (const k of ['repo','quant','ctx','memory','reserve','kv','device']) p.set(k, s[k]);
    for (const k of s.pins ?? []) p.append('pin', k);
    return p.toString().replaceAll('%2F','/').replaceAll('%3A',':');
  }
  function hfCheck(s) {
    if (s.device !== 'cpu' || !pathOK(s.repo) || s.repo.split('/').length !== 2 ||
        typeof s.quant !== 'string' || !/^[\w-]+$/.test(s.quant) ||
        !contexts.includes(s.ctx) || !caches.includes(s.kv) ||
        ![s.memory, s.reserve].every(n => Number.isFinite(n) && Number.isInteger(n * 4)) ||
        s.memory < 1 || s.memory > 2048 || s.reserve < 0 || s.reserve >= s.memory) {
      throw Error('Invalid CPU plan');
    }
    let check = 'hf gguf ' + s.repo + ':' + s.quant + ' -m ' + s.memory + ' --reserve ' + s.reserve +
      ' -c ' + (s.ctx / 1024) + 'K --kv ' + s.kv;
    if (s.vision !== undefined) {
      if (typeof s.vision !== 'string' || !/^[0-9a-f]{64}$/.test(s.vision) ||
          ![0,256,512,1024,2048].includes(s.cap)) throw Error('Invalid projector');
      check += ' --vision --projector ' + s.vision;
      if (s.cap) check += ' --image-max-tokens ' + s.cap;
    }
    return check;
  }
  function cachePair(kv) {
    const parts = typeof kv === 'string' ? kv.split(':') : [];
    if (!parts.length || parts.length > 2 || parts[0] === parts[1] ||
        !parts.every(v => caches.includes(v) || v === 'q5_1')) throw Error('Invalid cache format');
    return [parts[0],parts[1] || parts[0]];
  }
  function command(source, build, s, pinned = false) {
    const [key,value] = cachePair(s.kv);
    if (![source.repo, ...build.files.map(f => f.path)].every(pathOK) ||
        !/^[0-9a-f]{40}$/.test(source.revision) || !contexts.includes(s.ctx) ||
        !devices.includes(s.device)) throw Error('Invalid command fields');
    let start = 'llama-cli -hf ' + source.repo + ' -hff ' + build.files[0].path + ' --no-mmproj';
    if (pinned) {
      const files = build.files.map(f => f.path).join(' ');
      const dir = 'gguf-' + source.revision.slice(0,8);
      start = 'hf download ' + source.repo + ' ' + files + ' --revision ' + source.revision +
        ' --local-dir ' + dir + ' && llama-cli -m ' + dir + '/' + build.files[0].path;
    }
    return start + ' -c ' + s.ctx + ' -fa on -ctk ' + key + ' -ctv ' + value +
      ' -b 512 -ub 128 -ngl ' + (s.device === 'cpu' ? '0' : s.device === 'mac' ? 'all -dev MTL0 -t 2' : 'auto');
  }
  function tableGuide(source, build) {
    // Limit links to the revisions covered by the table comparison.
    const pin = source.repo + '@' + source.revision;
    let id;
    if (pin === 'unsloth/Qwen4-35B-A3B-GGUF@3260a77d6f04ad2a5b227b1915b6a1d148140fad') {
      id = 'qwen4/unsloth/' + build.quant;
    } else if (pin === 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF@d84dcdef7b153330554f89c54070152486b12b8f') {
      id = 'deepseek/unsloth/' + build.quant;
    } else if (pin === 'bartowski/Qwen4-35B-A3B-GGUF@beca70cfdea28322e3ed11e224848936fb0ccfc6' && build.quant === 'BF16') {
      id = 'qwen4/bartowski/bf16';
    } else return null;
    return 'https://paul-cch.github.io/which-gguf/reuse/#to=' + encodeURIComponent(id).replaceAll('%2F','/');
  }
  function guide(source, build, s) {
    const base = 'https://paul-cch.github.io/which-gguf/';
    const owner = source.repo.split('/')[0];
    const model = owner + '/' + build.quant;
    const {ctx, kv} = s;
    if (source.repo === 'unsloth/DeepSeek-V4.1-Flash-1214-GGUF') {
      // The per-table sweep starts at 8K. Omit the table to select the bundled one.
      const start = Math.max(8192,ctx);
      return {
        href:base + 'deepseek-v4-1-flash/#' + new URLSearchParams({build:build.quant,ctx:start,kv}),
        text:'Compare Engram tables on CPU' + (ctx < start ? ' at 8K' : '')
      };
    }
    const budget = s.device === 'cpu' ? {ram:s.memory,reserve:s.reserve} : {};
    if (source.repo.endsWith('/Muse-Glimmer-1.5-30B-GGUF')) {
      const p = new URLSearchParams({model,ctx,kv,vision:'off',...budget});
      return {href:base + 'muse-glimmer/?' + p, text:'Check DFlash-2 and mixed caches on CPU'};
    }
    if (source.repo.endsWith('/NemoChonk-Nano-95B-A7B-Preview-GGUF')) {
      const p = new URLSearchParams({build:model,ctx,kv,...budget});
      return {href:base + 'mistral-5-nano/?' + p, text:'Check tool support and the chat template'};
    }
    return null;
  }
  // These models need a different runtime or memory layout from the main grid.
  // Only recognize family names. Never redirect a pasted file, URL or revision.
  function familyGuides(text, s) {
    if (/\.gguf$/i.test(text.trim())) return [];
    const name = text.trim().toLowerCase().replace(/[ ._-]+/g, '');
    const root = 'https://paul-cch.github.io/which-gguf/';
    const {ctx, kv} = s;
    const budget = s.device === 'cpu' ? {ram:s.memory, reserve:s.reserve} : {};
    if (/^(?:nvidia)?(?:nemotron)?(?:labs)?cascade3(?:30b)?(?:a3b)?(?:gguf)?$/.test(name)) {
      return [{
        text:'Cascade 3 · Check the extra BOS token and compare RAM',
        href:root + 'cascade-3/?' + new URLSearchParams({ctx,k:kv,v:kv,...budget})
      }];
    }
    if (/^(?:nvidia)?(?:nemotron)?(?:labs)?dory(?:2(?:0)?)?(?:4b)?(?:gguf)?$/.test(name)) {
      return [{
        text:'Dory 2.0 · Compare loops and cache on CPU',
        href:root + 'nemotron-dory-2/?' + new URLSearchParams({ctx,kv,...budget})
      }];
    }
    if (['ollama','ollamaid','ggufid','ollamalist'].includes(name)) {
      return [{text:'Identify an Ollama ID or GGUF file', href:root + 'identify/'}];
    }
    if (/^(?:fermion(?:research)?)?neutrino(?:2)?(?:trellis|q50|gguf)?$/.test(name)) {
      const start = Math.min(ctx,131072);
      const params = new URLSearchParams({ctx:start,key:kv,val:kv,file:/q50|gguf/.test(name)?'stock':'packed'});
      if (s.device==='cpu') params.set('ram',s.memory - s.reserve);
      return [
        {text:'Neutrino-2 · Compare Trellis and Q5_0 on CPU'+(ctx>start?' at 128K':''),href:root+'neutrino-cpu/#'+params},
        {text:'Try image input with Trellis',href:root+'neutrino-cpu/vision/'},
        {text:'Check CPU and GPU splits for Q5_0',href:root+'neutrino-2/'}
      ];
    }
    const loyal = ['loyal','loyalai'].includes(name);
    const links = [];
    if (loyal || /^(?:loyalai)?loyal6gb(?:mtp|tq10)?(?:gguf)?$/.test(name)) {
      const mtp = name.includes('mtp');
      const params = new URLSearchParams({ctx,kv,mtp_ctx:ctx,mtp_kv:kv});
      links.push({
        text:mtp ? 'Loyal 6GB · Compare MTP memory' : 'Loyal 6GB · Run or convert locally',
        href:root + 'loyal-6gb/?' + params + (mtp ? '#mtp' : '')
      });
    }
    if (loyal || /^(?:loyal)?puli(?:30b)?(?:gguf)?$/.test(name)) {
      const start = Math.min(ctx,131072);
      links.push({
        text:'Loyal Puli 30B · Compare CPU layouts' + (ctx > start ? ' at 128K' : ''),
        href:root + 'loyal-puli-30b/#' + new URLSearchParams({layout:'gguf',ctx:start,kv,...budget})
      });
    }
    if (loyal || /^(?:loyal)?puli(?:15(?:30b)?)?(?:gguf)?$/.test(name)) {
      const start = Math.min(ctx,131072);
      const layout = name.endsWith('gguf') ? 'gguf' : 'packed';
      links.push({
        text:'Loyal Puli 1.5 · Check your file and run on CPU',
        href:root + 'loyal-puli-1-5/#' + new URLSearchParams({layout,ctx:start,kv,...budget})
      });
    }
    return links;
  }
  function compactRows(source, selected) {
    const variants = source.variants;
    if (variants.length <= 9) return variants;
    const keep = new Set([selected, variants[0], variants.at(-1)]);
    for (const bits of [2,3,4,5,6,8]) {
      const row = variants.filter(v => bitDepth(v.quant) === bits)
        .sort((a,b) => rank(a.quant) - rank(b.quant))[0];
      if (row) keep.add(row);
    }
    return variants.filter(v => keep.has(v));
  }
  function badge(link) {
    if (!/^https:\/\/(?:paulccg-which-gguf\.static\.hf\.space\/(?:inspect\.html)?|paul-cch\.github\.io\/which-gguf\/inspect\.html)#[\w%=&.\-/:+]+$/.test(link)) {
      throw Error('Use a public Which GGUF link');
    }
    return '[![Check GGUF memory](https://paul-cch.github.io/which-gguf/check-ram.svg)](' + link + ')';
  }
  function tensorSummary(types, source, build) {
    const rows = types[choiceKey(source,build)];
    if (!Array.isArray(rows) || !rows.length || rows.length > 128 ||
        rows.some(r => !Array.isArray(r) || r.length !== 4 || !/^[A-Z0-9_]+$/.test(r[0]) ||
          r.slice(1).some(n => !Number.isSafeInteger(n) || n <= 0))) throw Error('Invalid tensor rows');
    const sum = i => rows.reduce((a,r) => a+r[i],0);
    const bytes = sum(1), elements = sum(2), count = sum(3);
    if (bytes > size(build) || elements !== build.parameters ||
        new Set(rows.map(r => r[0])).size !== rows.length) throw Error('Inconsistent totals');
    return {rows,bytes,elements,count,overhead:size(build)-bytes};
  }
  async function metalResponse(response) {
    // A server can either deliver the gzip file itself or decode it in transit.
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes[0] === 31 && bytes[1] === 139) {
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Response(stream).json();
    }
    return JSON.parse(new TextDecoder().decode(bytes));
  }
  return {GiB, metalResponse, contexts, caches, cachePair, devices, defaults, size, pathOK, bitDepth, available, reserveFor, hasExperts, choiceKey,
    memoryState, parseNum, catalog, encode, command, hfCheck, guide, tableGuide, familyGuides, compactRows, badge, tensorSummary};
})();
if (typeof module !== 'undefined') module.exports = Fit;
