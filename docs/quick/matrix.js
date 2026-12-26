/* Resolve only catalog entries. The user’s URL never enters an outgoing link. */
const Quick = ((fit, hub, input) => {
  'use strict';
  const page = 'https://paul-cch.github.io/which-gguf/quick/';
  const app = 'https://paulccg-which-gguf.static.hf.space/';
  const sample = 'unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M';
  const base = {device:'cpu', memory:16, reserve:3, ctx:131072, kv:'f16'};
  const devices = ['cpu', 'mac'];
  const settings = ['memory','reserve','ctx','kv','device'];
  const fields = ['repo', 'rev', 'quant', ...settings];
  const check = (val) => { if (!val) throw Error('Invalid memory card'); };
  const ctxLabel = n => (n / 1024) + 'K';
  const gib = bytes => (bytes / fit.GiB).toFixed(2);
  const gap = bytes => Math.abs(bytes) < .005 * fit.GiB && bytes ? '<0.01' : gib(Math.abs(bytes));

  // The smaller catalog has CPU plans only. Keep the two profile namespaces
  // separate. In particular, never attach the core Metal rows to a CPU-only entry.
  function catalog(primary, extra) {
    const core = fit.catalog(primary);
    const loyal = fit.catalog(extra);
    const sources = [...primary.sources,...extra.sources];
    const repos = new Map([...core.repos,...loyal.repos]);
    const keys = new Map([...core.keys,...loyal.keys]);
    const more = new Set([...loyal.keys.values()].map(({build}) => build));
    check(repos.size === sources.length && keys.size === core.keys.size + loyal.keys.size);
    check(extra.sources.every(src => src.guide && !primary.sources.some(s=>s.base_model===src.base_model)));
    const group = source => loyal.repos.has(source.repo) ? loyal : core;
    return {
      data:{sources,snapshot:primary.snapshot},repos,keys,
      attachMetal:core.attachMetal,
      plan:(b, s, ctx) => (more.has(b) ? loyal : core).plan(b, s, ctx),
      choose:(source,s) => group(source).choose(source,s),
      summary:(list,s) => group(list[0]).summary(list,s),
    };
  }
  function budget(s) {
    return devices.includes(s?.device) &&
      [s.memory,s.reserve].every(n => typeof n === 'number' && Number.isInteger(n * 4)) &&
      s.memory >= 1 && s.memory <= 2048 && s.reserve >= 0 && s.reserve < s.memory;
  }
  function valid(s) {
    return budget(s) && fit.contexts.includes(s.ctx) && fit.caches.includes(s.kv);
  }
  function hardware(s) {
    check(budget(s));
    return {device:s.device, memory:s.memory, reserve:s.reserve};
  }
  // A model card has no file selection. Start with a common build so a
  // tighter budget does not silently change the example when the cache changes.
  function example(source) {
    for (const name of ['Q4_K_M','UD-Q4_K_M','UD-Q4_K_XL','Q4_K','Q4_0','IQ4_XS','Q4_K_S','IQ4_NL','MXFP4']) {
      const match = source.variants.find(b=>b.quant===name);
      if (match) return match;
    }
    return source.variants[0];
  }
  function resolve(index, s, raw, fromTab = false) {
    check(valid(s));
    if (typeof raw !== 'string' || raw.length > 4096 || /[\u0000-\u001f\u007f]/.test(raw)) return null;
    // A browser tab must be an HTTPS Hub page. Never match bits of an unrelated URL.
    if (fromTab && !/^https:\/\/(?:(?:www\.)?huggingface\.co|hf\.co)\//i.test(raw)) return null;
    const value = raw.split(/[?#]/,1)[0].trim();
    if (!value || (!/^https:\/\//i.test(raw) && value !== raw.trim())) return null;
    const result = hub.search(index,s,value,input);
    if (!result) return null;
    let hit = result;
    if (result.kind === 'filename') {
      if (result.matches.length !== 1) return null;
      hit = result.matches[0];
    }
    const {source,build} = hit;
    if (!source || !build) return null;
    if (result.kind === 'repo' || result.kind === 'base') return {source,build:example(source),kind:result.kind};
    return {source,build,kind:result.kind};
  }
  function open(index, hash) {
    if (!hash || hash === '#') {
      const match = index.keys.get(sample);
      check(match);
      return {...match, kind:'example', setup:{...base}};
    }
    check(typeof hash === 'string' && hash.length <= 1024);
    const params = new URLSearchParams(hash.replace(/^#/,''));
    check([...params.keys()].length === fields.length && fields.every(k=>params.has(k)));
    const entry = index.keys.get(params.get('repo') + ':' + params.get('quant'));
    check(entry && entry.source.revision === params.get('rev'));
    const number = k => {
      const raw = params.get(k);
      check(/^(?:0|[1-9]\d{0,3})(?:\.(?:25|5|75))?$/.test(raw));
      return Number(raw);
    };
    const setup = {device:params.get('device'),memory:number('memory'),reserve:number('reserve'),
      ctx:Number(params.get('ctx')),kv:params.get('kv')};
    check(valid(setup) && String(setup.ctx) === params.get('ctx'));
    return {...entry,kind:'shared',setup};
  }
  function guide(source, build, s) {
    const home = 'https://paul-cch.github.io/which-gguf/';
    const {ctx,kv,memory:ram,reserve} = s;
    if (['trellis','neutrino'].includes(source.guide)) {
      const file = source.guide === 'trellis' ? 'packed' : 'stock';
      return home + 'neutrino-cpu/#' + new URLSearchParams({ram:ram-reserve,ctx,key:kv,val:kv,file});
    }
    if (source.guide === 'loyal') return home + 'loyal-6gb/?' + new URLSearchParams({ctx,kv});
    if (['puli10','puli15'].includes(source.guide)) {
      const prefix = source.guide === 'puli10' ? 'loyal-puli-30b/' : 'loyal-puli-1-5/';
      const layout = source.repo.startsWith('LoyalAI/') ? build.quant : 'gguf';
      return home + prefix + '#' + new URLSearchParams({ctx,kv,ram,reserve,layout});
    }
    if (['iq2_mix','q2_k'].includes(source.guide)) {
      const p = new URLSearchParams({variant:source.guide,ctx:ctx/1024,k:kv,v:kv});
      if ([8,12,16,18,20,24,32,36,48,64].includes(ram) && [1,2,3,4,6,8].includes(reserve)) {
        p.set('ram',ram);
        p.set('reserve',reserve);
      }
      return home + 'pack-of-pups/#' + p;
    }
    throw Error('Unknown CPU guide');
  }
  function plan(index, {source, build}, s) {
    check(valid(s) && index.repos.get(source.repo) === source && source.variants.includes(build));
    const total = fit.available(s);
    const grid = fit.contexts.map(ctx => fit.caches.map(kv => {
      const p = index.plan(build,{...s,kv},ctx);
      if (!p) return null;
      const fits = p.total <= total;
      return {ctx,kv,bytes:p.total,spare:total-p.total,fits,status:p.status,
        version:p.version ?? null, state:p.state, work:p.work, model:p.model ?? build.model_bytes};
    }));
    const max = fit.caches.map((_,c) => grid.filter(row => row[c]?.fits).at(-1)?.[c].ctx ?? 0);
    const selected = grid[fit.contexts.indexOf(s.ctx)][fit.caches.indexOf(s.kv)];
    const config = {repo:source.repo,quant:build.quant,...hardware(s),kv:s.kv,ctx:s.ctx};
    const args = fit.encode(config);
    const url = page + '#' + args + '&rev=' + source.revision;
    const files = build.files.map(f => ({...f,href:'https://huggingface.co/' + source.repo +
      '/blob/' + source.revision + '/' + f.path}));
    const detail = !selected ? null : source.guide ? guide(source,build,s)
      : app + '#' + args + '&open=' + encodeURIComponent(files[0].href);
    return {grid,max,selected,total,files,size:fit.size(build),url,detail};
  }
  function embed(card) {
    check(card.url.startsWith(page+'#') && /^[\w=&.:/-]+$/.test(card.url.slice(page.length+1)));
    return '<iframe title="GGUF memory by context and KV cache" src="' +
      card.url.replaceAll('&','&amp;') + '" width="460" height="680" ' +
      'style="max-width:100%;border:0" loading="lazy" referrerpolicy="no-referrer"></iframe>';
  }
  return {base,sample,page,app,ctxLabel,gib,gap,catalog,example,budget,valid,hardware,resolve,open,plan,embed};
})(...(typeof module === 'undefined'
  ? [Fit,HubLink,GGUFInput]
  : [require('../engine.js'),require('../hub-link.js'),require('../inspect-core.js')]));
if (typeof module !== 'undefined') module.exports = Quick;
