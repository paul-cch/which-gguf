/* Markdown for public GGUFs. No clipboard access, user budgets or untrusted link targets. */
const MemoryCard = (() => {
  'use strict';
  const fit = typeof module === 'undefined' ? Fit : require('./engine.js');
  const app = 'https://paulccg-which-gguf.static.hf.space/';
  const hub = 'https://huggingface.co/';
  const gib = bytes => {
    if (!Number.isSafeInteger(bytes) || bytes <= 0) throw Error('Invalid byte count');
    return bytes < 0.005 * fit.GiB ? '<0.01' : (bytes / fit.GiB).toFixed(2);
  };
  function sourceURL(source, build) {
    if (!fit.pathOK(source.repo) || source.repo.split('/').length !== 2 ||
        /^(spaces|datasets|buckets)\//i.test(source.repo) || !/^[a-f0-9]{40}$/.test(source.revision) ||
        !build.files.length || !build.files.every(f => fit.pathOK(f.path) && /\.gguf$/i.test(f.path) &&
          Number.isSafeInteger(f.bytes) && f.bytes > 0)) throw Error('Expected a pinned public GGUF');
    return hub + source.repo + '/blob/' + source.revision + '/' + build.files[0].path;
  }
  function table(entries, state, backend, url) {
    const {ctx,kv} = state;
    const [k,v] = fit.cachePair(kv).map(x => x.toUpperCase());
    const cache = k === v ? k + ' cache' : k + ' keys, ' + v + ' values';
    if (!fit.contexts.includes(ctx) || !entries.length) throw Error('Unknown context or empty selection');
    // Keep comparisons readable on model cards. Include shorter contexts for small models.
    const windows = new Set([8192,32768,131072,ctx]);
    for (const e of entries) {
      if (![...windows].some(n => e.plan(n))) {
        const last = fit.contexts.filter(n => n < 8192 && e.plan(n)).at(-1);
        if (last) windows.add(last);
      }
    }
    const columns = [...windows].sort((a,b) => a-b).filter(n => entries.some(e => e.plan(n)));
    if (!columns.length) return null;
    const single = entries.every(e => e.source.repo === entries[0].source.repo);
    const title = 'Estimated ' + backend + ' · ' + cache + ' · GiB';
    const repo = single ? entries[0].source.repo : '';
    const headers = ['GGUF', 'Disk', ...columns.map(n => n / 1024 + 'K')];
    const rows = entries.map(({source,build,plan}) => {
      const file = sourceURL(source,build);
      const name = build.quant || build.files[0].path;
      if (!fit.pathOK(name)) throw Error('Invalid build name');
      const label = (single ? '' : source.repo + ':') + name;
      const parts = build.files.length;
      const cells = [gib(fit.size(build)), ...columns.map(n => {
        const p = plan(n);
        return p ? gib(p.total) : '—';
      })];
      return {file,label,parts,cells};
    });
    let note = 'llama.cpp text buffers only. Leave room for the runtime and OS.';
    if (rows.some(row => row.parts > 1)) note += ' Sizes include all parts. Links open part one.';
    if (rows.some(row => row.cells.includes('—'))) note += ' A dash means no plan.';
    const line = cells => '| ' + cells.join(' | ') + ' |';
    const markdown = [
      '**' + title + '**' + (repo ? ' · `' + repo + '`' : ''), '',
      line(headers), line(headers.map((_,i) => i ? '---:' : ':---')),
      ...rows.map(row => line([
        '[`' + row.label + '`](' + row.file + ')' + (row.parts > 1 ? ' (' + row.parts + ' parts)' : ''),
        ...row.cells
      ])), '',
      note + ' [Change the settings in Which GGUF?](' + url + ')'
    ].join('\n');
    return {title,repo,headers,rows,note,url,markdown};
  }
  function indexed(index, state, scope) {
    const focus = index.keys.get(state.repo + ':' + state.quant);
    if (!focus || !fit.devices.includes(state.device) || !fit.caches.includes(state.kv)) throw Error('Unknown setup');
    const chosen = scope === 'repo' ? focus.source.variants.map(build => ({source:focus.source,build})) :
      scope === 'compare' ? state.pins.map(key => index.keys.get(key)) : scope === 'file' ? [focus] : [];
    if (!chosen.length || chosen.some(x => !x) ||
        (scope === 'compare' && (chosen.length < 2 || chosen.length > 4))) throw Error('Check the build selection');
    // GPU mode uses CPU buffers as a rough cross-check. Never present these numbers as VRAM.
    const device = state.device === 'mac' ? 'mac' : 'cpu';
    const backend = device === 'mac' ? 'Apple M3 unified memory' : 'CPU RAM';
    const {source,build} = scope === 'compare' ? chosen[0] : focus;
    const params = new URLSearchParams({repo:source.repo,quant:build.quant,ctx:state.ctx,kv:state.kv,device});
    if (scope === 'compare') for (const item of chosen) params.append('pin',fit.choiceKey(item.source,item.build));
    const entries = chosen.map(item => ({...item,plan:n => index.plan(item.build,state,n)}));
    return table(entries, state, backend, app + '#' + params.toString().replaceAll('%2F','/').replaceAll('%3A',':'));
  }
  function inspected(remote, plans, selected, planner) {
    if (!remote || !plans.includes(selected) || !['linux','wasm'].includes(planner)) throw Error('Check a public file first');
    const url = sourceURL(remote,remote);
    const {ctx,kv} = selected;
    const params = new URLSearchParams({url,ctx,kv,planner});
    const page = kv.includes(':') ? 'https://paul-cch.github.io/which-gguf/' : app;
    const plan = n => plans.find(p => p.ctx === n && p.kv === kv);
    return table([{source:remote,build:remote,plan}], selected,
      planner === 'linux' ? 'Linux CPU RAM' : 'CPU RAM (browser plan)', page + 'inspect.html#' + params);
  }
  return {indexed,inspected};
})();
if (typeof module !== 'undefined') module.exports = MemoryCard;
