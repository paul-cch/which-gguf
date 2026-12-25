/* Match only public Hub addresses. No requests and no reading the clipboard. */
const HubLink = (() => {
  'use strict';
  const site = 'https://paul-cch.github.io/which-gguf/';
  const fields = ['device','memory','reserve','ctx','kv'];
  function target(setup) {
    const p = new URLSearchParams();
    for (const key of fields) p.set(key,setup[key]);
    return site + '#' + p + '&open=';
  }

  function bookmark(setup) {
    // All settings come from the validated picker. Carry only the public path.
    const dest = JSON.stringify(target(setup));
    return 'javascript:(()=>{const l=location;if(["https://huggingface.co","https://www.huggingface.co","https://hf.co"].includes(l.origin))' +
      'window.open(' + dest + '+encodeURIComponent(l.origin+l.pathname),"_blank","noopener,noreferrer")})()';
  }

  function resolve(index, setup, input, parser) {
    if (typeof input !== 'string' || input.length>4096) throw Error('Invalid Hub URL');
    const query = parser.parseLink(input);
    const id = query.repo.toLowerCase();
    const direct = index.data.sources.find(r=>r.repo.toLowerCase()===id);
    const inspect = {kind:'inspect',query};
    if (direct) {
      if (query.revision!=='main' && query.revision!==direct.revision) return inspect;
      if (query.path || query.folder) {
        const matches = direct.variants.filter(b=>query.path ?
          b.files.some(f=>f.path===query.path) : b.files.every(f=>f.path.startsWith(query.folder+'/')));
        if (matches.length!==1) return inspect;
        return {kind:query.folder?'folder':'file',query,source:direct,build:matches[0]};
      }
      return {kind:'repo',query,source:direct,build:index.choose(direct,setup)};
    }
    // Pinned upstream revisions and file URLs must never select a conversion.
    if (query.path || query.folder || query.revision!=='main') return inspect;
    const sources = index.data.sources.filter(r=>r.base_model?.toLowerCase()===id);
    if (!sources.length) return inspect;
    const summary = index.summary(sources,setup);
    const best = summary.recommended ?? summary.smallest;
    const source = best?.source ?? sources[0];
    const build = best?.build ?? index.choose(source,setup);
    return {kind:'base',query,source,build,publishers:sources.length};
  }

  // A label in a llama.cpp -hf argument specifies a build. It must not be
  // replaced by the one the picker would recommend for the current budget.
  function search(index, setup, text, parser) {
    const raw = text.trim();
    if (/^[\w.-]+(?:\/[\w.-]+)*\.gguf$/i.test(raw) && parser.safePath(raw)) {
      const exact=raw.includes('/');
      const matches=[];
      for (const source of index.data.sources) for (const build of source.variants) {
        const part=build.files.find(f=>exact ? f.path===raw : f.path.split('/').at(-1)===raw);
        if (part) matches.push({source,build});
      }
      return {kind:'filename',matches,lookup:exact ? {path:raw} : {name:raw}};
    }
    const flag = /^(?:-hf|-hfr|--hf-repo)(?:[ \t]+|=)/.exec(raw);
    const value = flag ? raw.slice(flag[0].length) : raw;
    const named = /^([\w.-]+\/[\w.-]+):([\w-]+)$/.exec(value);
    if (!flag && !named && !value.includes('/')) return null;
    if (flag || named) {
      if (raw.length>4096 || /[\x00-\x08\x0a-\x1f\x7f]/.test(raw)) return {kind:'invalid'};
      const repo = named ? named[1] : value;
      // Accept only this single option and argument. Never parse whole commands.
      if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) return {kind:'invalid'};
      let query;
      try { query=parser.parseLink(repo); } catch { return {kind:'invalid'}; }
      const label = named ? named[2] : 'Q4_K_M';
      const source=index.data.sources.find(r=>r.repo.toLowerCase()===repo.toLowerCase());
      const matches=source?.variants.filter(b=>b.quant.toLowerCase()===label.toLowerCase());
      if (matches?.length!==1) return {kind:'inspect',query,label};
      return {kind:'label',query,source,build:matches[0]};
    }
    try { return resolve(index,setup,value,parser); }
    catch {
      return /^(?:[\w+.-]+:|(?:www\.)?(?:hf\.co|huggingface\.co)\/)/i.test(value) ?
        {kind:'invalid'} : null;
    }
  }

  return {resolve,target,bookmark,search};
})();
if (typeof module!=='undefined') module.exports=HubLink;
