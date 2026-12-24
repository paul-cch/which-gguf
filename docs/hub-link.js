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
      if (query.path) {
        const matches = direct.variants.filter(b=>b.files.some(f=>f.path===query.path));
        if (matches.length!==1) return inspect;
        return {kind:'file',query,source:direct,build:matches[0]};
      }
      return {kind:'repo',query,source:direct,build:index.choose(direct,setup)};
    }
    // Pinned upstream revisions and file URLs must never select a conversion.
    if (query.path || query.revision!=='main') return inspect;
    const sources = index.data.sources.filter(r=>r.base_model?.toLowerCase()===id);
    if (!sources.length) return inspect;
    const summary = index.summary(sources,setup);
    const best = summary.recommended ?? summary.smallest;
    const source = best?.source ?? sources[0];
    const build = best?.build ?? index.choose(source,setup);
    return {kind:'base',query,source,build,publishers:sources.length};
  }

  return {resolve,target,bookmark};
})();
if (typeof module!=='undefined') module.exports=HubLink;
