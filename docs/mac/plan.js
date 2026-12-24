/* A model counts once, even when several publishers offer files for it. */
const Mac = (F => {
  'use strict';
  const tiers = [8,16,24,32,48,64,96,128];
  const options = [0,4,5,6,8];
  const tabs = ['fits','change','cache','all'];
  const defaults = {memory:16,compare:24,reserve:4,ctx:32768,kv:'f16',bits:4,tab:'fits'};
  function decode(hash) {
    const p = new URLSearchParams(hash.replace(/^[?#]/,''));
    const memory = F.parseNum(p.get('memory'),16,1,2048);
    const reserve = F.parseNum(p.get('reserve'),F.reserveFor('mac',memory),0,memory-0.25);
    const compare = F.parseNum(p.get('compare'),tiers.find(n=>n>memory) || Math.min(2048,memory+32),
      Math.max(1,reserve+0.25),2048);
    const choice = (k,values) => values.find(v=>String(v)===p.get(k)) ?? defaults[k];
    return {memory,compare,reserve,ctx:choice('ctx',F.contexts),kv:choice('kv',F.caches),
      bits:choice('bits',options),tab:choice('tab',tabs)};
  }
  function encode(s) {
    return new URLSearchParams(Object.keys(defaults).map(k=>[k,s[k]])).toString();
  }
  const cap = (s,n=s.memory) => Math.round((n - s.reserve) * F.GiB);
  const next = cache => ({f16:'q8_0',q8_0:'q4_0',q4_0:'q8_0'})[cache];
  const fits = (plan, bytes) => plan != null && bytes >= plan.total;
  function one(index, family, s) {
    const files = [];
    let smallest, alternative;
    const state = {...s,device:'mac'};
    const other = {...state,kv:next(s.kv)};
    for (const source of family.sources) {
      for (const build of source.variants) {
        if (F.bitDepth(build.quant) < s.bits) continue;
        const main = index.plan(build,state);
        const alt = index.plan(build,other);
        if (!main && !alt) continue;
        const choice = {source,build,main,alt};
        files.push(choice);
        if (main && (!smallest || main.total < smallest.main.total)) smallest = choice;
        if (alt && (!alternative || alt.total < alternative.alt.total)) alternative = choice;
      }
    }
    const here = fits(smallest?.main,cap(s));
    const there = fits(smallest?.main,cap(s,s.compare));
    const otherFits = fits(alternative?.alt,cap(s));
    const pop = Math.max(...family.sources.map(r=>r.downloads || 0));
    return {name:family.name,files,smallest,alternative,here,there,otherFits,pop};
  }
  function compare(index,s) {
    const rows = index.models.map(family=>one(index,family,s))
      .sort((a,b)=>b.pop-a.pop || a.name.localeCompare(b.name));
    const count = fn => rows.filter(fn).length;
    const chart = [...new Set([...tiers,s.memory,s.compare])].sort((a,b)=>a-b)
      .map(n=>({size:n,n:n <= s.reserve ? null : count(r=>fits(r.smallest?.main,cap(s,n)))}));
    const plans = count(r=>r.smallest);
    return {rows,chart,plans,fits:count(r=>r.here),other:count(r=>r.there),
      change:count(r=>r.here!==r.there),cache:count(r=>r.here!==r.otherFits),all:rows.length};
  }
  function shown(data, tab, query='') {
    const norm = q=>q.toLowerCase().replace(/[-_ /.:]/g,'');
    const key = norm(query);
    const match = r => norm(r.name).includes(key) ||
      r.files.some(f=>norm(f.source.repo+' '+f.build.quant).includes(key));
    return data.rows.filter(r=>(tab==='all' || (tab==='change' && r.here!==r.there) ||
      (tab==='cache' && r.here!==r.otherFits) || (tab==='fits' && r.here)) && (!key || match(r)));
  }
  function picker(choice,s,memory=s.memory,kv=s.kv) {
    return F.encode({repo:choice.source.repo,quant:choice.build.quant,ctx:s.ctx,kv,
      device:'mac',memory,reserve:s.reserve,pins:[]});
  }
  function csv(rows,s) {
    const lines = [['model','repo_id','quant','revision','context_tokens','kv_type','memory_gib','reserve_gib',
      'compare_gib','metal_mib','host_mib','upper_mib','spare_mib','fits','fits_compare','cache_compare',
      'cache_compare_mib','llama_build','llama_cpp','file_bytes','plan_bytes','chat_bytes','plan_minus_chat_bytes']];
    for (const row of rows) for (const f of row.files) {
      const p = f.main;
      if (!p) continue;
      lines.push([row.name,f.source.repo,f.build.quant,f.source.revision,s.ctx,s.kv,s.memory,s.reserve,
        s.compare,p.metal/2**20,p.host/2**20,p.total/2**20,p.spare/2**20,p.spare>=0,
        s.compare > s.reserve ? fits(p,cap(s,s.compare)) : '',next(s.kv),f.alt ? f.alt.total/2**20 : '',
        p.version,p.commit,F.size(f.build),p.planBytes,p.chatBytes,p.planBytes-p.chatBytes]);
    }
    return lines.map(line=>line.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n')+'\r\n';
  }
  return {tiers,options,tabs,defaults,decode,encode,cap,compare,shown,picker,csv,next};
})(typeof module === 'undefined' ? Fit : require('../engine.js'));
if (typeof module !== 'undefined') module.exports = Mac;
