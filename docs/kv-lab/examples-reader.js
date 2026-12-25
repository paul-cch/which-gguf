/* Restore shared token IDs once per sentence. Check every score before displaying it. */
const CacheExamples = (() => {
  'use strict';
  function load(data,core) {
    function guard(ok) { if(!ok) throw Error('Inconsistent saved scores'); }
    guard(data.version===1 && data.rows.length===64 &&
      data.sha256.join()===core.models.map(m=>m.sha).join() &&
      data.bytes.join()==='5898240,4116480,2641920');
    const seen=new Set();
    return data.rows.map((r,index)=>{
      const parts=core.clean(r.parts);
      const key=core.tsv(parts);
      guard(!seen.has(key));
      seen.add(key);
      guard(r.prefix.length===2 && r.native.length===2 && r.browser.length===2);
      const byWeight=r.browser.map((set,w)=>{
        guard(set.length===3 && r.native[w].length===3);
        const results=core.check(set.map((item,k)=>{
          const sides=[0,1].map(s=>{
            guard(item[2+s].length===r.tokens.length);
            return {prefix:r.prefix[s],nll:item[s],tokens:r.tokens.map(([id,hex],i)=>({id,hex,nll:item[2+s][i]}))};
          });
          return {bytes:data.bytes[k],sides};
        }),parts);
        const metrics=results.map(core.compare);
        const native=r.native[w].map(pair=>{
          guard(pair.length===2 && pair.every(v=>Number.isFinite(v) && v>=0));
          return core.compare({sides:pair.map(nll=>({nll,tokens:[]}))});
        });
        const q4=metrics[2].winner!==metrics[0].winner, q8=metrics[1].winner!==metrics[0].winner;
        const cpu=metrics.some((v,i)=>v.winner!==native[i].winner);
        return {results,metrics,native,flags:{all:true,q4,q8,cpu,same:!q4&&!q8}};
      });
      return {parts,index,byWeight};
    });
  }
  return {load};
})();
if(typeof module!=='undefined') module.exports=CacheExamples;
