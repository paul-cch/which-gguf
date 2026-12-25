/* b13638 prints the host cache counters at context destruction. */
const CacheLog = (() => {
  'use strict';
  const limit=2*1024*1024;
  function expect(ok,message) {
    if(!ok) {
      const error=new Error(message);
      error.publicMessage=message;
      throw error;
    }
  }
  function parse(text) {
    expect(typeof text==='string'&&text.length<=limit,'Choose a log of at most 2 MiB or paste its last cache lines.');
    const lines=text.split(/\r\n?|\n/);
    const rows=[];
    let skipped=0,largeCopies=0;
    for(let i=0;i<lines.length;i++) {
      let line=lines[i];
      if(!line.includes('llama_moe_cache:')) continue;
      if(line.length>4096) {skipped++;continue;}
      if(line.trimStart().startsWith('{')) {
        try {
          const obj=JSON.parse(line);
          line=[obj?.message,obj?.msg,obj?.text].find(s=>typeof s==='string'&&s.includes('llama_moe_cache:'))||'';
        } catch {skipped++;continue;}
      }
      line=line.replace(/\x1b\[[\d;]*m/g,'').trimEnd();
      if(line.includes('llama_moe_cache: large batches:')) {largeCopies++;continue;}
      const start=line.indexOf('llama_moe_cache: ubatch');
      if(start<0) continue;
      const match=/^llama_moe_cache: ubatch\s+(<=|>)\s+8:\s+hits = (\d{1,15}), misses = (\d{1,15})(?: \((\d{1,15}) on the CPU\))?, hit rate = (\d{1,3}\.\d{2})%, uploaded = (\d{1,13}\.\d{2}) MiB$/.exec(line.slice(start));
      if(!match) {skipped++;continue;}
      const [,kind,h,m,c,printed,volume]=match;
      const hits=Number(h),misses=Number(m),cpu=c===undefined?null:Number(c);
      const requests=hits+misses,rate=100*hits/requests,uploaded=Number(volume);
      if(!requests||cpu>misses||Math.abs(rate-Number(printed))>0.005001||
        ((misses===0||cpu===misses)&&uploaded>0)) {skipped++;continue;}
      rows.push({line:i+1,bucket:kind==='<='?'small':'large',hits,misses,cpu,
        copies:cpu===null?null:misses-cpu,requests,rate,uploaded});
      expect(rows.length<=128,'Paste a shorter part of the log, up to 128 cache reports.');
    }
    expect(rows.length,skipped?
      'No valid cache totals. Check the complete hit, miss, CPU and upload numbers from the same line.':
      'No cache counters here. Use -lv 4, run a prompt and exit llama.cpp cleanly. Copy the lines starting with llama_moe_cache: ubatch.');
    return {rows,skipped,largeCopies};
  }
  return {parse,limit};
})();
if(typeof module!=='undefined') module.exports=CacheLog;
