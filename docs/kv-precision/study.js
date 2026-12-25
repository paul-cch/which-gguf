/* Keep each model, passage and window paired with its own F16 reference. */
const KVStudy = (() => {
  'use strict';
  const mib = 2 ** 20;
  const windows = [2048, 16384];
  const models = {qwen4:'Qwen4 35B A3B', glimmer:'Muse Glimmer 1.5 30B'};
  const formats = {
    f16: ['f16','f16'], q8: ['q8_0','q8_0'], q4: ['q4_0','q4_0'],
    q8k: ['q8_0','q4_0'], q8v: ['q4_0','q8_0']
  };
  const labels = {f16:'F16', q8:'Q8', q4:'Q4', q8k:'Q8 keys · Q4 values', q8v:'Q4 keys · Q8 values'};
  const simple = {f16:'F16', q8_0:'Q8', q4_0:'Q4'};
  const names = Object.keys(models);
  function check(ok) { if (!ok) throw Error('Incomplete or inconsistent cache study'); }
  const near = (a,b) => Math.abs(a-b) <= Math.max(Math.abs(b)*1e-10,1e-12);
  const number = n => Number.isSafeInteger(n) && n >= 0;
  const ratio = (a,b) => a / b;
  const change = (a,b) => (ratio(a,b)-1)*100;
  const name = r => Object.keys(formats).find(k=>{
    const [a,b]=formats[k];
    return r.key_type===a && r.value_type===b;
  });
  const point = (r,p) => p ? r.passages[p-1] : r;
  const tag = r => simple[r.key_type]+' / '+simple[r.value_type];
  const short = n => n / 1024 + 'K';
  const textFlags = (r,n=r.context_tokens) =>
    '-c '+n+' -ctk '+r.key_type+' -ctv '+r.value_type+' -fa on -b 512 -ub 128 -ngl 0 -t 4 -tb 4 --no-repack'+
    (r.model==='glimmer'?' --swa-full':'');
  function validateScores(r, base) {
    check(r.passages.length===4 && r.predictions===4092);
    const quantities=['predictions','correct','changed','gained','lost'];
    for(let i=0;i<=4;i++) {
      const row=point(r,i), ref=point(base,i);
      check(row.predictions===(i?1023:4092) && quantities.every(k=>number(row[k])&&row[k]<=row.predictions));
      check(Number.isFinite(row.ppl) && row.ppl>=1 && Number.isFinite(row.ratio_to_f16) &&
        near(row.ratio_to_f16,row.ppl/ref.ppl));
      check(row.gained+row.lost<=row.changed && row.correct===ref.correct+row.gained-row.lost);
      check(row.lost<=ref.correct && row.changed-row.lost<=row.predictions-ref.correct);
      if (base===r) check(row.changed===0);
    }
    for(const key of quantities) check(r[key]===r.passages.reduce((s,p)=>s+p[key],0));
    check(near(r.ppl, Math.exp(r.passages.reduce((s,p)=>s+Math.log(p.ppl),0)/4)));
  }
  function load(data) {
    check(data.runtime==='cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4');
    const lookup=new Map(), codes={};
    const get=(model,ctx,code)=>lookup.get([model,ctx,code].join('/'));
    for (const r of data.settings) {
      const code=name(r);
      check(code && names.includes(r.model) && windows.includes(r.context_tokens));
      check(!get(r.model,r.context_tokens,code));
      check(['key_bytes','value_bytes','kv_bytes','rotation_bytes','recurrent_bytes','context_bytes','peak_kib'].every(k=>number(r[k])));
      check(r.kv_bytes===r.key_bytes+r.value_bytes && r.kv_bytes>0 && r.peak_kib>0);
      check(r.context_bytes===r.kv_bytes+r.rotation_bytes+r.recurrent_bytes);
      check(r.swa_full===true && number(r.compact_context_bytes));
      const sliding=r.model==='glimmer' && r.context_tokens===16384;
      const expected=sliding?r.kv_bytes*(13*16384+39*2304)/(52*16384):r.kv_bytes;
      check(r.compact_context_bytes===expected+r.rotation_bytes+r.recurrent_bytes);
      lookup.set([r.model,r.context_tokens,code].join('/'),r);
    }
    for(const model of names) {
      const info=data.models[model];
      check(info && /^[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-]+$/.test(info.repo_id) &&
        /^[a-f0-9]{40}$/.test(info.revision) && /^[a-zA-Z0-9_-]+$/.test(info.quant));
      codes[model]=Object.keys(formats).filter(k=>windows.every(n=>get(model,n,k)));
      const all=codes[model];
      check(all.length===Object.keys(formats).length);
      for(const n of windows) {
        const base=get(model,n,'f16');
        for(const code of Object.keys(formats)) {
          const row=get(model,n,code);
          check(!!row===all.includes(code));
          if(row) validateScores(row,base);
        }
      }
    }
    function decode(hash) {
      const q = new URLSearchParams(hash.replace(/^[?#]/,''));
      const model=names.includes(q.get('model'))?q.get('model'):'qwen4';
      const code=codes[model].includes(q.get('cache'))?q.get('cache'):'q4';
      const ctx=windows.find(n=>String(n)===q.get('ctx'))||windows[1];
      return {model,code,ctx};
    }
    function summary(s) {
      const {model,code,ctx}=s;
      check(codes[model]?.includes(code)&&windows.includes(ctx));
      const rows=windows.map(n=>get(model,n,code));
      const active=get(model,ctx,code),base=get(model,ctx,'f16');
      const reference=code==='q8k'?'q8v': code==='q8v'?'q8k':'f16';
      const pairs=windows.map((n,i)=>[rows[i],get(model,n,reference)]);
      const relative=([row,ref],i)=>ratio(point(row,i).ppl,point(ref,i).ppl);
      const chart=Array.from({length:5},(_,i)=>{
        const [before,after]=pairs.map(pair=>relative(pair,i));
        return {passage:i,before,after,ratio:after/before};
      });
      const different=active.changed-active.gained-active.lost;
      return {model,code,ctx,reference,active,base,rows,chart,different,
        delta:change(active.ppl,base.ppl),saved:base.context_bytes-active.context_bytes,
        compactSaved:base.compact_context_bytes-active.compact_context_bytes,
        flags:textFlags(active),all:codes[model].map(k=>get(model,ctx,k))};
    }
    return {get,decode,summary,codes,models:data.models};
  }
  function encode(s) { return new URLSearchParams({model:s.model,cache:s.code,ctx:s.ctx}).toString(); }
  return {models,names,formats,labels,simple,load,encode,mib,windows,name,tag,short,textFlags,change};
})();
if (typeof module!=='undefined') module.exports=KVStudy;
