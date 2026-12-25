/* WinoGrande has two options. Every changed choice must be a gain or a loss. */
const WinoChoices = (() => {
  'use strict';
  const names = {f16:'F16', q8_0:'Q8', q4_0:'Q4'};
  const pairs = [['f16','f16'], ['q8_0','f16'], ['q4_0','f16'], ['q4_0','q8_0']];
  const views = {q4:2, q8:1, pair:3};
  const source = 'https://huggingface.co/datasets/allenai/winogrande/viewer/winogrande_xl/validation?row=';
  const ok = valid => { if (!valid) throw Error('Inconsistent WinoGrande choices'); };
  function fixed(n,max) { return Number.isSafeInteger(n) && n>=0 && n<=max; }
  function checkRow(row, n, before, block=-1) {
    ok(row.items===n && fixed(row.correct,n) && fixed(before,n));
    for (const key of ['gained','lost','ties']) {
      const ids=row[key];
      ok(Array.isArray(ids) && ids.every((id,i)=>
        fixed(id,block<0?n-1:1266) && (block<0||id%6===block) && (!i||ids[i-1]<id)));
    }
    const {gained,lost}=row;
    const wins=new Set(gained);
    ok(lost.every(id=>!wins.has(id)) && lost.length<=before && gained.length<=n-before);
    ok(row.changed===gained.length+lost.length && before+gained.length-lost.length===row.correct);
  }
  function same(a,b) { return a.length===b.length && a.every((x,i)=>x===b[i]); }
  function checkGroup(group,block=-1) {
    const n=block<0?1267:block===0?212:211;
    ok(group.length===4 && group[0].changed===0);
    group.forEach((row,i)=>{
      const [a,b]=pairs[i];
      ok(row.cache===a && row.reference===b);
      checkRow(row,n,group[i===3?1:0].correct,block);
    });
    const [,q8,q4,vs]=group;
    ok(q4.correct===vs.correct && same(q4.ties,vs.ties));
    const turns=(r)=>new Map([...r.gained.map(i=>[i,1]),...r.lost.map(i=>[i,-1])]);
    const a=turns(q8), b=turns(q4), c=turns(vs);
    for(const id of new Set([...a.keys(),...b.keys(),...c.keys()])) {
      ok((b.get(id)||0)-(a.get(id)||0)===(c.get(id)||0));
    }
  }
  function load(data,model,runtime) {
    ok(['repo_id','quant','revision'].every(k=>data[k]===model[k]) && data.runtime_revision===runtime);
    ok(data.input_sha256==='6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c');
    ok(data.groups.length===6 && data.threads===4);
    checkGroup(data.overall);
    data.groups.forEach(checkGroup);
    data.overall.forEach((r,i)=>{
      for(const field of ['correct','items','changed']) {
        ok(r[field]===data.groups.reduce((n,g)=>n+g[i][field],0));
      }
      for(const field of ['gained','lost','ties']) {
        ok(same(r[field],data.groups.flatMap(g=>g[i][field]).sort((a,b)=>a-b)));
      }
    });
    const serial=data.serial_f16;
    checkRow(serial,24,serial.reference_correct);
    ok(Number.isFinite(serial.max_abs_margin_change) && serial.max_abs_margin_change>=0);
    const decode=hash=>{
      const key=new URLSearchParams(hash.replace(/^#/,'')).get('answers');
      return Object.hasOwn(views,key)?key:'q4';
    };
    function compare(key) {
      ok(Object.hasOwn(views,key));
      const i=views[key];
      const row=data.overall[i], ref=data.overall[i===3?1:0];
      const bothCorrect=row.correct-row.gained.length;
      const bothWrong=row.items-row.changed-bothCorrect;
      return {row,ref,bothCorrect,bothWrong,net:row.correct-ref.correct,
        candidate:names[row.cache],reference:names[row.reference],
        groups:data.groups.map(group=>group[i])};
    }
    return {compare,decode,serial,readings:data.overall.slice(0,3)};
  }
  return {names,views,source,load};
})();
if (typeof module!=='undefined') module.exports=WinoChoices;
