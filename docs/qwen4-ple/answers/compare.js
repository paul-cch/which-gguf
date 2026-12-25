/* One verdict per original WinoGrande row. No question text in the bundled data. */
const PleCompare=(()=>{
  'use strict';
  function check(ok) {if(!ok) throw Error('Incompatible Qwen4 results. Reopen the original files.');}
  const keys=['iq4','q2','ptq','q1','ptq-q8','ptq-q4','q1-on'];
  const names=['IQ4_NL','Q2_0-opt','PTQ1_0','Q1_0','PTQ1_0','PTQ1_0','Q1_0'];
  const caches=['f16','f16','f16','f16','q8_0','q4_0','f16'];
  const states=['kept','lost','gained','missed'];
  const outcomes=['missed','gained','lost','kept'];
  function models(data) {
    check(data?.items===1267&&data.models?.length===keys.length&&
      data.sha==='6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c');
    const map=new Map();
    for(const [i,x] of data.models.entries()) {
      check(x.id===keys[i]&&x.table===names[i]&&x.cache===caches[i]);
      check(x.mode===(x.id==='q1-on'?'on':'auto')&&Number.isSafeInteger(x.pair_bytes)&&x.pair_bytes>0);
      check(/^[01]{1267}$/.test(x.bits)&&x.correct===x.bits.split('1').length-1);
      check(x.peak_kib.length===6&&x.peak_kib.every(n=>Number.isSafeInteger(n)&&n>0));
      check(/^https:\/\/huggingface\.co\/(qmint-ai|paulccg|unsloth)\/[A-Za-z0-9.-]+\/blob\/[0-9a-f]{40}\//.test(x.url));
      if(x.cache==='f16') {
        for(const row of [x.loaded_kib,x.scored_kib]) check(Array.isArray(row)&&row.length===6&&row.every(n=>Number.isSafeInteger(n)&&n>=0));
        check(x.loaded_kib.every(n=>x.id==='q1'?n>0:n===0));
      }
      const label=x.table+' · '+({f16:'F16',q8_0:'Q8',q4_0:'Q4'})[x.cache]+
        (x.id==='q1-on'?' · on demand':x.id==='q1'?' · auto':'');
      map.set(x.id,{...x,label,peak:Math.max(...x.peak_kib),low:Math.min(...x.peak_kib)});
    }
    const q=map.get('q1'),on=map.get('q1-on');
    check(q.bits===on.bits&&q.pair_bytes===on.pair_bytes&&q.url===on.url&&data.forced?.length===7);
    for(const [i,m] of data.forced.entries()) {
      check(m.group_id===i&&m.items===(i===6?24:i?211:212));
      if(i<6) check(q.peak_kib[i]===m.auto&&on.peak_kib[i]===m.on);
    }
    return map;
  }
  function compare(a,b) {
    check(a&&b&&a.id!==b.id&&a.bits.length===1267&&b.bits.length===1267);
    const rows=[],index={kept:[],gained:[],lost:[],missed:[],changed:[],all:[]};
    for(let i=0;i<1267;i++) {
      const status=outcomes[2*Number(a.bits[i])+Number(b.bits[i])];
      rows.push(status);
      index[status].push(i);
      if(a.bits[i]!==b.bits[i]) index.changed.push(i);
      index.all.push(i);
    }
    check(a.correct===index.kept.length+index.lost.length&&b.correct===index.kept.length+index.gained.length);
    return {a,b,rows,index,delta:b.correct-a.correct,peak:b.peak-a.peak,disk:b.pair_bytes-a.pair_bytes,
      kind:a.table===b.table?(a.mode!==b.mode?'loading':'cache'):
        a.cache===b.cache?(a.mode!==b.mode?'table-loading':'table'):'both'};
  }
  function readHash(hash) {
    const p=new URLSearchParams(hash.replace(/^#/,''));
    const a=keys.includes(p.get('from'))?p.get('from'):'iq4';
    const b=keys.includes(p.get('to'))&&p.get('to')!==a?p.get('to'):a==='q1'?'iq4':'q1';
    const x=p.get('row');
    return {a,b,row:/^\d{1,4}$/.test(x)&&Number(x)<1267?Number(x):null,
      filter:[...states,'changed','all'].includes(p.get('filter'))?p.get('filter'):'changed'};
  }
  function nearby(list,current,step) {
    check(list.length>0&&(step===1||step===-1));
    const at=list.indexOf(current);
    if(at<0) return step===1?list[0]:list.at(-1);
    return list[(at+step+list.length)%list.length];
  }
  function blockSummary(pair) {
    return Array.from({length:6},(_,k)=>{
      const part=pair.rows.filter((_,i)=>i%6===k);
      const lost=part.filter(x=>x==='lost').length,gained=part.filter(x=>x==='gained').length;
      return {id:k,count:part.length,gained,lost,delta:gained-lost,peakA:pair.a.peak_kib[k],peakB:pair.b.peak_kib[k]};
    });
  }
  function delta(n,unit,places) {
    return n===0?'Same':Math.abs(n).toFixed(places)+' '+unit+(n>0?' more':' less');
  }
  function headline(p) {
    const disk=p.disk===0?'Same files':delta(p.disk/2**30,'GiB',2)+' on disk';
    const peak=p.peak===0?'Same peak RAM':delta(p.peak/1024,'MiB',0)+' at peak';
    return [disk,peak];
  }
  function state(catalog,options) {
    const {a,b}=options;
    const pair=compare(catalog.get(a),catalog.get(b));
    const filter=pair.index[options.filter]?.length?options.filter:'all';
    const row=pair.index[filter].includes(options.row)?options.row:pair.index[filter][0];
    return {a,b,pair,filter,row};
  }
  return {models,compare,readHash,nearby,blockSummary,headline,state};
})();
if(typeof module!=='undefined') module.exports=PleCompare;
