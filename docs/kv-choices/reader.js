/* KV Choices 1 reports contain differences, not the label of every unchanged item. */
const ChoiceReport = (() => {
  'use strict';
  const revision = 'cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4';
  const scorer = '0be2d6d056d76c2a2555376c5b0b3341de03fc4641f6ee9f4fc905c4387129ce';
  const dataset = '6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c';
  const codes = ['f16','q8_0','q4_0'];
  const labels = ['F16','Q8','Q4'];
  const pairs = [[0,0],[1,0],[2,0],[2,1]];
  const keys = ['base','q8','q4','pair'];
  const limit = 1048576;
  function expect(value, detail='The answer counts or row numbers disagree.') {
    if (!value) {
      const error = new Error(detail);
      error.publicMessage = detail;
      throw error;
    }
  }
  const int = (v,lo,hi) => Number.isSafeInteger(v) && v>=lo && v<=hi;
  const object = v => v!==null && typeof v==='object' && !Array.isArray(v);
  const digest = s => typeof s==='string' && /^[a-f0-9]{64}$/.test(s);
  function shape(obj, fields) {
    expect(object(obj) && Object.keys(obj).length===fields.length &&
      fields.every(f=>Object.hasOwn(obj,f)), 'Use a complete JSON report from KV Choices 1.0.');
  }
  const equal = (a,b) => a.length===b.length && a.every((v,i)=>v===b[i]);
  const lists = ['gained','lost','ties'];
  const counts = ['items','correct','changed'];
  function row(r,n,block,serial=false) {
    shape(r,[...counts,...lists,...(serial?['max_abs_margin_change']:['cache','reference'])]);
    expect(r.items===n && int(r.correct,0,n) && int(r.changed,0,n));
    for (const key of lists) {
      const ids=r[key];
      expect(Array.isArray(ids) && ids.length<=n && ids.every((v,i)=>
        int(v,0,block===null?n-1:1266) && (block===null||v%6===block) && (!i||ids[i-1]<v)));
    }
    const change=new Map(r.gained.map(i=>[i,1]));
    for (const i of r.lost) {
      expect(!change.has(i));
      change.set(i,-1);
    }
    expect(change.size===r.changed && r.gained.length<=r.correct && r.lost.length<=n-r.correct);
    return change;
  }
  function group(rows,n,block=null) {
    expect(Array.isArray(rows) && rows.length===4);
    const turns=rows.map((r,i)=>{
      const map=row(r,n,block);
      const [to,from]=pairs[i];
      expect(r.cache===codes[to] && r.reference===codes[from]);
      expect(r.correct===rows[from].correct+r.gained.length-r.lost.length);
      return map;
    });
    expect(rows[0].changed===0 && rows[2].correct===rows[3].correct && equal(rows[2].ties,rows[3].ties));
    // When any choice differs, its direction tells us whether F16 was correct.
    const verdict=new Map();
    const ties=rows.slice(0,3).map(r=>new Set(r.ties));
    for (const id of new Set(turns.flatMap(m=>[...m.keys()]))) {
      const a=turns[1].get(id)||0, b=turns[2].get(id)||0;
      expect((turns[3].get(id)||0)===b-a);
      const f=Number((a||b)<0);
      const results=[f,f+a,f+b];
      // Any cache with a tied score chooses the first option.
      expect(new Set(results.filter((_,k)=>ties[k].has(id))).size<=1);
      verdict.set(id,results);
    }
    const known=[...verdict.values()].reduce((v,z)=>v+z[0],0);
    expect(known<=rows[0].correct && verdict.size-known<=n-rows[0].correct);
    return {turns,verdict};
  }
  function control(data,main) {
    const s=data.serial_f16;
    const steps=row(s,24,null,true);
    const margin=s.max_abs_margin_change;
    expect(Number.isFinite(margin)&&margin>=0&&(margin>0||steps.size===0));
    const baseline=s.correct-s.gained.length+s.lost.length;
    expect(!s.ties.some(i=>steps.has(i)&&data.overall[0].ties.includes(i)));
    expect(int(baseline,0,24));
    let low=0,high=0;
    for (let b=0;b<6;b++) {
      const f=data.blocks[b][0];
      let fixed=0,free=0,others=0,open=0;
      for(let i=b;i<1267;i+=6) {
        let v=main.verdict.get(i)?.[0];
        if(steps.has(i)) {
          const ref=Number(steps.get(i)<0);
          expect(v===undefined||v===ref);
          v=ref;
        }
        if(i<24) {if(v===undefined) free++; else fixed+=v;}
        else if(v===undefined) open++; else others+=v;
      }
      const left=f.correct-others-fixed;
      expect(int(left,0,free+open));
      low+=fixed+Math.max(0,left-open);
      high+=fixed+Math.min(free,left);
    }
    expect(baseline>=low&&baseline<=high);
    return {...s,baseline};
  }
  function read(data) {
    expect(object(data)&&data.schema===1&&['quick','full'].includes(data.mode),
      'Choose a KV Choices JSON result. An inspection or a GGUF has no answers.');
    const full=data.mode==='full';
    shape(data,['schema','mode','threads','runtime_revision','binary_sha256','input_sha256',
      'model_sha256','counts','overall',...(full?['blocks','serial_f16']:[])]);
    expect(data.input_sha256===dataset,'This report uses a different question set.');
    expect(data.runtime_revision===revision,'This viewer supports the b13638 runtime in KV Choices 1.0.');
    expect(int(data.threads,1,256) && digest(data.binary_sha256),'Check the thread count and scorer identity.');
    const hashes=data.model_sha256;
    expect(Array.isArray(hashes)&&hashes.length<10000&&(!full||hashes.length>0)&&hashes.every(digest)&&
      new Set(hashes).size===hashes.length,'Check the model file hashes.');
    const n=full?1267:48, c=data.counts;
    shape(c,['items','vocabulary','decoded','scored','longest']);
    expect(c.items===n&&int(c.vocabulary,2,2147483647)&&int(c.longest,2,129)&&
      int(c.decoded,2*n,2*n*(c.longest-1))&&int(c.scored,2*n,c.decoded)&&c.scored%2===0,'The token counts do not match this run.');
    const main=group(data.overall,n);
    let serial=null;
    if(full) {
      expect(Array.isArray(data.blocks)&&data.blocks.length===6);
      data.blocks.forEach((g,b)=>group(g,b?211:212,b));
      for(const [i,r] of data.overall.entries()) {
        for(const k of counts) expect(r[k]===data.blocks.reduce((v,g)=>v+g[i][k],0));
        for(const k of lists) expect(equal(r[k],data.blocks.flatMap(g=>g[i][k]).sort((a,b)=>a-b)));
      }
      serial=control(data,main);
    }
    // A changed F16 answer in the control also reveals the batched F16 verdict.
    if(serial) for(const [ids,f] of [[serial.gained,0],[serial.lost,1]]) {
      for(const id of ids) if(!main.verdict.has(id)) main.verdict.set(id,[f,f,f]);
    }
    function compare(code) {
      const index=keys.indexOf(code);
      expect(index>=1);
      const [to,from]=pairs[index];
      const item=data.overall[index],ref=data.overall[from];
      const retained=item.correct-item.gained.length;
      const missed=n-retained-item.changed;
      return {code,item,ref,to:labels[to],from:labels[from],retained,missed,
        net:item.correct-ref.correct,turns:main.turns[index]};
    }
    function question(i) {
      expect(int(i,0,n-1));
      const known=main.verdict.get(i);
      return labels.map((cache,j)=>({cache,hit:known?Boolean(known[j]):null,tie:data.overall[j].ties.includes(i)}));
    }
    return {full,n,counts:c,hashes,threads:data.threads,standard:data.binary_sha256===scorer,
      serial,compare,question,rows:data.overall.slice(0,3),blocks:data.blocks};
  }
  function overlap(a,b) {
    expect(a.item.items===b.item.items && a.code===b.code,'Match the question set and cache pair first.');
    const both=[],opposite=[];
    for (const [id,v] of a.turns) if (b.turns.has(id)) (b.turns.get(id)===v?both:opposite).push(id);
    const count=both.length+opposite.length;
    return {both:both.sort((x,y)=>x-y),opposite:opposite.sort((x,y)=>x-y),
      onlyA:a.turns.size-count, onlyB:b.turns.size-count,neither:a.item.items-a.turns.size-b.turns.size+count};
  }
  function parse(text) {
    expect(typeof text==='string'&&text.length<=limit,'Choose a report no larger than 1 MiB.');
    let data;
    try { data=JSON.parse(text); }
    catch { expect(false,'The file could not be read as JSON. Choose the file saved with --out.'); }
    return read(data);
  }
  function filters(result,comparison,intersection) {
    const all=Array.from({length:result.n},(_,i)=>i);
    const filters=new Map();
    function add(id,name,rows) {
      if(rows.length) filters.set(id,{name,rows});
    }
    const diff=comparison.turns;
    add('changed','Changed',all.filter(i=>diff.has(i)));
    add('lost','Lost',comparison.item.lost);
    add('gained','Gained',comparison.item.gained);
    if(intersection) {
      add('same','Same direction',intersection.both);
      add('opposite','Opposite directions',intersection.opposite);
    }
    add('stable','Unchanged',all.filter(i=>!diff.has(i)));
    add('ties','Tied scores',all.filter(i=>result.rows.some(r=>r.ties.includes(i))));
    if(result.serial) add('serial','Batch changes',
      [...result.serial.gained,...result.serial.lost].sort((a,b)=>a-b));
    add('all','All questions',all);
    return filters;
  }
  function csv(result) {
    // All cells are fixed field names, integers, empty or sign-safe enum values.
    const fields=['row','f16_correct','q8_correct','q4_correct','f16_tie','q8_tie','q4_tie',
      'q8_vs_f16','q4_vs_f16','q4_vs_q8','serial_vs_batched_f16'];
    const lines=[fields.join(',')];
    const diffs=keys.slice(1).map(k=>result.compare(k).turns);
    const serial=result.serial;
    for(let i=0;i<result.n;i++) {
      const row=result.question(i);
      const batch=!serial||i>=24?'':serial.gained.includes(i)?'gained':serial.lost.includes(i)?'lost':'same';
      const fields=[i,...row.map(r=>r.hit===null?'':Number(r.hit)),...row.map(r=>Number(r.tie)),
        ...diffs.map(map=>!map.has(i)?'same':map.get(i)>0?'gained':'lost'),batch];
      lines.push(fields.join(','));
    }
    return lines.join('\r\n')+'\r\n';
  }
  return {read,parse,overlap,filters,csv,limit,keys,labels,revision,scorer,dataset};
})();
if (typeof module!=='undefined') module.exports=ChoiceReport;
