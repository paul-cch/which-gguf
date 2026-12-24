/* Integer byte calculations for text-only, one-sequence llama.cpp CPU plans. */
const ContextPlans = (() => {
  'use strict';
  const unit = 2 ** 30, first = 2048, last = 262144, step = 256;
  const formats = ['f16','q8_0','q4_0'];
  const order = ['f16','q8_0','q8_0:q4_0','q4_0:q8_0','q4_0','f16:q8_0','f16:q4_0','q8_0:f16','q4_0:f16'];
  const columns = ['context_bytes','compute_bytes','chat_compute_bytes'];
  const check = (ok,msg) => {if (!ok) throw Error(msg);};
  const positive = n => Number.isSafeInteger(n) && n>0;
  const label = kv => {
    const [k,v=k] = kv.split(':');
    check(formats.includes(k) && formats.includes(v) && order.includes(kv),'Unsupported pair');
    return [k,v].map(s=>s.toUpperCase()).join(' / ');
  };
  function decode(codes,n) {
    check(Array.isArray(codes) && codes.length%2===1 && codes.every(Number.isSafeInteger) &&
      positive(n) && n<=(last-first)/step+1 && positive(codes[0]),'Invalid planner series');
    const values=[codes[0]];
    for (let i=1;i<codes.length;i+=2) {
      const count=codes[i], delta=codes[i+1];
      check(count>0 && count+values.length<=n,'Invalid run length');
      for (let j=0;j<count;j++) {
        const value=values.at(-1)+delta;
        check(positive(value),'Invalid buffer size');
        values.push(value);
      }
    }
    check(values.length===n,'Incomplete planner series');
    return values;
  }
  // b13638 returns float32 logits outside llama_get_memory_breakdown.
  // Default perplexity keeps a second copy for the latter half of a chunk.
  function outputs(mode,vocab,n) {
    const row=4*vocab;
    const output=mode==='chat'?row:mode==='batch'?512*row:0;
    const copied=mode==='batch'?n/2*row:0;
    return {output,copied,capacity:2*copied};
  }
  function open(catalog,data) {
    check(data.schema===2 && data.separate && typeof data.separate==='object' &&
      !Array.isArray(data.separate) && data.first===first && data.last===last && data.step===step &&
      data.llama_cpp===catalog.llama_cpp && data.snapshot===catalog.snapshot &&
      data.columns.join()===columns.join() && data.profiles.length===catalog.profiles.length &&
      data.vocab_counts?.length===data.profiles.length &&
      data.vocab_counts.every(n=>positive(n) && n<=2000000) &&
      data.counts.representatives===data.profiles.length &&
      data.counts.representatives+data.counts.other_builds===catalog.counts.builds,'Different model snapshots');
    return (build,mode) => {
      check(['chat','batch','library'].includes(mode),'Choose a CPU mode');
      const p=build.profile, vocab=data.vocab_counts[p];
      const key=build.files.map(f=>f.sha256).join(':');
      const specific=Object.hasOwn(data.separate,key);
      const profile=specific?data.separate[key]:data.profiles[p], anchors=catalog.profiles[p];
      const count=Math.floor((Math.min(build.context_limit,last)-first)/step)+1;
      check(profile && positive(count) && positive(build.model_bytes),'Missing build');
      const types=Object.keys(profile);
      check([3,9].includes(types.length) && types.every(key=>order.includes(key)) &&
        formats.every(key=>types.includes(key)),'Incomplete cache coverage');
      const series=new Map();
      function read(idx) {
        check(Number.isSafeInteger(idx) && idx>=0 && idx<data.series.length,'Invalid series index');
        if (!series.has(idx)) series.set(idx,decode(data.series[idx],count));
        return series.get(idx);
      }
      return order.filter(kv=>types.includes(kv)).map(kv=>{
        const indexes=profile[kv];
        check(indexes.length===3,'Wrong buffer columns');
        const [state,batch,chat]=indexes.map(read);
        if (anchors[kv]) {
          for (const [n,[bytes,work]] of Object.entries(anchors[kv])) {
            const i=(Number(n)-first)/step;
            check(state[i]===bytes && batch[i]===work,'Catalog disagrees with context plan');
          }
        }
        const compute=mode==='chat'?chat:batch;
        const total=state.map((bytes,i)=>{
          const {output,copied}=outputs(mode,vocab,first+step*i);
          return build.model_bytes+bytes+compute[i]+output+copied;
        });
        check(total.every(positive),'Invalid byte total');
        return {kv,state,compute,total,specific,cap:first+(count-1)*step,mode,vocab};
      });
    };
  }
  function scan(row,available) {
    check(positive(available),'Supply a positive memory budget in bytes');
    // Compute scratch can shrink at a longer length. Check every alignment.
    let index=-1, cheapest=0, gap=false, over=false;
    for (let i=0;i<row.total.length;i++) {
      if (row.total[i]<row.total[cheapest]) cheapest=i;
      if (row.total[i]<=available) {
        if (over) gap=true;
        index=i;
      } else over=true;
    }
    return {max:index<0 ? null : first+index*step, cheapest:first+cheapest*step, gap};
  }
  function at(row,n) {
    check(Number.isSafeInteger(n) && n>=first && n<=row.cap && n%step===0,'Unsupported context size');
    const i=(n-first)/step;
    const edge=i===row.total.length-1 ? i-1 : i;
    const slope=edge<0 ? null : (row.state[edge+1]-row.state[edge])/step;
    return {n,total:row.total[i],compute:row.compute[i],state:row.state[i],slope,...outputs(row.mode,row.vocab,n),
      interval:edge<0 ? null : [first+edge*step,first+(edge+1)*step]};
  }
  function changes(row) {
    const runs=[];
    for (let i=1; i<row.state.length; i++) {
      const slope=(row.state[i]-row.state[i-1])/step;
      const end=first+i*step;
      if (runs.at(-1)?.slope===slope) runs.at(-1).end=end;
      else runs.push({start:end-step,end,slope});
    }
    return runs;
  }
  function command(file,kv,n,mode) {
    check(/^[A-Za-z0-9_][a-zA-Z0-9_.-]*\.gguf$/.test(file) && !file.includes('\n') &&
      ['batch','chat'].includes(mode) && order.includes(kv) &&
      Number.isSafeInteger(n) && n>=first && n<=last && n%step===0,'Invalid launch options');
    const [k,v=k]=kv.split(':');
    const exe=mode==='chat'?'llama-cli':'llama-perplexity';
    const extra=mode==='chat'?' -np 1':' -f "$CORPUS" --chunks 1';
    return exe+' --offline -m ./'+file+' --fit off -ngl 0 -fa on -t 2 -tb 2 -c '+n+
      ' -b 512 -ub 128 -ctk '+k+' -ctv '+v+extra;
  }
  function share(source,build,state) {
    return 'https://paul-cch.github.io/which-gguf/context-length/#' + new URLSearchParams({
      repo:source.repo,quant:build.quant,ram:state.ram,keep:state.keep,mode:state.mode,pair:state.kv,
      ...(state.n==null ? {} : {ctx:state.n}),
    });
  }
  function markdown(source,build,state,rows) {
    const fmt=n=>(n/unit).toFixed(3);
    const length=state.n;
    const measurement=at(rows[0],length);
    const edge=measurement.interval;
    const mode={chat:'one chat output',batch:'stock llama-perplexity b13638',library:'library buffers only'}[state.mode];
    const note={chat:' Includes one output row.',batch:' Includes the output batch and copied scores. Virtual reservation is larger.',library:' Excludes output and scoring memory.'}[state.mode];
    const text=[
      '### CPU memory for '+build.quant+' at '+length.toLocaleString('en-US')+' tokens',
      '',
      '['+source.repo+'](https://huggingface.co/'+source.repo+'/tree/'+source.revision+') · llama.cpp · '+mode+' · one sequence · Flash Attention · batch 512 · microbatch 128',
      '',
      '| Keys / values | Context (GiB) | Total (GiB) | Context bytes per token | Longest planned context |',
      '|---|---:|---:|---:|---:|',
    ];
    for (const row of rows) {
      const m=at(row,length);
      text.push('| '+[label(row.kv),fmt(m.state),fmt(m.total),m.slope??'n/a',row.max??'over budget'].join(' | ')+' |');
    }
    text.push('', 'Totals include weights, context and compute.'+note+' Peak RAM varies. '+
      (edge?'Bytes per token use the change in context buffers from '+edge[0]+' to '+edge[1]+' tokens. ':'Only one length was available. ')+
      'The longest context uses '+state.ram+' GiB RAM with '+state.keep+' GiB kept free. The grid runs from 2048 to '+
      rows[0].cap+' tokens in steps of 256.','',
      '[Adjust the budget or compare formats]('+share(source,build,state)+') · [Method](https://github.com/paul-cch/which-gguf/blob/main/tools/cache_study/contexts.md)');
    return text.join('\n');
  }
  function csv(source,build,state,rows) {
    const fields='repo_id,revision,quant,mode,context_tokens,key_type,value_type,model_bytes,context_bytes,compute_bytes,vocab_tokens,output_bytes,copied_logits_bytes,logits_capacity_bytes,total_bytes,available_bytes,spare_bytes,largest_planned_tokens';
    const lines=[fields];
    const available=(state.ram-state.keep)*unit;
    for (const row of rows) {
      const [k,v=k]=row.kv.split(':');
      row.total.forEach((value,i)=>{
        const {output,copied,capacity}=outputs(row.mode,row.vocab,first+i*step);
        lines.push([source.repo,source.revision,build.quant,state.mode,first+i*step,k,v,build.model_bytes,
          row.state[i],row.compute[i],row.vocab,output,copied,capacity,value,available,available-value,row.max??''].join(','));
      });
    }
    return lines.join('\n')+'\n';
  }
  return {first,last,step,unit,order,label,decode,open,scan,at,changes,command,share,markdown,csv};
})();
if (typeof module!=='undefined') module.exports=ContextPlans;
