/* No storage, telemetry or network APIs. Files and log entries stay in this document. */
(() => {
  'use strict';
  const by=id=>document.getElementById(id);
  const el=(name,value,cls)=>{
    const node=document.createElement(name);
    if(value!=null) node.textContent=value;
    if(cls) node.className=cls;
    return node;
  };
  const set=(id,value)=>{by(id).textContent=value;};
  const alert=(id,message='')=>{set(id,message);by(id).hidden=!message;};
  const num=n=>n.toLocaleString('en-US');
  const fixed=(n,k=2)=>n.toLocaleString('en-US',{minimumFractionDigits:k,maximumFractionDigits:k});
  const volume=bytes=>{
    const unit=bytes>=2**40?40:bytes>=2**30?30:bytes>=2**20||bytes===0?20:bytes>=1024?10:0;
    return fixed(bytes/2**unit,unit?2:0)+' '+({0:'B',10:'KiB',20:'MiB',30:'GiB',40:'TiB'})[unit];
  };
  const percent=s=>s.hits+s.misses?100*s.hits/(s.hits+s.misses):null;
  const rate=s=>percent(s)==null?'—':fixed(percent(s))+'%';
  const scopes={small:'Small batches · ≤8',large:'Larger batches · >8',total:'All lookups'};
  const labels={small:'≤8',large:'>8',total:'All'};
  const sampleById=new Map(CACHE_EXAMPLES.samples.map(s=>[s.id,s]));
  const first=CACHE_EXAMPLES.samples[0];
  const sample=by('sample');
  for(const s of sampleById.values()) sample.add(new Option(s.label,s.id));
  const engine=Uint8Array.from(atob(CACHE_EXAMPLES.wasm),c=>c.charCodeAt(0));
  let local=null,worker=null,runId=0,timer=0,current=null,bucket='small',plot='up';
  const nums=['mib','base','cutoff'];
  const settings=()=>({mib:by('mib').valueAsNumber,compare:by('base').valueAsNumber,
    share:by('share').valueAsNumber/100,warm:by('warm').checked,cpuMax:by('cutoff').valueAsNumber});
  function stop() {
    clearTimeout(timer);
    runId++;
    if(worker) worker.terminate();
    worker=null;
  }
  function invalidate(message='') {
    stop();
    current=null;
    for(const id of ['results','audit']) by(id).hidden=true;
    for(const id of ['chart','counts','rate','cpu','up','startup','verdict','details','command','scope','coverage','capacity','copied','trialStatus','legend']) by(id).replaceChildren();
    by('status').className='';
    set('status',message);
    alert('error');
    alert('warn');
  }
  function clearFile() {
    local=null;
    by('file').value='';
    by('clear').hidden=true;
    sample.querySelector('option[value="private"]')?.remove();
    by('link').hidden=false;
  }
  function defaults(item) {
    by('mib').value=item.mib;
    by('base').value=item.compare;
    by('share').value=item.share||0;
    by('warm').checked=!!item.warm;
    by('cutoff').value=31;
    bucket='small';
    plot='up';
  }
  function useExample(item) {
    clearFile();
    sample.value=item.id;
    by('ink').checked=false;
    defaults(item);
    set('origin',item.origin);
  }
  function valid() {
    for(const id of nums) if(!by(id).checkValidity()||!Number.isInteger(by(id).valueAsNumber)) return false;
    return true;
  }
  function displayChoice() {
    document.querySelectorAll('button[data-bucket]').forEach(n=>n.setAttribute('aria-pressed',String(n.dataset.bucket===bucket)));
    document.querySelectorAll('button[data-plot]').forEach(n=>n.setAttribute('aria-pressed',String(n.dataset.plot===plot)));
    set('shareValue',by('share').value+'%');
  }
  function fromHash() {
    const params=new URLSearchParams(location.hash.slice(1));
    const item=sampleById.get(params.get('trace'))||first;
    useExample(item);
    if(params.get('trace')===item.id) {
      for(const id of [...nums,'share']) {
        const value=params.get(id);
        const box=by(id);
        if(/^\d{1,7}$/.test(value)&&Number(value)>=Number(box.min)&&Number(value)<=Number(box.max)) box.value=String(Number(value));
      }
      if(params.has('warm')) by('warm').checked=params.get('warm')==='1';
      if(Object.hasOwn(scopes,params.get('batch'))) bucket=params.get('batch');
      if(params.get('plot')==='rate') plot='rate';
    }
    run();
  }
  function link() {
    if(local||!current||!sampleById.has(sample.value)) return '';
    const p=new URLSearchParams({trace:sample.value,mib:by('mib').value,base:by('base').value,
      share:by('share').value,warm:by('warm').checked?'1':'0',cutoff:by('cutoff').value,batch:bucket,plot});
    return 'https://paul-cch.github.io/which-gguf/moe/replay/#'+p;
  }
  function run(delay=0) {
    invalidate('Replaying the recorded lookups…');
    displayChoice();
    if(!valid()) {
      set('status','');
      alert('error','Use whole MiB between 1 and 1,048,576 and a CPU cutoff from 0 to 32.');
      return;
    }
    const token=runId;
    const fetchTrace=async()=>{
      try {
        const item=sampleById.get(sample.value);
        const inkling=local?by('ink').checked:item.inkling;
        const bytes=local?new Uint8Array(await local.arrayBuffer()):expandSample(item);
        if(token!==runId) return;
        worker=cacheTask();
        worker.onmessage=({data})=>{
          if(token!==runId) return;
          if(data.error) {invalidate();alert('error',data.error);return;}
          if(data.done) {
            stop();
            current=data;
            draw();
          } else set('status','Replaying cache sizes · '+data.progress+' of '+data.count);
        };
        worker.onerror=e=>{
          if(token!==runId) return;
          e.preventDefault();
          invalidate();
          alert('error','The replay worker stopped. Check browser support for workers and WebAssembly, or try a smaller trace.');
        };
        worker.postMessage({...settings(),bytes,engine,inkling},[bytes.buffer]);
      } catch {
        if(token!==runId) return;
        invalidate();
        alert('error','Could not open this trace. Check the file is available and your browser allows local workers.');
      }
    };
    timer=setTimeout(fetchTrace,delay);
  }
  function draw() {
    displayChoice();
    if(!current) return;
    const {rows,info}=current;
    const {mib,compare,share,warm,cpuMax}=settings();
    const row=rows.find(x=>x.plan.mib===mib);
    const ref=rows.find(x=>x.plan.mib===compare);
    const s=row[bucket],other=ref[bucket];
    const plan=row.plan;
    const partial=x=>x.total.skipped>0;
    const both=!partial(row)&&!partial(ref);
    const available=s.hits+s.misses;
    const badge=local?'Private trace':sampleById.get(sample.value).short;
    set('scope',badge+' · '+scopes[bucket]+' · '+num(mib)+' MiB');
    set('rate',rate(s));
    set('up',available?volume(s.uploaded):'—');
    set('cpu',available?num(s.cpu):'—');
    let note;
    if(!available) note=s.records?'No recorded lookups in this bucket would use the cache.':'The trace contains no lookups in this bucket. Try All.';
    else if(!both) note='The two sizes cover different work or skip some lookups. A lower total can hide bypassed work.';
    else if(mib===compare) note='Choose a different reference size to see the change in uploads.';
    else {
      const diff=s.uploaded-other.uploaded;
      note=diff?volume(Math.abs(diff))+(diff>0?' more':' less')+' uploaded than at '+num(compare)+' MiB.':
        'Same upload total as at '+num(compare)+' MiB.';
      note+=' '+num(s.hits)+' hits and '+num(s.misses)+' misses.';
    }
    set('verdict',note);
    let warning='';
    if(!plan.slots) warning='Too small to hold one token in any group. llama.cpp would reject this cache.';
    else if(!both) warning=(partial(row)?'Selected size bypasses '+num(row.total.skipped)+' of '+num(info.records)+' lookups. Counts cover only the rest. ':'')+
      (partial(ref)?'The reference bypasses '+num(ref.total.skipped)+' lookups. ':'')+
      (info.limits.complete?'Try at least '+num(info.limits.complete)+' MiB for all recorded lookups.':'This split cannot cover all recorded lookups within the available range.');
    alert('warn',warning);
    const chart=by('chart');
    const focused=chart.contains(document.activeElement);
    const metric=plot==='up'?'Uploads':'Hit rate';
    set('chart-title',metric+' by cache size');
    const max=plot==='up'?Math.max(1,...rows.filter(x=>!partial(x)).map(x=>x[bucket].uploaded)):100;
    chart.replaceChildren();
    for(const x of rows) {
      const n=x.plan.mib;
      const stats=x[bucket], picked=n===mib,refSize=n===compare;
      const skip=partial(x),value=plot==='up'?stats.uploaded:percent(stats);
      const label=skip?'Partial':!stats.records?'—':plot==='up'?volume(value):rate(stats);
      const button=el('button',null,'bar'+(skip?' incomplete':'')+(refSize&&!picked?' ref':''));
      button.type='button';
      button.dataset.size=String(n);
      button.setAttribute('aria-pressed',String(picked));
      button.setAttribute('aria-description',(refSize?'Reference cache. ':'')+(skip?num(x.total.skipped)+' bypassed lookups':metric));
      const size=el('span',num(n)+' MiB','label');
      if(picked||refSize) size.append(el('b',picked?'Now':'Ref',picked?'pick':''));
      const track=el('span',null,'track'),svg='http://www.w3.org/2000/svg';
      const bar=document.createElementNS(svg,'svg'),fill=document.createElementNS(svg,'rect');
      bar.setAttribute('aria-hidden','true');
      bar.setAttribute('focusable','false');
      bar.setAttribute('width','100%');
      bar.setAttribute('height','12');
      fill.setAttribute('rx','2');
      fill.setAttribute('height','12');
      fill.setAttribute('width',(skip||!value?0:100*value/max)+'%');
      bar.append(fill);
      track.append(bar);
      button.append(size,track,el('span',label,'value'));
      button.addEventListener('click',()=>{
        by('mib').value=n;
        draw();
      });
      chart.append(button);
    }
    if(focused) chart.querySelector('[aria-pressed=true]')?.focus({preventScroll:true});
    const incomplete=rows.some(partial);
    set('legend','Pick a row to change the cache size.'+(mib===compare?'':' Ref marks the reference.')+
      (incomplete?' Stripes mean at least one lookup would bypass the cache, so that row has no comparison bar.':''));
    set('startup',num(plan.slots)+' of '+num(plan.total)+' expert slots. '+
      (warm?'Preloading adds '+volume(plan.preload)+' before the first lookup.':'Starts empty. No expert weights preloaded.'));
    set('details',num(info.records)+' layer lookups · '+num(info.selections)+' expert selections · '+num(info.single)+
      ' single-token lookups · largest batch '+num(info.peak)+' tokens.');
    by('counts').replaceChildren();
    for(const k of Object.keys(scopes)) {
      const x=row[k],tr=el('tr');
      const th=el('th',labels[k]);th.scope='row';tr.append(th);
      for(const val of [x.records,x.skipped,x.hits,x.misses,x.cpu,x.copies]) tr.append(el('td',num(val)));
      tr.append(el('td',fixed(x.uploaded/2**20)));
      by('counts').append(tr);
    }
    set('coverage','Each miss is either computed on the CPU or uploaded. '+
      (row.total.skipped?'The bypassed lookups hold '+num(row.total.skippedIds)+' raw selections. Their traffic is unknown. ':'')+
      'Buckets follow the llama.cpp counter. A lookup is small when it has at most 8 × '+info.top+' selected IDs.');
    const full=info.limits.full,minimum=info.limits.complete;
    set('capacity',num(info.physical)+' physical layers in '+num(info.groups)+' groups on '+num(info.devices)+(info.devices===1?' device. ':' devices. ')+
      volume(plan.bytes)+' in expert banks. '+(minimum?num(minimum)+' MiB covers every recorded lookup. ':'')+
      (full?num(full)+' MiB holds every expert in the header. ':'')+
      'Full capacity still has first-use misses when started empty.');
    set('command','LLAMA_MOE_CACHE_WARMUP='+(warm?'1':'0')+' LLAMA_MOE_CACHE_IN_GRAPH=0 llama-completion -m ./model.gguf -ngl all --cpu-moe --no-repack --moe-cache-mib '+mib+' --moe-cache-cpu-share '+share+' --no-warmup -lv 4');
    by('flags').disabled=by('trial').disabled=!plan.slots;
    set('trialStatus','');
    by('link').hidden=!!local;
    by('results').hidden=false;
    by('audit').hidden=false;
    by('status').className='sr';
    set('status',num(mib)+' MiB · '+scopes[bucket]+' · '+rate(s)+' hit rate. '+note+
      (share&&cpuMax!==31?' Custom CPU cutoff.':''));
    set('copied','');
  }
  async function copy(value,target) {
    if(!value) return;
    set(target,'');
    try {
      if(!navigator.clipboard?.writeText) throw Error();
      await navigator.clipboard.writeText(value);
      set(target,'Copied.');
    } catch {
      const input=el('textarea');
      input.readOnly=true;
      input.value=value;
      input.setAttribute('aria-label','Copy this text');
      set(target,'Select and copy the text below.');
      by(target).append(input);
      input.focus();input.select();
    }
  }
  function logReset() {
    by('logRows').replaceChildren();
    alert('logAlert');
    set('logStatus','');
  }
  function readLog() {
    logReset();
    try {
      const {rows,largeCopies,skipped}=CacheLog.parse(by('lines').value);
      set('logStatus',num(rows.length)+' valid '+(rows.length===1?'line':'lines')+'. Each stands alone.'+
        (skipped?' Ignored '+num(skipped)+' malformed lines.':'')+
        (largeCopies?' Large-batch copy summaries use separate counters.':''));
      for(const row of rows) {
        const box=el('div');
        box.append(el('h3','Line '+row.line+' · '+labels[row.bucket]+' · '+fixed(row.rate)+'% hits'),
          el('p',num(row.hits)+' hits, '+num(row.misses)+' misses.'+
          (row.cpu===null?' No CPU count printed.':' '+num(row.cpu)+' on the CPU, '+num(row.copies)+' uploaded.')+
          ' Uploads total '+fixed(row.uploaded)+' MiB.'));
        by('logRows').append(box);
      }
    } catch(e) {alert('logAlert',e.publicMessage||'Could not read the cache lines.');}
  }
  by('browse').onclick=()=>by('file').click();
  by('file').onchange=()=>{
    const file=by('file').files[0];
    by('file').value='';
    if(!file) return;
    invalidate();
    clearFile();
    if(!file.size||file.size>Replay.limit) {
      useExample(first);
      alert('error','Choose a nonempty MCT1 trace up to 16 MiB. No file was read. Choose Reset settings to reopen the example.');
      return;
    }
    local=file;
    sample.add(new Option('My private trace','private'));
    sample.value='private';
    by('link').hidden=true;
    by('clear').hidden=false;
    set('origin','Private trace · '+volume(file.size)+'. Clear it to release the file and results.');
    run();
  };
  by('clear').onclick=()=>{useExample(first);run();};
  by('ink').onchange=()=>{if(local) run();};
  sample.onchange=()=>{
    if(!sampleById.has(sample.value)) return;
    useExample(sampleById.get(sample.value));
    run();
  };
  by('reset').onclick=()=>{defaults(sampleById.get(sample.value)||first);run();};
  for(const id of [...nums,'share','warm']) by(id).addEventListener('input',()=>run(id==='warm'?0:180));
  for(const b of document.querySelectorAll('[data-bucket]')) b.onclick=()=>{bucket=b.dataset.bucket;draw();};
  for(const b of document.querySelectorAll('[data-plot]')) b.onclick=()=>{plot=b.dataset.plot;draw();};
  by('csv').onclick=()=>{
    if(!current) return;
    const url=URL.createObjectURL(new Blob([Replay.csv(current.rows)],{type:'text/csv;charset=utf-8'}));
    const a=el('a');a.href=url;a.download='expert-cache-totals.csv';
    a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
  };
  by('flags').onclick=()=>{
    if(!current) return;
    const {mib,share}=settings();
    copy('--cpu-moe --no-repack --moe-cache-mib '+mib+' --moe-cache-cpu-share '+share,'copied');
  };
  by('link').onclick=()=>copy(link(),'copied');
  by('trial').onclick=()=>copy(by('command').textContent,'trialStatus');
  by('copyCommand').onclick=()=>copy(by('shell').textContent,'commandStatus');
  by('lines').oninput=logReset;
  by('read').onclick=readLog;
  by('testLog').onclick=()=>{by('lines').value=CACHE_EXAMPLES.log.join('\n');readLog();};
  by('wipe').onclick=()=>{by('lines').value='';logReset();};
  window.addEventListener('hashchange',()=>{if(location.hash.startsWith('#trace=')&&!local) fromHash();});
  window.addEventListener('pagehide',()=>{
    stop();
    if(local) {invalidate();useExample(first);}
    by('lines').value='';logReset();
  });
  window.addEventListener('pageshow',e=>{if(e.persisted&&!current) fromHash();});
  by('lines').value='';
  fromHash();
})();
