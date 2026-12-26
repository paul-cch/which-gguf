(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent=text;
    if (cls) node.className=cls;
    return node;
  };
  const n = v => v.toLocaleString('en-US');
  const mib = v => n(v)+' MiB';
  const tokens = v => v%1024 ? n(v) : n(v/1024)+'K';
  const site = 'https://paul-cch.github.io/which-gguf/moe/auto/';
  const {examples,builds,hardware}=ExpertSamples;
  const reader=ExpertFit;
  const methods={
    inkling:'One Inkling file at three context lengths with Q8 KV. Experts explicitly on CPU.',
    unplaced:'Same Inkling file and 8K window, this time without --cpu-moe.',
    qwen:'Qwen4 35B UD-IQ2_XXS with Q8 KV. Includes the companion table.',
    nemo:'NemoChonk MXFP4 at 8K with the microbatch fixed at 512.',
    fixture:'A real server start on a small zero-weight test model. Only the cache and memory events are included.',
  };
  const labels={inkling:'Inkling 2 Mini · UD-IQ4_XS',unplaced:'Inkling 2 Mini · UD-IQ4_XS',
    qwen:'Qwen4 35B · UD-IQ2_XXS',nemo:'NemoChonk · MXFP4',fixture:'Synthetic model · 3 layers'};
  let data, index=0, example='', readNumber=0;
  let card=hardware[0];
  const scrollToPanel=() => {
    const rect=$('result').getBoundingClientRect();
    if (rect.top>innerHeight*.6 || rect.top<0) $('result').scrollIntoView({block:'start'});
  };
  function addNote(text,warning=false) {
    $('notes').append(el('p',text,warning?'caution':''));
  }
  function stat(name,value) {
    const item=el('div');
    item.append(el('span',name),el('strong',value));
    $('aux').append(item);
  }
  function table(title,rows) {
    const wrap=el('div',undefined,'hscroll');
    const t=el('table');
    t.append(el('caption',title));
    for (let i=0;i<rows.length;i++) {
      const row=t.insertRow();
      for (let j=0;j<rows[i].length;j++) {
        const head=!j||!i;
        const td=el(head?'th':'td',rows[i][j]);
        if (head) td.scope=i?'row':'col';
        row.append(td);
      }
    }
    wrap.append(t);
    $('visible-data').append(wrap);
    if (wrap.scrollWidth>wrap.clientWidth) {
      wrap.tabIndex=0;
      wrap.setAttribute('role','region');
      wrap.setAttribute('aria-label',title);
    }
  }
  function amounts(p) {
    return [p.model,p.context,p.compute,p.total].map(n);
  }
  function bars(items) {
    const max=Math.max(...items.map(([,p])=>p.device.total),1);
    const ns='http://www.w3.org/2000/svg';
    $('chart').hidden=false;
    for (const [label,p] of items) {
      const chart=el('div',undefined,'bar');
      const info=el('div',undefined,'row');
      info.append(el('span',label),el('strong',mib(p.device.total)));
      const svg=document.createElementNS(ns,'svg');
      svg.setAttribute('viewBox','0 0 1000 20');
      svg.setAttribute('preserveAspectRatio','none');
      svg.setAttribute('role','img');
      svg.setAttribute('aria-label',[label,'weights '+mib(p.device.model),
        'context and cache '+mib(p.device.context),'compute '+mib(p.device.compute)].join(', '));
      let x=0;
      for (const name of ['model','context','compute']) {
        const rect=document.createElementNS(ns,'rect');
        const ratio=p.device[name]/max*1000;
        rect.setAttribute('x',String(x));
        rect.setAttribute('width',String(ratio));
        rect.setAttribute('height','20');
        x+=ratio;
        svg.append(rect);
      }
      chart.append(info,svg);
      $('bars').append(chart);
    }
    table('Planned or logged buffers in MiB',[
      ['Pool','Weights','Context','Compute','Total'],
      ...items.flatMap(([label,p])=>[[label,...amounts(p.device)],[label.replace('Device','Host + other'),...amounts(p.host)]])
    ]);
  }
  function runInfo(text) {
    $('visible-data').append(el('p',text,'hint'));
  }
  function summarize(run,isPreview) {
    const picked=run.status==='picked';
    const cache=isPreview ? run.after.cache : run.cache;
    const ubatch=isPreview ? run.after.ubatch : run.ubatch;
    $('headline').textContent=picked ? 'Expert cache request' : 'Automatic decision';
    $('number').textContent=picked ? n(cache) : reader.statusText[run.status];
    $('unit').textContent=picked ? ' MiB' : '';
    $('number').parentElement.parentElement.classList.toggle('words',!picked);
    if (picked) {
      const changed=isPreview && run.before.ubatch !== ubatch;
      stat('Microbatch',changed ? n(run.before.ubatch)+' → '+n(ubatch) : n(ubatch));
      if (!isPreview && run.share!==undefined) stat('CPU share',n(run.share*100)+'%');
    }
    const plan=isPreview?run.after:run.memory;
    if (plan && (!picked || isPreview)) stat('Host + other',mib(plan.host.total));
    if (!picked) $('explain').textContent=reader.hints[run.status];
  }
  function preview(run) {
    const {before,after,status,ctx}=run;
    const picked=status==='picked';
    $('model').textContent=example?labels[example]:data.build;
    $('source').textContent=run.software?'Software Vulkan':data.device+' · preview';
    summarize(run,true);
    if (picked) {
      const change=after.device.total-before.device.total;
      const delta=change===0?'The device total stayed the same.':
        'The device total '+(change>0?'grew':'fell')+' by '+mib(Math.abs(change))+'.';
      const detail=before.ubatch===after.ubatch?'The microbatch stayed fixed.':
        'The microbatch changed too, so the cache alone doesn’t explain the difference.';
      $('explain').textContent=delta+' '+detail;
    }
    bars([['Device before',before],['Device after',after]]);
    const cpu=after.cpu?'Experts on CPU. ':'Initial placement retained. ';
    addNote(cpu+mib(after.host.model)+' of weights remained on the host. The '+n(ctx)+'-token plan includes the expert cache in the context column.');
    if (after.free<after.device.total+data.reserve) addNote('The final device estimate plus your reserve exceeds the last free-memory reading.',true);
    if (run.software) addNote('Both rows use CPU memory in this software Vulkan test. The result changes with available memory. It gives no GPU speed estimate.');
    else if (run.integrated) addNote('Integrated GPU detected. Allow for both host and device buffers in shared memory.');
    else addNote('These are estimates. Check both memory budgets and allow for other programs and runtime overhead.');
    if (data.fixed) addNote('Microbatch fixed at '+n(data.fixed)+' tokens for this run.');
    runInfo(data.build+' · '+data.device+' · '+data.kv.toUpperCase()+' KV · '+mib(data.reserve)+' reserve · '+n(data.threads)+' threads');
    runInfo('Batch '+n(after.batch)+' · microbatch '+n(after.ubatch)+' · load mode '+after.mode+
      '. The device reported '+mib(after.free)+' free at the last measurement.');
    if (picked) {
      runInfo('The fitter requested '+n(after.cacheBytes)+' bytes. The headline shows whole MiB, as llama.cpp prints them. Rounding can affect how many experts fit.');
      runInfo('Add these preview settings to your own b13638 llama-server command with the actual GGUF. The server will choose again using current memory.');
      $('visible-data').append(el('pre',reader.flags(data,run)));
    }
    runInfo('Revision '+data.revision+'. Buffer totals use the original byte counts before rounding.');
  }
  function log(run) {
    $('model').textContent=example?labels[example]:'Your server log';
    $('source').textContent=run.software?'Software Vulkan':'Startup log';
    summarize(run,false);
    if (run.status==='picked') {
      $('explain').textContent=run.kept?'The server kept a cache size supplied at launch.':
        run.budget?'The fitter used the available device memory and left a margin of '+mib(run.budget.margin)+'.':
        'The “same as” line gives the selected settings. It doesn’t say how many experts the cache actually holds.';
      if (run.budget) {
        const b=run.budget;
        const equation=mib(b.free)+' free − '+n(b.model)+' weights − '+n(b.context)+' context − '+n(b.compute)+
          ' compute − '+n(b.margin)+' reserve − '+n(b.extra)+' buffer';
        runInfo('The log’s sizing calculation used rounded counts in MiB. The host weight limit was '+mib(b.cap)+'. The final check can reduce the request.');
        $('visible-data').append(el('pre',equation));
      }
      runInfo('Load mode '+run.mode+' · '+n(run.threads)+' threads · '+n(run.batchThreads)+' batch threads'+
        (run.batch?' · batch '+n(run.batch):'')+(run.draft?' · draft microbatch '+n(run.draft):'')+'.');
      runInfo(run.moved?'The fitter added CPU expert placement.':'The “same as” line leaves existing placement options out. Preserve your original placement settings.');
    }
    if (run.memory) {
      bars([['Device in log',run.memory]]);
      addNote('The last memory table after the decision shows '+mib(run.memory.host.total)+' on the host and in other buffers.'+
        (run.memory.devices>1?' The device row sums '+n(run.memory.devices)+' devices.':''));
      runInfo('Logged rows show whole MiB. Individual columns may add up to slightly less than a row total.');
    } else addNote(run.incomplete?'The last memory table was incomplete, so no totals are shown.':'No memory breakdown followed the decision. Enable --log-jsonl to include allocation figures.');
    if (run.status!=='picked') runInfo('Without a final “same as” line the log gives no new cache request. Check whether any cache settings were supplied at launch.');
    if (example==='fixture') addNote('The small test server ran on a CPU with synthetic weights. It reached a healthy startup. There was no text generation.');
    if (!example && run.software) addNote('This log mentions a software Vulkan driver. Check which device the server selected.');
  }
  function draw() {
    const run=data.runs[index];
    for (const key of ['aux','notes','bars','visible-data','tabs']) $(key).replaceChildren();
    $('feedback').textContent='';
    $('chart').hidden=true;
    $('share').hidden=!example;
    $('clear').hidden=!!example;
    $('method').textContent=example?methods[example]:'Your local file or pasted excerpt. Only the parsed settings stay in this tab.';
    if (data.type==='preview') {
      for (const [i,entry] of data.runs.entries()) {
        const btn=el('button',tokens(entry.ctx));
        btn.append(el('span',' tokens'));
        btn.setAttribute('aria-label',tokens(entry.ctx)+' tokens');
        btn.type='button';
        btn.setAttribute('aria-pressed',String(i===index));
        btn.addEventListener('click',()=>{
          index=i;
          if (example) replaceHash('example='+example+'&ctx='+entry.ctx);
          draw();
          $('tabs').children[i].focus({preventScroll:true});
        });
        $('tabs').append(btn);
      }
      preview(run);
    } else log(run);
    $('tabs').hidden=data.runs.length<=1;
  }
  function replaceHash(hash) {
    try { history.replaceState(null,'',location.pathname+location.search+(hash?'#'+hash:'')); }
    catch { /* Local file URLs can disallow changes to history. */ }
  }
  function show(name,ctx) {
    readNumber++;
    data=reader.parse(examples[name]);
    index=Math.max(0,data.runs.findIndex(x=>x.ctx===ctx));
    example=name;
    $('example').value=name;
    $('text').value='';
    $('file').value='';
    $('error').textContent='';
    $('paste').open=false;
    draw();
  }
  function imported(raw) {
    const result=reader.parse(raw);
    data=result;
    index=0;
    example='';
    $('example').value='';
    $('text').value='';
    $('paste').open=false;
    $('error').textContent='';
    replaceHash('');
    draw();
    scrollToPanel();
  }
  function error(e) {
    $('error').textContent=(e instanceof Error && e.name==='Error' && e.message.length<210)?
      e.message+' The previous result is still shown.':'Couldn’t read this file. The previous result is still shown.';
  }
  function route(initial) {
    const hash=new URLSearchParams(location.hash.slice(1));
    const choice=hash.get('example');
    const report=hardware.find(r=>r.id===hash.get('card'));
    if (choice && Object.hasOwn(examples,choice)) {
      show(choice,Number(hash.get('ctx')));
      if (!initial) scrollToPanel();
    } else if (initial) show('inkling');
    const selection=builds.find(row=>row[0]+':'+row[1]===hash.get('plan'));
    if (selection) {
      showRounding(selection);
      $('rounding').scrollIntoView({block:'start'});
    }
    if (report) {
      chooseCard(report);
      $('reports').scrollIntoView({block:'start'});
    } else if (initial) chooseCard(hardware[0]);
  }
  function chooseCard(value) {
    card=value;
    $('card').value=card.id;
    $('machine').textContent=card.card;
    $('memory').textContent=card.hardware;
    $('setup').textContent=card.model+' · '+card.settings;
    $('lesson').textContent=card.note;
    $('pair-stats').replaceChildren();
    for (const [key,val] of [card.a,card.b]) {
      const group=el('div');
      group.append(el('span',key),el('strong',val));
      $('pair-stats').append(group);
    }
    $('citation').href=card.source;
    $('citation').textContent='Source · '+card.posted+' ↗';
  }
  const largest = builds.filter(b=>b[4]!==null).reduce((a,b)=>a[5]-a[6]>b[5]-b[6]?a:b);
  function showRounding(row) {
    const [repo,quant,,,bytes,first,second]=row;
    const mib=v=>(v/1048576).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2})+' MiB';
    $('round-repo').value=repo;
    $('round-quant').replaceChildren();
    for (const [,q] of builds.filter(r=>r[0]===repo)) $('round-quant').add(new Option(q,q));
    $('round-quant').value=quant;
    $('round-stats').replaceChildren();
    $('copied-plan').textContent='';
    if (bytes===null) {
      $('difference').textContent='No room for an expert cache on this run. The initial plan used '+mib(first)+' of device context buffers.';
      $('round-hint').textContent='There was no automatic budget to round. This says nothing about available memory on another device.';
      return;
    }
    for (const [label,val] of [['Exact request',first],['Printed request',second]]) {
      const field=el('div');
      field.append(el('span',label),el('strong',mib(val)));
      $('round-stats').append(field);
    }
    const change=first-second;
    $('difference').textContent='The fitter chose '+n(bytes)+' bytes and printed '+n(Math.floor(bytes/1048576))+
      ' MiB. '+(change?'Rounding reduced the device context buffer by '+n(change)+' bytes ('+mib(change)+').':
      'Both requests gave identical buffer sizes.');
    $('round-hint').textContent='Weights, microbatch and all other settings stayed fixed. The cache holds whole expert slots, so a small rounding difference can change the allocation. I didn’t test speed or quality here.';
  }
  function command() {
    $('copied').textContent='';
    $('override').textContent='';
    const repo=$('repo').value,quant=$('quant').value;
    const dev=$('device').value,raw=$('ctx').value,margin=$('reserve').value;
    const k=$('keys').value,v=$('values').value;
    const list=raw.split(',').map(p=>p.trim().toUpperCase());
    const normalized=list.map(t=>Number(t.replace(/[KM]$/,''))*(t.endsWith('M')?1048576:t.endsWith('K')?1024:1));
    const build=builds.find(row=>row[0]===repo && row[1]===quant);
    function bad(reason) {
      $('invalid').textContent=reason;
      $('cmd').textContent='';
      $('copy').disabled=true;
    }
    if (!build || !/^[a-zA-Z0-9][a-zA-Z0-9._/-]*$/.test(repo) || !/^[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(quant)) return bad('Choose a listed build.');
    if (!/^(?:Vulkan|CUDA)(?:0|[1-9]\d?)$/.test(dev)) return bad('Use one device name such as CUDA0 or Vulkan0.');
    if (!/^\d{1,7}$/.test(margin) || Number(margin)>1048576) return bad('Use a whole number from 0 to 1,048,576 MiB.');
    if (list.length>8 || list.some(t=>!/^\d{1,7}[KM]?$/.test(t)) || normalized.some(i=>i<512||i%256||i>Math.min(build[2],1048576))) {
      return bad('Use up to eight contexts from 512 to '+n(Math.min(build[2],1048576))+' tokens in multiples of 256.');
    }
    if (![k,v].every(type=>['q8_0','q4_0','f16'].includes(type)) || !['','128','256','512'].includes($('ubatch').value)) return bad('Choose KV formats and a microbatch.');
    const fixed=build[3]==='nemochonk' && dev.startsWith('Vulkan') && !$('ubatch').value;
    const ub=$('ubatch').value || (fixed?'512':'');
    const args=['python3 -IB auto.py',repo+':'+quant,'--bin ../llama-b13638','--device '+dev,
      '-c '+list.join(','),'--kv '+k+(v===k?'':'/'+v),'--reserve '+margin];
    if (ub) args.push('--ubatch '+ub);
    if ($('cpu').checked) args.push('--cpu-moe');
    args.push('--json');
    $('cmd').textContent='(set -C && '+args.join(' ')+' > fit.json)';
    $('override').textContent=fixed?'NemoChonk on Vulkan uses a fixed 512-token microbatch here. Larger automatic trials failed on the software driver.':'The command leaves an existing fit.json untouched. Use a fresh directory or a new output name for another run.';
    $('copy').disabled=false;
    $('invalid').textContent='';
  }
  function quants() {
    $('quant').replaceChildren();
    for (const [,q] of builds.filter(row=>row[0]===$('repo').value)) $('quant').add(new Option(q,q));
  }
  async function copy(value,target) {
    try {
      await navigator.clipboard.writeText(value);
      $(target).textContent='Copied';
    } catch {
      const node=el('textarea');
      node.value=value;
      node.readOnly=true;
      node.setAttribute('aria-label','Select and copy');
      $(target).replaceChildren(node);
      node.select();
    }
  }
  for (const repo of new Set(builds.map(r=>r[0]))) {
    $('repo').add(new Option(repo,repo));
    $('round-repo').add(new Option(repo,repo));
  }
  $('round-repo').addEventListener('change',()=>showRounding(builds.find(b=>b[0]===$('round-repo').value)));
  $('round-quant').addEventListener('change',()=>showRounding(builds.find(b=>b[0]===$('round-repo').value && b[1]===$('round-quant').value)));
  $('largest').addEventListener('click',()=>showRounding(largest));
  $('find').addEventListener('click',()=>showRounding(builds.find(b=>b[0]===$('repo').value && b[1]===$('quant').value)));
  $('share-plan').addEventListener('click',()=>copy(site+'#plan='+encodeURIComponent($('round-repo').value+':'+$('round-quant').value),'copied-plan'));
  showRounding(largest);
  $('repo').value='unsloth/Inkling-2-Mini-GGUF';
  quants();
  $('quant').value='UD-IQ4_XS';
  $('repo').addEventListener('change',()=>{quants();command();});
  for (const id of ['device','quant','ctx','reserve','keys','values','cpu','ubatch']) {
    $(id).addEventListener('input',command);
    $(id).addEventListener('change',command);
  }
  $('copy').addEventListener('click',()=>copy($('cmd').textContent,'copied'));
  $('share').addEventListener('click',()=>{
    if (!example) return;
    const ctx=data.runs[index].ctx;
    copy(site+'#example='+example+(ctx?'&ctx='+ctx:''),'feedback');
  });
  $('export').addEventListener('click',()=>{
    const a=el('a');
    a.href=URL.createObjectURL(new Blob([reader.csv(data)],{type:'text/csv;charset=utf-8'}));
    a.download='expert-cache.csv';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  });
  $('example').addEventListener('change',()=>{
    show($('example').value);
    replaceHash('example='+example);
  });
  $('open').addEventListener('click',()=>$('file').click());
  $('file').addEventListener('change',async()=>{
    const file=$('file').files[0];
    const request=++readNumber;
    $('file').value='';
    if (!file) return;
    try {
      if (file.size>reader.maxBytes) throw Error('Choose a log up to 5 MiB.');
      const text=await file.text();
      if (readNumber===request) imported(text);
    } catch (e) { if (readNumber===request) error(e); }
  });
  $('read').addEventListener('click',()=>{
    readNumber++;
    try { imported($('text').value); } catch (e) { error(e); }
  });
  $('clear').addEventListener('click',()=>{
    show('inkling');
    replaceHash('');
    $('example').focus();
  });
  for (const report of hardware) $('card').add(new Option(report.card+' · '+report.model,report.id));
  $('card').addEventListener('change',()=>{chooseCard(hardware.find(r=>r.id===$('card').value));$('copied-card').textContent='';});
  $('share-card').addEventListener('click',()=>copy(site+'#card='+card.id,'copied-card'));
  window.addEventListener('hashchange',()=>route(false));
  window.addEventListener('pageshow',()=>{ if (example) $('text').value=''; });
  $('numbers').addEventListener('toggle',()=>{
    if (!$('numbers').open) return;
    const wrap=$('numbers').querySelector('.hscroll');
    if (wrap && wrap.scrollWidth>wrap.clientWidth) {
      wrap.tabIndex=0;
      wrap.setAttribute('role','region');
      wrap.setAttribute('aria-label','Buffer sizes');
    }
  });
  command();
  route(true);
})();
