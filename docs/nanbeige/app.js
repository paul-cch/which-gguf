/* Keep local reports in this tab. The only shared settings are from the built-in reference. */
(() => {
  'use strict';
  const api=Nanbeige, data=NanbeigeData, $=id=>document.getElementById(id);
  const el=(name,text)=>{const node=document.createElement(name);node.textContent=text;return node;};
  const num=n=>n.toLocaleString('en-US',{maximumFractionDigits:2});
  const mb=b=>num(Math.floor(b/api.MiB));
  const size=b=>b>0 && b<api.MiB ? num(b/1024)+' KiB' : mb(b)+' MiB';
  const label=kv=>kv.split('/').map(k=>k.toUpperCase()).join(' / ');
  const cache=kv=>kv.includes('/') ? label(kv)+' keys / values' : label(kv)+' keys and values';
  const device=m=>m==='cpu' ? 'CPU only' : m==='host' ? 'KV in RAM' : 'KV on GPU';
  const preset=()=>api.fromHash(location.hash);
  let state=preset(), own=null, prior=null, tool='extension', request=0;
  let rows=[];
  const setOptions=(node,options,current,format)=>{
    node.replaceChildren(...options.map(value=>new Option(format(value),value)));
    node.value=current;
  };
  function prepare() {
    setOptions($('q'),api.labels,state.q,q=>q+' · '+(data.models[q].file.bytes/1e9).toFixed(2)+' GB');
    setOptions($('kv'),api.formats(state.q),state.kv,label);
    setOptions($('ctx'),api.contexts(state.mode),state.ctx,n=>n/1024+'K');
    $('mode').value=state.mode;
    for (const id of ['q','kv','ctx','mode']) $(id).disabled=Boolean(own);
    for (const id of ['vram','ram']) $(id).value=api.budget(state[id]) ? state[id] : '';
    $('share').hidden=Boolean(own);
    $('share-status').textContent='';
    $('return').hidden=!own;
    $('options').hidden=Boolean(own);
    $('failure').textContent='';
    $('publisher').href=api.link(state);
    rows=own ? own.rows : api.series(data,state);
    redraw();
  }
  function change(id,value) {
    if (own) return;
    const prev=state.mode;
    state[id]=value;
    if (id==='q') state.kv=api.formats(value).at(-1);
    if (id==='mode') {
      if (!api.contexts(value).includes(state.ctx)) state.ctx=32768;
      if (value==='cpu') state.ngl=0;
      else if (prev==='cpu') state.ngl=45;
    }
    prepare();
  }
  function figure(columns,index,limit) {
    const group=$('drawing'), ns='http://www.w3.org/2000/svg';
    const bar=640/columns.length;
    const node=(name,attrs)=>{
      const x=document.createElementNS(ns,name);
      for (const [k,v] of Object.entries(attrs)) x.setAttribute(k,v);
      group.append(x);
    };
    group.replaceChildren();
    const maximum=Math.max(...columns.map(r=>r.gpu.total),1);
    const show=api.budget(limit) && limit*api.GiB<=maximum*1.35;
    const scale=162/Math.max(maximum,show?limit*api.GiB:0);
    const colors={weights:'#145f53',context:'#4caaa0',compute:'#e5a041'};
    for (const [i,row] of columns.entries()) {
      let y=172;
      for (const key of ['weights','context','compute']) {
        const height=row.gpu[key]*scale;
        if (height>0) node('rect',{x:i*bar+1,y:y-height,width:bar-2,height,fill:colors[key],opacity:index===i ? 1 : .79});
        y-=height;
      }
    }
    $('cap-key').hidden=!show;
    if (show) {
      const y=172-limit*api.GiB*scale;
      node('line',{x1:0,x2:640,y1:y,y2:y,stroke:'#7e3417','stroke-width':2,'stroke-dasharray':'7 4'});
    }
    node('rect',{x:index*bar+.9,y:2,width:bar-1.8,height:170,fill:'none',stroke:'#092d29','stroke-width':1.8,rx:2});
    const best=api.best(columns,state);
    $('plot-title').textContent='Stacked device allocations for requests 0 to 45. At '+index+', '+
      size(columns[index].gpu.total)+'. '+(best===null ? 'No selected budget match.' : 'Largest request within both budgets is '+best+'.');
  }
  function showTotal(id,pool,budget) {
    const valid=api.budget(budget), spare=budget*api.GiB-pool.upper;
    const heading=$(id), box=heading.parentNode;
    heading.replaceChildren(mb(pool.total)+' ',el('b','MiB'));
    box.classList.toggle('over',valid && spare<0);
    let margin='Check budget';
    if (valid) margin=(Math.abs(spare)<api.MiB ? 'Under 1 MiB' : mb(Math.abs(spare))+' MiB')+
      (spare>=0 ? ' spare' : ' over');
    $(id+'-margin').textContent=margin;
  }
  function breakdown(gpu,host,cpu) {
    const body=$('breakdown').tBodies[0];
    body.replaceChildren();
    for (const [name,pool] of (cpu ? [['RAM',host]] : [['VRAM',gpu],['RAM',host]])) {
      const tr=body.insertRow(),th=el('th',name);
      th.scope='row';tr.append(th);
      for (const key of ['weights','context','compute']) {
        const n=pool[key];
        tr.insertCell().textContent=n>0 && n<api.MiB ? size(n) : own && !n ? '<1' : mb(n);
      }
    }
  }
  function comparison(cpu) {
    $('compare-settings').textContent=state.q+' · '+state.ctx/1024+'K · '+device(state.mode)+
      (cpu ? '' : ' · -ngl '+state.ngl)+' · MiB';
    $('gpu-col').hidden=cpu;
    const body=$('compare').tBodies[0];
    body.replaceChildren();
    for (const kv of api.formats(state.q)) {
      const tr=body.insertRow(),th=el('th',''),btn=el('button',label(kv));
      const option=api.series(data,{...state,kv})[state.ngl];
      const inside=api.fits(option,state);
      const active=state.kv===kv;
      if (active) tr.className='current';
      btn.type='button';
      btn.setAttribute('aria-pressed',String(active));
      btn.onclick=()=>{
        change('kv',kv);
        $('compare').querySelector('[aria-pressed=true]').focus({preventScroll:true});
      };
      th.scope='row';th.append(btn);tr.append(th);
      if (!cpu) tr.insertCell().textContent=mb(option.gpu.total);
      tr.insertCell().textContent=mb(option.host.total);
      const status=tr.insertCell();
      status.textContent=inside===null ? 'Check' : inside ? 'Yes' : 'No';
      if (inside===false) status.className='bad';
    }
    const trained={Q4_K_M:'Q5_1 for keys and values',Q6_K:'Q8_0 keys with Q5_1 values',Q8_0:'Q8_0 for both'}[state.q];
    $('training').textContent='Nanbeige recommends F16 by default. '+
      (trained ? 'The trained cache target for '+state.q+' uses '+trained+'. ' : '')+
      'Q8_0 is the more widely supported compressed option. Changing cache precision can change answers.';
  }
  function commands() {
    const run=tool==='launch', zip=tool==='standalone', result=api.commands(state,zip);
    $('command').value=run ? result.run : result.plan;
    $('copied').textContent='';
    for (const id of ['extension','standalone','launch']) $(id).setAttribute('aria-pressed',String(id===tool));
    $('install').textContent=zip ? 'Download the Python tool ↗' : 'Install hf gguf ↗';
    $('install').href=zip ? 'https://github.com/paul-cch/which-gguf/releases/download/v1.10.0/which-gguf-device.pyz' :
      'https://github.com/paul-cch/hf-gguf#install';
    $('install').hidden=run;
    const meta=data.models[state.q].file;
    $('command-note').textContent=run ? 'Run in the folder containing the selected GGUF. This command loads the model with fitting off. Check the local plan and allow headroom before running it.' :
      (zip ? 'Use Python 3.10 or later with the downloaded tool in this folder. ' : 'Use hf gguf 1.10 or later. ')+
      'The check reads '+num(meta.prefix_bytes)+' bytes of the pinned file, including the header. It runs '+
      (state.mode==='cpu' ? 'one CPU plan' : '46 layer requests')+' and writes a new fit.json. Existing files are left alone.';
  }
  function describe(row,cpu) {
    if (own) {
      const example=api.series(data,state)[state.ngl];
      const pool=cpu ? 'host' : 'gpu';
      const delta=Math.floor(row[pool].total/api.MiB)-Math.floor(example[pool].total/api.MiB);
      return 'Your reported '+(cpu ? 'RAM' : 'VRAM')+' is '+(delta ? num(Math.abs(delta))+' MiB '+(delta>0?'above':'below') : 'the same as')+
        ' the reference at whole-MiB precision.'+(cpu ? '' : ' Select another request to compare it.');
    }
    if (cpu) return 'At '+state.ctx/1024+'K, context buffers take '+size(row.host.context)+
      '. The two passes through the model share weights and keep separate caches.';
    const n=state.ngl;
    if (!n) return 'Requesting zero layers can still reserve device workspace. Select CPU only to disable the device.';
    if (n<=23) return 'Only 12 KiB of weights are on the device. '+(state.mode==='host' ?
      'The cache stays in RAM.' : 'Device context uses '+size(row.gpu.context)+'.')+' The first transformer block moves at 24.';
    if (state.mode==='host') return 'The full cache is in RAM. The flag --no-kv-offload also moves attention work to the CPU, which can change speed.';
    return 'At '+n+', '+(n-23)+' of 22 weight blocks and '+(n-1)+' of 44 cache slots are on the device. '+
      (n===45 ? 'The embedding and output matrices still use '+size(row.host.weights)+' in RAM.' : 'Try a lower count to see where only cache moves.');
  }
  function redraw() {
    const cpu=state.mode==='cpu', row=rows[state.ngl];
    const valid=api.budget(state.ram) && (cpu || api.budget(state.vram));
    const max=api.best(rows,state);
    $('source').textContent=own ? 'Your report · '+own.label : cpu ? 'Linux CPU' : 'Software Vulkan';
    $('config').textContent=state.q+' · '+state.ctx/1024+'K · '+cache(state.kv)+' · '+device(state.mode);
    for (const id of ['gpu-box','graph','budget-gpu','pick']) $(id).hidden=cpu;
    $('pick').disabled=max===null;
    $('pick').textContent=max===state.ngl ? 'Show the largest request in budget' : 'Use largest request in budget';
    $('jump').textContent=(cpu ? 'CPU · '+size(row.host.total)+' RAM' : size(row.gpu.total)+' VRAM')+' ↓';
    $('prev').disabled=state.ngl===0;
    $('next').disabled=state.ngl===45;
    $('pick-note').textContent=!valid ? 'Enter a budget from 0 to 4,096 GiB.' :
      cpu ? (max===null ? 'The CPU plan exceeds this budget.' : 'The CPU plan is within budget.') :
      max===null ? 'No request fits both budgets. Try a shorter context.' :
      'The largest request within both budgets is -ngl '+max+'. Speed can vary.';
    if (!cpu) {
      showTotal('gpu',row.gpu,state.vram);
      $('count').textContent=state.ngl;
      $('ngl').value=state.ngl;
      figure(rows,state.ngl,state.vram);
    }
    showTotal('host',row.host,state.ram);
    breakdown(row.gpu,row.host,cpu);
    $('interpretation').textContent=describe(row,cpu);
    $('caution').textContent=own ? 'Margins allow 1 MiB per buffer row for rounding. Allow extra room for peak use.' :
      'MiB values round down. Margins use the original bytes. '+ (cpu ? 'CPU plan with repacking off.' : 'The software device leaves large matrices in RAM. Your GPU can use more VRAM.');
    if (!own) comparison(cpu);
    $('share-status').textContent='';
    commands();
  }
  function move(n) {
    if (state.mode==='cpu') return;
    state.ngl=Math.min(45,Math.max(0,Math.round(n)));
    redraw();
  }
  for (const id of ['q','kv','mode','ctx']) $(id).onchange=()=>change(id,id==='ctx' ? Number($(id).value) : $(id).value);
  for (const id of ['ram','vram']) $(id).oninput=()=>{state[id]=$(id).valueAsNumber;redraw();};
  $('ngl').oninput=()=>move($('ngl').valueAsNumber);
  $('prev').onclick=()=>move(state.ngl-1);
  $('next').onclick=()=>move(state.ngl+1);
  $('plot').onclick=e=>{
    const rect=$('plot').getBoundingClientRect();
    move((e.clientX-rect.left)*46/rect.width-.5);
  };
  $('pick').onclick=()=>{
    const n=api.best(rows,state);
    if (n!==null) { move(n); $('ngl').focus(); }
  };
  function restore(value) {
    request++;
    own=null;prior=null;state=value;
    prepare();
  }
  $('return').onclick=()=>restore(prior || preset());
  $('reset').onclick=()=>restore(api.fromHash(''));
  for (const id of ['extension','standalone','launch']) $(id).onclick=()=>{tool=id;commands();};
  $('share').onclick=async()=>{
    if (own) return;
    let url;
    try { url='https://paul-cch.github.io/which-gguf/nanbeige/'+api.hash(state); }
    catch { $('share-status').textContent='Enter valid budgets first.';return; }
    try { await navigator.clipboard.writeText(url);$('share-status').textContent='Link copied with both budgets and the selected settings.'; }
    catch { $('share-status').textContent=url; }
  };
  $('copy').onclick=async()=>{
    try { await navigator.clipboard.writeText($('command').value);$('copied').textContent='Copied'; }
    catch { $('command').focus();$('command').select();$('copied').textContent='Selected. Use your keyboard to copy.'; }
  };
  async function load(files) {
    const token=++request;
    $('failure').textContent='';
    try {
      if (files.length!==1 || files[0].size>DeviceReport.maxBytes) throw Error('Choose a single fit.json under 5 MiB.');
      let text;
      try { text=await files[0].text(); } catch { throw Error('Could not read the file. Try selecting it again.'); }
      const result=api.readLocal(text,data,DeviceReport);
      if (token!==request) return;
      if (!own) prior={...state};
      own=result;
      state={...state,...own.config};
      state.ngl=api.best(own.rows,state) ?? state.ngl;
      prepare();
      $('plan-title').tabIndex=-1;
      $('plan-title').focus();
    } catch (e) {
      if (token===request) $('failure').textContent=e.message;
    }
  }
  $('open').onclick=()=>$('file').click();
  $('file').onchange=()=>{const files=Array.from($('file').files);$('file').value='';if (files.length) load(files);};
  for (const id of ['dragenter','dragover','dragleave','drop']) $('load').addEventListener(id,e=>{
    e.preventDefault();
    $('load').classList.toggle('drag',['dragenter','dragover'].includes(id));
    if (id==='drop') load(e.dataTransfer.files);
  });
  $('csv').onclick=()=>{
    const a=el('a','Download CSV');
    a.download='nanbeige-plans.csv';
    a.href=URL.createObjectURL(new Blob([api.allCsv(data)],{type:'text/csv;charset=utf-8'}));
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  addEventListener('hashchange',()=>{
    if (!location.hash || /^#(?:q|kv|mode|ngl|ctx|ram|vram)=/.test(location.hash)) restore(preset());
  });
  prepare();
})();
