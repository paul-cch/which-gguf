(() => {
  'use strict';
  const by = id => document.getElementById(id);
  const el = (tag,text,cls) => {
    const n=document.createElement(tag);
    if (text!==undefined) n.textContent=text;
    if (cls) n.className=cls;
    return n;
  };
  const show=(id,visible)=>{ by(id).hidden=!visible; };
  const set=(id,value)=>{ by(id).textContent=value; };
  const fmt=n=>n.toLocaleString('en-US');
  const mib=n=>fmt(n)+' MiB';
  const gib=n=>(n/1024).toFixed(2);
  const tokens=n=>(n%1024===0 ? n/1024+'K' : fmt(n))+' tokens';
  const placed = {within:'Within',over:'Over',invalid:'—',unknown:'Check'};
  let local=null, data, current, shared, imported=0, notice;
  function notify(s) {
    set('notice',s);
    clearTimeout(notice);
    notice=setTimeout(()=>set('notice',''),5000);
  }
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); notify('Copied'); }
    catch {
      const field=el('textarea');
      field.value=text;
      field.setAttribute('aria-label','Copy this text');
      field.style.cssText='position:fixed;top:10%;left:5%;width:90%;z-index:20;background:white;padding:10px';
      document.body.append(field);
      field.focus();field.select();
      let done=false;
      try { done=document.execCommand('copy'); } catch { /* Leave visible for keyboard copy. */ }
      if (done) field.remove();
      else field.onblur=()=>field.remove();
      notify(done?'Copied':'Use your device’s Copy command.');
    }
  }
  const option=r=>r.tokens?tokens(r.tokens):N2.labels(r);
  const ram=()=>by('ram').valueAsNumber;
  const gpu=()=>by('gpu').valueAsNumber;
  const estimate=r=>N2.estimate(r,shared,ram(),gpu());
  const isCPU=()=>current==='cpu';
  const mac=()=>current.startsWith('mac');
  const vk=()=>current.startsWith('vk');
  function fact(r,calc) {
    const box=by('fact');
    box.replaceChildren();
    let msg;
    if (mac()) {
      if (current==='macExperts') msg='Moving every expert to the CPU shifts 16,038 MiB of weights off Metal. Both processors still use the same RAM.';
      else if (['24','25','26'].includes(r.layers)) msg='At 24 and 25 layers, Metal holds 467 MiB of weights. The first distinct block lands on Metal at 26, bringing it to 1,164 MiB.';
      else msg='With all layers requested, Metal holds 17,305 MiB of weights. The host still needs memory for the remaining weights and compute buffers.';
      if (calc.state==='over') {
        const a=el('a','Try Fermion’s 4.84 GB Mac file →');
        a.href='https://huggingface.co/FermionResearch/Neutrino-2';
        box.append(el('p',msg),a);
        return;
      }
    } else if (vk()) {
      msg='Mesa llvmpipe runs on a CPU. Its 128 MiB storage buffer limit keeps the large expert tensors on the host. A physical GPU can give very different results.';
      if (current==='vkCache') msg='Here the cache adds memory while the experts remain on the host. llama.cpp reports that allocation in the context column. This is a software backend.';
    } else if (isCPU()) {
      const reference=N2.example('cpu').runs.find(p=>p.tokens===r.tokens);
      const saved=N2.sum(reference,'context')-N2.sum(r,'context');
      msg=saved ? 'This cache uses '+mib(saved)+' less context memory than F16 at the same length. Lower precision can change answers.'
        : 'The cache grows as you increase context. The 17,772 MiB of model weights stay constant. Try Q8_0 keys and values to reduce the cache.';
    } else {
      msg='This is your local planner output. Check that the selected memory layout matches your hardware. Actual peak usage can exceed the planned buffers.';
    }
    box.append(el('p',msg));
  }
  function chart(r,calc) {
    const devices=N2.deviceRows(r), total=calc.total;
    const type=devices.length ? (mac()?'Metal':vk()?'Vulkan':'Device')+' weights' : 'CPU weights';
    const target=devices.length?N2.deviceMiB(r):N2.sum(r,'model');
    const items=[[type,target,'weights']];
    if (devices.length) items.push(['Host weights',N2.sum(r,'model')-target,'host']);
    items.push(['Context',N2.sum(r,'context'),'context'],['Compute',N2.sum(r,'compute'),'compute']);
    const bar=el('div',undefined,'rail');
    bar.setAttribute('aria-hidden','true');
    const keys=el('dl');
    for (const [label,value,cls] of items) {
      const piece=el('span',undefined,cls);
      piece.style.width=(100*value/total)+'%';
      bar.append(piece);
      const row=el('div'),dt=el('dt',label);
      dt.prepend(el('span',undefined,cls));
      row.append(dt,el('dd',mib(value)));
      keys.append(row);
    }
    by('bars').replaceChildren(bar,keys);
    set('number',gib(total));
    set('what','GiB '+(shared?'planned':'across RAM and VRAM'));
    const flag=by('state');
    flag.dataset.state=calc.state;
    const status={within:'Within budget',over:'Over budget',invalid:'Check budget',unknown:'Check buffers'};
    flag.textContent=status[calc.state];
    if (calc.extra.length) set('balance','Unknown buffer type. See the individual rows before deciding.');
    else if (calc.state==='invalid') set('balance','Enter an amount above 0 and up to 4,096 GiB for each budget.');
    else {
      const parts=calc.pools.map(p=>{
        const remaining=Math.abs(p.remaining);
        const size=remaining<1024?mib(remaining):gib(remaining)+' GiB';
        return (shared?'':p.name+' · ')+size+(p.remaining<0?' over budget':' left');
      });
      set('balance',parts.join('   /   ')+' after rounding.');
    }
    fact(r,calc);
  }
  function table(index) {
    const rows=by('sweepRows');
    const oldFocus=rows.contains(document.activeElement);
    const grouped=!!N2.deviceRows(data.runs[0]).length;
    const mode=data.runs[0];
    const split=mode.cpuExperts!==undefined, cache=mode.expertMiB!==undefined;
    const volume=r=>grouped?N2.deviceMiB(r):N2.sum(r,'context');
    const maximum=Math.max(1,...data.runs.map(volume));
    const which=isCPU()?'Tokens':split?'Experts on CPU':cache?'Expert cache':'GPU layers';
    set('sweepSetting',which);
    set('sweepMeasure',grouped?(mac()?'Metal':'Device')+' weights':'Context');
    set('sweepTotal',shared?'Total':'Combined');
    set('comparison-title',isCPU()?'How much does a longer context cost?':split?'What moves with the experts?':cache?'What does the expert cache add?':grouped?'Where do the weights go?':'What does the CPU plan include?');
    set('viewhint',grouped?'Select a row to compare weight placement. All sizes in MiB.':'Select a row to see the memory breakdown. All sizes in MiB.');
    const fragment=document.createDocumentFragment();
    for (const [i,r] of data.runs.entries()) {
      const tr=el('tr'), th=el('th'), button=el('button',option(r));
      const calc=estimate(r);
      th.scope='row';
      button.type='button';
      button.setAttribute('aria-pressed',String(i===index));
      th.append(button);
      const track=el('div',undefined,'track'),fill=el('span');
      fill.style.width=(100*volume(r)/maximum)+'%';
      track.append(fill); track.setAttribute('aria-hidden','true');
      const view=el('div',undefined,'amount');
      view.append(track,el('span',fmt(volume(r))));
      const measure=el('td');
      measure.append(view);
      const state=el('td',placed[calc.state],'verdict');
      state.dataset.state=calc.state;
      tr.dataset.active=String(index===i);
      tr.append(th,measure,el('td',fmt(calc.total)),state);
      tr.onclick=()=>{ by('option').selectedIndex=i; draw(); by('sweepRows').querySelector('[aria-pressed=true]').focus({preventScroll:true}); };
      fragment.append(tr);
    }
    rows.replaceChildren(fragment);
    if (oldFocus) rows.querySelector('[aria-pressed=true]').focus({preventScroll:true});
  }
  function detail(r,calc) {
    const body=by('details');
    body.replaceChildren();
    for (const item of r.rows) {
      const tr=el('tr'), th=el('th',item.name);
      th.scope='row';
      tr.append(th,...['model','context','compute','self'].map(k=>el('td',fmt(item[k]))));
      body.append(tr);
    }
    const cmd=N2.command(data,r);
    show('runBlock',!!cmd && !vk() && calc.state==='within');
    set('runNote','Run this in the folder containing the verified GGUF. This is a suggested command from the plan. Some backends have additional limits.');
    set('run',cmd);
    by('run').parentElement.querySelector('button').hidden=!cmd;
  }
  function draw() {
    const index=by('option').selectedIndex;
    const r=data.runs[index], calc=estimate(r);
    const ctx=tokens(r.tokens??data.ctx);
    const title=mac()?'M3 Metal':vk()?'Software Vulkan':isCPU()?'Linux CPU':'Local report';
    const kv=data.kv.toUpperCase().replace('/',' / ');
    set('reading',title+' · '+ctx+' · '+kv);
    chart(r,calc); table(index); detail(r,calc);
    if (current!=='own') {
      const hash=new URLSearchParams({set:current,i:index,ram:ram()>0 && ram()<=4096 ? ram():''});
      if (isCPU()) {hash.set('k',by('key').value);hash.set('v',by('value').value);}
      by('share').href=(location.protocol==='file:'?'https://paul-cch.github.io/which-gguf/neutrino-2/':'')+'#'+hash;
    }
  }
  function load(name,index,amount) {
    current=name;
    by('preset').value=name;
    data=name==='own'?local:N2.example(name,by('key').value,by('value').value);
    const first=data.runs[0], devices=N2.deviceRows(first);
    const own=name==='own';
    const caption=own?'From this tab only. Review the budget before using it.':mac()?'Metal on a 16 GiB Mac · b13368':vk()?'Linux · llvmpipe on CPU · b13638':'Linux · CPU only · b13638';
    set('preset-caption',caption);
    show('types',isCPU());show('layoutRow',own && !!devices.length);
    show('share',!own);show('forget',!!local);
    if (own) {
      const unified=devices.some(x=>/^(MTL|Metal)/i.test(x.name));
      by('layout').value=unified?'shared':'split';
    }
    shared=!own || !devices.length || by('layout').value==='shared';
    by('ram').value=amount??(own?'':mac()?13:20);
    if (own) by('gpu').value='';
    set('settingName',isCPU()?'Context':first.cpuExperts!==undefined?'Expert blocks on CPU':first.expertMiB!==undefined?'Expert cache size':'GPU layers');
    by('option').replaceChildren(...data.runs.map((r,i)=>new Option(option(r),String(i))));
    by('option').selectedIndex=Number.isInteger(index)&&index>=0&&index<data.runs.length?index:
      (own?0:isCPU()?2:first.cpuExperts!==undefined?Math.floor(data.runs.length/2):first.expertMiB!==undefined?2:Math.min(data.runs.length-1,3));
    layout();
  }
  function layout() {
    const hasDevice=!!N2.deviceRows(data.runs[0]).length;
    shared=current!=='own' || !hasDevice || by('layout').value==='shared';
    show('gpuRow',!shared);
    set('ram-label',!shared?'RAM GiB':hasDevice?'Usable shared memory (GiB)':'Usable RAM (GiB)');
    set('reserve',shared?'Enter what the model can use after reserving memory for your OS, apps and runtime.':'Use the RAM and per-device VRAM left after reserving space for everything else.');
    by('budgets').classList.toggle('one',shared);
    draw();
  }
  function fromHash() {
    const q=new URLSearchParams(location.hash.slice(1));
    if (!N2.given.includes(q.get('set'))) return false;
    for (const [name,key] of [['key','k'],['value','v']]) by(name).value=N2.kinds.includes(q.get(key))?q.get(key):'f16';
    const amount=Number(q.get('ram'));
    load(q.get('set'),q.has('i')?Number(q.get('i')):undefined,amount>0 && amount<=4096?amount:undefined);
    return true;
  }
  function localCommand() {
    const device=by('target').value;
    const cpu=device==='none';
    by('mode').disabled=cpu;
    if (cpu) by('mode').value='layers';
    const mode=by('mode').value;
    const flags=cpu?' --gpu-layers 0':mode==='experts'?' --n-cpu-moe 0..24':mode==='cache'?' --moe-cache-mib 0,2048,4096':'';
    set('check','python3 -I neutrino-fit.pyz --device '+device+' -c '+by('ctx').value+' --kv '+by('kv').value+flags+' --json > fit.json');
    set('localHint',cpu?'This writes one CPU plan for the selected context.':mode==='cache'?'Requires expert cache support. Keeps experts on the host and tests three cache budgets.':mode==='experts'?'Tests all 25 counts with -ngl all and --no-repack. This may take a minute.':'Checks 11 settings from -ngl 0 to all. Substitute the device name your build prints.');
  }
  by('preset').onchange=e=>load(e.target.value);
  for (const id of ['key','value']) by(id).onchange=()=>load('cpu',by('option').selectedIndex,by('ram').value);
  by('layout').onchange=layout;
  by('option').onchange=draw;
  by('ram').oninput=by('gpu').oninput=draw;
  by('share').onclick=e=>{e.preventDefault();copy(by('share').href);};
  by('csv').onclick=()=>{
    const a=el('a'); const url=URL.createObjectURL(new Blob([N2.exportRows(data)],{type:'text/csv;charset=utf-8'}));
    a.href=url;
    a.download='neutrino-2-'+current+'.csv';document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  };
  by('file').onchange=async e=>{
    const f=e.target.files[0];e.target.value='';
    if(!f) return;
    const id=++imported;
    try {
      if (f.size>DeviceReport.maxBytes) throw Error('Choose a report under 5 MiB.');
      const next=N2.fromFile(await f.text());
      if (id!==imported) return;
      local=next;by('ownChoice').disabled=false;show('ownChoice',true);
      load('own');set('importStatus','Opened '+local.runs.length+' local plan'+(local.runs.length===1?'':'s')+'.');
      by('preset').focus({preventScroll:true});by('explore').scrollIntoView();
    } catch (error) {
      if (id===imported) set('importStatus',error.message+' The current view is unchanged.');
    }
  };
  by('forget').onclick=()=>{
    ++imported; local=null; by('ownChoice').disabled=true;show('ownChoice',false);
    by('file').value='';set('importStatus','Local data cleared.');
    if (current==='own') load('mac'); else show('forget',false);
    by('preset').focus();
  };
  for (const id of ['mode','ctx','kv','target']) by(id).onchange=localCommand;
  for (const button of document.querySelectorAll('[data-copy]')) {
    button.hidden=false;
    button.onclick=()=>copy(by(button.dataset.copy).textContent);
  }
  addEventListener('hashchange',()=>{ if (fromHash()) by('explore').scrollIntoView(); });
  if (!fromHash()) load('mac');
  localCommand();
  for (const id of ['explore','localOptions','openFile']) show(id,true);
})();
