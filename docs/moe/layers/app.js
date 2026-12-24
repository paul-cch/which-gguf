/* No network requests or persistence. Only the public file and planner settings go into a link. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const el = (tag,text,cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent=text;
    if (cls) node.className=cls;
    return node;
  };
  if (typeof VulkanLocations === 'undefined' || typeof ExpertData === 'undefined' || typeof ExpertLayers === 'undefined' ||
      typeof DeviceReport === 'undefined' || ExpertData.schema!=='which-gguf-experts/1') {
    $('unavailable').textContent='The measurements did not load. Use the example and data links below.';
    return;
  }
  const api=ExpertLayers;
  const data=ExpertData.builds;
  const home='https://paul-cch.github.io/which-gguf/moe/layers/';
  const fmt=x=>x.toLocaleString('en-US',{maximumFractionDigits:2});
  const size=x=>fmt(x)+' MiB';
  const gib=x=>fmt(x/1024)+' GiB';
  const num=id=>Number($(id).value);
  const signed=x=>x===0?'0':(x>0?'−':'+')+fmt(Math.abs(x));
  const names=Array.from(new Set(data.map(b=>b.repo)));
  const menu=(id,choices,wanted,label=String)=>{
    const node=$(id);
    node.replaceChildren(...choices.map(x=>new Option(label(x),x)));
    if (choices.includes(wanted)) node.value=String(wanted);
  };
  let build,main,draft,plans,personal,request=0,timer;
  const state=()=>({repo:$('repo').value,quant:$('quant').value,from:num('from'),to:num('to'),
    gain:num('gain'),ctx:num('ctx'),at:num('at')});
  function resetInput(message='') {
    request++;
    personal=null;
    $('file').value=$('json').value='';
    $('clear').hidden=true;
    $('status').textContent=message;
    $('status').classList.remove('over');
  }
  function select(quant) {
    const choices=data.filter(x=>x.repo===$('repo').value);
    const quants=choices.map(x=>x.quant);
    const fallback=['Q4_K_M','UD-IQ4_XS','Q4_K','Q8_0'].find(x=>quants.includes(x));
    menu('quant',quants,quants.includes(quant)?quant:fallback);
    const next=choices.find(b=>b.quant===$('quant').value);
    if (next!==build) resetInput(personal?'Cleared the report when you changed files.':'');
    build=next;
    ({main,draft}=api.blocks(build));
    plans={metal:api.series(build.metal),vulkan:api.series(build.vulkan)};
    const {repo,revision,files}=build;
    $('which').textContent=api.owner(build)+' · '+build.quant;
    const offline = window.OFFLINE_EXPERTS===true;
    const cmd=api.command(build);
    $('command').value=offline ? 'python3 which-gguf-device.pyz ' + cmd.slice(cmd.indexOf(build.repo)).replace(' --json',' --offline --json') : cmd;
    const viewer = offline ? (window.OFFLINE_KIT ? 'llama-memory.html' : 'https://paul-cch.github.io/which-gguf/device/') : '../../device/index.html';
    $('device').href=viewer+'#'+new URLSearchParams({repo,quant:build.quant,ctx:32768,kv:'q8_0',ncmoe:1});
    $('run-title').textContent='Command for '+api.owner(build)+' '+build.quant;
    $('source').href='https://huggingface.co/'+repo+'/blob/'+revision+'/'+files[0].path.split('/').map(encodeURIComponent).join('/');
    $('source').textContent=api.owner(build)+' · '+build.quant+' ↗';
    $('file-size').textContent=fmt(files.reduce((a,f)=>a+f.bytes,0)/1e9)+' GB across '+files.length+
      (files.length===1?' file':' files')+(draft?' · '+size(draft.mib)+' of MTP expert weights excluded':' · No extra MTP block');
    renderMac();
    redraw();
  }
  function inspect() {
    const n=num('inspect'),b=main[n];
    const label='Block '+n+', '+size(b.mib);
    $('block').textContent=n;
    $('inspect').setAttribute('aria-valuetext',label);
    [...$('bars').children].forEach((bar,i)=>bar.classList.toggle('selected',i===n));
    const loc=api.location(build,b,VulkanLocations);
    const where = loc.device.length === 0 ? 'All three tensors start on the host.' :
      loc.host.length === 0 ? 'All three tensors start on the device.' :
      'On device · '+loc.device.join(' + ')+'. On host · '+loc.host.join(' + ')+'.';
    $('placement').textContent=where+' Moving block '+n+' to CPU shifts '+size(loc.mib)+' of expert weights.';
    $('types').replaceChildren(...b.weights.map(w=>{
      const part=el('span',w.part+' ');
      part.append(el('b',w.name),document.createTextNode(' · '+size(w.bytes/api.MiB)));
      return part;
    }));
  }
  function redraw() {
    const {from,to,gain}=state();
    const {low,high,mib,direction}=api.span(main,from,to);
    const count=high-low;
    const label=count===1?'block '+low:'blocks '+low+'–'+(high-1);
    $('change').textContent=count?size(mib)+' in '+label:'Same setting · 0 MiB changed';
    const min=Math.min(...main.map(x=>x.mib)),max=Math.max(...main.map(x=>x.mib));
    const text=direction===1?'The new setting asks the CPU to keep these experts.' :
      direction===-1?'The new setting removes the CPU override from these experts.':'Choose two different counts to see which layers change.';
    $('detail').textContent=text+' '+(min===max?'Each block holds '+size(min)+'.':'Blocks range from '+fmt(min)+' to '+size(max)+'.');
    $('max').textContent='0–'+size(max);
    $('bars').replaceChildren(...main.map(({index,mib})=>{
      const bar=el('i',undefined,index<low?'both':index<high?'shift':'other');
      bar.style.height=100*mib/max+'%';
      return bar;
    }));
    $('inspect').value=Math.min(low,39);
    inspect();
    const target=api.first(from,gain,n=>api.span(main,from,n).mib);
    $('target').textContent=target?(target.n-from===1?'One more layer reaches that target.':
      (target.n-from)+' more layers reach that target.') :
      'The remaining blocks hold less than '+size(gain)+' at -ncmoe '+from+'.';
    $('apply').hidden=!target;
    if (target) {
      $('apply').textContent='Try -ncmoe '+target.n+' · '+size(target.mib);
      $('apply').onclick=()=>{ $('to').value=target.n;redraw(); };
    }
    showResults();
  }
  function panel(name,series,from,to,info,own=false) {
    const change=api.compare(series,from,to);
    const box=el('div',undefined,'backend'+(own?' own':''));
    const heading=el('div',undefined,'row');
    const delta=change.device;
    const headingValue=delta===0?'No device change':size(Math.abs(delta))+(delta>0?' less':' more')+' on device';
    heading.append(el('h3',name),el('strong',headingValue,delta===0?'same':delta>0?'lower':'higher'));
    const table=el('table');
    table.setAttribute('aria-label',name+' planned totals in MiB');
    const header=table.createTHead().insertRow();
    for (const text of ['MiB','Device','Host','Sum']) {
      const col=el('th',text);col.scope='col';header.append(col);
    }
    const body=table.createTBody();
    for (const [label,p] of [['-ncmoe '+from,change.a],['-ncmoe '+to,change.b],['Change',change]]) {
      const row=body.insertRow(),th=el('th',label);
      th.scope='row';row.append(th);
      for (const k of ['device','host','total']) row.append(el('td',label==='Change'?signed(p[k]):fmt(p[k])));
    }
    box.append(heading,table,el('p',info(change),'hint'));
    return box;
  }
  function showResults() {
    const {from,to}=state();
    const out=$('results');
    out.replaceChildren();
    if (personal) out.append(panel('Your '+personal.name,personal.points,from,to,change=>
      (change.model===0?'Device weights are unchanged.':'Device weights '+(change.model>0?'fell':'rose')+' by '+size(Math.abs(change.model))+'.')+
      ' The device viewer can compare the totals with your budget.',true));
    out.append(panel('Apple Metal',plans.metal,from,to,change=>{
      const sum=change.total===0?'The sum stays at '+size(change.a.total)+'.':
        'The sum '+(change.total>0?'falls':'rises')+' by '+size(Math.abs(change.total))+'.';
      return 'A Mac uses one physical pool. '+sum;
    }));
    out.append(panel('Software Vulkan',plans.vulkan,from,to,change=>{
      if (from===to) return 'Both rows refer to the same software driver plan.';
      const request=api.span(main,from,to).mib;
      if (!change.model) return 'Mesa lavapipe already places these experts on the host. Check your own GPU below.';
      return size(Math.abs(change.model))+' of the '+size(request)+' in expert weights change sides. Physical GPUs can behave differently.';
    }));
    $('csv').textContent=personal?'Save all three as CSV':'Save 41 settings as CSV';
  }
  function renderMac() {
    const {ctx,at}=state();
    const plans=api.apple(build.metal,at,ctx);
    const scale=Math.max(...plans.map(p=>p.total));
    $('caches').replaceChildren(...plans.map(({kv,total,device,host,deviceContext})=>{
      const div=el('div'),line=el('div',undefined,'row');
      const value=el('strong',size(total));
      value.append(el('small',' · '+gib(total)));
      line.append(el('b',kv.toUpperCase()),value);
      const track=el('div',undefined,'track');
      track.setAttribute('aria-hidden','true');
      const bar=el('i',undefined,'weights');
      bar.style.width=100*total/scale+'%';track.append(bar);
      div.append(line,track,el('p',fmt(device)+' device + '+fmt(host)+' host · '+size(deviceContext)+' device context','hint'));
      return div;
    }));
    const [f,q8,q4]=plans;
    const total=api.compare(api.series(build.metal,'q8_0',ctx),0,40).total;
    const effect=total===0?'leaves the sum unchanged':(total>0?'cuts':'adds')+' '+size(Math.abs(total));
    $('mac-note').textContent='At '+ctx/1024+'K, switching from F16 to Q8_0 saves '+size(f.total-q8.total)+
      '. Q4_0 saves '+size(f.total-q4.total)+' versus F16. Moving all 40 expert layers to the CPU with Q8_0 '+effect+'.';
    $('lazy').textContent='The sums include a '+gib(build.lazy/api.MiB)+' embedding table. llama.cpp can read it on demand, so resident memory can be lower. The runtime can need extra room.';
  }
  function update() {
    const {settings:s,invalid}=api.parse(data,location.hash);
    $('warning').hidden=!invalid;
    menu('repo',names,s.repo,repo=>repo.split('/')[0]);
    for (const key of ['from','to']) menu(key,api.counts,s[key]);
    menu('ctx',api.windows,s.ctx,n=>n/1024+'K');
    menu('at',api.snapshots,s.at);
    menu('gain',api.gains,s.gain,n=>n>=1024?gib(n):size(n));
    select(s.quant);
    $('calculator').hidden=false;
    $('unavailable').hidden=true;
  }
  function toast(t) {
    $('toast').textContent=t;
    $('toast').hidden=false;
    clearTimeout(timer);
    timer=setTimeout(()=>{$('toast').hidden=true;},2100);
  }
  function issue(t) {
    $('status').textContent=t;
    $('status').classList.add('over');
  }
  function read(text) {
    $('json').value='';
    try {
      personal=api.local(text,build,DeviceReport);
      $('clear').hidden=false;
      $('status').classList.remove('over');
      $('status').textContent='Added 41 local settings. The CSV now includes your totals.';
      showResults();
      $('impact').focus({preventScroll:true});
      $('impact').scrollIntoView({block:'start'});
    } catch (e) {
      issue(e.message+(personal?' The previous report remains visible.':''));
    }
  }
  $('inspect').oninput=inspect;
  $('repo').onchange=()=>select($('quant').value);
  $('quant').onchange=()=>select($('quant').value);
  for (const key of ['from','to','gain']) $(key).onchange=redraw;
  for (const key of ['ctx','at']) $(key).onchange=renderMac;
  $('reset').onclick=()=>{
    resetInput();
    try { history.replaceState(null,'',location.pathname+location.search); } catch { location.hash=''; }
    update();
    $('repo').focus();
  };
  $('read').onclick=()=>{request++;read($('json').value);};
  $('load').onclick=()=>$('file').click();
  $('file').onchange=async e=>{
    const f=e.target.files[0];e.target.value='';
    if (!f) return;
    const id=++request;
    if (f.size>DeviceReport.maxBytes) return issue('Choose a JSON file smaller than 5 MiB.');
    try {
      const text=await f.text();
      if (request===id) read(text);
    } catch { if (request===id) issue('Could not read the file. Try pasting the JSON.'); }
  };
  $('clear').onclick=()=>{resetInput('Cleared your comparison.');showResults();$('json').focus();};
  $('copy').onclick=async()=>{
    try { await navigator.clipboard.writeText($('command').value);toast('Command copied'); }
    catch { $('command').focus();$('command').select();toast('Selected for manual copy'); }
  };
  $('share').onclick=async()=>{
    const link=home+api.encode(state());
    try { await navigator.clipboard.writeText(link);toast(personal?'Link copied without your report':'Link copied'); }
    catch { $('address').value=link;$('manual').showModal();$('address').select(); }
  };
  $('csv').onclick=()=>{
    const a=el('a');
    a.href=URL.createObjectURL(new Blob([api.csv(build,personal)],{type:'text/csv;charset=utf-8'}));
    a.download='qwen4-'+api.owner(build)+'-'+build.quant+'-32k-q8_0.csv';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  window.addEventListener('hashchange',()=>{ if (location.hash.includes('=')) update(); });
  if (window.OFFLINE_EXPERTS===true) {
    $('offline').hidden=true;
    $('setup').textContent='Use Python 3.10+ and a recent llama-fit-params. Run this in the folder with which-gguf-device.pyz. It checks all 41 settings without network access.';
    const pyz=el('a','Download the Python bundle');
    pyz.href='https://github.com/paul-cch/which-gguf/releases/download/moe-v0.2.0/which-gguf-device.pyz';
    $('install').replaceChildren(pyz,' · ',$('device'));
    $('device').textContent='Open the device viewer';
  }
  update();
})();
