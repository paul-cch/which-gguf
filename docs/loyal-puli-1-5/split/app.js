(() => {
  'use strict';
  const $ = id=>document.getElementById(id);
  const number = n=>n.toLocaleString('en-US');
  const possible = (arr,x,def)=>arr.includes(x)?x:def;
  const page='https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/';
  const {preview,read,choose,command,label,decimal,budget}=PuliSplit;
  const {files,models,contexts,caches}=PuliData;
  const state=new URLSearchParams(location.hash.slice(1));
  let source,limits,current,rows,loadNumber=0,toastTask;
  let id=possible(files,state.get('model'),'loyal-q4');
  const text=(tag,cls,value)=>{
    const el=document.createElement(tag);el.className=cls;el.textContent=value;return el;
  };
  function announce(msg){
    $('toast').textContent=msg;$('toast').hidden=false;
    clearTimeout(toastTask);toastTask=setTimeout(()=>{$('toast').hidden=true;},3000);
  }
  async function copy(value,button){
    try{
      await navigator.clipboard.writeText(value);
      announce('Copied to clipboard');
    }catch{
      const area=document.createElement('textarea');
      area.className='copy-value';area.value=value;area.readOnly=true;
      area.setAttribute('aria-label','Select and copy');
      button.closest('.command,.help').after(area);
      area.select();area.addEventListener('blur',()=>area.remove(),{once:true});
      announce('Select and copy the highlighted text.');
    }
  }
  function link(){
    const out=new URLSearchParams({
      model:id,ram:$('ram').value,pool:$('pool').value,
      ctx:String(source.context),kv:source.cache,ngl:$('layer').value
    });
    if(!limits.shared)out.set('vram',$('vram').value);
    return page+'#'+out;
  }
  function updateCheck(){
    const ram=$('ram').value,vram=$('vram').value, key=$('models').value;
    const valid=!!limits;
    const flags=['python3 -I puli-fit.pyz'];
    if(key!=='pair')flags.push('--models '+key);
    if(source.context!==32768)flags.push('-c '+source.context/1024+'k');
    if(source.cache!=='f16')flags.push('--kv '+source.cache);
    if(valid){
      if(source.local)flags.push('--device '+source.device);
      if(source.device==='none')flags.push('--ram '+ram);
      else if(limits.shared)flags.push('--unified '+ram);
      else flags.push('--ram '+ram,'--vram '+vram);
      flags.push('--save puli.json');
    }
    $('cmd').textContent=valid ? flags.join(' ') : 'Enter a valid budget above.';
    document.querySelector('[data-copy=cmd]').disabled=!valid;
  }
  function makeRow(item){
    const file=models[item.id], cell=document.createElement('button');
    cell.className='choice';cell.type='button';cell.dataset.id=item.id;
    const part=text('span','name','');
    part.append(text('span','badge',item.id==='which-10'?'1.0':'1.5'),
      text('span','build',label(item.id).slice(6)),text('span','bytes',decimal(file.bytes)));
    const stat=(caption,n,cls)=>{
      const el=text('span','stat '+cls,'');
      el.append(text('span','phone',caption),text('span','figure',n));return el;
    };
    const plan=item.top;
    cell.append(part,stat('Request','-ngl '+plan.n,'layers'),
      stat('Device MiB',number(plan.card),'device'),stat('RAM MiB',number(plan.host),'host'),
      text('span','result '+(plan.gap?'over':'fit'),plan.gap?'Short '+number(plan.gap)+' MiB':'Fits'));
    cell.addEventListener('click',()=>select(item.id));
    return cell;
  }
  function bar(title,segments,need,cap){
    const root=text('div','bar',''), labels=text('div','spread',''), base=text('div','track','');
    const spent=segments.reduce((n,x)=>n+x.value,0);
    labels.append(text('b','',title),text('span','number',number(spent)+' / '+number(cap)+' MiB'));
    const max=Math.max(cap,need);
    for(const segment of segments){
      const el=text('span',segment.type,'');
      el.style.width=100*segment.value/max+'%';base.append(el);
    }
    const desc=need>cap ? number(need-cap)+' MiB short' : number(cap-need)+' MiB left';
    if(need>cap){
      root.classList.add('excess');
      const marker=text('span','limit','');marker.style.left=100*cap/max+'%';base.append(marker);
    }
    root.append(labels,base,text('p','note',desc+' after rounding'));
    return root;
  }
  function select(key,n){
    current=rows.find(x=>x.id===key)||rows[0];id=current.id;
    const file=models[id];
    for(const cell of $('choices').children)cell.setAttribute('aria-pressed',String(cell.dataset.id===id));
    $('selected').textContent='Puli '+label(id);
    $('fileinfo').textContent=decimal(file.bytes)+' · '+file.repo+' · '+file.revision.slice(0,8);
    $('repo').href='https://huggingface.co/'+file.repo+'/blob/'+file.revision+'/'+file.path;
    $('layer').max=String(current.all.length-1);
    $('layer').disabled=current.all.length===1;
    $('end').textContent=current.all.length===1?'CPU only':'53 · all';
    $('layer').value=String(current.all[n]?.n??current.top.n);
    $('best').textContent=current.count?'Use -ngl '+current.top.n:'Closest · -ngl '+current.top.n;
    $('test-link').textContent='Check '+formatName(id)+' locally ↓';
    renderPlan();
  }
  function formatName(key){return decimal(models[key].bytes)+' '+models[key].quant;}
  function renderPlan(){
    if(!limits)return;
    const plan=current.all[+$('layer').value],{run,card,host,n,needRam,needCard}=plan;
    $('ngl').textContent='-ngl '+n;$('layer').setAttribute('aria-valuetext',n+' requested GPU layers');
    $('answer').textContent=plan.gap?'Over budget by '+number(plan.gap)+' MiB':'Within budget';
    $('answer').classList.toggle('over',plan.gap>0);
    const next=current.all[n+1];
    let detail=current.all.length===1?'CPU allocation only.':current.count+' of '+current.all.length+' settings fit.';
    if(n===current.top.n&&!plan.gap&&next?.gap){
      detail+=' At '+next.n+', '+(next.overCard?'the device needs '+number(next.overCard):'memory needs '+number(next.overRam))+' MiB more than the limit.';
    }else if(!current.count)detail+=' This file needs more usable memory.';
    else if(plan.gap)detail+=' Try -ngl '+current.top.n+'.';
    $('margin').textContent=detail;
    const hostPart={type:'host',value:host},devicePart={type:'gpu',value:card};
    const all=limits.shared ? [bar(source.device==='none'?'System RAM':'Shared memory',[devicePart,hostPart],needRam,limits.ram)] :
      [bar('Device memory',[devicePart],needCard,limits.vram),bar('System RAM',[hostPart],needRam,limits.ram)];
    $('bars').replaceChildren(...all);
    const dev=run.rows.find(r=>r.kind==='device');
    for(const [k,target]of [['model','weights'],['context','context'],['compute','compute']]){
      const other=run.rows.reduce((total,x)=>total+(x.kind==='device'?0:x[k]),0);
      $(target).textContent=number(dev?.[k]||0)+' device + '+number(other)+' RAM · MiB';
    }
    const total=plan.modelGPU+plan.modelHost;
    const pct=(100*plan.modelGPU/total).toFixed(1);
    $('offload').textContent=pct+'% of the reported weight memory is on the device. '+number(plan.modelHost)+
      ' MiB stays in RAM. The totals and their components round down separately.';
    const start=command(id,source,plan);
    $('start-server').hidden=!start;
    $('launch').textContent=start;
    $('size').textContent=decimal(models[id].bytes);
  }
  function calculate(n){
    const cpu=source.device==='none', shared=cpu||$('pool').value==='shared';
    $('vl').hidden=shared;$('rl').textContent=shared&&!cpu?'Usable shared RAM':'Usable RAM';
    $('pool').parentElement.hidden=cpu;
    const ram=budget($('ram').value),vram=shared?0:budget($('vram').value);
    limits=ram!==null&&vram!==null ? {ram,vram,shared} : null;
    $('hint').textContent=source.local?'Enter usable limits here. Your report contains allocations only.':
      ram===13312&&vram===11264?'This example leaves 1 GiB of VRAM and 3 GiB of RAM free.':'Leave room for the OS, other apps and peak use.';
    $('invalid').hidden=!!limits;$('results').hidden=!limits;
    $('share').disabled=!limits;
    for(const [input,value]of [['ram',ram],['vram',vram]])$(input).setAttribute('aria-invalid',String(value===null));
    updateCheck();if(!limits)return;
    rows=source.reports.map(r=>choose(r,limits));
    const fits=rows.filter(x=>x.count).length;
    $('choices').replaceChildren(...rows.map(makeRow));
    $('summary').textContent=fits+' of '+rows.length+' '+(rows.length===1?'file':'files')+
      ' within budget. Each row shows the largest request that fits or the closest miss. Select a row to compare settings.';
    select(id,n);
  }
  function show(next,n){
    source=next;
    const local=source.local, metal=/^(Metal|MTL)/i.test(source.device),cpu=source.device==='none';
    $('ctx').value=String(source.context);$('kv').value=source.cache;
    $('ctx').disabled=$('kv').disabled=local;
    $('pool').disabled=metal;
    $('cmd-help').textContent=cpu?'For a GPU check, return to the examples and choose new limits.':
      'This checks 54 requests per file and can take several minutes. '+(local?'The command keeps the device from your report. Choose a new output name before running again.':'For more than one GPU add --device CUDA0 or a name from llama-fit-params --list-devices. For CPU only, use --device none --ram 24 in place of the memory options.');
    if(metal)$('pool').value='shared';
    $('back').hidden=!local;$('local-link').hidden=local;$('presets').hidden=local;
    $('test-link').hidden=local;
    $('origin').textContent=(local?'Your report · '+(cpu?'CPU only':source.device):'Example · software Vulkan')+
      ' · '+source.context/1024+'K · '+source.cache.toUpperCase();
    $('warning').textContent=local?'The context and cache come from your file. Check startup memory before serving.':
      'These Linux allocation estimates depend on the driver. Check your backend for actual placement. No inference speed was measured.';
    calculate(n);
  }
  function example(n){
    loadNumber++;
    $('feedback').textContent='';
    show(preview(+$('ctx').value,$('kv').value),n);
  }
  async function openReport(file){
    const token=++loadNumber;
    try{
      if(!file || file.size>DeviceReport.maxBytes)throw Error('Choose a single puli.json under 5 MiB.');
      const report=read(await file.text());
      if(token!==loadNumber)return;
      show(report);
      $('feedback').textContent='Report opened locally. No file was uploaded.';
      $('origin').scrollIntoView({block:'start'});
      $('back').focus({preventScroll:true});
    }catch{
      if(token!==loadNumber)return;
      $('feedback').textContent='Could not open that file. Choose an unmodified puli.json from puli-fit.pyz v1.0.0 under 5 MiB. The comparison above is unchanged.';
    }
  }
  function save(){
    const report=source.reports.find(x=>x.id===id);
    const lines=['file,backend,context_tokens,kv_type,gpu_layers,device_mib,host_mib,device_weights_mib,host_weights_mib'];
    for(const x of current.all)lines.push([report.id,source.device,source.context,source.cache,x.n,x.card,x.host,x.modelGPU,x.modelHost].join(','));
    const url=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv'}));
    const a=document.createElement('a');a.href=url;
    a.download='puli-'+id+'-'+(source.local?'local':'example')+'-'+source.context+'-'+source.cache+'.csv';
    a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  for(const c of contexts)$('ctx').add(new Option(c/1024+'K',String(c)));
  for(const key of files)$('models').add(new Option(label(key)+' · '+decimal(models[key].bytes),key));
  if(!['which-15','loyal-q4'].includes(id))$('models').value=id;
  $('ctx').value=String(possible(contexts,Number(state.get('ctx')),32768));
  $('kv').value=possible(caches,state.get('kv'),'f16');
  $('pool').value=possible(['split','shared'],state.get('pool'),'split');
  for(const key of ['vram','ram']){
    if(budget(state.get(key)))$(key).value=state.get(key);
    $(key).oninput=()=>calculate();
  }
  $('pool').onchange=()=>calculate();
  $('ctx').onchange=$('kv').onchange=()=>example();
  $('models').onchange=updateCheck;
  $('reset').onclick=()=>{
    $('vram').value='11';$('ram').value='13';$('pool').value='split';
    $('ctx').value='32768';$('kv').value='f16';id='loyal-q4';example();
  };
  $('layer').oninput=renderPlan;
  $('best').onclick=()=>select(id);
  $('share').onclick=()=>copy(link(),$('share'));
  $('save').onclick=save;
  $('test-link').onclick=()=>{$('models').value=id;updateCheck();};
  for(const button of document.querySelectorAll('[data-copy]'))button.onclick=()=>copy($(button.dataset.copy).textContent,button);
  $('back').onclick=()=>{example();$('ctx').focus();};
  $('open').onclick=()=>$('local-file').click();
  $('local-file').onchange=e=>{const [file]=e.target.files;e.target.value='';if(file)openReport(file);};
  $('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('hover');};
  $('drop').ondragleave=()=>$('drop').classList.remove('hover');
  $('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('hover');
    const f=e.dataTransfer.files;openReport(f.length===1?f[0]:null);};
  example(/^(?:[0-9]|[1-4][0-9]|5[0-3])$/.test(state.get('ngl')) ? Number(state.get('ngl')):undefined);
  $('calculator').hidden=false;
  const anchor=location.hash;
  const section=state.get('check')==='1'?'local':
    ['#local','#difference','#detail'].includes(anchor)?anchor.slice(1):null;
  if(section){
    const target=$(section);
    target.scrollIntoView();
    // Font metrics can move the requested section above the viewport on first load.
    window.addEventListener('load',async()=>{
      await document.fonts.ready;
      if(location.hash===anchor && Math.abs(target.getBoundingClientRect().top)<180)target.scrollIntoView();
    },{once:true});
  }
})();
