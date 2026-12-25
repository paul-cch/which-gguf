/* Data and calculations stay on this page. Only the initial archive is fetched. */
(() => {
  'use strict';
  const M = MoeFit;
  const $ = id => document.getElementById(id);
  const el = (tag,text,cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const pageSize = 10;
  const amount = new Intl.NumberFormat('en-US',{maximumFractionDigits:2});
  const number = n => amount.format(n);
  const mib = bytes => number(Math.floor(bytes/M.MiB)) + ' MiB';
  const gib = bytes => (bytes/M.GiB).toFixed(2);
  const cap = n => n/1024 + ' GiB';
  const ctx = n => n/1024 + 'K';
  const kv = k => ({f16:'F16',q8_0:'Q8_0',q4_0:'Q4_0'})[k];
  const home = 'https://paul-cch.github.io/which-gguf/';
  const presets = {
    ink:M.initial,
    qwen:{...M.initial,repo:'unsloth/Qwen4-35B-A3B-GGUF',quant:'UD-Q4_K_M',vram:11,ram:40},
    oss:{...M.initial,repo:'unsloth/gpt-oss-20b-GGUF',quant:'Q8_0',vram:5,ram:13},
  };
  const cautions = {
    partial:'llama.cpp warned that the cache is too small for some layers. Those layers go uncached.',
    disabled:'The backend disabled expert caching for this plan.',
    unknown:'No zero-cache reference is available to confirm a device increase.',
    unchanged:'This request did not increase device use. Check caching support on your backend.',
  };
  let catalog,s,current,page = 0, alternatives = [], timer, invalid = [];
  const selectedFile = () => catalog.files.get(M.key(s));
  function link(label,url) {
    const a=el('a',label);
    a.href=url;
    a.target='_blank';
    a.rel='noopener';
    return a;
  }
  function menu(id,names,choice,format=x=>x) {
    $(id).replaceChildren(...names.map(name=>new Option(format(name),name)));
    $(id).value=String(choice);
  }
  function presetsState() {
    for (const b of document.querySelectorAll('[data-preset]')) {
      const match = M.encode(s) === M.encode(presets[b.dataset.preset]);
      b.setAttribute('aria-pressed',String(match));
    }
  }
  function synchronize() {
    const {source} = selectedFile();
    $('model').value=source.name;
    $('model').title=source.name;
    const siblings=catalog.models.get(source.name);
    const owners = siblings.map(x=>x.repo.split('/')[0]);
    menu('repo',siblings.map(x=>x.repo),source.repo,repo=>{
      const owner=repo.split('/')[0];
      return owners.filter(n=>n===owner).length===1 ? owner : repo;
    });
    $('repo').title = source.repo;
    menu('quant',source.builds.map(v=>v.quant),s.quant);
    $('quant').title = s.quant;
    for (const id of ['vram','ram','kv','ctx','cache']) $(id).value=String(s[id]);
    $('budget-error').hidden=true;
    for (const id of ['vram','ram']) $(id).removeAttribute('aria-invalid');
    $('problem').hidden=!invalid.length;
    $('problem').textContent=invalid.length ?
      'Unrecognized link settings (' + invalid.join(', ') + '). Defaults are shown for those fields. Choose a setup to confirm the settings.' : '';
  }
  function choose(file) {
    Object.assign(s,{repo:file.source.repo,quant:file.build.quant});
    change();
  }
  function selectRepo(repo) {
    const builds=catalog.repos.get(repo).builds;
    const q=[s.quant,'Q4_K_M','UD-Q4_K_M','UD-IQ4_XS','Q8_0'].find(q=>builds.some(v=>v.quant===q));
    choose(catalog.files.get(repo+':'+(q || builds[0].quant)));
  }
  function change() {
    invalid=[];
    synchronize();
    render();
  }
  function updateBudget() {
    let bad=false;
    for (const id of ['vram','ram']) {
      const ok=$(id).validity.valid && M.budgetOK($(id).valueAsNumber);
      $(id).setAttribute('aria-invalid',String(!ok));
      bad ||= !ok;
    }
    $('budget-error').hidden=!bad;
    if (bad) {
      for (const id of ['result','options','alternatives','csv','jump']) $(id).hidden=true;
      $('upgrade').hidden=true;
      $('sweep-note').textContent='Enter both available memory amounts to compare requests.';
      $('warnings').hidden=$('auto').hidden=$('back-result').hidden=true;
      return;
    }
    s.ram=$('ram').valueAsNumber;
    s.vram=$('vram').valueAsNumber;
    render();
  }
  function margin(bytes) {
    const size = Math.abs(bytes);
    if (!size) return 'At budget';
    const value = size >= M.GiB ? gib(size) + ' GiB' :
      size < M.MiB/100 ? '<0.01 MiB' : number(size/M.MiB) + ' MiB';
    return value + (bytes < 0 ? ' over' : ' left');
  }
  function bar(label,bytes,delta,parts) {
    const box=el('div'), head=el('div',undefined,'bar-top'), track=el('div',undefined,'track');
    const total=el('strong',gib(bytes)+' GiB ');
    total.append(el('small','/ '+number((bytes+delta)/M.GiB)+' GiB'));
    head.append(el('b',label),total,el('em',margin(delta),delta<0?'over':''));
    const scale=Math.max(bytes,bytes+delta,1);
    parts.forEach((value,i)=>{
      const part=el('i',undefined,['weights','context','compute'][i]);
      part.style.width=100*value/scale+'%';
      part.title=['Weights','Context and caches','Compute'][i]+' · '+mib(value);
      track.append(part);
    });
    if (delta<0) {
      const excess=el('i',undefined,'beyond');
      excess.style.width=100*(-delta)/scale+'%';
      track.append(excess);
    }
    track.setAttribute('aria-hidden','true');
    box.append(head,track);
    return box;
  }
  function detailRows(plan) {
    const table=el('table'),thead=el('thead'),titles=el('tr');
    for (const label of ['MiB','Weights','Context','Compute','Total']) {
      const th=el('th',label);
      th.scope='col';
      titles.append(th);
    }
    thead.append(titles);
    const tbody=el('tbody');
    for (const [label,i,total] of [['GPU',2,plan.gpu],['Host',5,plan.ram]]) {
      const row=el('tr'), th=el('th',label);
      th.scope='row';
      row.append(th);
      for (const value of [...plan.row.slice(i,i+3),total]) row.append(el('td',number(Math.floor(value/M.MiB))));
      tbody.append(row);
    }
    table.append(thead,tbody);
    return table;
  }
  function evidence(file,plan) {
    const {source,build,group}=file;
    const root='https://huggingface.co/'+source.repo;
    $('numbers').replaceChildren();
    if (plan) $('numbers').append(detailRows(plan),
      el('p','Whole MiB match the CLI display. Components and totals round down separately. Budget checks use exact bytes.'));
    const disk=build.files.length===1 ? 'One GGUF.' : build.files.length+' shards. Keep all parts together.';
    $('geometry').textContent=disk+' The file has '+number(build.tensors)+' routed tensors in '+
      number(build.blocks)+' physical blocks ('+gib(build.routed)+' GiB on disk). The model has '+
      group.layers+' logical layers. A shared block can serve more than one layer. Extra prediction blocks may stay unloaded.'+
      (group.lazy?' The model also declares '+gib(group.lazy)+' GiB of weights eligible for on-demand reads.':'');
    $('revision').replaceChildren(link(source.repo,root),' · ',link('Revision '+source.revision.slice(0,10),root+'/tree/'+source.revision),
      ' · License tag '+(source.license||'unlisted')+'. Check the model card for terms.');
    $('files').replaceChildren(...build.files.map(f=>{
      const li=el('li');
      li.append(link(f.path,root+'/blob/'+source.revision+'/'+f.path),' · '+gib(f.bytes)+' GiB',el('code','SHA-256 '+f.sha256));
      return li;
    }));
  }
  function renderPlan() {
    const {file,selected:p,best,rows}=current;
    const {build,source,group}=file;
    $('identity').textContent=source.repo.split('/')[0]+' · '+build.quant;
    $('chosen').textContent=source.name;
    $('file-summary').textContent=number(build.bytes/1e9)+' GB on disk · '+ctx(s.ctx)+' tokens · '+kv(s.kv)+' KV cache';
    $('chart').hidden=!p;
    const error=!p || !p.fits;
    const text=[];
    $('verdict').className='verdict'+(error?' over':p.warning?' caution':'');
    if (!p) {
      $('state').textContent='No plan for this setting';
      $('allocation').textContent=rows.length?'Try another cache size':'Try a shorter context';
      text.push(s.ctx>group.limit?'This model declares a limit of '+number(group.limit)+' tokens.' :
        rows.length?'We didn’t test that request for this file. Select a row below or switch to Auto.' :
          'No complete plan is available. You can still check this model with llama.cpp on your machine.');
      $('bars').replaceChildren();
    } else {
      $('state').textContent=p.fits?(p.warning?'Within budget · check warning':'Within both budgets') :
        p.spare<0 && p.free<0 ? 'Over both budgets' : p.spare<0 ? 'Over VRAM budget':'Over RAM budget';
      $('allocation').textContent=p.mib?cap(p.mib)+' expert cache requested':'No GPU expert cache';
      $('bars').replaceChildren(bar('GPU VRAM',p.gpu,p.spare,p.row.slice(2,5)),
        bar('System RAM',p.ram,p.free,p.row.slice(5,8)));
      if (p.warning) text.push(cautions[p.warning]);
      if (p.mib && p.gain>0) text.push('The cache request adds '+mib(p.gain)+' on the GPU compared with 0 GiB. The experts stay in RAM.');
      if (!p.mib) text.push('The expert weights stay in system RAM. Other layers and the KV cache can still use VRAM.');
      if (best && p!==best && (!p.fits || p.warning)) text.push('Try '+cap(best.mib)+' to stay within both budgets without a cache warning.');
      if (!best) text.push('No tested request fits both budgets without a warning. Try reducing the context, KV precision or weight size.');
    }
    $('meaning').textContent=text.join(' ');
    $('announce').textContent=[source.name,build.quant,$('state').textContent,$('allocation').textContent].join(' · ');
    const flags=M.flags(s,p);
    $('copy-flags').disabled=!flags || !!invalid.length;
    const beyond=s.ctx>group.limit;
    $('copy-check').disabled=$('commands').hidden=beyond || !!invalid.length;
    $('share').disabled=!!invalid.length;
    $('shorter').hidden=!beyond;
    $('check-text').textContent=M.check(file,s,p);
    $('flags-text').textContent=flags;
    $('flags-guide').hidden=!flags;
    $('why-no-flags').hidden=!!flags;
    const params=new URLSearchParams({repo:s.repo,quant:s.quant,ctx:s.ctx,kv:s.kv,moe:1,vram:s.vram,ram:s.ram,cache:p?.mib ?? s.cache});
    $('device').href=(window.OFFLINE_KIT ? 'llama-memory.html' : window.OFFLINE_MOE ? home+'device/' : '../device/index.html')+'#'+params;
    evidence(file,p);
  }
  function status(p) {
    if (!p.fits) return p.free<0 ? (p.spare<0?'Both over':'RAM over') : 'VRAM over';
    if (p.warning) return p.warning==='partial' ? 'Partial' : 'Warning';
    return 'Fits';
  }
  function line(className,labels) {
    const header=el('div',undefined,className);
    for (const label of labels) header.append(el('span',label));
    return header;
  }
  function sweep() {
    const {rows,selected}=current;
    $('csv').disabled=!rows.length;
    $('auto').hidden=s.cache==='auto';
    $('back-result').hidden=s.cache==='auto' || !selected;
    $('options').replaceChildren();
    $('warnings').hidden=true;
    $('sweep-note').textContent=rows.length ?
      'Select a request to compare both budgets. The 0 GiB row keeps the experts in RAM without a GPU cache.' :
      'No tested sizes at this context and precision.';
    if (!rows.length) return;
    $('options').append(line('sweep-head',['Request','VRAM','RAM','Budgets']));
    const warnings=new Set();
    for (const p of rows) {
      const button=el('button',undefined,'cache');
      button.type='button';
      button.setAttribute('aria-pressed',String(selected===p));
      const info=status(p);
      const label=cap(p.mib)+(p.warning?' *':'');
      button.append(el('span',label),el('span',gib(p.gpu)),el('span',gib(p.ram)),
        el('span',info,p.fits&&!p.warning?'fit':'over'));
      button.setAttribute('aria-description',['Requested expert cache, VRAM and RAM in GiB.',cautions[p.warning]].filter(Boolean).join(' '));
      button.dataset.request=String(p.mib);
      if (p.warning) warnings.add(cautions[p.warning]);
      button.onclick=()=>{
        s.cache=p.mib;
        change();
        $('options').querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
      };
      $('options').append(button);
    }
    $('warnings').hidden=false;
    $('warnings').textContent='RAM and VRAM in GiB. '+[...warnings].map(t=>'* '+t).join(' ');
  }

  function browse() {
    const term=$('query').value.trim();
    const url=/^(?:[a-z][a-z0-9+.-]*:|(?:www\.)?(?:huggingface\.co|hf\.co)\/)/i.test(term);
    let sorted;
    if (url) {
      // A file link selects exactly its build, even if the second shard was pasted.
      // Keep pasted paths, query strings and model searches out of shared URLs.
      try {
        const q=GGUFInput.parseLink(term);
        const files=[...catalog.files.values()].filter(f=>
          f.source.repo.toLowerCase()===q.repo.toLowerCase() &&
          (q.revision==='main' || q.revision===f.source.revision) &&
          (!q.folder || f.build.files.every(part=>part.path.startsWith(q.folder+'/'))) &&
          (!q.path || f.build.files.some(part=>part.path===q.path)));
        const found=new Set(files);
        sorted=alternatives.filter(r=>found.has(r.file) &&
          (q.path || q.folder || !$('fits').checked || r.plan.fits));
        if (!found.size || (q.path && found.size!==1)) sorted=[];
      } catch {
        sorted=[];
      }
    } else {
      sorted=M.filter(alternatives,term,$('fits').checked);
    }
    const order=$('sort').value;
    if (order!=='name') sorted.sort((a,b)=>{
      if (order==='bytes') return a.file.build.bytes-b.file.build.bytes;
      if (order==='cache') return b.plan.mib-a.plan.mib;
      return a.plan[order]-b.plan[order];
    });
    const pages=Math.ceil(sorted.length/pageSize);
    page=Math.max(0,Math.min(page,pages-1));
    $('pages').hidden=pages<=1;
    $('page').textContent=pages ? (page+1)+' of '+pages : '';
    $('prev').disabled=!page;
    $('next').disabled=page+1>=pages;
    const matches=$('matches');
    matches.replaceChildren();
    if (sorted.length) {
      const families=new Set(sorted.map(x=>x.file.source.name)).size;
      $('count').textContent=number(sorted.length)+(sorted.length===1?' build':' builds')+' across '+
        families+(families===1?' model':' models')+' · Select a build to see its plan';
      matches.append(line('match-head',['File','VRAM (GiB)','RAM (GiB)','Request','Budgets']));
    } else {
      $('count').textContent=url ? 'No plan for this link and selection. Check the revision, context and cache request.' :
        'No matching plans. Try clearing the filters, choosing Auto or using a shorter context.';
    }
    if (url && sorted.length===1 && !sorted[0].plan.fits && $('fits').checked) {
      $('count').textContent='Exact file match · Shown despite the budget filter because you entered its URL.';
    }
    for (const {file,plan} of sorted.slice(page*pageSize,page*pageSize+pageSize)) {
      const b=el('button',undefined,'match');
      b.type='button';
      const name=el('span',file.source.name);
      name.append(el('small',file.source.repo.split('/')[0]+' · '+file.build.quant+
        (file.build.files.length>1?' · '+file.build.files.length+' parts':'')));
      const note=status(plan);
      b.append(name,el('span',gib(plan.gpu)),el('span',gib(plan.ram)),el('span',cap(plan.mib)),
        el('span',note,plan.fits&&!plan.warning?'fit':'over'));
      b.setAttribute('aria-description',file.source.repo+', '+gib(plan.gpu)+' GiB VRAM, '+
        gib(plan.ram)+' GiB RAM, '+cap(plan.mib)+' cache requested.');
      b.onclick=()=>{
        const oldPage=page;
        choose(file);
        page=oldPage;
        browse();
        $('result').focus({preventScroll:true});
        $('result').scrollIntoView({block:'start'});
      };
      matches.append(b);
    }
  }

  function render() {
    for (const id of ['result','options','alternatives','csv','jump']) $(id).hidden=false;
    const upgrade=new URLSearchParams({vram:s.vram,ram:s.ram,ctx:s.ctx,kv:s.kv,pick:M.key(s)});
    $('upgrade').hidden=!!invalid.length || Math.max(s.vram,s.ram)>4092;
    $('upgrade').href=(window.OFFLINE_MOE ? home+'moe/ram-or-vram/' : 'ram-or-vram/index.html')+
      '#'+upgrade.toString().replaceAll('%2F','/');
    current=M.lookup(selectedFile(),s);
    renderPlan();
    sweep();
    presetsState();
    alternatives=M.alternatives(catalog,s);
    const ok=alternatives.filter(x=>x.plan.fits).length;
    $('jump').textContent='Browse '+number(ok)+' matching '+(ok===1?'build':'builds')+' ↓';
    const missing=catalog.files.size-alternatives.length;
    $('scope').textContent=ctx(s.ctx)+' context · '+kv(s.kv)+' · '+
      (s.cache==='auto'?'Auto per file':cap(s.cache)+' requested')+
      (missing?' · '+number(missing)+' without a plan at these settings':'');
    page=0;
    browse();
    if (!invalid.length) {
      try {history.replaceState(null,'',M.encode(s));} catch { /* Local files may block history. */ }
    }
  }

  async function copy(value,message) {
    try {
      await navigator.clipboard.writeText(value);
      $('toast').textContent=message;
      $('toast').hidden=false;
      clearTimeout(timer);
      timer=setTimeout(()=>{ $('toast').hidden=true; },2300);
    } catch {
      $('clipboard').value=value;
      $('manual').showModal();
      $('clipboard').select();
    }
  }
  function init() {
    const incoming = new URLSearchParams(location.hash.slice(1));
    $('ram-note').hidden = !incoming.has('vram') || incoming.has('ram');
    ({state:s,invalid}=M.parse(catalog,location.hash));
    synchronize();
    render();
  }
  function events() {
    menu('ctx',M.contexts,s.ctx,ctx);
    menu('kv',M.types,s.kv,kv);
    menu('cache',['auto',...M.sizes],s.cache,n=>n==='auto'?'Auto · largest that fits':n?cap(n):'0 GiB · cache off');
    menu('model',[...catalog.models.keys()].sort((a,b)=>a.localeCompare(b,'en',{numeric:true})),selectedFile().source.name);
    $('model').onchange=()=>{
      const choices=catalog.models.get($('model').value);
      const publisher=s.repo.split('/')[0];
      const next=choices.find(v=>v.repo.split('/')[0]===publisher) || choices[0];
      selectRepo(next.repo);
    };
    $('repo').onchange=()=>selectRepo($('repo').value);
    $('quant').onchange=()=>{s.quant=$('quant').value;change();};
    $('ctx').onchange=()=>{s.ctx=Number($('ctx').value);change();};
    $('kv').onchange=()=>{s.kv=$('kv').value;change();};
    $('cache').onchange=()=>{
      const value=$('cache').value;
      s.cache=value==='auto'?value:Number(value);
      change();
    };
    $('ram').oninput=()=>{ $('ram-note').hidden=true;updateBudget(); };
    $('vram').oninput=updateBudget;
    for (const b of document.querySelectorAll('[data-preset]')) {
      b.onclick=()=>{ $('ram-note').hidden=true;s={...presets[b.dataset.preset]};change(); };
    }
    const compact=window.matchMedia('(max-width: 850px)');
    $('settings').open=!compact.matches;
    compact.addEventListener('change',()=>{
      $('settings').open=!compact.matches || $('settings').contains(document.activeElement);
    });
    $('auto').onclick=()=>{
      s.cache='auto';
      change();
      $('result').focus();
    };
    $('back-result').onclick=e=>{
      e.preventDefault();
      $('result').focus({preventScroll:true});
      $('result').scrollIntoView({block:'start'});
    };
    $('jump').onclick=e=>{
      e.preventDefault();
      $('query').focus({preventScroll:true});
      $('alternatives').scrollIntoView({block:'start'});
    };
    $('share').onclick=()=>copy(home+'moe/'+M.encode(s),'Plan link copied');
    $('copy-check').onclick=()=>copy($('check-text').textContent,'GPU check copied');
    $('copy-flags').onclick=()=>copy($('flags-text').textContent,'Run flags copied');
    $('csv').onclick=()=>{
      const a=el('a');
      a.href=URL.createObjectURL(new Blob([M.csv(current,s)],{type:'text/csv;charset=utf-8'}));
      a.download='which-gguf-moe.csv';
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(()=>URL.revokeObjectURL(a.href),3000);
    };
    for (const id of ['query','sort','fits']) $(id).oninput=()=>{page=0;browse();};
    $('reset').onclick=()=>{
      $('fits').checked=false;
      $('query').value='';
      $('sort').value='name';
      page=0;
      browse();
    };
    $('prev').onclick=()=>{page--;browse();$('alternatives').scrollIntoView({block:'start'});};
    $('next').onclick=()=>{page++;browse();$('alternatives').scrollIntoView({block:'start'});};
    window.addEventListener('hashchange',init);
  }

  async function read() {
    let bytes;
    if (window.OFFLINE_MOE) {
      bytes=Uint8Array.from(atob(window.OFFLINE_MOE),c=>c.charCodeAt(0));
      $('offline').hidden=true;
    } else {
      const r=await fetch('plans.json.gz',{credentials:'omit'});
      if (!r.ok) throw Error('Plans missing');
      bytes=new Uint8Array(await r.arrayBuffer());
    }
    if (bytes[0]===31 && bytes[1]===139) {
      const decompressed=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Response(decompressed).json();
    }
    // Some hosts signal Content-Encoding: gzip and the browser has already decoded it.
    return JSON.parse(new TextDecoder().decode(bytes));
  }
  async function start() {
    catalog=M.index(await read());
    s={...M.initial};
    events();
    init();
    const counts=catalog.counts;
    $('study').textContent=number(counts.plans)+' plans cover '+number(counts.builds)+' builds from '+counts.repos+
      ' repositories. We checked '+counts.cli+' cases against llama-fit-params. These figures assume one software Vulkan device with its own memory budget. A Mac or integrated GPU may share one pool.';
    $('loading').hidden=true;
    $('tool').hidden=false;
  }
  start().catch(()=>{
    $('tool').hidden=true;
    $('loading').replaceChildren('Could not open the plans. Try a current browser with gzip support, or ',
      link('see the Inkling example',home+'device/#inkling'),'.');
  });
})();
