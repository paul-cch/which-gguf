/* The archive is public. Inputs and searches stay local. */
(() => {
  'use strict';
  const M = MoeFit, U = Upgrade;
  const $ = id => document.getElementById(id);
  const el = (name,text,cls) => {
    const node = document.createElement(name);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const pageSize = 8;
  const num = n => new Intl.NumberFormat('en-US',{maximumFractionDigits:4}).format(n);
  const size = b => (b/M.GiB).toFixed(2)+' GiB';
  const ctx = n => n/1024+'K';
  const fmt = k => k.toUpperCase();
  const noun = (n,one,many=one+'s') => n+' '+(n===1?one:many);
  const example = {
    ink:'unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS',
    oss:'unsloth/gpt-oss-20b-GGUF:Q8_0',
  };
  let catalog,s,view,pick,model,page=0,timer;
  const stateHash = () => U.encode(s,view,pick);
  const bad = () => !$('warning').hidden;
  function remember() {
    if (bad()) return;
    try { history.replaceState(null,'',stateHash()); } catch { /* A local file may block history. */ }
  }
  async function share() {
    const url = 'https://paul-cch.github.io/which-gguf/moe/ram-or-vram/'+stateHash();
    try {
      await navigator.clipboard.writeText(url);
      $('toast').textContent='Comparison link copied';
      $('toast').hidden=false;
      clearTimeout(timer);
      timer=setTimeout(()=>{ $('toast').hidden=true; },2200);
    } catch {
      $('clipboard').value=url;
      $('manual').showModal();
      $('clipboard').select();
    }
  }
  function exportRows() {
    const blob = new Blob([U.csv(model,s)],{type:'text/csv;charset=utf-8'});
    const link = el('a');
    link.download='ram-or-vram-'+s.ctx+'-'+s.kv+'.csv';
    link.href=URL.createObjectURL(blob);
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  }
  function choose(viewName,build='',jump=false) {
    $('warning').hidden=true;
    $('search').value='';
    pick=build;
    view=viewName;
    page=0;
    list();
    if (jump) {
      $('list-title').focus({preventScroll:true});
      $('builds').scrollIntoView();
    }
  }
  function paint() {
    const {now,ram,vram}=model.totals;
    $('conditions').textContent=ctx(s.ctx)+' · '+fmt(s.kv)+' · '+model.planned+' builds with plans';
    let headline;
    if (ram.added===vram.added) {
      headline = ram.added ? 'Each upgrade adds '+noun(ram.added,'build')+'.' :
        now.fit===model.planned ? 'Every build with a plan fits now.' : 'Neither upgrade adds a build.';
    } else {
      const key = ram.added>vram.added ? 'ram' : 'vram';
      headline = 'More '+fmt(key)+' adds '+noun(model.totals[key].added,'build')+'.';
    }
    $('headline').textContent=headline;
    const scale=Math.max(1,ram.fit,vram.fit);
    const label={now:'Now',ram:'+'+s.add+' GiB RAM',vram:'+'+s.add+' GiB VRAM'};
    const graph=$('bars');
    graph.replaceChildren();
    for (const k of U.scenarios) {
      const item=model.totals[k];
      const row=el('div',undefined,'plot');
      const track=el('span',undefined,'meter');
      track.setAttribute('aria-hidden','true');
      for (const [cls,n] of [['same',now.fit-item.larger],['larger',item.larger],['new',item.added]]) {
        const part=el('i',undefined,cls);
        part.style.width=n*100/scale+'%';
        track.append(part);
      }
      const left=el('button',label[k]);
      left.type='button';
      left.title='Show '+(k==='now'?'builds that fit now':'new fits with extra '+fmt(k));
      left.onclick=()=>choose(k==='now'?'fits':k,'',true);
      row.append(left,track,el('strong',item.fit),el('span',noun(item.names,'model name'),'names'));
      row.append(el('span',noun(item.added,'new fit')+', '+noun(item.larger,'larger request'),'sr'));
      graph.append(row);
    }
    const change=el('button',noun(vram.larger,'build'));
    change.type='button';
    change.onclick=()=>choose('cache','',true);
    $('cache-finding').replaceChildren('With extra VRAM, ',change,' that already fit have room for a larger expert cache.');
    if (ram.larger) $('cache-finding').append(' Extra RAM opens up a larger request for '+noun(ram.larger,'build')+'.');
    if (!vram.larger && !ram.larger) $('cache-finding').textContent='For every build that fits now, the largest tested cache request stays the same.';
    if (!now.fit) $('cache-finding').textContent='No build fits the current budgets. Select an upgrade above to see which files it brings within reach.';
  }
  function explain() {
    const {under,misleading,overRam,overVram,totals}=model;
    const sum = num(s.ram+s.vram);
    const message = !under ? 'None of the planned files is as small as the combined '+sum+' GiB budget. Check both memory pools anyway.' :
      !misleading ? 'All '+under+' files within the combined '+sum+' GiB limit also fit separately here. A different split can change that.' :
        'Of '+under+' downloads within '+sum+' GiB, '+misleading+' exceed at least one budget. With the expert cache off, '+
        (overVram && overRam ? overRam+' exceed available RAM and '+overVram+' exceed VRAM.' :
          overRam ? 'each of those files needs more system RAM.' : 'each of those files needs more VRAM.');
    $('trap').textContent=message;
    $('show-trap').hidden=!misleading;
    $('precision').textContent='At '+ctx(s.ctx)+', '+noun(totals.now.large,'build')+
      ' can fit a 4 GiB or larger expert cache request without an upgrade. KV precision can affect answers.';
    const box=$('switch');
    box.replaceChildren();
    for (const k of M.types) {
      const alt=k===s.kv ? totals : U.compare(catalog,{...s,kv:k}).totals;
      const btn=el('button',fmt(k));
      btn.type='button';
      btn.append(el('small',noun(alt.now.fit,'fit')));
      btn.setAttribute('aria-pressed',String(k===s.kv));
      btn.onclick=()=>{
        $('kv').value=k;
        update();
        box.children[M.types.indexOf(k)].focus({preventScroll:true});
      };
      box.append(btn);
    }
  }
  function poolName(row) {
    const gpu=row.ref.spare<0, ram=row.ref.free<0;
    return ram && gpu ? 'Over both' : ram ? 'Over RAM' : gpu ? 'Over VRAM' : 'No fit';
  }
  function entry(row) {
    const {file}=row;
    const item=el('div',undefined,'file');
    const label=el('button',file.source.name);
    label.type='button';
    label.title='Show this build only';
    label.append(el('small',file.source.repo.split('/')[0]+' · '+file.build.quant+' · '+
      (file.build.bytes/1e9).toFixed(2)+' GB'));
    label.onclick=()=>{ choose('all',file.id); $('clear').focus({preventScroll:true}); };
    item.append(label);
    for (const k of U.scenarios) {
      if (!row.ref) { item.append(el('span','No plan','miss')); continue; }
      const p=row[k], gain=p&&(!row.now || p.mib>row.now.mib);
      const a=el('a',p ? p.mib/1024+' GiB' : poolName(row),p ? gain?'plus':'ok' : 'miss');
      a.href=U.planner(row,model.budgets[k]);
      a.target='_blank';
      a.rel='noopener';
      const prefix=k==='now'?'Current budget':'Extra '+fmt(k);
      const detail=p ? size(p.gpu)+' VRAM · '+size(p.ram)+' RAM' : 'See the shortfall with no expert cache';
      a.title=detail;
      a.setAttribute('aria-label',[file.id,prefix,a.textContent,detail,'Open calculator'].join(', '));
      item.append(a);
    }
    return item;
  }
  function list() {
    $('view').value=view;
    $('list-title').textContent=pick ? 'One build, three budgets' : view==='changed' ? 'Which builds change?' : 'Compare builds';
    const pool=pick ? model.rows.filter(r=>r.file.id===pick) : U.filter(model.rows,view,$('search').value);
    const n=pool.length, start=page*pageSize;
    $('count').textContent=noun(n,'build')+(n ? ' · '+(start+1)+'–'+Math.min(n,start+pageSize) : '');
    $('pages').hidden=n<=pageSize;
    $('page').textContent=(page+1)+' / '+Math.max(1,Math.ceil(n/pageSize));
    $('previous').disabled=page===0;
    $('next').disabled=start+pageSize>=n;
    $('list').replaceChildren();
    $('summary').replaceChildren();
    $('summary').hidden=!pick;
    for (const k of Object.keys(example)) $(k).setAttribute('aria-pressed',String(example[k]===pick));
    if (pick) {
      const row=pool[0];
      const hint=row.ref ? 'With the expert cache off, '+row.file.build.quant+' needs '+size(row.ref.ram)+
        ' of system RAM and '+size(row.ref.gpu)+' of VRAM.' : 'No plan for this build at '+ctx(s.ctx)+'. Try a shorter context.';
      $('summary').textContent=hint;
    }
    if (!n) {
      $('list').append(el('p','No builds match these filters. Choose “Show all” or change the memory settings.','empty'));
    } else {
      const labels=el('div',undefined,'file cols');
      for (const title of ['Build','Now','+'+s.add+' GiB RAM','+'+s.add+' GiB VRAM']) labels.append(el('span',title));
      $('list').append(labels,...pool.slice(start,start+pageSize).map(entry));
    }
    remember();
  }
  function update(init=false) {
    const next={};
    for (const k of Object.keys(U.base)) next[k]=k==='kv'?$(k).value:
      (k==='vram'||k==='ram')?$(k).valueAsNumber:Number($(k).value);
    if (!init) $('warning').hidden=true;
    const ok=U.valid(next);
    for (const k of ['ram','vram']) {
      $(k).setAttribute('aria-invalid',String(!M.budgetOK(next[k]) || next[k]+next.add>4096));
    }
    $('error').hidden=ok;
    $('results').hidden=$('report').hidden=!ok;
    for (const button of document.querySelectorAll('[data-preset]')) {
      button.setAttribute('aria-pressed',String(ok&&U.encode(next)===U.encode(U.presets[button.dataset.preset])));
    }
    if (!ok) return;
    s=next;
    model=U.compare(catalog,s);
    page=0;
    paint();
    explain();
    list();
  }
  function load(settings,selectedView,build,invalid) {
    for (const k of Object.keys(U.base)) $(k).value=settings[k];
    $('search').value='';
    $('warning').hidden=!invalid;
    view=selectedView;
    pick=build;
    update(true);
  }
  function fromHash() {
    const {settings,view:v,pick:file,invalid}=U.parse(catalog,location.hash);
    load(settings,v,file,invalid);
  }
  function bind() {
    for (const [id,values,format] of [['ctx',M.contexts,ctx],['kv',M.types,fmt],['add',U.steps,n=>n+' GiB']]) {
      $(id).replaceChildren(...values.map(n=>new Option(format(n),n)));
      $(id).onchange=()=>update();
    }
    for (const k of ['ram','vram']) $(k).oninput=()=>update();
    for (const button of document.querySelectorAll('[data-preset]')) {
      button.onclick=()=>load(U.presets[button.dataset.preset],'changed','',false);
    }
    for (const [id,build] of Object.entries(example)) $(id).onclick=()=>choose('all',build);
    $('show-trap').onclick=()=>choose('sum','',true);
    $('copy').onclick=$('share-list').onclick=share;
    $('export').onclick=exportRows;
    $('clear').onclick=()=>choose('all');
    $('search').oninput=()=>{
      if (pick || view==='changed') { pick=''; view='all'; }
      page=0;
      list();
    };
    $('view').onchange=()=>{ view=$('view').value; pick=''; page=0; list(); };
    for (const [id,delta] of [['previous',-1],['next',1]]) {
      $(id).onclick=()=>{ page+=delta; list(); $('builds').scrollIntoView(); };
    }
    window.addEventListener('hashchange',fromHash);
  }
  async function start() {
    const response=await fetch('../plans.json.gz',{credentials:'omit'});
    if (!response.ok) throw Error('Plans missing');
    const bytes=new Uint8Array(await response.arrayBuffer());
    const raw=bytes[0]===31 && bytes[1]===139 ?
      new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))) : new Response(bytes);
    catalog=M.index(await raw.json());
    if (catalog.files.size!==614 || Object.values(example).some(id=>!catalog.files.has(id))) throw Error('Snapshot changed');
    bind();
    fromHash();
    $('loading').hidden=true;
    $('interactive').hidden=false;
  }
  start().catch(()=>{
    $('interactive').hidden=true;
    $('loading').textContent='Couldn’t open the comparison. Try a current browser with gzip support, or use the example and CSV below.';
  });
})();
