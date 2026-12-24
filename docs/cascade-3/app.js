'use strict';
(() => {
  const d=CascadeData, c=Cascade, $=id=>document.getElementById(id);
  const home='https://paul-cch.github.io/which-gguf/cascade-3/';
  const byID=new Map(d.files.map(f=>[f.id,f]));
  const cmp=(a,b)=>c.title(a).localeCompare(c.title(b),'en',{numeric:true});
  const sorted=d.files.slice().sort(cmp);
  const labels=n=>n===1048576?'1M':(n/1024)+'K';
  const num=n=>n.toLocaleString('en-US');
  const signed=n=>(n>0?'+':n<0?'−':'')+num(Math.abs(n));
  const size=n=>n>=2**30?c.binary(n):(n/2**20).toFixed(2)+' MiB';
  const plural=(n,unit)=>num(n)+' '+unit+(n===1?'':'s');
  const expertText=l=>Array.from(l.types,([format,n])=>n+' × '+format).join(', ');
  const el=(tag,text,cls)=>{
    const node=document.createElement(tag);
    if (text!==undefined) node.textContent=text;
    if (cls) node.className=cls;
    return node;
  };
  function link(f,text) {
    const a=el('a',text);
    a.href=c.url(f);
    a.target='_blank';
    a.rel='noopener noreferrer';
    a.title=f.path+' · '+f.revision;
    return a;
  }
  function button(text,action,description) {
    const b=el('button',text);
    b.type='button';
    if (description) b.setAttribute('aria-label',description);
    b.addEventListener('click',action);
    return b;
  }

  let state=c.settings(d,location.search);
  let rows=[], ticket=0, timer;
  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      $('copied').textContent='Copied to clipboard';
      clearTimeout(timer);
      timer=setTimeout(()=>$('copied').textContent='',1900);
    } catch {
      $('clip').value=text;
      $('manual').showModal();
      $('clip').focus();
      $('clip').select();
    }
  }
  $('close').onclick=()=>$('manual').close();
  for (const b of document.querySelectorAll('[data-copy]')) {
    b.onclick=()=>copy($(b.dataset.copy).textContent);
    b.disabled=false;
  }
  $('share').onclick=()=>copy(home+c.params(state)+'#compare');

  function notice(title,text,tone='') {
    $('verdict').textContent=title;
    $('reason').textContent=text;
    $('candidates').replaceChildren();
    $('result').dataset.tone=tone;
    $('result').hidden=false;
    if (title!=='Reading the header…') $('result').scrollIntoView({block:'nearest'});
  }
  async function inspect(file) {
    const id=++ticket;
    notice('Reading the header…','The file stays on this device.');
    try {
      const result=await c.match(d,file);
      if (id!==ticket) return;
      const {hits,bos,read}=result;
      if (bos===null) {
        notice('No matching Cascade 3 tokenizer',
          'Check that you chose the first part of the right model. Leave its settings alone until you have tested the server.','issue');
        return;
      }
      const found=hits.length===1?'One stored header and file size match.':
        hits.length>1?hits.length+' builds share this header and file size. The header alone cannot distinguish them.':
        'The tokenizer fields look like Cascade 3, but the file is unlisted. Verify the running server before changing any settings.';
      const advice=hits.length===0?'':bos?' Use the launch option above to skip the extra token.':
        ' The header already has the corrected setting. No additional override is needed.';
      notice(bos?'Automatic BOS is on':'Automatic BOS is off',
        found+advice+' Read '+num(read)+' bytes. The weights and any other parts are unchecked.',bos?'issue':'');
      for (const f of hits) {
        const li=el('li');
        li.append(link(f,c.title(f)+' ↗'),el('small',f.revision.slice(0,12)),
          button('Compare as A',()=>pick('a',f.id,true),'Compare '+c.title(f)+' as A'));
        $('candidates').append(li);
      }
    } catch (error) {
      if (id!==ticket) return;
      const msg=error.name==='Error'?error.message:'Select a readable GGUF v3 file with a complete local header.';
      notice('Could not check the file',msg+' No changes were made.','issue');
    }
  }
  $('choose').disabled=false;
  $('choose').onclick=()=>$('file').click();
  $('file').onchange=()=>{
    const file=$('file').files[0];
    $('file').value='';
    if (file) inspect(file);
  };
  $('clear').onclick=()=>{
    ticket++;
    $('result').hidden=true;
    $('candidates').replaceChildren();
    $('choose').focus();
  };
  // Do not let a missed drop navigate the tab to a many-gigabyte file.
  for (const type of ['dragover','drop']) {
    document.addEventListener(type,event=>{
      if (event.dataTransfer?.types.includes('Files')) event.preventDefault();
    });
  }
  const drop=$('drop');
  drop.ondragover=event=>{event.preventDefault();drop.classList.add('active');};
  drop.ondragleave=event=>{if (!drop.contains(event.relatedTarget)) drop.classList.remove('active');};
  drop.ondrop=event=>{
    event.preventDefault();
    drop.classList.remove('active');
    const files=event.dataTransfer.files;
    if (files.length===1) inspect(files[0]);
    else {
      ticket++;
      notice('Choose one GGUF','For a split build, choose the first part only.','issue');
    }
  };

  function card(key,file,layout) {
    const plan=c.plan(d,file,state);
    const box=el('article',undefined,'box card');
    const head=el('div',undefined,'cardHead');
    head.append(el('span',key.toUpperCase()),el('h3',c.title(file)),link(file,'File ↗'));
    const large=el('div',undefined,'metric');
    large.append(el('strong',c.binary(plan.total)),el('span',size(Math.abs(plan.free))+
      (plan.fits?' left':' over budget'),plan.fits?'pass':'fail'));
    const fits=d.contexts.filter(ctx=>c.plan(d,file,{...state,ctx}).fits);
    const list=el('dl');
    for (const [label,value] of [
      ['Download',c.gb(file.bytes)+(file.parts>1?' · '+file.parts+' parts':'')],
      ['Weights',c.binary(plan.weights)],['Cache & state',size(plan.context)],
      ['Compute',size(plan.compute)],['Largest context in budget',fits.length?labels(fits.at(-1)):'None fit']
    ]) {
      const item=el('div');
      item.append(el('dt',label),el('dd',value));
      if (label==='Download') item.title=num(file.bytes)+' bytes';
      list.append(item);
    }
    const note={standard:'Standard layout.',padded:'Padded projections, 2,048 wide, with extra tensors.',
      pruned:'Pruned to half the routed experts.'}[file.layout];
    box.append(head,large,list,el('p',note+' '+num(file.experts)+' routed experts across 23 blocks. '+
      c.gb(layout.expert)+' in '+expertText(layout)+'.'));
    return box;
  }
  function bars(pair) {
    const svg=$('bars'), max=Math.max(...pair.map(([f])=>f.bytes));
    svg.replaceChildren();
    for (const [i,[file,layout]] of pair.entries()) {
      // Render both rows on one scale. Text equivalents sit in the two cards.
      const row=document.createElementNS(svg.namespaceURI,'svg');
      row.setAttribute('y',String(i*26));
      const tag=document.createElementNS(svg.namespaceURI,'text');
      tag.setAttribute('y','15');
      tag.setAttribute('fill','#132f2a');
      tag.setAttribute('font-size','14');
      tag.textContent=i?'B':'A';
      row.append(tag);
      for (const [cls,n] of [['rest',file.bytes],['experts',layout.expert]]) {
        const rect=document.createElementNS(svg.namespaceURI,'rect');
        rect.setAttribute('width',(n/max*90)+'%');
        rect.setAttribute('x','22');
        rect.setAttribute('height','19');
        rect.setAttribute('rx','3');
        rect.setAttribute('class',cls);
        row.append(rect);
      }
      svg.append(row);
    }
  }
  function tensorTable() {
    const filter=$('find').value.trim().toLowerCase();
    const list=rows.filter(r=>[r.name,r.kind,r.x?.type,r.y?.type].join(' ').toLowerCase().includes(filter));
    const frag=document.createDocumentFragment();
    for (const row of list) {
      const tr=el('tr');
      tr.append(el('td',row.name),el('td',row.kind));
      for (const v of [row.x,row.y]) {
        const cell=el('td',v?v.type:'—');
        if (v) cell.append(el('small',v.shape),el('small',num(v.bytes)+' B'));
        tr.append(cell);
      }
      tr.append(el('td',signed(row.delta)));
      frag.append(tr);
    }
    $('tensors').replaceChildren(frag);
    $('tensorCount').textContent=list.length+' of '+rows.length+' changes. Shape changes can also include a change of format.';
  }
  function compare(a,b) {
    const diff=c.difference(d,a,b);
    rows=diff.rows;
    const delta=b.bytes-a.bytes;
    $('gap').textContent=delta?'B is '+num(Math.abs(delta))+' bytes '+(delta>0?'larger':'smaller')+' than A.':
      'Both downloads are '+num(a.bytes)+' bytes.';
    bars([[a,diff.left],[b,diff.right]]);
    const missing=diff.oneSide?' '+plural(diff.oneSide,'tensor')+' in only one file.':'';
    $('summary').textContent=plural(diff.same,'tensor')+' with the same shape and format. '+
      plural(diff.formats,'format change')+', '+plural(diff.shapes,'shape change')+'.'+missing;
    $('delta').textContent='Tensor bytes change by '+signed(delta-diff.overhead)+
      ' and headers and padding by '+signed(diff.overhead)+'. Identical layouts can store different values.';
    $('tensorTitle').textContent=rows.length?'Inspect '+plural(rows.length,'changed tensor'):'No tensor layout changes';
    $('changes').hidden=!rows.length;
    $('find').value='';
    $('tensors').replaceChildren();
    if ($('changes').open) tensorTable();
  }
  function list() {
    const needle=$('filter').value.trim().toLowerCase();
    const ready=!$('comparison').hidden;
    const items=sorted.filter(f=>[f.repo,f.path,f.layout,f.sha,f.label].join(' ').toLowerCase().includes(needle))
      .map(f=>({f,p:c.plan(d,f,state)})).filter(({p})=>!ready || !$('fits').checked || p.fits);
    const order=$('order').value;
    if (order!=='name') items.sort((a,b)=>order==='ram'?a.p.total-b.p.total:
      order==='bytes'?a.f.bytes-b.f.bytes:b.f.bytes-a.f.bytes);
    const frag=document.createDocumentFragment();
    for (const {f,p} of items) {
      const tr=el('tr'), name=el('td'), buttons=el('td'), options=el('div',undefined,'choices');
      name.append(link(f,c.title(f)+' ↗'));
      for (const k of ['a','b']) {
        const upper=k.toUpperCase();
        const b=button(upper,()=>pick(k,f.id,true),'Compare '+c.title(f)+' as '+upper);
        b.setAttribute('aria-pressed',String(f.id===state[k]));
        options.append(b);
      }
      buttons.append(options);
      const total=el('td',ready?c.binary(p.total):'—');
      if (ready) total.append(el('small',p.fits?'In budget':'Over budget'));
      tr.append(name,buttons,el('td',c.gb(f.bytes)),total,el('td',f.layout));
      frag.append(tr);
    }
    $('files').replaceChildren(frag);
    $('count').textContent=items.length+' of '+d.files.length+' builds. '+(ready?
      num(state.ctx)+' tokens · '+state.k.toUpperCase()+' keys · '+state.v.toUpperCase()+' values · '+
        num(state.ram-state.reserve)+' GiB available.':'Enter a valid RAM budget above to compare plans.');
  }

  function render(updateURL=true) {
    for (const key of ['a','b','ctx','k','v']) $(key).value=state[key];
    const valid=c.valid($('ram').value,$('reserve').value);
    $('invalid').hidden=valid;
    $('comparison').hidden=!valid;
    $('share').disabled=$('fits').disabled=!valid;
    for (const k of ['ram','reserve']) $(k).setAttribute('aria-invalid',String(!valid));
    if (valid) {
      state.ram=+$('ram').value;
      state.reserve=+$('reserve').value;
    }
    for (const b of document.querySelectorAll('[data-example]')) {
      const pair=c.examples[b.dataset.example];
      b.setAttribute('aria-pressed',String(pair[0]===state.a && pair[1]===state.b));
    }
    const a=byID.get(state.a), b=byID.get(state.b);
    if ($('cards').dataset.key!==a.id+b.id) {
      compare(a,b);
      $('cards').dataset.key=a.id+b.id;
    }
    if (valid) {
      $('cards').replaceChildren(card('a',a,c.layout(d,a)),card('b',b,c.layout(d,b)));
      const cmd=c.command(d,a,state)||c.command(d,b,state);
      $('launch').hidden=!cmd;
      $('cmd').textContent=cmd||'';
      if (updateURL && /^https?:$/.test(location.protocol)) {
        const hash=['#compare','#builds','#test','#check','#results','#changes'].includes(location.hash)?location.hash:'';
        try {history.replaceState(null,'',c.params(state)+hash);} catch { /* Embeds can restrict history. */ }
      }
    }
    list();
  }
  function pick(k,id,scroll) {
    c.choose(state,k,id);
    render();
    if (scroll) {
      $('compareTitle').focus({preventScroll:true});
      $('compare').scrollIntoView();
    }
  }
  function restore() {
    state=c.settings(d,location.search);
    for (const key of ['ram','reserve']) $(key).value=state[key];
    render(false);
  }
  for (const k of ['a','b']) {
    for (const file of sorted) $(k).add(new Option(c.title(file)+' · '+c.gb(file.bytes),file.id));
    $(k).onchange=()=>pick(k,$(k).value,false);
  }
  for (const k of ['k','v','ctx']) {
    for (const value of k==='ctx'?d.contexts:d.formats) {
      $(k).add(new Option(k==='ctx'?labels(value):value.toUpperCase(),value));
    }
    $(k).onchange=()=>{state[k]=k==='ctx'?+$(k).value:$(k).value;render();};
  }
  for (const k of ['ram','reserve']) $(k).oninput=()=>render();
  for (const b of document.querySelectorAll('[data-example]')) {
    b.onclick=()=>{[state.a,state.b]=c.examples[b.dataset.example];render();};
  }
  $('swap').onclick=()=>pick('a',state.b,false);
  $('changes').ontoggle=()=>{if ($('changes').open) tensorTable();};
  $('find').oninput=tensorTable;
  $('filter').oninput=list;
  $('order').onchange=$('fits').onchange=list;
  for (let i=0;i<d.cases.length;i+=3) {
    const tr=el('tr');
    tr.append(el('td',d.cases[i][0].split('/')[0]));
    for (const test of d.cases.slice(i,i+3)) tr.append(el('td',test[1]));
    $('cases').append(tr);
  }
  $('comparator').hidden=$('list').hidden=false;
  restore();
  if (location.hash==='#results'||location.hash==='#changes') $(location.hash.slice(1)).open=true;
  if (/^https?:$/.test(location.protocol)) window.addEventListener('popstate',restore);
  window.addEventListener('hashchange',()=>{
    if (location.hash==='#results'||location.hash==='#changes') $(location.hash.slice(1)).open=true;
  });
})();
