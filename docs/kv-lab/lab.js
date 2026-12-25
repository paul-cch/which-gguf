/* Saved examples are independent of the optional local model worker. */
(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const el=(name,cls='',text='')=>{
    const v=document.createElement(name);
    if(cls) v.className=cls;
    v.textContent=text;
    return v;
  };
  const button=(label,fn,cls='')=>{
    const b=el('button',cls,label);
    b.type='button';
    b.addEventListener('click',fn);
    return b;
  };
  const say=(id,text)=>{ $(id).textContent=text; };
  const pressed=(b,value)=>b.setAttribute('aria-pressed',String(value));
  const fieldIds=['opening','first','second','ending'];
  const shortcuts=[[29,'Goalkeeper'],[39,'Ribbon'],[20,'Morning'],[0,'Bakery']];
  const mebibytes=n=>(n/1048576).toFixed(2)+' MiB';
  const size=i=>(CachePair.models[i].bytes/1e6).toFixed(1)+' MB';
  const percent=p=>p>.9995?'>99.9%':p<.0005?'<0.1%':(100*p).toFixed(1)+'%';
  const name=n=>['Tie','A','B'][n];
  const short=s=>Array.from(s).length<=24?s:Array.from(s).slice(0,22).join('')+'…';
  let examples=[], selected=29, weight=0, local=null;
  const presets=new Map();

  function select(index, w, update=true) {
    if(!examples[index] || ![0,1].includes(w)) return;
    selected=index;
    weight=w;
    local=null;
    if(update) {
      try {history.replaceState(null,'','#n='+(index+1)+'&w='+(w?'q3':'q4'));} catch {}
    }
    $('filetype').value=String(w);
    updateButton();
    render();
  }
  function fromHash() {
    const q=new URLSearchParams(location.hash.slice(1));
    if(/^(?:[1-9]|[1-5][0-9]|6[0-4])$/.test(q.get('n')||'')) select(Number(q.get('n'))-1,q.get('w')==='q3'?1:0,false);
    else if(!location.hash) select(29,0,false);
  }
  function present() {
    if(local) return local;
    const ex=examples[selected];
    return {parts:ex.parts,...ex.byWeight[weight]};
  }
  function focusPaper() {
    $('start').scrollIntoView({block:'start'});
    $('sentence').tabIndex=-1;
    $('sentence').focus({preventScroll:true});
  }
  function summary(metrics,parts) {
    const [f,q8,q4]=metrics.map(v=>v.winner);
    const word=w=>w?'“'+short(parts[w])+'”':'a tie';
    const verb=w=>w?'favors '+word(w):'is tied';
    if(f===q8 && f===q4) return f?'All three caches favor '+word(f)+'.':'All three caches give a tie.';
    if(f===q8 && f && q4) return 'Q4 switches the pick from '+word(f)+' to '+word(q4)+'.';
    if(f===q4 && f && q8) return 'Only Q8 changes the pick. It favors '+word(q8)+'.';
    if(q8===q4 && q4 && f) return 'Q8 and Q4 favor '+word(q4)+'. F16 favors '+word(f)+'.';
    return 'F16 '+verb(f)+'. Q8 '+verb(q8)+'. Q4 '+verb(q4)+'.';
  }
  function showScores(results,metrics,parts) {
    $('rows').replaceChildren();
    results.forEach((v,i)=>{
      const m=metrics[i], ctr=el('div','columns result');
      const code=el('span','code',CachePair.formats[i]);
      const scores=el('div','scores');
      const bar=el('div','bar');
      bar.setAttribute('aria-hidden','true');
      const side=el('span');
      side.style.width=(m.share*100)+'%';
      bar.append(side);
      const num=el('div','axis');
      for(const j of [1,2]) {
        const n=el('span',j===1?'ink-a':'ink-b');
        n.append(el('span','sr-only',name(j)+' '));
        n.append(percent(j===1?m.share:1-m.share));
        if(m.winner===j) n.append(el('span','favored',' Pick'));
        num.append(n);
      }
      scores.append(bar,num);
      const memory=el('span','memory',mebibytes(v.bytes));
      ctr.append(code,scores,memory);
      $('rows').append(ctr);
    });
    const diff=results[0].bytes-results[2].bytes;
    say('saving','Q4 saves '+mebibytes(diff)+' of context memory at 256 positions.');
    say('outcome',summary(metrics,parts));
  }
  function renderGallery(){
    if(!examples.length) return;
    const q=$('filter').value;
    const count=k=>examples.filter(v=>v.byWeight[weight].flags[k]).length;
    const group=examples.filter(v=>v.byWeight[weight].flags[q]);
    say('coverage','With '+CachePair.models[weight].quant+' weights, Q4 changed '+count('q4')+' of 64 picks relative to F16. Q8 changed '+count('q8')+'. The browser and Linux CPU disagreed on at least one setting for '+count('cpu')+' examples.');
    say('count',CachePair.models[weight].quant);
    $('gallery').replaceChildren();
    group.forEach(({parts,index,byWeight})=>{
      const b=button('',()=>{select(index,weight);focusPaper();},'gallery-line');
      b.append(el('span','ordinal',String(index+1).padStart(2,'0')));
      const title=el('span');
      title.append(parts[0]+' ',el('strong','',parts[1]+' / '+parts[2]),' '+parts[3]);
      b.append(title);
      const picks=el('span','picks-mini');
      byWeight[weight].metrics.forEach((v,i)=>{
        const m=el('span','m'+v.winner,name(v.winner));
        m.title=CachePair.formats[i]+' · '+name(v.winner);
        m.setAttribute('aria-label',m.title);
        picks.append(m);
      });
      b.append(picks);
      if(selected===index && !local) b.setAttribute('aria-current','true');
      $('gallery').append(b);
    });
    if(!group.length) $('gallery').append(el('p','empty','No matching examples for these weights.'));
  }
  function tokenRow(label,values,scale,cls='') {
    const row=el('div','token-row '+cls);
    row.setAttribute('role','row');
    const cell=el('span','piece',label);
    cell.setAttribute('role','rowheader');
    row.append(cell);
    for(const n of values) {
      const col=el('div','cell');
      col.setAttribute('role','cell');
      const fg=n>0?'A':n<0?'B':'';
      const bar=el('span','meter');
      const fill=el('span','fill-'+fg.toLowerCase());
      fill.style.width=Math.min(50,50*Math.abs(n)/scale)+'%';
      bar.append(fill);
      bar.setAttribute('aria-hidden','true');
      const magnitude=Math.abs(n);
      const display=(fg?fg+' ':'')+(magnitude>0 && magnitude<.005?'<.01':magnitude.toFixed(2));
      col.append(bar,el('span','ink-'+fg.toLowerCase(),display));
      row.append(col);
    }
    $('tokens').append(row);
  }
  function breakdown({parts,results,metrics,native}) {
    $('detail').hidden=false;
    const pieces=CachePair.pieces(results[0]);
    const rows=pieces.map(t=>({label:t.text,values:metrics.map(m=>m.delta.slice(t.start,t.stop).reduce((a,b)=>a+b,0))}));
    const totals=metrics.map(m=>m.gap);
    const scale=Math.max(.001,...[...rows.flatMap(r=>r.values),...totals].map(Math.abs));
    const head=el('div','token-row head');
    head.setAttribute('role','row');
    for(const t of ['Ending',...CachePair.formats]){
      const cell=el('span','',t);cell.setAttribute('role','columnheader');head.append(cell);
    }
    $('tokens').replaceChildren(head);
    for(const row of rows) tokenRow(row.label,row.values,scale);
    tokenRow('Total',totals,scale,'total');
    $('target').replaceChildren(el('bdi','ink-a','A · '+parts[1]),' or ',el('bdi','ink-b','B · '+parts[2]),' before “'+parts[3]+'”');
    const table=el('table');
    const header=table.createTHead().insertRow();
    const columns=['Cache','A loss','B loss','Pick',...(native?['Native pick']:[])];
    for(const label of columns) {
      const th=el('th','',label);
      th.scope='col';header.append(th);
    }
    const body=table.createTBody();
    results.forEach((r,i)=>{
      const row=body.insertRow();
      const values=[CachePair.formats[i],...r.sides.map(s=>s.nll.toFixed(4)),name(metrics[i].winner)];
      if(native) values.push(name(native[i].winner));
      for(const value of values) row.insertCell().textContent=value;
    });
    const scroll=el('div','scroll');
    scroll.setAttribute('role','region');scroll.setAttribute('aria-label','Loss table');scroll.tabIndex=0;
    scroll.append(table);
    const [a,b]=results[0].sides;
    $('raw').replaceChildren(el('p','','Prefix lengths are '+a.prefix+' and '+b.prefix+' tokens. The shared ending has '+a.tokens.length+
      (a.tokens.length===1?' token.':' tokens.')+' Each loss is the negative log likelihood. Lower is better.'),
      scroll,el('p','caption',native?'Scores are from the browser engine. Native picks use the Linux AVX2 build on the same weights and text.':'Your sentence ran in this browser only.'));
    $('numbers').querySelector('summary').textContent=native?'See the scores and compare with native llama.cpp':'See the scores';
  }
  function render(){
    const view=present();
    const {parts,metrics,results}=view;
    $('paper').hidden=false;
    $('arrows').hidden=$('weights').hidden=$('share').hidden=!!local;
    $('local-model').hidden=!local;
    if(local) say('local-model','SmolLM2 135M · '+CachePair.models[local.index].quant);
    say('source',local?'Your browser run':'Saved browser run');
    say('position',(selected+1)+' / 64');
    $('sentence').replaceChildren(parts[0]+' ',el('bdi','mark-a',parts[1]),
      el('span','or',' or '),el('bdi','mark-b',parts[2]),' ',el('u','',parts[3]));
    say('a','A · '+parts[1]);
    say('b','B · '+parts[2]);
    for(const [index,b]of presets) pressed(b,!local&&selected===index);
    pressed($('w4'),weight===0);pressed($('w3'),weight===1);
    showScores(results,metrics,parts);
    breakdown(view);
    renderGallery();
    say('share','Copy example link');
    $('share-url')?.remove();
  }
  let worker=null,ready=false,running=false,model=0,snapshot,watchdog;
  const messages={
    size:'That file has the wrong size. Choose one of the two supported GGUF files.',
    network:'The model download failed. Retry or open the exact GGUF file from your device.',
    digest:'The file did not match its published SHA-256. We stopped before opening it.',
    file:'The browser could not read that file. Try a local copy.',
    features:'This needs HTTPS, WebAssembly SIMD and exception support. Try a recent desktop browser.',
    engine:'The browser engine failed to start. Try refreshing in a recent desktop browser.',
    load:'The model could not load. Check free memory or try a desktop browser.',
    length:'Use at most 129 tokens per completed sentence. Trim the opening or ending and try again.',
    boundary:'These choices change how the ending splits into tokens. Try ending both choices with a letter.',
    timeout:'The browser stopped responding. The worker has been closed. Try a shorter sentence.',
    decode:'Scoring failed. Try a shorter sentence or free up memory.'
  };
  function updateButton(){ say('download','Download & run · '+size(Number($('filetype').value))); }
  function state() {
    $('stop').hidden=!worker;
    say('stop',running?'Stop':'Unload model');
    $('rescore').hidden=!ready;
    $('rescore').disabled=running;
    for(const id of ['download','choose','setup']) $(id).hidden=!!worker;
    for(const id of [...fieldIds,'reuse']) $(id).disabled=running;
    $('meter').hidden=!running;
    $('run').setAttribute('aria-busy',String(running));
  }
  function quit(message) {
    clearTimeout(watchdog);
    worker?.terminate();
    worker=null;running=false;ready=false;
    snapshot=null;
    $('file').value='';
    state();say('progress',message);
  }
  function timeout(){ clearTimeout(watchdog);watchdog=setTimeout(()=>quit(messages.timeout),120000); }
  function score(){
    timeout();
    running=true;state();
    say('progress','Reading the two sentences…');
    worker.postMessage({type:'score',parts:snapshot});
  }
  function start(file) {
    if(running) return;
    try{snapshot=CachePair.clean(fieldIds.map(k=>$(k).value));}
    catch(e){say('progress',e.message);return;}
    if(ready) return score();
    if(file) {
      model=CachePair.models.findIndex(m=>m.bytes===file.size);
      if(model<0) return quit(messages.size);
      $('filetype').value=String(model);
      updateButton();
    } else model=Number($('filetype').value);
    running=true;
    $('meter').removeAttribute('value');
    say('progress','Starting the browser engine…');
    try {
      const w=new Worker('./worker.js');
      worker=w;
      w.onerror=()=>{ if(worker===w) quit(messages.engine); };
      w.onmessage=e=>{ if(worker===w) receive(e.data); };
      state();timeout();
      w.postMessage({type:'load',file,index:model});
    } catch { quit(messages.features); }
  }
  function receive(d) {
    timeout();
    if(d.type==='ready') {
      ready=true;score();return;
    }
    if(d.type==='scores') {
      clearTimeout(watchdog);
      try {
        const results=CachePair.check(d.results,snapshot);
        local={parts:snapshot,results,metrics:results.map(CachePair.compare),index:model};
        render();
        say('progress',CachePair.models[model].quant+' loaded. Edit the sentence and run again, or unload the model.');
        running=false;state();
        try {history.replaceState(null,'',location.pathname);} catch {}
        focusPaper();
      } catch { quit(messages.decode); }
      return;
    }
    if(d.type==='failed') {
      if(ready && ['length','boundary'].includes(d.reason)) {
        clearTimeout(watchdog);running=false;state();say('progress',messages[d.reason]);
      } else quit(messages[d.reason]||messages.decode);
      return;
    }
    if(d.type==='receiving') {
      $('meter').max=CachePair.models[model].bytes;
      $('meter').value=d.length;
      say('progress','Downloading '+(d.length/1e6).toFixed(1)+' of '+size(model)+'…');
      return;
    }
    const steps={reading:'Reading your local file…',verifying:'Checking the model checksum…',loading:'Loading weights into memory…'};
    if(d.type==='scoring') {
      $('meter').max=3;$('meter').value=d.index+1;
      say('progress','Scoring with '+CachePair.formats[d.index]+' cache · '+(d.index+1)+' of 3');
    } else if(steps[d.type]){
      $('meter').removeAttribute('value');
      say('progress',steps[d.type]);
    }
  }
  function bind() {
    for(const [index,label]of shortcuts) {
      const b=button(label,()=>select(index,weight));
      presets.set(index,b);$('presets').append(b);
    }
    $('prev').onclick=()=>select((selected+63)%64,weight);
    $('next').onclick=()=>select((selected+1)%64,weight);
    $('w4').onclick=()=>select(selected,0);
    $('w3').onclick=()=>select(selected,1);
    $('filter').onchange=renderGallery;
    $('filetype').onchange=updateButton;
    $('reuse').onclick=()=>{
      if(examples.length||local) present().parts.forEach((v,i)=>{ $(fieldIds[i]).value=v; });
      $('opening').focus();
    };
    $('download').onclick=()=>start(null);
    $('choose').onclick=()=>$('file').click();
    $('file').onchange=()=>{
      const f=$('file').files[0];
      $('file').value='';
      if(f) start(f);
    };
    $('rescore').onclick=()=>start(null);
    $('stop').onclick=()=>quit(running?'Stopped. The worker has been closed.':'Model unloaded.');
    for(const m of CachePair.models) $('digests').append(el('dt','',m.name),el('dd','',m.sha));
    $('share').onclick=async()=>{
      if(local) return;
      const link=document.querySelector('link[rel=canonical]').href+'#n='+(selected+1)+'&w='+(weight?'q3':'q4');
      try{await navigator.clipboard.writeText(link);say('share','Link copied');}
      catch {
        $('share-url')?.remove();
        const i=el('input');i.id='share-url';i.readOnly=true;i.value=link;
        i.setAttribute('aria-label','Public example URL');
        $('share').parentNode.after(i);i.select();
      }
    };
    window.addEventListener('hashchange',fromHash);
    window.addEventListener('pagehide',()=>{if(worker) quit('Model unloaded.');});
  }
  bind();
  try {
    examples=CacheExamples.load(window.KV_EXAMPLES,CachePair);
    render();fromHash();
  } catch {
    $('fault').hidden=false;$('presets').hidden=$('catalog').hidden=$('reuse').hidden=true;
  }
})();
