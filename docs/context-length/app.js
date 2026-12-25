/* A share link contains the selected model and settings. Model files stay out of this page. */
(async () => {
  'use strict';
  const P=ContextPlans;
  const $=id=>document.getElementById(id);
  const el=(tag,text,cls)=>{const n=document.createElement(tag); n.textContent=text; if (cls) n.className=cls; return n;};
  const num=n=>n.toLocaleString('en-US',{maximumFractionDigits:4});
  const gib=n=>(n/P.unit).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
  const unit=n=>n>=P.unit ? gib(n)+' GiB' :
    n>=2**20 ? num(Math.round(n/2**20*100)/100)+' MiB' :
    n>=1024 ? num(Math.round(n/1024*100)/100)+' KiB' : num(n)+' B';
  const label=kv=>P.label(kv).replaceAll('_0','');
  const short=kv=>label(kv).replaceAll(' ','');
  const slug=(file,n)=>file.split('/').slice(n).join('/');
  const colors=['#154b44','#ae4a19','#3266aa','#745199'];
  const settings={
    glimmer:{repo:'unsloth/Muse-Glimmer-1.5-30B-GGUF',quant:'UD-IQ3_XXS',ram:16,keep:3,pair:'q8_0:q4_0'},
    qwen:{repo:'unsloth/Qwen4-35B-A3B-GGUF',quant:'UD-IQ3_XXS',ram:32,keep:3,pair:'q8_0:q4_0'},
    llama:{repo:'bartowski/Meta-Llama-3.1-8B-Instruct-GGUF',quant:'Q4_K_M',ram:8,keep:2,pair:'f16'},
  };
  async function load() {
    if (window.OFFLINE_CONTEXT) return window.OFFLINE_CONTEXT;
    const [main,index]=await Promise.all(['../catalog.json','plans.json'].map(url=>fetch(url,{credentials:'omit'})));
    if (!main.ok || !index.ok) throw Error('Missing model data');
    const data=await index.json(),raw=await main.arrayBuffer();
    if (globalThis.crypto?.subtle) {
      const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',raw));
      if (Array.from(digest,x=>x.toString(16).padStart(2,'0')).join('')!==data.catalog_sha256) throw Error('Catalog changed');
    }
    return {catalog:JSON.parse(new TextDecoder().decode(raw)),data};
  }
  async function copy(value,command=false) {
    const field=$(command?'command-manual':'manual'),feedback=$(command?'command-status':'feedback');
    field.hidden=true;
    try {
      await navigator.clipboard.writeText(value);
      feedback.textContent='Copied.';
    } catch {
      field.value=value;
      field.hidden=false;
      field.focus();
      field.select();
      feedback.textContent='Select and copy the text below.';
    }
  }
  function actual() {
    if (!window.CONTEXT_RUNS) return;
    const change=()=>{
      const rows=window.CONTEXT_RUNS.filter(r=>r.pair===$('actual').value);
      const body=$('runtime').tBodies[0];
      body.replaceChildren();
      for (const r of rows) {
        const tr=el('tr',''),head=el('th',r.name);
        head.scope='row';
        tr.append(head,...[r.batch,r.chat,r.peak].map(n=>el('td',num(Math.round(n/2**20)))));
        body.append(tr);
      }
    };
    $('actual').onchange=change;
    change();
    $('checks').hidden=false;
  }
  function svg(tag,fields) {
    const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [k,v] of Object.entries(fields)) node.setAttribute(k,v);
    return node;
  }
  function chart(rows,current,n) {
    const graph=$('curves');
    const only=current.cap===P.first;
    for (const id of ['plot','slider','legend','axis']) $(id).hidden=only;
    if (only) return;
    const series=['f16','q8_0','q4_0',current.kv].filter((kv,i,a)=>a.indexOf(kv)===i)
      .map(kv=>rows.find(r=>r.kv===kv));
    const max=Math.max(...series.flatMap(r=>r.state));
    const x=i=>i*1000/(current.state.length-1);
    const y=v=>199-197*v/max;
    const cursor=(n-P.first)/P.step;
    $('plot-size').textContent=unit(max);
    $('cursor').textContent=num(n)+' tokens';
    graph.replaceChildren();
    $('legend').replaceChildren();
    for (const tick of [2,51.25,100.5,149.75,199]) graph.append(svg('path',{d:'M0 '+tick+'H1000',class:'gridline'}));
    graph.append(svg('path',{d:'M'+x(cursor)+' 0V200',class:'cursor'}));
    for (const [i,row] of series.entries()) {
      const points=row.state.map((v,j)=>x(j).toFixed(2)+','+y(v).toFixed(2)).join(' ');
      const line=svg('polyline',{points,stroke:colors[i],class:row===current?'chosen':'other'});
      graph.append(line);
      const key=el('span',short(row.kv)+' · '+unit(P.at(row,n).state));
      key.style.setProperty('--swatch',colors[i]);
      if (row===current) key.className='chosen';
      $('legend').append(key);
    }
    const dot=y(current.state[cursor]);
    graph.append(svg('path',{d:'M'+x(cursor)+' '+dot+'h.01',class:'point',stroke:colors[series.indexOf(current)]}));
  }
  function summary(build,row,available,keep) {
    const target=row.max??row.cheapest;
    const reading=P.at(row,target);
    $('answer-title').textContent=row.max?'Longest planned context':'No length fits this budget';
    $('maximum').textContent=row.max?num(row.max):unit(reading.total-available);
    $('suffix').textContent=row.max?'tokens':'short';
    let reason='';
    if (!row.max) reason='The lowest total is '+gib(reading.total)+' GiB at '+num(target)+' tokens. Try a smaller file or another cache.';
    else if (target===row.cap) reason=build.context_limit>row.cap ?
      'At the end of the grid. The file declares '+num(build.context_limit)+' tokens, beyond the range of this calculation.' :
      'At the last aligned context allowed by this file.';
    else {
      const next=P.at(row,target+P.step);
      reason='The next step at '+num(next.n)+' tokens exceeds the budget by '+unit(next.total-available)+'.';
    }
    $('reason').textContent=reason;
    const spare=available-reading.total;
    const list=[['Model',build.model_bytes,'weights'],['Context',reading.state,'state'],
      ['Compute',reading.compute,'work']];
    if (reading.output) list.push(['Output',reading.output,'outbuf']);
    if (reading.copied) list.push(['Copied scores',reading.copied,'copied']);
    list.push([spare<0?'Over budget':'Spare',Math.abs(spare),'left'],['Kept free',keep,'kept']);
    $('limit-strip').replaceChildren(); $('parts').replaceChildren();
    for (const [name,value,cls] of list) {
      const term=el('dt',name,cls),amount=el('dd',unit(value));
      if (spare<0 && cls==='left') {term.className='debt';amount.className='debt';}
      else if (value) {
        const piece=el('i','',cls);
        piece.style.flexGrow=String(value);
        $('limit-strip').append(piece);
      }
      amount.title=num(value)+' bytes';
      $('parts').append(term,amount);
    }
    const note={
      chat:'The window includes your input and the reply. Keep headroom for peak RAM.',
      batch:'The scorer reserves '+unit(reading.capacity)+' of virtual memory for the copy. The total includes only the '+unit(reading.copied)+' it writes.',
      library:'This excludes output and copied scores. Switch to chat or scoring before you run the model.',
    };
    $('warning').textContent=(row.gap?'Some shorter steps cost more. ':'')+
      (row.max?'':'The grid starts at 2,048 tokens. ')+note[row.mode];
  }
  function scoring() {
    const cases=window.SCORING_RUNS;
    if (!Array.isArray(cases) || cases.length!==5) return;
    const field=$('score-case'), panel=$('measured-peaks');
    const names=['Official b13638','Rebuilt b13638','Streaming build'];
    const mib=kib=>(kib/1024).toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1});
    cases.forEach((v,i)=>field.add(new Option(v.model+' · '+num(v.context),String(i))));
    function drawPeaks() {
      const row=cases[field.selectedIndex];
      const scale=Math.max(...row.peaks.flat());
      panel.replaceChildren();
      row.peaks.forEach(([low,mid,high],i)=>{
        const block=el('div','','reading');
        const info=el('div','','peak-label');
        info.append(el('b',names[i]),el('strong',mib(mid)+' MiB'));
        const track=el('div','','track'),fill=el('span','');
        track.setAttribute('aria-hidden','true');
        fill.style.width=(100*mid/scale)+'%';
        track.append(fill);
        block.append(info,track,el('div','Range '+mib(low)+'–'+mib(high)+' MiB','span-label'));
        panel.append(block);
      });
      const reduction=100*(1-row.peaks[2][1]/row.peaks[1][1]);
      const text='The streaming build used '+reduction.toFixed(1)+'% less peak RAM than the rebuilt scorer. '+
        'All three reported a perplexity of '+row.ppl+'.';
      panel.append(el('p',text,'measured-delta'));
    }
    field.value='3';
    field.onchange=drawPeaks;
    drawPeaks();
    $('score-checks').hidden=false;
  }
  try {
    actual();
    scoring();
    const {catalog,data}=await load();
    const open=P.open(catalog,data);
    const sources=[...catalog.sources].sort((a,b)=>a.repo.localeCompare(b.repo));
    const repo=$('repo'),quant=$('quant'),ram=$('ram'),keep=$('keep'),mode=$('mode'),pair=$('pair');
    const tokens=$('tokens'),slider=$('slider');
    const source=()=>sources[repo.selectedIndex], build=()=>source().variants[quant.selectedIndex];
    const set=(input,value)=>{if ([...input.options].some(o=>o.value===value)) {input.value=value;return true;} return false;};
    const safe=(n,min,max)=>/^\d+(?:\.\d+)?$/.test(n) && +n>=min && +n<=max && Number.isInteger(+n*4);
    let all=[],rows=[],active,state,setupLink,stick=true,chosen=P.first;
    function warn(message) {
      $('loading').textContent=message;
      $('loading').hidden=!message;
      $('results').hidden=!!message;
      $('answer').hidden=!!message;
    }
    function select(kv) {
      if (!set(pair,kv)) return;
      active=rows.find(r=>r.kv===pair.value);
      if (stick) chosen=active.max??active.cheapest;
      draw();
    }
    function recalc() {
      if (ram.checkValidity()) keep.max=+ram.value-.25;
      for (const n of [ram,keep]) n.setAttribute('aria-invalid',!n.checkValidity());
      if (!ram.checkValidity()) return warn('Enter 1 to 2,048 GiB of RAM in steps of 0.25 GiB.');
      if (!keep.checkValidity()) return warn('Enter a reserve in steps of 0.25 GiB. Leave at least 0.25 GiB for the model.');
      warn('');
      const available=(+ram.value- +keep.value)*P.unit;
      rows=all.map(r=>({...r,...P.scan(r,available)}));
      select(pair.value);
    }
    function caches(prefer) {
      $('file-summary').textContent=source().repo+' · '+build().quant;
      all=open(build(),mode.value);
      pair.replaceChildren(...all.map(r=>new Option(P.label(r.kv),r.kv)));
      set(pair,prefer) || set(pair,'f16');
      slider.max=tokens.max=all[0].cap;
      $('axis-end').textContent=num(all[0].cap)+' tokens';
      chosen=Math.min(chosen,all[0].cap);
      $('coverage').textContent=(all.length===3?'This model needs matching key and value formats. ':'')+
        (all[0].specific?'This file has a separate compute plan. ':'')+
        'Choose a pair to see its longest window. Q8 and Q4 mean Q8_0 and Q4_0. The graph shows the context alone. '+
        ({chat:'Totals also count weights, compute and one output row.',batch:'Totals also count weights, compute, the output batch and copied scores.',library:'Totals also count weights and compute. Output and copied scores are excluded.'})[mode.value];
      recalc();
    }
    function variants(prefer,cache) {
      const fileSize=b=>b.files.reduce((sum,f)=>sum+f.bytes,0);
      quant.replaceChildren(...source().variants.map(b=>new Option(b.quant+' · '+gib(fileSize(b))+' GiB',b.quant)));
      set(quant,prefer) || set(quant,'Q4_K_M') || set(quant,'UD-Q4_K_M') || set(quant,'UD-Q4_K_XL');
      caches(cache);
    }
    function compare(n) {
      const table=$('compare').tBodies[0];
      $('table-caption').textContent='Memory at '+num(n)+' tokens and the longest window for this budget';
      if (table.rows.length!==rows.length) {
        table.replaceChildren();
        for (const row of rows) {
          const tr=el('tr',''), th=el('th',''), button=el('button',short(row.kv));
          th.scope='row';button.type='button';button.dataset.kv=row.kv;
          button.onclick=()=>select(row.kv); th.append(button);
          tr.append(th,...['max','rate','st','total'].map(cls=>el('td','',cls)));
          table.append(tr);
        }
      }
      for (const [i,row] of rows.entries()) {
        const d=P.at(row,n),tr=table.rows[i],btn=tr.querySelector('button');
        const pressed=active.kv===row.kv;
        btn.setAttribute('aria-pressed',String(pressed));
        tr.className=pressed?'current':'';
        const cells=tr.cells;
        cells[1].textContent=row.max?num(row.max):'None';
        cells[2].textContent=d.slope===null?'—':num(d.slope);
        cells[3].textContent=gib(d.state);
        cells[4].textContent=gib(d.total);
        cells[4].classList.toggle('over',d.total>(state.ram-state.keep)*P.unit);
        if (d.total>(state.ram-state.keep)*P.unit) cells[4].append(el('span',' over budget','sr'));
        cells[3].title=num(d.state)+' bytes';
        cells[4].title=num(d.total)+' bytes';
      }
      const m=P.at(active,n);
      let slope=m.interval?'Bytes per token use the change in context memory from '+num(m.interval[0])+' to '+
        num(m.interval[1])+' tokens. ':'There is only one supported length, so bytes per token are unavailable. ';
      const segments=P.changes(active);
      if (segments.length===1 && segments[0].slope>=0) {
        const fixed=active.state[0]-segments[0].slope*P.first;
        if (fixed>0) slope+='For '+short(active.kv)+', another '+unit(fixed)+' stays fixed across the grid. ';
      } else if (segments.length===2) {
        slope+='For '+short(active.kv)+', the growth rate changes at '+num(segments[0].end)+' tokens. ';
      }
      $('slope').textContent=slope+'The longest window uses the total at every tested length. Red totals exceed this budget.';
    }
    function run(selected,available) {
      const b=build(), file=b.files[0].path, dir=file.split('/').slice(0,-1).join('/');
      const fit=selected.total<=available;
      const library=state.mode==='library', launch=fit && !library;
      const title=fit?(library?'Library buffers at ':'Run at '):'Over budget at ';
      $('run-title').textContent=title+num(selected.n)+' tokens';
      $('selected').textContent=short(active.kv)+' uses '+gib(selected.total)+' GiB. '+
        (fit?unit(available-selected.total)+' left above the reserve.':unit(selected.total-available)+' above the budget.');
      const notes=[];
      if (state.mode==='batch') notes.push('The scorer writes '+unit(selected.copied)+' of copied scores for this window. It reserves '+unit(selected.capacity)+' for them in virtual memory.');
      if (library) notes.push('This view omits output memory. Select chat or scoring to check a launch command.');
      if (launch) {
        notes.push('Run from the folder with '+(b.files.length===1?'the file':'all '+b.files.length+' parts')+(dir?' ('+dir+')':'')+'.');
        if (state.mode==='batch') notes.push('Set CORPUS to a local file with at least '+num(2*selected.n)+' tokens for this tokenizer.');
      }
      if (!fit) notes.push(active.max?'Use the longest planned setting or choose another cache.':'Try a smaller file or model.');
      $('instructions').textContent=notes.join(' ');
      $('command').parentElement.hidden=$('copy').hidden=!launch;
      $('command').textContent=launch?P.command(slug(file,-1),active.kv,selected.n,state.mode):'';
      $('files').href='https://huggingface.co/'+source().repo+'/tree/'+source().revision+(dir?'/'+dir:'');
    }
    function draw(message='') {
      if ($('results').hidden) return;
      const available=(+ram.value- +keep.value)*P.unit;
      state={ram:+ram.value,keep:+keep.value,mode:mode.value,kv:active.kv,n:chosen};
      tokens.value=slider.value=chosen;
      tokens.setAttribute('aria-invalid','false');
      slider.setAttribute('aria-valuetext',num(chosen)+' tokens');
      $('use-max').disabled=!active.max||stick;
      $('use-max').textContent=stick&&active.max?'Using longest':'Use longest';
      $('rounding').textContent=message;
      $('feedback').textContent=$('command-status').textContent='';
      $('manual').hidden=$('command-manual').hidden=true;
      summary(build(),active,available,state.keep*P.unit);
      chart(rows,active,chosen);
      compare(chosen);
      run(P.at(active,chosen),available);
      setupLink=P.share(source(),build(),state);
      const cachePage=window.OFFLINE_KIT?'kv-cache.html':
        window.OFFLINE_CONTEXT?'https://paul-cch.github.io/which-gguf/kv-cache/':'../kv-cache/index.html';
      const opts=new URLSearchParams({repo:source().repo,quant:build().quant,ram:state.ram,keep:state.keep,pair:state.kv});
      if (catalog.profiles[build().profile].f16[chosen]) opts.set('ctx',chosen);
      $('budget-link').href=cachePage+'#budget?'+opts;
      $('quality').href=cachePage+(/Glimmer|Qwen4-35B/.test(source().repo)?'#large':'#comparison');
    }
    function apply(opts) {
      set(repo,opts.repo) || set(repo,settings.glimmer.repo);
      ram.value=safe(opts.ram,1,2048)?+opts.ram:16;
      keep.value=safe(opts.keep,0,+ram.value-.25)?+opts.keep:Math.min(3,Math.floor(+ram.value*2)/4);
      set(mode,opts.mode) || set(mode,'chat');
      stick=!/^\d+$/.test(opts.ctx)||+opts.ctx<P.first||+opts.ctx>P.last;
      chosen=stick?P.first:Math.ceil(+opts.ctx/P.step)*P.step;
      variants(opts.quant,opts.pair);
    }
    function restore(initial=false) {
      // Jumping to a section such as #method must leave the current setup alone.
      const hash=location.hash.slice(1);
      if (!initial && hash && !hash.includes('=')) return;
      const params=Object.fromEntries(new URLSearchParams(hash.includes('=')?hash:location.search));
      const match=sources.find(s=>s.repo===params.repo);
      const invalid=params.repo && (!match || (params.quant && !match.variants.some(b=>b.quant===params.quant)));
      if (invalid) {
        if (initial) apply(settings.glimmer);
        $('match').textContent='That file is missing from this snapshot. Choose a repository and GGUF below.';
        warn('No plan for the shared build. Choose a file to continue.');
        return;
      }
      $('match').textContent='';
      apply(match?params:{...settings.glimmer,ram:params.ram??16,keep:params.keep??3});
      if (params.pair && params.pair!==pair.value) $('match').textContent='That cache pair is unavailable. Showing '+P.label(pair.value)+'.';
      if (params.ctx && !stick && +params.ctx!==chosen) draw(+params.ctx>chosen ?
        'The request exceeds this file’s plans. Showing '+num(chosen)+' tokens.' :
        'llama.cpp rounds '+num(+params.ctx)+' up to '+num(chosen)+' tokens.');
    }
    const finder=Fit.catalog(catalog);
    const lookup=$('lookup'),address=$('address'),toggle=$('toggle-lookup');
    function showLookup(visible) {
      lookup.hidden=!visible;
      toggle.setAttribute('aria-expanded',String(visible));
      toggle.textContent=visible?'Close':'Paste a link';
      address.value='';
      if (visible) address.focus();
    }
    toggle.onclick=()=>{showLookup(lookup.hidden);$('match').textContent='';};
    lookup.onsubmit=event=>{
      event.preventDefault();
      if (!ram.checkValidity() || !keep.checkValidity()) {
        $('match').textContent='Check your RAM and reserve first.';
        return;
      }
      let found;
      try {
        const setup={...Fit.defaults,memory:+ram.value,reserve:+keep.value,ctx:8192,kv:pair.value.split(':')[0]};
        found=HubLink.resolve(finder,setup,address.value,GGUFInput);
      } catch {
        $('match').textContent='Paste a public Hugging Face model or file link. The selection is unchanged.';
        return;
      }
      if (found.kind==='inspect') {
        $('match').textContent='No match for this link and revision in the snapshot. The selection is unchanged. ';
        const inspect=el('a','Check the file separately');
        inspect.href=$('other-file').href;
        $('match').append(inspect);
        return;
      }
      const {source:s,build:b,kind}=found;
      const cache=pair.value;
      apply({repo:s.repo,quant:b.quant,ram:ram.value,keep:keep.value,pair:cache,mode:mode.value});
      showLookup(false);
      const extra=b.files.length>1?' Includes all '+num(b.files.length)+' parts.':'';
      const note=kind==='file'?'Matched the file.':kind==='folder'?'Matched the only build in this folder.':kind==='base'?'Selected a conversion of this model.':'Selected one GGUF from this repository.';
      $('match').textContent=note+extra+(cache===pair.value?'':' Showing '+P.label(pair.value)+' because this build needs matching formats.');
      repo.focus();
    };
    repo.replaceChildren(...sources.map(s=>new Option(s.repo,s.repo)));
    repo.onchange=()=>{$('match').textContent='';variants(quant.value,pair.value);};
    quant.onchange=mode.onchange=()=>{$('match').textContent='';caches(pair.value);};
    ram.oninput=keep.oninput=recalc;
    pair.onchange=()=>select(pair.value);
    slider.oninput=()=>{stick=false;chosen=+slider.value;draw();};
    tokens.onchange=()=>{
      if (!tokens.checkValidity()) {
        tokens.setAttribute('aria-invalid','true');
        $('rounding').textContent='Use a whole number from 2,048 to '+num(active.cap)+'. The table still shows '+num(chosen)+'.';
        return;
      }
      stick=false;
      const target=+tokens.value;
      chosen=Math.ceil(target/P.step)*P.step;
      draw(chosen===target?'':'llama.cpp rounds '+num(target)+' up to '+num(chosen)+' tokens.');
    };
    tokens.onkeydown=e=>{if(e.key==='Enter') tokens.blur();};
    $('use-max').onclick=()=>{stick=true;select(pair.value);};
    $('card').onclick=()=>copy(P.markdown(source(),build(),state,rows));
    $('link').onclick=()=>copy(setupLink);
    $('copy').onclick=()=>copy($('command').textContent,true);
    $('save').onclick=()=>{
      const blob=new Blob([P.csv(source(),build(),state,rows)],{type:'text/csv;charset=utf-8'});
      const link=document.createElement('a');
      link.href=URL.createObjectURL(blob);link.download='gguf-context-'+state.mode+'.csv';link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),2000);
    };
    document.querySelectorAll('[data-example]').forEach(btn=>{
      const preset=settings[btn.dataset.example];
      btn.hidden=!sources.some(s=>s.repo===preset.repo);
      btn.onclick=()=>{$('match').textContent='';showLookup(false);apply(preset);};
    });
    $('see-gap').onclick=()=>{
      showLookup(false);
      $('match').textContent='';
      apply({...settings.glimmer,quant:'UD-Q5_K_L',ram:22,mode:'library',pair:'q8_0',ctx:64000});
      tokens.focus({preventScroll:true});
      $('answer').scrollIntoView({block:'start'});
    };
    $('see-score').onclick=()=>{
      showLookup(false);
      $('match').textContent='';
      apply({...settings.glimmer,ram:20,mode:'batch',ctx:6400});
      mode.focus({preventScroll:true});
      $('answer').scrollIntoView({block:'start'});
    };
    window.addEventListener('hashchange',()=>restore());
    restore(true);
    $('calculator').hidden=false;
  } catch {
    $('calculator').hidden=true;
    $('loading').hidden=false;
    $('loading').textContent='The calculator could not verify the model index. Reload this page or download a fresh offline copy.';
  }
})();
