/* global Glimmer, DeviceReport */
(() => {
  'use strict';
  const g=Glimmer, $=id=>document.getElementById(id);
  const el=(tag,text='')=>{const x=document.createElement(tag);x.textContent=text;return x};
  const link=(text,url)=>{const a=el('a',text);a.href=url;a.target='_blank';a.rel='noopener';return a};
  const svg=(tag,attrs,text='')=>{
    const x=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [key,value] of Object.entries(attrs)) x.setAttribute(key,value);
    x.textContent=text;
    return x;
  };
  const decimal=(n,d=2)=>(n/g.GiB).toFixed(d);
  const gib=n=>decimal(n)+' GiB';
  const unit=n=>n<g.GiB ? Math.round(n/g.MiB).toLocaleString('en-US')+' MiB' : gib(n);
  const label=b=>g.owner(b)+' · '+b.quant;
  const colors=['#006954','#3d5abe','#a1530b','#963e73'];
  const keys=['model','cache','work','vision','draft'];
  const captions=['Text weights','KV cache','Working memory','Vision file + work','DFlash-2 weights + KV'];
  const tones=['#d9f789','#80d5be','#9fabff','#f6bf7d','#efa4d2'];
  let data,state,lastQuery,qaQuery='';
  let focusIndex=null,points=[];
  const choiceRows=new Map();
  const messages=new WeakMap();
  function save(blob,name) {
    const a=el('a');
    a.href=URL.createObjectURL(blob);a.download=name;a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),2000);
  }
  async function copy(button,value) {
    let ok=false;
    try{await navigator.clipboard.writeText(value);ok=true}catch{
      const t=el('textarea');t.value=value;t.readOnly=true;t.className='sr';document.body.append(t);
      t.select();try{ok=document.execCommand('copy')}catch{}t.remove();button.focus();
    }
    const original=messages.get(button)?.original || button.textContent;
    clearTimeout(messages.get(button)?.timer);
    button.textContent=ok?'Copied ✓':'Select text';
    if(!ok) {
      if(button.id==='share'||button.id==='qa-share') window.prompt('Copy this link',value);
      else {
        const range=document.createRange(),selection=getSelection();
        range.selectNodeContents($(button.dataset.copy));selection.removeAllRanges();selection.addRange(range);
      }
    }
    const timer=setTimeout(()=>{button.textContent=original;messages.delete(button)},1700);
    messages.set(button,{original,timer});
  }
  function choices() {
    const groups=new Map();
    for(const build of [...data.builds].sort((a,b)=>a.model-b.model)) {
      const pub=g.owner(build);
      if(!groups.has(pub)) {
        const group=el('optgroup');group.label=pub;groups.set(pub,group);
      }
      groups.get(pub).append(new Option(label(build),g.id(build)));
    }
    for(const pub of ['meta-models','unsloth']) {
      if(groups.has(pub)){$('build').append(groups.get(pub));groups.delete(pub)}
    }
    $('build').append(...groups.values());
    $('vision').add(new Option('Off · text only','off'));
    for(const k of ['int4','compact','wide','q4','q8','bf16']) $('vision').add(new Option(data.vision[k].name,k));
    for(const n of data.caps) $('cap').add(new Option(n.toLocaleString('en-US'),n));
    for(const ctx of data.lengths) {
      const name=g.windowSize(ctx),b=el('button',name);
      b.type='button';b.dataset.ctx=ctx;
      b.setAttribute('aria-label',name+' context');
      b.onclick=()=>change({ctx});
      $('steps').append(b);
      $('ctx').add(new Option(name,ctx));
      $('mobile-ctx').add(new Option(name,ctx));
    }
    for(const k of data.caches) {
      $('mobile-kv').add(new Option(g.labels[k],k));
      const tr=el('tr'),th=el('th'),b=el('button'),sw=el('span');
      th.scope='row';b.type='button';sw.className='swatch';
      b.append(sw,document.createTextNode(g.labels[k]));
      b.setAttribute('aria-label',g.labels[k]+(k.includes('/')?', Q8 keys and Q4 values':' keys and values'));
      th.append(b);
      tr.append(th,el('td',g.slope(data,k).toFixed(2)),el('td'),el('td'));
      tr.onclick=()=>change({kv:k});
      choiceRows.set(k,tr);$('options').append(tr);
    }
    for(const k of ['compact','wide','int4','q4','q8','bf16']) {
      const v=data.vision[k],row=el('tr'),th=el('th'),b=el('button',v.name);
      row.dataset.vision=k;th.scope='row';
      b.onclick=()=>{change({vision:k});focusTop()};
      b.setAttribute('aria-label','Use '+v.name);th.append(b);
      row.append(th,el('td',decimal(v.bytes,3)+' GiB'),...[256,1024,4096].map(n=>el('td',decimal(v.total[n],3)+' GiB')));
      $('vrows').append(row);
    }
    $('zipsha').textContent=data.device.sha256;
    $('helper').textContent='the '+Math.round(data.device.bytes/1024)+' KiB offline checker';
  }
  function focusTop() {
    $('build').focus({preventScroll:true});
    $('calculator').scrollIntoView({block:'start'});
  }
  function drawPlot() {
    if(!state||$('calculator').hidden)return;
    const plot=$('plot'),width=Math.max(254,plot.clientWidth),height=width<530?184:207;
    const left=width<530?30:37,right=6,top=14,bottom=height-10;
    $('steps').classList.toggle('dense',width<530);
    const step=(width-left-right)/data.lengths.length;
    const x=i=>left+step*(i+.5),y=gib=>bottom-(bottom-top)*gib/14;
    const index=focusIndex??data.lengths.indexOf(state.ctx);
    const ctx=data.lengths[index];
    points=data.lengths.map((_,i)=>x(i));
    const chart=svg('svg',{viewBox:'0 0 '+width+' '+height,preserveAspectRatio:'none'});
    for(const n of [0,4,8,12]){
      chart.append(svg('line',{x1:left,y1:y(n),x2:width-right,y2:y(n),class:'grid'}));
      chart.append(svg('text',{x:left-8,y:y(n)+4,'text-anchor':'end'},n));
    }
    chart.append(svg('text',{x:0,y:13},'GiB'));
    chart.append(svg('line',{x1:x(index),x2:x(index),y1:top,y2:bottom,class:'cursor'}));
    for(const k of [...data.caches].reverse()) {
      const slot=data.caches.indexOf(k),color=colors[slot];
      const values=data.plans.server[k];
      const points=data.lengths.map((n,i)=>[x(i),y(values[n].context/g.GiB)]);
      const attrs={points:points.map(p=>p.join(',')).join(' '),fill:'none',stroke:color,
        'stroke-linecap':'round','stroke-linejoin':'round','stroke-width':k===state.kv?3.5:2.1};
      if(slot%2) attrs['stroke-dasharray']=slot===1?'6 5':'1 5';
      chart.append(svg('polyline',attrs));
      points.forEach(([cx,cy],i)=>chart.append(svg('circle',{cx,cy,r:i===index?4.6:2.3,
        fill:color,stroke:'#fff','stroke-width':i===index?1.6:.6})));
    }
    const text=g.windowSize(ctx)+' · '+unit(data.plans.server[state.kv][ctx].context);
    const lineX=index>5?x(index)-9:x(index)+9;
    chart.append(svg('text',{x:lineX,y:18,'text-anchor':index>5?'end':'start',class:'tip'},text));
    plot.replaceChildren(chart);
  }
  function near(event) {
    const pt=event.clientX-$('plot').getBoundingClientRect().left;
    return points.reduce((best,p,i)=>Math.abs(p-pt)<Math.abs(points[best]-pt)?i:best,0);
  }
  function drawControls() {
    const {ram,reserve,vision,cap,ctx,kv,build,draft}=state;
    for(const [k,v] of Object.entries({ram,reserve,vision,cap,ctx,build:g.id(build),draft:Number(draft)})) {
      if(document.activeElement!==$(k)||$(k).type!=='number')$(k).value=v;
    }
    $('mobile-ctx').value=ctx;$('mobile-kv').value=kv;
    $('cap').disabled=vision==='off';
    for(const b of $('steps').children)b.setAttribute('aria-pressed',String(Number(b.dataset.ctx)===ctx));
    for(const r of $('vrows').children)r.classList.toggle('picked',r.dataset.vision===vision);
    for(const [k,r] of choiceRows) {
      const p=g.plan(data,{...state,kv:k});
      r.children[2].textContent=unit(p.cache);
      r.children[3].textContent=gib(p.total);
      r.classList.toggle('picked',kv===k);r.querySelector('button').setAttribute('aria-pressed',String(kv===k));
    }
    drawPlot();
  }
  // The text planner contains all Glimmer builds from these four pinned revisions.
  const textRevisions=new Set([
    '3fd47b689ebdc2e160b537717cae869a85e1811a',
    '4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa',
    '85c133da355876bc4d488681b11aa1666b9fee02',
    '916bf4e6737f6e99751310a7d4c569f21da516aa',
  ]);
  function chatLink() {
    const {build,ctx,kv,ram,reserve}=state;
    const valid=textRevisions.has(build.revision) && ram>reserve &&
      Number.isInteger(ram*4) && Number.isInteger(reserve*4);
    $('fine-steps').hidden=!valid;
    const link=$('text-window');
    if (!valid) return link.removeAttribute('href');
    const page=window.GLIMMER_DATA?'https://paul-cch.github.io/which-gguf/context-length/':'../context-length/index.html';
    const opts=new URLSearchParams({repo:build.repo,quant:build.quant,ram,keep:reserve,pair:kv.replace('/',':')});
    if (ctx<=262144) opts.set('ctx',ctx);
    link.href=page+'#'+opts;
  }
  function drawResult(p) {
    chatLink();
    $('total').textContent=decimal(p.total);
    $('margin').classList.toggle('warn',!p.fits);
    $('margin').textContent=!p.usable?'The image limit leaves no room for text.':
      p.left>=0 ? unit(p.left)+' left after reserving '+state.reserve+' GiB' :
      unit(-p.left)+' over budget after reserve';
    $('stack').replaceChildren();$('bill').replaceChildren();
    let x=0;
    keys.forEach((key,i)=>{
      if(!p[key])return;
      const dt=el('dt'),sq=el('i'),w=400*p[key]/p.total;
      sq.className='b'+i;dt.append(sq,document.createTextNode(captions[i]));
      $('bill').append(dt,el('dd',unit(p[key])));
      $('stack').append(svg('rect',{x,y:0,width:w,height:14,fill:tones[i]}));x+=w;
    });
    const largest=g.longest(data,state);
    $('longest').disabled=!largest||largest===state.ctx;
    $('longest').textContent=largest?g.windowSize(largest)+(largest!==state.ctx?' →':''):'None';
    const alt=data.caches.find(k=>g.plan(data,{...state,kv:k}).fits);
    let note='';
    if(!p.usable) note='Lower the image limit or increase the context before running.';
    else if(!p.fits&&alt)note='Switch to '+g.labels[alt]+' to keep this window and the same files.';
    else if(!p.fits)note='Try a shorter context, smaller text file or lower image limit.';
    else if(state.kv==='f16')note='Q8 keys with Q4 values save '+unit(p.total-g.plan(data,{...state,kv:'q8_0/q4_0'}).total)+' here.';
    else note='The F16 cache would add '+unit(g.plan(data,{...state,kv:'f16'}).total-p.total)+' at '+g.windowSize(state.ctx)+'.';
    $('limit').textContent=note;
  }
  function alternatives() {
    const ranked=data.builds.map(build=>({build,...g.plan(data,{...state,build})})).sort((a,b)=>a.total-b.total);
    const fits=ranked.filter(x=>x.fits);
    $('fitcount').textContent=fits.length+' of '+ranked.length+' fit';
    if(!$('alternatives').open)return;
    const rows=$('fits').checked?fits:ranked;
    const dom=rows.map(({build,total,left,usable})=>{
      const tr=el('tr'),th=el('th'),b=el('button',label(build));
      b.type='button';b.onclick=()=>{change({build});focusTop()};
      tr.classList.toggle('picked',build===state.build);
      th.scope='row';th.append(b);
      const remain=el('td',usable ? (left<0?'−':'')+gib(Math.abs(left)) : 'Lower cap');
      remain.classList.toggle('over',left<0||!usable);
      tr.append(th,el('td',gib(g.fileSize(build))),el('td',gib(total)),remain);
      return tr;
    });
    if(!rows.length) {
      const tr=el('tr'),cell=el('td','No file fits these settings. Try a smaller context or turn off vision.');
      cell.colSpan=4;tr.append(cell);dom.push(tr);
    }
    $('builds').replaceChildren(...dom);
  }
  function commands(p) {
    const pack=g.launch(data,state);
    $('chosen').textContent=label(state.build);
    $('download-size').textContent=gib(p.disk)+' on disk';
    $('warning').hidden=p.fits;
    $('warning').textContent=p.usable?'This plan exceeds your available RAM. Reduce the memory cost before starting the server.':'The image cap is at least as large as the whole context. Pick a smaller cap first.';
    $('files').replaceChildren(...pack.files.map(f=>{
      const li=el('li');
      li.append(el('span',({vision:'Vision',text:'Text',draft:'DFlash-2'})[f.role]),
        link(f.file.path,f.url),el('b',unit(f.file.bytes)));
      return li;
    }));
    $('downloads').textContent=pack.download;
    $('launch').textContent=pack.run;
    $('scope').textContent=state.draft?'DFlash-2 uses the official INT4 drafter, F16 draft cache and three draft tokens. Only the buffer plan was measured. Check speed and pairing support on your machine.':
      'Only the requested buffers are included. Leave room for your OS, the tokenizer, server and other processes.';
    $('probe').textContent=g.device(state);
  }
  function change(patch={},update=true) {
    state={...state,...patch};focusIndex=null;
    const p=g.plan(data,state);
    drawControls();drawResult(p);commands(p);alternatives();
    if(update) {
      try{history.replaceState(null,'','?'+g.encode(state)+(qaQuery?'&'+qaQuery:'')+location.hash)}catch{}
    }
    if(lastQuery!==g.device(state)&&$('report').value) clearReport(true);
    lastQuery=g.device(state);
  }
  function clearReport(changed=false) {
    $('report').value='';$('report-results').replaceChildren();$('report-results').hidden=true;
    $('status').textContent=changed?'The model or cache changed. Run the new check to update the report.':'';
    $('status').classList.remove('bad');
  }
  function readReport() {
    const dest=$('report-results'),msg=$('status');
    dest.replaceChildren();dest.hidden=true;msg.classList.remove('bad');
    try{
      const input=$('report').value;
      const doc=JSON.parse(input),report=DeviceReport.parse(input);
      if(report.format!=='device'||doc.repo!==state.build.repo||doc.quant!==state.build.quant||
         doc.revision!==state.build.revision||report.ctx!==state.ctx||report.kv!==state.kv||
         report.cpuMoe||report.noKV)throw Error('settings');
      const table=el('table'),head=el('thead'),titles=el('tr'),body=el('tbody');
      let anyDevice=false;
      for(const h of ['GPU layers','Pool','Weights','Context','Compute','Total'])titles.append(el('th',h));
      head.append(titles);
      for(const run of report.runs) {
        const {budgets,extra}=DeviceReport.pools(run);
        for(const row of [...budgets,...extra]){
          if(row.kind==='device')anyDevice=true;
          const tr=el('tr');
          tr.append(el('th',run.layers),el('td',row.name),
            ...['model','context','compute','self'].map(k=>el('td',row[k].toLocaleString('en-US')+' MiB')));
          body.append(tr);
        }
      }
      table.append(head,body);dest.append(table);dest.hidden=false;
      msg.textContent=(anyDevice?'Device and host plans':'CPU only. No offload device was reported')+' · text model only · vision and DFlash-2 excluded';
    }catch(error) {
      msg.classList.add('bad');
      msg.textContent=error.message==='settings'?'The settings differ. Use the command shown for this exact text file, context and KV format.':'Paste the full JSON output of the local checker.';
    }
  }
  function wire() {
    $('build').onchange=e=>change({build:data.builds.find(x=>g.id(x)===e.target.value)});
    $('draft').onchange=e=>change({draft:e.target.value==='1'});
    $('vision').onchange=e=>change({vision:e.target.value});
    $('mobile-kv').onchange=e=>change({kv:e.target.value});
    $('mobile-ctx').onchange=e=>change({ctx:Number(e.target.value)});
    for(const k of ['ctx','cap']) $(k).onchange=e=>change({[k]:Number(e.target.value)});
    for(const k of ['ram','reserve']){
      $(k).oninput=e=>{if(e.target.validity.valid&&e.target.value!=='')change({[k]:e.target.valueAsNumber})};
      $(k).onblur=()=>{$(k).value=state[k]};
    }
    $('reset').onclick=()=>change(g.defaults(data));
    $('longest').onclick=()=>{const ctx=g.longest(data,state);if(ctx)change({ctx})};
    $('plot').onpointermove=e=>{if(e.pointerType==='mouse'&&near(e)!==focusIndex){focusIndex=near(e);drawPlot()}};
    $('plot').onpointerleave=()=>{focusIndex=null;drawPlot()};
    $('plot').onclick=e=>change({ctx:data.lengths[near(e)]});
    $('compare').onclick=()=>{$('alternatives').open=true;alternatives();$('alternatives').scrollIntoView({block:'start'});$('alternatives').querySelector('summary').focus({preventScroll:true})};
    $('alternatives').ontoggle=alternatives;
    $('fits').onchange=alternatives;
    $('share').disabled=false;
    $('share').onclick=()=>copy($('share'),'https://paul-cch.github.io/which-gguf/muse-glimmer/?'+g.encode(state));
    for(const b of document.querySelectorAll('[data-copy]'))b.onclick=()=>copy(b,$(b.dataset.copy).textContent);
    $('read').onclick=readReport;
    $('clear').onclick=()=>clearReport();
    $('report').oninput=()=>{$('report-results').hidden=true;$('status').textContent=''};
    $('checks').onclick=()=>save(new Blob([g.launch(data,state).checks],{type:'text/plain'}),'SHA256SUMS');
    $('save').onclick=()=>{
      const rows=['repo,revision,quant,vision,image_cap,dflash2,context_tokens,cache_k,cache_v,model_bytes,cache_bytes,compute_bytes,vision_bytes,draft_bytes,total_bytes,usable_image_cap'];
      for(const ctx of data.lengths)for(const kv of data.caches){
        const p=g.plan(data,{...state,kv,ctx}),[k,v]=kv.split('/');
        rows.push([state.build.repo,state.build.revision,state.build.quant,state.vision,state.vision==='off'?0:state.cap,
          state.draft,ctx,k,v||k,...keys.map(t=>p[t]),p.total,p.usable].join(','));
      }
      save(new Blob([rows.join('\n')+'\n'],{type:'text/csv'}),'glimmer-memory.csv');
    };
    new ResizeObserver(drawPlot).observe($('plot'));
    window.addEventListener('popstate',()=>change(g.parse(data,location.search),false));
    document.fonts.ready.then(drawPlot);
  }
  async function read(name) {
    if(window.GLIMMER_DATA)return window.GLIMMER_DATA[name];
    const res=await fetch(name+'.json');
    if(!res.ok)throw Error('Missing '+name);
    return res.json();
  }
  async function answers() {
    const scores=await read('scores');
    const text=data.builds.find(x=>g.id(x)==='magnitudedev/IQ3_XXS');
    const label=g.projectors;
    if(!text || scores.schema!==2 || scores.image_limit!==256 || scores.cases.length!==100 ||
       Object.keys(label).some(k=>scores.memory[k].vision_bytes!==data.vision[k].total[256] ||
         scores.memory[k].file_bytes!==data.vision[k].bytes)) {
      throw Error('Different experiment');
    }
    const file=$('qa-file'),ref=$('qa-ref'),metric=$('qa-metric'),group=$('qa-group');
    for(const [key,name] of Object.entries(label)) {
      file.add(new Option(name,key));
      ref.add(new Option(name,key));
    }
    let active;
    const page='https://paul-cch.github.io/which-gguf/muse-glimmer/';
    const markers={same:'',gain:'+',loss:'−',other:'='};
    function tile(key) {
      const box=el('span',markers[key]);
      box.className='qa-tile '+key;
      return box;
    }
    function compare(e) {
      if(file.value===ref.value) {
        if(e?.target===ref) file.value=active.b;
        else ref.value=active.a;
      }
      const a=file.value,b=ref.value,k=metric.value;
      active={a,b,group:group.value,metric:k};
      const {rows,counts,result:actual}=g.answerPairs(scores,active);
      const total=rows.length,results=scores[group.value].scores;
      const tally=id=>results[id][k];
      qaQuery=g.answerQuery(active);
      if(e) {
        try{history.replaceState(null,'','?'+g.encode(state)+'&'+qaQuery+'#answers')}catch{}
      }
      $('qa-grid').replaceChildren(...actual.map(tile));
      const categories={same:'Same answer',gain:'Gained a point',loss:'Lost a point',other:'Changed, same score'};
      $('qa-key').replaceChildren(...Object.entries(categories).map(([key,title])=>{
        const line=el('div'),icon=tile(key);
        icon.setAttribute('aria-hidden','true');
        line.append(icon,el('b',String(counts[key])),el('span',title));
        return line;
      }));
      $('qa-score').replaceChildren(el('b',tally(a)+' / '+total),' for '+label[a],
        el('br'),el('b',tally(b)+' / '+total),' for '+label[b]);
      const changed=total-counts.same;
      $('qa-trade').textContent=changed+' of '+total+' answers differed. '+label[a]+' gained '+
        counts.gain+' and lost '+counts.loss+' under '+k+' scoring.';
      const capped=r=>r[a].length_limit||r[b].length_limit;
      const below=rows.filter(r=>!capped(r));
      const diff=below.filter(r=>!r[a]['matches_'+b]).length;
      $('qa-limits').textContent=counts.other+' changed without affecting the score. '+
        (below.length===total?'Neither file reached the output limit.':
          'Answers differed on '+diff+' of '+below.length+' questions where both replies stayed below 64 tokens.');
      const saved=scores.memory[b].vision_bytes-scores.memory[a].vision_bytes;
      $('qa-memory').textContent=saved===0 ?
        'Both files need '+unit(scores.memory[a].vision_bytes)+' of planned vision memory at the 256-token limit.' :
        label[a]+' uses '+unit(Math.abs(saved))+(saved>0?' less':' more')+' planned vision memory at the 256-token limit.';
      $('qa-summary').replaceChildren(...Object.keys(label).sort((x,y)=>scores.memory[x].file_bytes-scores.memory[y].file_bytes).map(id=>{
        const row=el('tr'),th=el('th',label[id]),m=scores.memory[id];
        th.scope='row';
        if(id===a||id===b)row.className='qa-selected';
        row.append(th,el('td',unit(m.file_bytes)),el('td',unit(m.vision_bytes)),el('td',gib(m.peak_kib*1024)),
          el('td',results[id].exact+' / '+total),el('td',results[id].relaxed+' / '+total),
          el('td',String(results[id].length_limit)),el('td',String(results[id].empty)));
        return row;
      }));
      $('qa-download').onclick=()=>{
        const lines=['row,group,file,reference,metric,file_correct,reference_correct,same_answer,change'];
        rows.forEach((r,i)=>lines.push([r.row,r.group,a,b,k,r[a][k],r[b][k],actual[i]==='same',actual[i]].join(',')));
        save(new Blob([lines.join('\n')+'\n'],{type:'text/csv'}),'glimmer-'+a+'-vs-'+b+'-'+group.value+'-'+k+'.csv');
      };
      $('qa-try').textContent='Plan '+label[a]+' at 4K ↑';
      $('qa-a').textContent=label[a];
      $('qa-b').textContent=label[b];
      $('qa-count').textContent='See scores for the '+changed+' changed '+(changed===1?'answer':'answers');
      $('qa-rows').hidden=!changed;
      $('qa-changes').replaceChildren(...rows.filter((r,i)=>actual[i]!=='same').map(r=>{
        const tr=el('tr'),th=el('th');
        th.scope='row';
        const source=link(String(r.row),'https://huggingface.co/datasets/HuggingFaceM4/ChartQA/viewer/default/test?row='+r.row);
        source.setAttribute('aria-label','Open ChartQA test row '+r.row+' on Hugging Face');
        source.rel='noopener noreferrer';
        th.append(source);
        tr.append(th,el('td',r.group),el('td',r[a][k]?'Right':'Wrong'),el('td',r[b][k]?'Right':'Wrong'));
        return tr;
      }));
    }
    function restore() {
      const config=g.answerView(location.search);
      file.value=config.a;ref.value=config.b;group.value=config.group;metric.value=config.metric;
      compare();
    }
    [file,ref,metric,group].forEach(control=>control.addEventListener('change',compare));
    for(const id of ['q8','q4']) {
      $('qa-'+id).onclick=e=>{
        file.value=id;
        ref.value='bf16';
        compare(e);
      };
    }
    $('qa-share').onclick=()=>copy($('qa-share'),page+'?'+qaQuery+'#answers');
    $('qa-swap').onclick=e=>{[file.value,ref.value]=[ref.value,file.value];compare(e)};
    window.addEventListener('popstate',restore);
    $('qa-try').onclick=()=>{
      change({build:text,vision:file.value,ctx:4096,cap:256,kv:'f16',draft:false},false);
      try{history.pushState(null,'','?'+g.encode(state)+'&'+qaQuery)}catch{}
      $('calculator').scrollIntoView();
      $('vision').focus({preventScroll:true});
    };
    restore();
    $('experiment').hidden=false;
  }
  async function start() {
    $('loading').hidden=false;
    data=await read('plans');
    if(data.schema!==1||data.builds?.length!==59)throw Error('Unexpected plans');
    choices();wire();$('calculator').hidden=false;
    change(g.parse(data,location.search),false);
    $('loading').hidden=true;
    answers().catch(()=>{
      $('qa-state').textContent='The interactive results could not load. The scores are available in the linked CSV.';
    });
    if(['#device','#vision-files','#answers','#details','#commands','#alternatives'].includes(location.hash)) {
      if(location.hash==='#alternatives')$('alternatives').open=true;
      $(location.hash.slice(1)).scrollIntoView();
    }
  }
  start().catch(()=>{
    $('calculator').hidden=true;$('loading').hidden=false;
    $('loading').textContent='Could not load the calculator. Reload to try again, or use the fixed memory table below.';
    const failed=el('td','The vision table needs the local plan file.');failed.colSpan=5;
    const tr=el('tr');tr.append(failed);$('vrows').replaceChildren(tr);
  });
})();
