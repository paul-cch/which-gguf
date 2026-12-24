'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const Delta = GGUFDelta, Chart = GGUFChart;
  const {size,short,count,percentage} = Chart;
  const base = 'https://paul-cch.github.io/which-gguf/gguf-diff/';
  const examples = {
    nano:['NemoChonk-Nano-95B-A7B-Preview','UD-Q4_K_XL','UD-Q8_K_XL'],
    qwen:['Qwen4-35B-A3B','UD-Q4_K_XL','UD-Q5_K_XL'],
    glimmer:['Muse-Glimmer-1.5-30B','UD-IQ4_XS','UD-Q4_K_XL'],
    deepseek:['DeepSeek-V4.1-Flash-1214','UD-Q3_K_XL','UD-Q4_K_XL']
  };
  const labels={same:'Same format',changed:'Different format',shape:'Different shape',added:'Only in B',removed:'Only in A'};
  const defaultCaption='Select a band or a row below to see its tensors.';
  const itemCount=12;
  let index, model, secondModel, diff, palette, page=0, rows=[], mode='bytes', currentMap=[], block=0, entered;
  const sides={a:null,b:null};
  const offline=Boolean(window.DIFF_BUNDLE);
  const element=(tag,text,cls)=>{
    const node=document.createElement(tag);
    if (text!==undefined) node.textContent=text;
    if (cls) node.className=cls;
    return node;
  };
  const option=(text,val)=>new Option(text,val);
  const arrow=(label,href)=>{
    const a=element('a',label);
    a.href=href;a.target='_blank';a.rel='noopener noreferrer';
    return a;
  };
  function save(blob,name) {
    const a=element('a');
    a.href=URL.createObjectURL(blob);
    a.download=name;document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  }
  function swatch(type) {
    const group=element('span'),chip=element('i',undefined,'swatch');
    chip.style.background=palette.get(type)||'#c9d3cb';
    group.append(chip,type||'Absent');
    return group;
  }
  function exampleKeys(key) {
    const [name,...quants]=examples[key];
    return quants.map(q=>'unsloth/'+name+'-GGUF:'+q);
  }
  const linkable=()=>sides.a.source==='catalog' && sides.b.source==='catalog';
  function fragment(){
    if(!linkable())return '';
    const params=new URLSearchParams({a:sides.a.key,b:sides.b.key});
    const group=$('category').value;
    if(Delta.roles.some(([key])=>key===group))params.set('group',group);
    return '#'+params;
  }
  function updateAddress(){
    const hash=location.protocol==='file:'?'':fragment();
    if(location.hash===hash && !location.search)return;
    try { history.replaceState(null,'',location.pathname+hash); }
    catch { /* Link copying still works in sandboxed browser frames. */ }
  }
  function pair(a,b,group='') {
    const first=index.builds.get(a), second=index.builds.get(b);
    if (!first || !second) return false;
    model=first.model;
    secondModel=second.model;
    sides.a=index.open(a);sides.b=index.open(b);
    render(group);
    return true;
  }
  function address() {
    const p=new URLSearchParams(location.hash.slice(1));
    if (p.has('a') && p.has('b') && pair(p.get('a'),p.get('b'),p.get('group'))) {
      if($('category').value)showDirectory();
      return;
    }
    pair(...exampleKeys('nano'));
    if (p.has('a') || p.has('b')) $('notice').textContent='That pair is unavailable in this snapshot. Showing Nano instead.';
  }
  function selectModel() {
    const group=index.models.get($('model').value);
    const first=group.find(b=>b.quant==='Q4_K_M') || group.find(b=>b.quant==='UD-Q4_K_XL') || group[0];
    if($('second-model').value && $('second-model').value!==first.model) {
      model=first.model;sides.a=index.open(first.key);render();return;
    }
    const other=group.find(b=>b.quant==='Q8_0' && b.key!==first.key) || group.find(b=>b.bytes>first.bytes) || group[0];
    pair(first.key,other.key);
  }
  function chooseSecond(){
    secondModel=$('second-model').value||model;
    const list=index.models.get(secondModel);
    const best=list.find(b=>b.quant===sides.a.quant && b.key!==sides.a.key) ||
      list.find(b=>b.quant==='Q4_K_M' && b.key!==sides.a.key) ||
      list.find(b=>b.quant==='UD-Q4_K_XL' && b.key!==sides.a.key) ||
      list.find(b=>b.key!==sides.a.key) || list[0];
    sides.b=index.open(best.key);render();
  }
  function displayChoice(side) {
    const b=sides[side],list=index.models.get(side==='a'?model:secondModel),sel=$(side),extra=$(side+'-extra');
    const owners=new Set(list.map(f=>f.repo.split('/')[0]));
    const full=owners.size<new Set(list.map(f=>f.repo)).size;
    const options=list.map(f=>option((full?f.repo:f.repo.split('/')[0])+'  /  '+f.quant+'  ·  '+size(f.bytes),f.key));
    if (b.source!=='catalog') options.unshift(option(b.display+' · '+size(b.bytes),'custom'));
    sel.replaceChildren(...options);sel.value=b.key||'custom';
    extra.replaceChildren(element('span',count(b.tensors.size)+' tensors · '+b.files.length+(b.files.length===1?' file':' files')));
    if (b.repo) {
      extra.append(arrow('Hub ↗',GGUFInput.publicURL({repo:b.repo,revision:b.revision,path:b.files[0].path})));
      if (b.source==='catalog') extra.append(arrow('Plan RAM ↗','https://paul-cch.github.io/which-gguf/#'+new URLSearchParams({repo:b.repo,quant:b.quant})));
    } else extra.append(element('span','Private · local'));
  }
  function reading(d) {
    const fraction=percentage(d.changed,d.matched);
    if (!d.matched) return 'No tensors share both a name and a shape.';
    if (!d.changed) return 'Every matching tensor keeps its storage type.';
    return fraction+' of '+(d.full?'the':'matched')+' values change storage type.';
  }
  function transfer(){
    const {a,b}=sides, panel=$('transfer');
    panel.hidden=!linkable();
    $('parts').replaceChildren();
    for (const id of ['shared-files','new-files','cli','cli-notice'])$(id).replaceChildren();
    if(panel.hidden){panel.open=false;return;}
    const known=new Map(a.files.map((file,i)=>[file.sha,i+1]));
    let reused=0, matches=0;
    for(const file of b.files){
      const part=known.get(file.sha);
      if(part){reused+=file.bytes;matches++;}
      const line=element('div',undefined,'file-item');
      const href=GGUFInput.publicURL({repo:b.repo,revision:b.revision,path:file.path});
      const link=arrow(file.path.split('/').pop(),href);
      link.title=file.path+' · SHA-256 '+file.sha;
      const note=element('span',part?'Same as A part '+part:'Only in B',part?'reuse':'');
      line.append(link,element('span',size(file.bytes)),note);
      $('parts').append(line);
    }
    const added=b.bytes-reused;
    $('new-files').textContent=added?size(added)+' in files unique to B':'All files in B match A';
    $('new-files').title=count(added)+' bytes';
    $('shared-files').textContent=matches?
      matches+(matches===1?' file in B matches':' files in B match')+' A by SHA-256 ('+size(reused)+'). Identical files can have different names.':
      'No complete files match by SHA-256. A small size difference can still mean a full download.';
    $('shared-files').title=count(reused)+' bytes in identical files';
  }
  function terminal(group){
    const {a,b}=sides;
    $('cli-notice').replaceChildren();
    if(!linkable())return;
    const key=/^[A-Za-z0-9_][A-Za-z0-9_.-]*\/[A-Za-z0-9_.-]+:[A-Za-z0-9_][A-Za-z0-9_.-]*$/;
    const safe=key.test(a.key)&&key.test(b.key)&&(!group||Delta.roles.some(([id])=>id===group));
    $('cli').textContent=safe?'hf gguf diff '+a.key+' '+(a.repo===b.repo?b.quant:b.key)+(group?' --group '+group:''):'No CLI command for this pair.';
    $('copy-cli').hidden=!safe;
  }
  function render(group='') {
    const {a,b}=sides;
    diff=Delta.compare(a,b);palette=Chart.colors(diff);
    $('model').value=model;
    $('second-model').value=secondModel===model?'':secondModel;
    const total=index.models.get(model).length;
    $('catalog-note').textContent=total+(total===1?' build · add a file to compare':' catalog builds');
    for (const k of ['a','b']) displayChoice(k);
    for(const button of document.querySelectorAll('[data-example]')) {
      const pair=exampleKeys(button.dataset.example);
      button.setAttribute('aria-pressed',String(pair[0]===a.key && pair[1]===b.key));
    }
    const warnings=[];
    if(a.key && a.key===b.key) warnings.push('Both sides show the same build. Choose a different file on either side.');
    if(linkable() && model!==secondModel) warnings.push('These are different models. Equal tensor shapes do not imply equal weights or functions.');
    if(a.arch && b.arch && a.arch!==b.arch) warnings.push('The architectures differ. Shared tensor names may have different meanings.');
    if(!diff.full) warnings.push('Some tensors have different shapes or appear on only one side. The percentage uses matching shapes only.');
    else if (!linkable()) warnings.push('Only names and shapes are matched. Confirm that these files represent the same model.');
    $('caution').hidden=!warnings.length;
    $('caution').textContent=warnings.join(' ');
    $('difference').textContent=size(diff.delta,true);
    $('difference').title=count(diff.delta)+' bytes';
    $('explanation').textContent=reading(diff);
    $('footing').textContent=diff.matched ? short(diff.changed)+' of '+short(diff.matched)+' values · '+count(diff.counts.changed)+' of '+count(diff.counts.changed+diff.counts.same)+' matched tensors.' : 'Compare two versions of the same model to isolate storage changes.';
    $('source-note').textContent=linkable() ? 'Catalog · '+index.snapshot+' · Header data only' : 'Custom files · Links disabled · CSV omits paths';
    $('notice').replaceChildren();
    $('link').hidden=!linkable();
    $('picture').hidden=!linkable();
    $('coverage').textContent=count(diff.counts.same)+' tensors keep their format. '+count(diff.counts.changed)+' change format. '+(diff.full?'All names and shapes match.':count(diff.counts.shape)+' change shape, '+count(diff.counts.removed)+' only in A, '+count(diff.counts.added)+' only in B.');
    $('tool').hidden=false;
    $('status').hidden=true;
    chart();breakdown();mapChoices();filterChoices(group);transfer();
    $('search').value='';
    if(group && [...$('category').options].some(opt=>opt.value===group))$('category').value=group;
    filter();
  }
  function chart() {
    if(!diff)return;
    $('bytes').setAttribute('aria-pressed',String(mode==='bytes'));
    $('values').setAttribute('aria-pressed',String(mode==='values'));
    const width=Math.max(205,Math.floor($('flow').getBoundingClientRect().width));
    const notify=s=>$('flow-caption').textContent=s||defaultCaption;
    notify('');
    $('flow').replaceChildren(Chart.diagram(diff,mode,palette,width,notify,filterBy));
  }
  function number(delta) {
    const cell=element('td',size(delta,true),delta===0?'zero':delta>0?'more':'less');
    cell.title=count(delta)+' bytes';
    return cell;
  }
  function breakdown() {
    const table=$('changes');table.replaceChildren();
    for(const g of diff.changes) {
      const tr=element('tr'),cell=element('td'),button=element('button',undefined,'transitions');
      button.append(swatch(g.from),element('span','→','arrow'),swatch(g.to));
      if(g.status==='shape') button.append(element('span','Shape changed','note'));
      button.append(element('span',' · '+labels[g.status]+', inspect '+count(g.count)+' tensors','sr'));
      button.addEventListener('click',()=>filterBy(g.id));
      cell.append(button);
      const values=g.fromElements===g.toElements?short(g.fromElements):g.status==='shape'?'Varies':short(g.fromElements||g.toElements);
      const value=element('td',values);
      value.title='A · '+count(g.fromElements)+' / B · '+count(g.toElements);
      tr.append(cell,element('td',count(g.count)),value,number(g.delta));
      table.append(tr);
    }
    const totals=$('totals');totals.replaceChildren();
    for(const [text,n] of [['Headers and padding',diff.overhead],['Total difference',diff.delta]]) {
      const tr=element('tr');
      tr.append(element('td',text),element('td',''),element('td',''),number(n));
      totals.append(tr);
    }
  }

  function mapChoices() {
    const groups=new Map();
    for (const r of diff.rows) {
      const id=/^blk\.(\d+)\.(.+)$/.exec(r.name);
      if(!id)continue;
      if(!groups.has(id[2]))groups.set(id[2],{name:id[2],rows:[],effect:0,volume:0});
      const group=groups.get(id[2]);
      group.rows.push({n:Number(id[1]),r});
      if(r.status!=='same')group.effect+=Math.max(r.left?.elements||0,r.right?.elements||0);
      group.volume+=(r.left?.size||0)+(r.right?.size||0);
    }
    const options=[...groups.values()].sort((a,b)=>b.effect-a.effect || b.volume-a.volume);
    $('blocks').hidden=!options.length;
    $('matrix').replaceChildren(...options.map((g,i)=>option(g.name,i)));
    $('matrix').onchange=()=>{
      currentMap=options[Number($('matrix').value)]?.rows||[];
      currentMap.sort((a,b)=>a.n-b.n);
      drawBlocks();
    };
    $('matrix').onchange();
  }
  function drawBlocks() {
    const axis=element('div',undefined,'matrix');
    const labels=element('div',undefined,'block-labels');
    labels.append(element('span',''),element('span','A'),element('span','B'));axis.append(labels);
    const used=new Set();
    currentMap.forEach(({n,r},i)=>{
      const tile=element('button',undefined,'tile');
      const code=type=>type||'Absent';
      const text='Block '+n+' · A '+code(r.left?.type)+' · B '+code(r.right?.type);
      tile.title=text;tile.setAttribute('aria-label',text);tile.tabIndex=-1;
      const label=element('small',String(n));
      if(i%5 && currentMap.length>14)label.hidden=true;
      tile.append(label);
      for(const [t,cls] of [[r.left,'first'],[r.right,'second']]) {
        const cell=element('span',undefined,cls);
        used.add(t?.type);
        cell.style.background=palette.get(t?.type)||'#c9d3cb';
        tile.append(cell);
      }
      tile.onclick=()=>selectBlock(i);
      tile.onkeydown=e=>{
        const target={ArrowLeft:i-1,ArrowRight:i+1,Home:0,End:currentMap.length-1}[e.key];
        if(target===undefined)return;
        e.preventDefault();selectBlock(target,true);
      };
      axis.append(tile);
    });
    $('strip').replaceChildren(axis);
    $('key').replaceChildren(...[...used].map(type=>{
      const el=swatch(type);el.className='legend';return el;
    }));
    selectBlock(Math.max(0,currentMap.findIndex(x=>x.r.status!=='same')));
  }
  function selectBlock(i,focus=false) {
    if(!currentMap.length)return;
    block=Math.max(0,Math.min(currentMap.length-1,i));
    const {n,r}=currentMap[block];
    const el=$('strip'),tiles=el.querySelectorAll('button');
    for(const tile of tiles) {
      tile.tabIndex=-1;tile.setAttribute('aria-pressed','false');
    }
    const active=tiles[block];
    active.tabIndex=0;active.setAttribute('aria-pressed','true');
    const outer=el.getBoundingClientRect(),pos=active.getBoundingClientRect();
    if(pos.left<outer.left+2 || pos.right>outer.right-2)el.scrollLeft+=pos.left-outer.left-outer.width/2;
    if(focus)active.focus({preventScroll:true});
    $('block-readout').textContent='Block '+n+' · '+(r.left?.type||'Absent')+' → '+(r.right?.type||'Absent')+' · '+size(r.delta,true);
    $('prev-block').disabled=block===0;$('next-block').disabled=block===currentMap.length-1;
  }
  function filterChoices(requested) {
    const relevant=new Set(diff.rows.map(r=>r.category));
    $('experts').hidden=!relevant.has('experts');
    if(requested)relevant.add(requested);
    $('category').replaceChildren(option('All tensors',''),...Delta.roles.filter(([key])=>relevant.has(key)).map(([key,title])=>option(title,key)));
    const main=Object.entries(labels).filter(([key])=>diff.counts[key]).map(([key,text])=>option(text,key));
    const group=element('optgroup');group.label='Storage types';
    group.append(...diff.changes.map(g=>option((g.from||'Absent')+' → '+(g.to||'Absent')+(g.status==='shape'?' · shape':''),g.id)));
    $('filter').replaceChildren(option('All comparisons',''),...main,group);
  }
  function groupSummary(){
    const summary=$('group-summary');
    summary.replaceChildren();
    const selected=$('category').value;
    summary.hidden=!selected||!rows.length;
    if(summary.hidden)return;
    const header=element('div',undefined,'between');
    header.append(element('h3',$('category').selectedOptions[0].textContent));
    if(linkable()){
      const link=element('button','Copy group link','text-btn');
      link.onclick=()=>copyLink($('group-notice'));
      header.append(link);
    }
    summary.append(header);
    for(const [letter,side,field] of [['A',sides.a,'left'],['B',sides.b,'right']]){
      const types=new Map();
      let total=0,elements=0,bytes=0;
      for(const row of rows){
        const t=row[field];
        if(!t)continue;
        const entry=types.get(t.type)||{count:0,elements:0,bytes:0};
        entry.count++;entry.elements+=t.elements;entry.bytes+=t.size;
        types.set(t.type,entry);
        total++;elements+=t.elements;bytes+=t.size;
      }
      const line=element('div',undefined,'group-row');
      const name=element('strong',undefined,'group-name');
      name.append(element('span',letter,'tag'),side.quant|| (side.source==='local'?'Local GGUF':'Hub file'));
      const stats=element('span',count(total)+(total===1?' tensor':' tensors')+' · '+short(elements)+' values · '+size(bytes),'note');
      stats.title=count(elements)+' values · '+count(bytes)+' bytes';
      const formats=element('div',undefined,'type-counts');
      for(const [type,info] of [...types].sort((a,b)=>b[1].count-a[1].count||a[0].localeCompare(b[0]))){
        const item=element('span');
        const text=count(info.elements)+' values · '+count(info.bytes)+' bytes';
        item.append(swatch(type),' × '+count(info.count),element('span',', '+text,'sr'));
        item.title=text;
        formats.append(item);
      }
      line.append(name,stats,formats);
      summary.append(line);
    }
    if($('search').value.trim()||$('filter').value){
      summary.append(element('p','Counts reflect the current filters. Links include the full group only.','note'));
    }
  }
  function filter() {
    const term=$('search').value.toLowerCase().trim(),group=$('category').value,status=$('filter').value;
    rows=diff.rows.filter(r=>(!term||r.name.toLowerCase().includes(term)) && (!group||group===r.category) &&
      (!status||status===r.id||status===r.status));
    page=0;
    $('matched').textContent=count(rows.length)+' of '+count(diff.rows.length)+' tensors';
    $('filtered-csv').disabled=!rows.length;
    $('notice').replaceChildren();$('group-notice').replaceChildren();
    updateAddress();groupSummary();directory();terminal(group);
  }
  function clear(){
    for(const id of ['search','filter','category'])$(id).value='';
    filter();
  }
  function filterBy(id) {
    $('search').value='';$('category').value='';$('filter').value=id;filter();
    showDirectory('filter');
  }
  function showDirectory(focus){
    $('tensors').scrollIntoView({block:'start'});
    if(focus)$(focus).focus({preventScroll:true});
  }
  async function copyLink(notice) {
    if(!linkable())return;
    const link=base+fragment();
    try{
      await navigator.clipboard.writeText(link);
      if(base+fragment()===link)notice.textContent='Comparison link copied.';
    } catch {
      if(base+fragment()===link)notice.replaceChildren('Copy this link · ',arrow(link,link));
    }
  }
  function directory() {
    const table=$('directory');
    table.replaceChildren();
    for(const r of rows.slice(page*itemCount,(page+1)*itemCount)) {
      const tr=element('tr'),cell=element('td'),details=element('details');
      details.append(element('summary',r.name));
      cell.append(details);tr.append(cell);
      for(const [key,t]of [['A',r.left],['B',r.right]]) {
        const text=t?t.shape.join(' × ')+' · '+count(t.elements)+' values · '+count(t.size)+' bytes · part '+t.part+' at byte '+count(t.offset):'Absent';
        details.append(element('p',key+' · '+text));
        const type=element('td',t?.type||'—');type.dataset.side=key;
        tr.append(type);
      }
      if(r.status==='shape')cell.append(element('span','Shape changed','note'));
      tr.append(number(r.delta));table.append(tr);
    }
    if(!rows.length){
      const tr=element('tr'),cell=element('td','No matching tensors. Try a shorter name or clear the filters.');
      cell.colSpan=4;tr.append(cell);table.append(tr);
    }
    const pages=Math.ceil(rows.length/itemCount);
    $('pages').hidden=pages<=1;
    $('page').textContent='Page '+(page+1)+' of '+pages;
    $('prev').disabled=page===0;
    $('next').disabled=page+1>=pages;
  }
  function changePage(delta){
    const value=page+delta;
    if(value<0||value*itemCount>=rows.length)return;
    page=value;directory();
    $('tensors').scrollIntoView({block:'start'});
    const first=$('directory').querySelector('summary');
    if(first)first.focus({preventScroll:true});
  }
  function decode(raw) {
    return Uint8Array.from(atob(raw),c=>c.charCodeAt(0));
  }
  async function loadIndex() {
    const input=offline ? new Blob([decode(window.DIFF_BUNDLE.index)]).stream() :
      (await fetch('layouts.bin',{credentials:'omit',referrerPolicy:'no-referrer'})).body;
    const raw=await new Response(input.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    if(raw.byteLength>16*1024**2)throw Error();
    if(crypto.subtle) {
      const signature=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw))).map(n=>n.toString(16).padStart(2,'0')).join('');
      if(signature!=='15bb9169b6227c6dd335848cdb7990bb214d660a06f372baf51709cf2a2f25fa')throw Error();
    }
    return Delta.index(JSON.parse(new TextDecoder().decode(raw)));
  }
  function inspect(bytes,signal) {
    const script=offline?URL.createObjectURL(new Blob([decode(window.DIFF_BUNDLE.worker)],{type:'text/javascript'})):'worker.js';
    return new Promise((ok,fail)=>{
      const worker=new Worker(script);
      const stop=message=>{clearTimeout(timer);worker.terminate();signal.removeEventListener('abort',cancel);if(message)fail(Error(message));};
      const cancel=()=>stop('Cancelled.');
      const timer=setTimeout(()=>stop('The header reader timed out. Check that the GGUFs are complete.'),45000);
      signal.addEventListener('abort',cancel,{once:true});
      worker.onmessage=({data})=>{stop(data.error);if(data.lines)ok(data.lines);};
      worker.onerror=event=>{event.preventDefault();stop('The reader could not start. Try a current browser with WebAssembly memory64 support.');};
      worker.postMessage(bytes,bytes);
    }).finally(()=>{if(offline)URL.revokeObjectURL(script);});
  }
  let controller, candidates=[];
  const dialog=$('open');
  function open(side) {
    entered=side;
    $('modal-heading').textContent='Open file '+side.toUpperCase();
    $('load-status').textContent='';
    $('files').value='';$('url').value='';$('found').hidden=true;candidates=[];
    dialog.showModal();
  }
  function pending(active){
    for(const id of ['files','url','paths','find','read'])$(id).disabled=active;
  }
  async function attempt(fn){
    if(controller)controller.abort();
    const c=controller=new AbortController();
    const limit=setTimeout(()=>{if(controller===c){
      $('load-status').textContent='The read timed out. Try opening the file locally.';c.abort();
    }},90000);
    try{
      pending(true);
      await fn(c.signal);
    } catch(e) {
      if(!c.signal.aborted) {
        $('load-status').textContent=e.name==='Error' && e.message.length<180 ? e.message :
          'Unable to read this selection. Check the files or try a local GGUF.';
      }
    } finally{
      clearTimeout(limit);
      if(controller===c){controller=null;pending(false);}
    }
  }
  async function loadFile(signal,hub) {
    const bytes=[],files=[];
    const inputs=hub?hub.files:GGUFInput.localFiles([...$('files').files]);
    for(const [i,f] of inputs.entries()){
      if(signal.aborted)return;
      $('load-status').textContent='Reading part '+(i+1)+' of '+inputs.length+'…';
      const buf=hub?await GGUFInput.prefix(hub,i,signal):
        await f.slice(0,(i?1:32)*1024**2).arrayBuffer();
      files.push({bytes:hub?f.bytes:f.size,read:buf.byteLength,path:hub?f.path:''});
      bytes.push(buf);
    }
    if(signal.aborted)return;
    $('load-status').textContent='Checking tensor shapes, split numbers and file sizes…';
    const output=await inspect(bytes,signal);
    if(signal.aborted)return;
    const actual=Delta.read(output,files);
    if(hub){
      actual.source='hub';actual.repo=hub.repo;actual.revision=hub.revision;
      actual.display=hub.repo.split('/')[0]+' / '+hub.files[0].path.split('/').pop();
    }else actual.display=inputs[0].name;
    sides[entered]=actual;
    render();
    $('notice').textContent='File '+entered.toUpperCase()+' loaded from '+(hub?'Hugging Face':'your device')+' · '+count(actual.tensors.size)+' tensors.';
    dialog.close();
    $(entered).focus();
  }
  function lookup(e) {
    e.preventDefault();
    $('found').hidden=true;
    attempt(async signal=>{
      $('load-status').textContent='Checking the public file list…';
      const query=GGUFInput.parseLink($('url').value);
      const result=await GGUFInput.fetchManifest(query,signal);
      if(signal.aborted)return;
      candidates=result;
      $('paths').replaceChildren(...result.map((item,i)=>option(item.files[0].path+' · '+size(item.files.reduce((n,f)=>n+f.bytes,0)),i)));
      $('found').hidden=false;
      $('load-status').textContent=result.length===1?'One complete file set found. Select Read headers to compare.':result.length+' complete file sets found. Select one to read its headers.';
    });
  }
  function actions(){
    for(const b of document.querySelectorAll('[data-example]')) b.onclick=()=>pair(...exampleKeys(b.dataset.example));
    for(const b of document.querySelectorAll('[data-open]')) b.onclick=()=>open(b.dataset.open);
    $('model').onchange=selectModel;
    $('second-model').onchange=chooseSecond;
    for(const side of ['a','b'])$(side).onchange=()=>{
      const key=$(side).value;
      if(index.builds.has(key)){sides[side]=index.open(key);render($('category').value);}
    };
    $('swap').onclick=()=>{
      [sides.a,sides.b]=[sides.b,sides.a];
      [model,secondModel]=[secondModel,model];render($('category').value);
    };
    $('experts').onclick=()=>{
      $('category').value='experts';$('search').value='';$('filter').value='';
      filter();showDirectory('category');
    };
    for (const id of ['bytes','values'])$(id).onclick=()=>{mode=id;chart();};
    $('clear').onclick=clear;
    $('search').oninput=filter;
    $('filter').onchange=filter;$('category').onchange=filter;
    $('prev').onclick=()=>changePage(-1);$('next').onclick=()=>changePage(1);
    $('prev-block').onclick=()=>selectBlock(block-1);$('next-block').onclick=()=>selectBlock(block+1);
    $('link').onclick=()=>copyLink($('notice'));
    $('copy-cli').onclick=async()=>{
      if(!linkable()||$('copy-cli').hidden)return;
      const command=$('cli').textContent;
      try{
        await navigator.clipboard.writeText(command);
        if(command===$('cli').textContent)$('cli-notice').textContent='Command copied.';
      }catch{
        if(command===$('cli').textContent)$('cli-notice').textContent='Select the command above to copy it.';
      }
    };
    $('picture').onclick=async()=>{
      if(!linkable())return;
      try{
        $('picture').disabled=true;
        const text=size(diff.delta,true)+'   ·   '+reading(diff);
        const title=model===secondModel?model:model+' → '+secondModel;
        const blob=await Chart.picture(diff,palette,title,text,'paul-cch.github.io/which-gguf/gguf-diff/');
        save(blob,'gguf-diff.png');
      }catch{$('notice').textContent='Image unavailable. You can still copy a link or save the CSV.';}
      finally{$('picture').disabled=false;}
    };
    $('filtered-csv').onclick=()=>save(new Blob([Delta.csv(rows)],{type:'text/csv;charset=utf-8'}),'gguf-diff-filtered.csv');
    $('all-csv').onclick=()=>save(new Blob([Delta.csv(diff.rows)],{type:'text/csv;charset=utf-8'}),'gguf-diff.csv');
    $('close').onclick=()=>dialog.close();
    dialog.onclose=()=>{controller?.abort();controller=null;pending(false);$('files').value='';$('url').value='';candidates=[];};
    $('files').onchange=()=>{if($('files').files.length)attempt(signal=>loadFile(signal,null));};
    $('remote').hidden=offline;
    $('lookup').onsubmit=lookup;
    $('url').oninput=()=>{$('found').hidden=true;candidates=[];$('load-status').textContent='';};
    $('read').onclick=()=>{const selected=candidates[Number($('paths').value)];if(selected)attempt(s=>loadFile(s,selected));};
    document.querySelector('a[href="#tensors"]').onclick=e=>{
      e.preventDefault();showDirectory('search');
    };
    $('deep-experts').onclick=e=>{
      if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;
      e.preventDefault();pair(...exampleKeys('deepseek'),'experts');showDirectory('category');
    };
    $('reuse-example').onclick=e=>{
      if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;
      e.preventDefault();
      const keys=new URLSearchParams($('reuse-example').hash.slice(1));
      if(pair(keys.get('a'),keys.get('b'))){
        $('transfer').open=true;$('transfer').scrollIntoView();$('transfer').querySelector('summary').focus({preventScroll:true});
      }
    };
    window.addEventListener('hashchange',()=>{
      if(!location.hash||location.hash.startsWith('#a=')||location.hash.startsWith('#b='))address();
    });
    window.addEventListener('resize',chart);
  }
  async function init() {
    try {
      index=await loadIndex();
      $('model').replaceChildren(...[...index.models.keys()].sort((a,b)=>a.localeCompare(b,'en',{numeric:true})).map(n=>option(n,n)));
      $('second-model').replaceChildren(option('Same model as A',''),...[...$('model').options].map(o=>option(o.text,o.value)));
      actions();address();
    } catch {
      $('tool').hidden=true;$('status').hidden=false;
      $('status').textContent='The tensor index could not open. Try a fresh copy in a browser with gzip stream support.';
    }
  }
  init();
})();
