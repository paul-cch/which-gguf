(() => {
  'use strict';
  const $ = id=>document.getElementById(id);
  const data = globalThis.GGUF_DATA;
  const Q = globalThis.TableQuery;
  const url = 'https://paul-cch.github.io/which-gguf/data/';
  const repo = 'https://huggingface.co/datasets/paulccg/which-gguf';
  const offline = !!$('packed');
  const int = n=>n.toLocaleString('en-US');
  const size = n=>n>=1e6 ? (n/1e6).toFixed(2)+' MB' : (n/1e3).toFixed(1)+' kB';
  const onSmallScreen = matchMedia('(max-width:860px)');
  const showValue = (x,pretty) => x==null?'null':typeof x==='object'?JSON.stringify(x,null,pretty?2:0):String(x);
  const element = (tag,text,cls) => {
    const n=document.createElement(tag);
    if (text!=null) n.textContent=text;
    if (cls) n.className=cls;
    return n;
  };
  function button(text,click,cls) {
    const n=element('button',text,cls);
    n.type='button';
    n.onclick=click;
    return n;
  }
  function actionLink(text,href) {
    const n=element('a',text);
    n.href=href;
    return n;
  }
  let state,meta,fields,rows,file,worker,controller,token=0,limit,timer,selected;
  let readerURL;
  let cache;
  let busy=false;
  const canStart=data && Q && typeof Worker==='function' && crypto.subtle;
  if (!canStart) {
    $('startup').textContent='This browser needs Web Workers and Web Crypto. You can still download the ZIP above.';
    return;
  }
  function notify(message) {
    clearTimeout(timer);
    const parent=document.querySelector('dialog[open] .dialogBody') || document.body;
    const toast=$('toast');
    parent.append(toast);
    toast.textContent=message;
    toast.hidden=false;
    timer=setTimeout(()=>{toast.hidden=true;},3100);
  }
  function save(blob,name) {
    const a=actionLink('',URL.createObjectURL(blob));
    a.download=name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  }
  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      notify('Copied.');
    } catch {
      $('manualText').value=text;
      $('manual').showModal();
      $('manualText').select();
    }
  }

  function browse(open) {
    $('catalog').classList.toggle('expanded',open);
    $('toggle').setAttribute('aria-expanded',String(open));
    $('toggle').textContent=open?'Close list':'Find a table';
    if (open) $('search').focus();
  }
  function list() {
    const words=$('search').value.toLowerCase().split(/\s+/).filter(Boolean);
    const items=data.tables.filter(t=>{
      const text=[t.id,t.path,t.group,t.title,t.detail,...Object.keys(t.fields)].join(' ').toLowerCase();
      return words.every(w=>text.includes(w));
    });
    let group='';
    $('choices').replaceChildren();
    $('tableCount').textContent=String(items.length);
    $('none').hidden=!!items.length;
    for (const t of items) {
      if (group!==t.group) {
        $('choices').append(element('h3',t.group));
        group=t.group;
      }
      const choice=button(null,()=>{
        browse(false);
        show({table:t.id,filters:[]},true);
        if (onSmallScreen.matches) $('results').focus();
      });
      choice.dataset.table=t.id;
      choice.append(element('span',t.title),element('small',int(t.rows)));
      choice.title=t.id+' · '+int(t.rows)+' rows';
      choice.setAttribute('aria-current',String(t.id===meta?.id));
      $('choices').append(choice);
    }
  }
  function highlight(jump) {
    for (const c of $('choices').querySelectorAll('button')) {
      const current=c.dataset.table===meta.id;
      c.setAttribute('aria-current',String(current));
      if (jump && current) {
        const panel=$('choices'), ref=panel.getBoundingClientRect(), box=c.getBoundingClientRect();
        if (box.bottom>ref.bottom || box.top<ref.top) panel.scrollTop+=box.top-ref.top-ref.height/3;
      }
    }
    const selected=Q.presetFor(state);
    for(const n of $('examples').querySelectorAll('button')) n.setAttribute('aria-pressed',String(n.dataset.example===selected?.id));
    $('description').textContent=selected?.note || meta.detail;
    if (meta.id.startsWith('three_codes')) {
      $('description').append(' Powered by Loyal Puli 1.5 by ',actionLink('Loyal','https://loyal.ai'),'.');
    }
  }
  function updateSource() {
    $('value').setAttribute('aria-describedby','units');
    $('group').textContent=meta.group+'  /  '+meta.id+'  ·  '+int(meta.rows)+' rows';
    $('name').textContent=meta.title;
    $('caption').textContent=meta.title+' from '+meta.path;
    $('hubFile').href=repo+'/blob/'+data.hub+'/'+meta.path;
    $('hubTable').href=repo+'/viewer/'+meta.id+'/'+meta.split;
    $('githubFile').href=Q.rawURL(meta);
    $('provenance').textContent=meta.path+' · '+int(meta.size)+' bytes · '+meta.split+' split. '+meta.detail+' '+
      (offline?'This file is inside the offline browser.':'The browser checks this release file against its SHA-256. The Hub links open the current dataset.')+
      ' The reader checks SHA-256 before opening it. Row numbers start at zero.';
    $('digest').textContent='SHA-256  '+meta.sha256;
    $('save').title='Save the original table with all rows and columns ('+size(meta.size)+')';
    $('source').open=false;
    $('field').replaceChildren(...Object.keys(meta.fields).map(k=>new Option(k,k)));
    options();
  }
  function sync() {
    if (location.protocol==='file:') {
      // Keep local visits offline and use the explicit copy action to share a public link.
      return;
    }
    try {history.replaceState(null,'',location.pathname+Q.toHash(state));} catch {}
  }

  function options() {
    const key=$('field').value;
    $('op').replaceChildren(...Q.operators(meta.fields[key]).map(op=>new Option(Q.ops[op],op)));
    $('value').value='';
    $('bool').value='true';
    inputKind();
  }
  function inputKind() {
    const kind=meta.fields[$('field').value];
    const hide=['empty','filled'].includes($('op').value);
    $('validation').hidden=true;
    $('boolField').hidden=hide || kind!=='boolean';
    $('textField').hidden=hide || kind==='boolean';
    $('value').placeholder={integer:'Whole number',number:'Number',text:'Enter text'}[kind]||'';
    const field=$('field').value;
    const unit=/_bytes$|_mib$/.test(field)?'Try 12 GiB or 512 MiB. A plain number uses the column’s unit.':
      /tokens$|^context$/.test(field)?'Try 32K for 32,768 tokens.':'';
    $('units').hidden=hide||kind!=='integer'||!unit;
    $('units').textContent=unit;
    $('value').inputMode=!$('units').hidden?'text':kind==='integer'?'numeric':kind==='number'?'decimal':'text';
  }
  function toggleFilter(open) {
    $('filters').hidden=!open;
    $('add').setAttribute('aria-expanded',String(open));
    $('validation').hidden=true;
    if(open) $('field').focus();
  }
  function editFilter(i) {
    const [field,op,v]=state.filters[i];
    $('field').value=field;
    options();
    $('op').value=op;
    inputKind();
    if (!$('boolField').hidden) $('bool').value=v;
    else $('value').value=meta.fields[field]==='integer'?Q.readable(field,v):v;
    $('filters').dataset.edit=String(i);
    toggleFilter(true);
    if (!$('textField').hidden) $('value').select();
  }
  function chip(label,remove,edit) {
    const group=element('span',null,'pair');
    const display=edit?button(label,edit,'chip'):element('span',label,'chip sort');
    if(edit) display.title='Edit '+label;
    const cross=button('×',remove,'chip remove'+(edit?'':' sort'));
    cross.setAttribute('aria-label','Remove '+label);
    group.append(display,cross);
    return group;
  }
  function chips() {
    const zone=$('chips');
    zone.replaceChildren();
    state.filters.forEach(([key,op,value],i)=>{
      const display=meta.fields[key]==='integer'?Q.readable(key,value):value;
      const label=key+' '+({eq:'=',ne:'≠',contains:'contains'}[op]||Q.ops[op])+(value?' '+display:'');
      zone.append(chip(label,()=>change({filters:state.filters.filter((_,j)=>i!==j)}),()=>editFilter(i)));
    });
    if (state.sort) zone.append(chip(state.sort+(state.desc?' ↓':' ↑'),()=>change({sort:'',desc:false})));
    const add=button('+ Filter',()=>{
      if (!$('filters').hidden && !$('filters').dataset.edit) return toggleFilter(false);
      delete $('filters').dataset.edit;
      options();
      toggleFilter(true);
    });
    add.id='add';
    add.disabled=state.filters.length>=Q.maxFilters;
    add.setAttribute('aria-controls','filters');
    zone.append(add);
    if(state.filters.length || state.sort) zone.append(button('Reset',reset,'plain'));
    toggleFilter(false);
  }
  function submit(e) {
    e.preventDefault();
    const raw=[$('field').value,$('op').value,$('boolField').hidden?$('value').value:$('bool').value];
    try {
      Q.parseFilter(meta,raw);
      const next=[...state.filters];
      const index=$('filters').dataset.edit;
      if(index===undefined)next.push(raw);
      else next[Number(index)]=raw;
      change({filters:next});
      $('add').focus();
    } catch(error) {
      $('validation').textContent=error.message;
      $('validation').hidden=false;
    }
  }

  function record(row) {
    selected=row;
    $('recordTitle').textContent=meta.title+' · Row '+int(row.index);
    $('values').replaceChildren();
    for(const key of Object.keys(meta.fields)) {
      const pair=element('div');
      const value=row.values[key];
      pair.append(element('dt',key),element('dd',typeof value==='string'?JSON.stringify(value):showValue(value,true)));
      $('values').append(pair);
    }
    $('record').showModal();
    $('record').scrollTop=0;
  }
  function columns(keys) {
    $('checks').replaceChildren();
    for (const [k,type] of Object.entries(meta.fields)) {
      const label=element('label');
      const box=element('input');
      box.type='checkbox';
      box.checked=keys.includes(k);
      box.value=k;
      box.onchange=checkSelection;
      label.title=k+' · '+type;
      label.append(box,element('span',k));
      $('checks').append(label);
    }
    checkSelection();
  }
  function visible() {
    return [...$('checks').querySelectorAll('input:checked')].map(e=>e.value);
  }
  function checkSelection() {
    const n=visible().length;
    $('applyColumns').disabled=!n;
    $('applyColumns').textContent='Show '+n+' column'+(n===1?'':'s');
  }
  function suggested() {return Object.keys(meta.fields).slice(0,meta.visible);}
  function grid() {
    const top=element('tr');
    const indexLabel=element('th','Row');
    indexLabel.title='Zero-based position in the Parquet file';
    indexLabel.scope='col';
    top.append(indexLabel);
    for(const key of fields) {
      const th=element('th');
      th.scope='col';
      const kind=meta.fields[key];
      if (kind==='number' || kind==='integer') th.className='number';
      if (kind==='list') th.textContent=key;
      else {
        const current=key===state.sort;
        const sort=button(key,()=>{
          const next=current&&state.desc?'':key;
          change({sort:next,desc:current&&!state.desc});
        });
        if (current) th.setAttribute('aria-sort',state.desc?'descending':'ascending');
        sort.title=current && state.desc?'Remove sorting':current?'Sort descending':'Sort ascending';
        const mark=element('span',current?(state.desc?'↓':'↑'):'↕');
        mark.setAttribute('aria-hidden','true');
        sort.append(mark);
        th.append(sort);
      }
      top.append(th);
    }
    $('grid').classList.toggle('has-model',fields[0]==='model');
    $('columns').textContent='Columns ('+fields.length+')';
    $('head').replaceChildren(top);
    const body=document.createDocumentFragment();
    for(const row of rows) {
      const tr=element('tr');
      const first=element('td');
      const open=button(int(row.index),null);
      open.setAttribute('aria-label','View row '+int(row.index));
      first.append(open);
      tr.append(first);
      tr.onclick=()=>record(row);
      for(const field of fields) {
        const value=row.values[field];
        const shown=typeof value==='number'&&Number.isInteger(value)?int(value):showValue(value,false);
        const td=element('td',shown,value==null?'null':typeof value==='number'?'number':'');
        td.title=showValue(value,true);
        tr.append(td);
      }
      body.append(tr);
    }
    $('body').replaceChildren(body);
  }
  function render(result) {
    rows=result.rows;
    limit=result.pages;
    state.page=result.page;
    sync();
    const total=result.total;
    $('count').replaceChildren(element('strong',int(total)),document.createTextNode(
      (state.filters.length?' of '+int(meta.rows):'')+' rows'));
    $('previous').disabled=state.page===1;
    $('next').disabled=state.page===limit;
    $('page').value=String(state.page);
    $('page').disabled=limit===1;
    $('pages').textContent='of '+int(limit);
    $('hint').textContent=total>5000?'Use SQL for all matches. JSONL saves this page.':'Select a row number for the full record.';
    const current=total>5000;
    $('export').dataset.page=String(current);
    $('export').querySelector('span').textContent=current?'Page JSONL':'JSONL';
    $('export').title=current?'Download this page as JSON Lines':'Download all '+int(total)+' matching rows as JSON Lines';
    $('export').disabled=!total;
    $('save').disabled=false;
    $('columns').disabled=false;
    $('empty').hidden=total>0;
    $('grid').hidden=false;
    $('paging').hidden=!total;
    grid();
    $('grid').scrollTop=0;
  }

  function readBase64(id) {
    const raw=atob($(id).textContent.trim());
    const b=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++) b[i]=raw.charCodeAt(i);
    return b.buffer;
  }
  async function source(item,signal) {
    if(cache?.id===item.id) return cache.file;
    let bytes;
    if (offline) {
      bytes=readBase64('file-'+item.id);
    } else {
      const response=await fetch(Q.rawURL(item),{signal,credentials:'omit',referrerPolicy:'no-referrer',redirect:'error'});
      if (!response.ok) throw Error('Could not read the pinned file.');
      bytes=await response.arrayBuffer();
    }
    if (bytes.byteLength!==item.size) throw Error('The table has an unexpected size.');
    const sum=await crypto.subtle.digest('SHA-256',bytes);
    const actual=Array.from(new Uint8Array(sum),v=>v.toString(16).padStart(2,'0')).join('');
    if (actual!==item.sha256) throw Error('The table did not match its checksum.');
    if (!signal.aborted) cache={id:item.id,file:bytes};
    return bytes;
  }
  function stop() {
    if (controller) controller.abort();
    if (worker) worker.terminate();
    worker=null;
    busy=false;
  }
  function working(on) {
    busy=on;
    $('results').setAttribute('aria-busy',String(on));
    if (on) {
      for (const id of ['previous','next','page','columns','export','save']) $(id).disabled=true;
      $('grid').inert=true;
      $('problem').hidden=true;
    } else $('grid').inert=false;
  }
  function failed(reason) {
    stop();
    working(false);
    $('count').textContent='Table unavailable';
    $('grid').hidden=$('paging').hidden=true;
    $('problem').hidden=false;
    $('problem').replaceChildren(element('p',reason+' Try again or open the source file directly.'),
      button('Retry',()=>show(state)),document.createTextNode('  '),
      actionLink('Hugging Face file ↗',$('hubFile').href));
  }
  async function request(download=false) {
    const id=++token;
    if (busy) stop();
    working(true);
    $('count').textContent=download?'Preparing your download…':worker?'Reading rows…':'Opening '+size(meta.size)+'…';
    const message={token:id,state,download};
    try {
      if (!worker) {
        controller=new AbortController();
        const bytes=await source(meta,controller.signal);
        if (id!==token) return;
        file=bytes;
        if(!readerURL) readerURL=offline ?
          URL.createObjectURL(new Blob([readBase64('packed')],{type:'text/javascript'})):'reader.js';
        worker=new Worker(readerURL);
        worker.onerror=()=>failed('The local Parquet reader could not start.');
        worker.onmessage=({data:event})=>{
          if(event.token!==token) return;
          if(event.error) return failed(event.error);
          working(false);
          if(event.result.blob) {
            save(event.result.blob,meta.id+'-filtered.jsonl');
            render({rows,total:event.result.total,page:state.page,pages:limit});
          } else render(event.result);
        };
        message.meta=meta;
        message.file=file.slice(0);
      }
      worker.postMessage(message,message.file?[message.file]:[]);
    } catch(error) {
      if(id===token) failed(error.message || 'The table could not be opened.');
    }
  }
  function show(input,jump=false) {
    const next=Q.clean(input);
    const other=meta?.id!==next.table;
    state=next;
    if(other) {
      stop();
      file=null;
      meta=Q.tableFor(next.table);
      fields=suggested();
      rows=[];
      $('body').replaceChildren();
      $('head').replaceChildren();
      $('paging').hidden=true;
      $('grid').hidden=true;
      updateSource();
    }
    if(jump && $('search').value) {
      $('search').value='';
      list();
    }
    highlight(jump);
    chips();
    sync();
    if(other||jump) $('grid').scrollLeft=0;
    request();
  }
  function change(parts) {show({...state,page:1,...parts});}
  function reset() {show({table:meta.id,filters:[]});}
  function load() {
    for(const dialog of document.querySelectorAll('dialog[open]'))dialog.close();
    try {show(Q.fromHash(location.hash),true);}
    catch {
      show(Q.clean(Q.presets[0]),true);
      notify('Invalid link. Showing the laptop example.');
    }
  }
  function page() {
    if (busy) return;
    const n=Number($('page').value);
    if (Number.isInteger(n) && n>=1 && n<=limit && n!==state.page) return change({page:n});
    $('page').value=String(state.page);
  }
  function statement() {
    const local=$('local').checked;
    $('statement').textContent=Q.sql(state,local);
    $('sqlHint').textContent=local ?
      'Unzip which-gguf-data.zip. Run DuckDB from the folder that contains data/.' :
      'This reads the pinned GitHub file over HTTPS. DuckDB may download its httpfs extension.';
  }

  for(const sample of Q.presets) {
    const b=button(sample.label,()=>{browse(false);show(sample,true);});
    b.dataset.example=sample.id;
    $('examples').append(b);
  }
  $('skip').onclick=e=>{
    e.preventDefault();
    $('results').focus();
    $('results').scrollIntoView();
  };
  $('share').onclick=()=>copy(url+Q.toHash(state));
  $('query').onclick=()=>{statement();$('sqlBox').showModal();};
  $('local').onchange=statement;
  $('copySQL').onclick=()=>copy($('statement').textContent);
  $('copyRecord').onclick=()=>copy(JSON.stringify(selected.values,null,2));
  $('saveRecord').onclick=()=>save(new Blob([JSON.stringify(selected.values,null,2)+'\n'],{type:'application/json'}),meta.id+'-'+selected.index+'.json');
  $('toggle').onclick=()=>browse(!$('catalog').classList.contains('expanded'));
  $('search').oninput=list;
  $('field').onchange=options;
  $('op').onchange=inputKind;
  $('filters').onsubmit=submit;
  $('cancel').onclick=()=>{toggleFilter(false);$('add').focus();};
  $('previous').onclick=()=>change({page:state.page-1});
  $('next').onclick=()=>change({page:state.page+1});
  $('page').onchange=page;
  $('page').onkeydown=e=>{if(e.key==='Enter') page();};
  $('clearEmpty').onclick=reset;
  $('save').onclick=()=>save(new Blob([file],{type:'application/vnd.apache.parquet'}),meta.path.split('/').pop());
  $('export').onclick=()=>{
    if($('export').dataset.page==='true'){
      return save(new Blob(rows.map(r=>JSON.stringify(r.values)+'\n'),{type:'application/x-ndjson'}),meta.id+'-page-'+state.page+'.jsonl');
    }
    request(true);
  };
  $('columns').onclick=()=>{columns(fields);$('fieldsBox').showModal();};
  $('defaults').onclick=()=>columns(suggested());
  $('all').onclick=()=>columns(Object.keys(meta.fields));
  $('one').onclick=()=>columns(suggested().slice(0,1));
  $('applyColumns').onclick=()=>{
    fields=visible();
    $('fieldsBox').close();
    grid();
    $('grid').scrollLeft=0;
  };
  if(offline) {
    $('offline').hidden=true;
    $('local').checked=true;
    $('licenses').href=URL.createObjectURL(new Blob([readBase64('credits')],{type:'text/plain;charset=utf-8'}));
    $('licenses').download='licenses.txt';
    $('stamp').prepend('Offline copy · ');
  }
  addEventListener('hashchange',load);
  list();
  $('view').hidden=false;
  $('startup').hidden=true;
  load();
})();
