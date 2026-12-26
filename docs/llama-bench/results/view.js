/* No network requests or persistent storage. Only public IDs enter links and exports. */
'use strict';
(() => {
  const $ = id=>document.getElementById(id);
  const el = (type,text,cls)=>{
    const node=document.createElement(type);
    if(text!==undefined) node.textContent=text;
    if(cls) node.className=cls;
    return node;
  };
  const set = (id,text)=>{$(id).textContent=text;};
  const link = (text,url)=>{
    const node=el('a',text);
    node.href=url;
    return node;
  };
  const click=(id,fn)=>$(id).addEventListener('click',fn);
  const select=(id,fn)=>$(id).addEventListener('change',e=>fn(e.target.value));
  const order = new Intl.Collator('en',{numeric:true,sensitivity:'base'}).compare;
  const unique = values=>[...new Set(values)].sort(order);
  const cols=['a','b'];
  let db,cur,c,toastId,lastFocus;
  const local={a:null,b:null};
  const version={a:0,b:0};
  const plain = (r,key)=>c.label(key,r[key]);
  const rate = r=>c.fmt(r.tps,2)+' ± '+c.fmt(r.sd,2);
  const rowKey=(g,r)=>plain(r,g.axis);
  const summary=g=>c.settings(g);
  const option=(name,value)=>new Option(name,String(value));
  function options(id,values,value) {
    const node=$(id);
    node.replaceChildren(...values.map(v=>Array.isArray(v)?option(v[1],v[0]):option(v,v)));
    node.value=value;
  }
  function popup(text) {
    clearTimeout(toastId);
    set('toast',text);
    toastId=setTimeout(()=>set('toast',''),3000);
  }
  function closeCopy() {
    if($('fallback').hidden) return;
    $('fallback').hidden=true;
    $('copy-text').value='';
    if(lastFocus?.isConnected) lastFocus.focus({preventScroll:true});
  }
  async function copy(text) {
    const focus=document.activeElement;
    try {
      await navigator.clipboard.writeText(text);
      popup('Copied');
    } catch {
      lastFocus=focus;
      $('fallback').hidden=false;
      $('copy-text').value=text;
      $('copy-text').focus();
      $('copy-text').select();
    }
  }
  function exportRows() {
    const blob=new Blob([c.csv(cur,db.sources[cur.a.source])],{type:'text/csv;charset=utf-8'});
    const url=URL.createObjectURL(blob), a=link('Download CSV',url);
    a.download='llama-bench-'+cur.id+'.csv';
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),20000);
  }
  function credit(source) {
    return ['Data by ',link(source.author,source.homepage),' · ',link('Original runs',source.source_url),
      ' · ',link('CC BY 4.0',source.license_url)];
  }
  function controls(p) {
    const {group:g,a,b}=p;
    const hardware=db.groups.filter(o=>o.device===g.device);
    const models=hardware.filter(o=>o.model===g.model);
    const setups=models.filter(o=>o.axis===g.axis).sort((x,y)=>order(summary(x),summary(y)));
    options('device',unique(db.groups.map(o=>o.device)),g.device);
    options('model',unique(hardware.map(o=>o.model)),g.model);
    options('axis',Object.keys(c.axes).filter(k=>models.some(o=>o.axis===k)).map(k=>[k,c.axes[k]]),g.axis);
    const concise=o=>summary(o).split(' · ').slice(0,-2).join(' · ');
    const labels=setups.map(o=>[o.id,concise(o)&&setups.filter(n=>concise(n)===concise(o)).length===1?concise(o):summary(o)]);
    options('group',labels,g.id);
    for(const k of ['model','axis','group']) $(k).disabled=$(k).length===1;
    const names=g.rows.map(r=>[r.run_id,rowKey(g,r)]);
    options('side-a',names,a.run_id);
    options('side-b',names,b.run_id);
    const count=models.reduce((sum,o)=>sum+o.rows.length*(o.rows.length-1)/2,0);
    set('context',c.fmt(count)+(count===1?' pair':' pairs')+' for this model on this hardware. '+
      'Options show only tested combinations.');
    for(const btn of document.querySelectorAll('[data-example]')) {
      btn.setAttribute('aria-pressed',String(c.examples[Number(btn.dataset.example)]===p.id));
    }
  }
  function best(candidates) {
    const {a,group:g}=cur;
    const score=o=>(o.model===g.model?16:0)+(o.axis===g.axis?8:0)+
      SpeedPairsData.axes.filter(k=>o.axis!==k && o.first[k]===a[k]).length;
    const chosen=candidates.reduce((x,y)=>score(y)>score(x)?y:x);
    return match(chosen);
  }
  function match(g) {
    if(g.axis===cur.group.axis) {
      const both=cols.map(k=>g.rows.find(r=>r[g.axis]===cur[k][g.axis]));
      if(both.every(Boolean)) return db.get(both.map(r=>r.run_id).join('.'));
    }
    const example=c.examples.find(id=>db.get(id).group===g);
    return db.get(example||g.id);
  }
  function chart(p) {
    const {group:g,a,b}=p;
    set('device-title',a.device+' / '+a.backend);
    set('model-title',a.model);
    $('weights').hidden=!a.repo;
    if(a.repo) $('weights').href='https://huggingface.co/'+a.repo+(a.revision?'/tree/'+a.revision:'');
    else $('weights').removeAttribute('href');
    set('kept',summary(g)+' · tg'+a.generation);
    set('axis-label',c.axes[g.axis]);
    const max=Math.max(...g.rows.map(r=>r.tps));
    const nodes=g.rows.map(r=>{
      const side=r===a?'A':r===b?'B':'';
      const name=rowKey(g,r);
      const button=el('button',undefined,'bar'+(side?' bar-'+side:''));
      button.dataset.key=r.run_id;
      const title=el('span',undefined,'bar-name');
      title.append(el('b',side||'·'),name);
      const bar=el('span',undefined,'track'), fill=el('span');
      fill.style.width=100*r.tps/max+'%';
      bar.append(fill);
      const value=el('span',undefined,'rate');
      value.append(el('b',c.fmt(r.tps,2)),el('span',' ± '+c.fmt(r.sd,2)));
      button.append(title,bar,value);
      const action=side==='A'?'Swap A and B.':side==='B'?'Currently B.':'Use as B.';
      button.append(el('span',' tokens per second. '+action,'sr-only'));
      button.addEventListener('click',()=>{
        if(r===b) return;
        display(r===a?db.get(b.run_id+'.'+a.run_id):db.get(a.run_id+'.'+r.run_id),true);
        const row=$('chart').querySelector('[data-key="'+r.run_id+'"]');
        row.focus({preventScroll:true});
        row.scrollIntoView({block:'nearest'});
      });
      return button;
    });
    $('chart').replaceChildren(...nodes);
    set('variation',(g.rows.length>2?'Pick a row to compare it with A. ':'')+
      'SD shows the spread of three runs.'+(a.kv==='Unreported'?' KV type unreported.':''));
    $('noisy').hidden=!(a.high_spread||b.high_spread);
    set('noisy','The standard deviation exceeds 10% of the mean for '+
      (a.high_spread&&b.high_spread?'both settings':a.high_spread?'A':'B')+'. Treat this difference with care.');
    $('byline').replaceChildren(...credit(db.sources[a.source]));
  }
  function times() {
    const tokens=Number($('tokens').value);
    $('times').replaceChildren(...cols.map(k=>{
      const duration=tokens/cur[k].tps;
      const node=el('span');
      node.append(el('b',k.toUpperCase()),c.fmt(duration,duration<10?2:1)+' s');
      return node;
    }));
  }
  function result(p) {
    const {a,b,group:g}=p;
    set('difference',c.delta(c.pct(a.tps,b.tps)));
    const from=rowKey(g,a), to=rowKey(g,b);
    const depth=r=>r.depth?c.fmt(r.depth)+' tokens':'an empty cache';
    const layers=r=>r.gpu_layers===-1?'automatic placement':r.gpu_layers+' GPU layers';
    const change={
      depth:'Starting depth went from '+depth(a)+' to '+depth(b),
      cpu_moe:'The CPU handled experts from '+b.cpu_moe+' layers instead of '+a.cpu_moe,
      kv:'The KV cache changed from '+from+' to '+to,
      gpu_layers:'The request changed from '+layers(a)+' to '+layers(b),
      quant:'The model file changed from '+from+' to '+to
    }[g.axis];
    const delta=b.tps-a.tps;
    set('description',change+'. '+
      (Math.abs(delta)<.005?'Less than 0.01 tokens/s apart.':
        'B generated '+c.fmt(Math.abs(delta),2)+(delta>0?' more':' fewer')+' tokens/s.'));
    const x=a.peak_vram_mib, y=b.peak_vram_mib;
    $('memory').hidden=g.axis==='depth'||x===null||y===null;
    if(!$('memory').hidden) {
      set('memory-change',x===y?'Same peak':c.fmt(Math.abs(y-x))+' MiB '+(y<x?'less':'more'));
      set('memory-detail',c.fmt(x)+' → '+c.fmt(y)+' MiB. Whole-device peaks over each setting, including other activity.');
    }
    times();
  }

  function sourceRows(p) {
    const {a,b,group:g}=p;
    const source=db.sources[a.source];
    const fields=[
      ['Run IDs',a.run_id+' / '+b.run_id],['Build',a.build+' · '+a.date],
      ['Backend',a.backend],['Host CPU',a.cpu],['Host RAM',a.host_ram_gib===null?null:a.host_ram_gib+' GiB'],
      ['Driver',a.driver],['Threads',a.threads],['Batch / microbatch',(a.batch??'Unknown')+' / '+(a.ubatch??'Unknown')],
      ['Flash Attention',a.flash_attention],['File loading',a.load_mode],
      ['Reported parameters',String(a.params_b)+' billion'],['Model revision',a.revision],['Generation',a.generation+' tokens × '+a.repeats],
      ...Object.keys(c.axes).map(k=>[c.axes[k],k===g.axis?plain(a,k)+' → '+plain(b,k):plain(a,k)]),
      ...(a.filename===b.filename?[['GGUF',a.filename]]:[['GGUF A',a.filename],['GGUF B',b.filename]])
    ];
    set('why','Both measurements come from '+source.author+'. The only recorded change is '+
      c.axes[g.axis].toLowerCase()+'. Each speed measures new tokens generated after filling the cache to the indicated depth.');
    $('fields').replaceChildren(...fields.flatMap(([k,v])=>[el('dt',k),el('dd',v??'Unreported')]));
    const url=name=>source.source_url.replace('/tree/','/blob/')+'/'+name.split('/').map(encodeURIComponent).join('/');
    const refs=cols.map(k=>{
      const r=p[k], node=el('p');
      node.append(el('b',k.toUpperCase()+' · '),link(r.input_file,url(r.input_file)),' · data record '+r.record);
      if(r.raw_file && r.raw_file!==r.input_file) node.append(' · ',link('Raw timings',url(r.raw_file)));
      return node;
    });
    $('references').replaceChildren(...refs);
    set('source-note',(a.timings?'We calculated means and sample SDs from the three generation times in each original file.':
      'These are published summary statistics. Individual timings were unavailable.')+
      (a.source==='advisor'?' We read CPU expert counts and system details from the notes.':'')+
      (a.peak_vram_mib!==null?' The author sampled total GPU memory with nvidia-smi every 0.4 seconds. The peak covers the whole setting and can include other depths and desktop use.':'')+
      ' Record numbers start at one, excluding CSV headers.');
  }
  function commands(p) {
    const limits=[
      'Replace the path after -m with your local file. These commands test the selected change on your setup.',
      'They use local defaults for threads and file loading.',
      p.a.backend==='CPU'?'GPU devices are disabled.':'Select the intended GPU or GPUs if the default differs.',
      p.a.kv==='Unreported'?'The source did not report the KV format, so both commands use the default.':'',
      p.a.load_mode==='mlock'?'The source locked the weights in memory. These commands leave them unlocked.':'',
      'Hardware, software versions and defaults can affect throughput.'
    ];
    set('commands-note',limits.filter(Boolean).join(' '));
    $('commands').replaceChildren(...cols.map(k=>{
      const cmd=c.command(p[k]), node=el('div'), head=el('div',undefined,'row');
      const cp=el('button','Copy '+k.toUpperCase());
      cp.addEventListener('click',()=>copy(cmd));
      head.append(el('b',k.toUpperCase()+' · '+rowKey(p.group,p[k])),cp);
      const pre=el('pre');
      pre.append(el('code',cmd));
      node.append(head,pre);
      return node;
    }));
  }
  function reset() {
    for(const k of cols) {
      version[k]++;
      local[k]=null;
      $('file-'+k).value='';
    }
    for(const id of ['local-title','local-text','local-limits','local-error','local-state']) set(id,'');
    $('clear').hidden=$('local-error').hidden=$('local-result').hidden=true;
  }
  async function read(k,file) {
    if(!file) return;
    const token=++version[k],other=k==='a'?'b':'a';
    for(const id of ['local-title','local-text','local-limits','local-error']) set(id,'');
    local[k]=null;
    $('file-'+k).value='';
    $('local-result').hidden=$('local-error').hidden=true;
    $('clear').hidden=false;
    set('local-state','Reading '+k.toUpperCase()+' locally…');
    try {
      if(!file.size||file.size>LocalPair.limit) throw Error('Use a nonempty JSON file up to 128 KiB.');
      let text;
      try { text=await file.text(); } catch {throw Error('The local file could not be read.');}
      if(token!==version[k]) return;
      local[k]=text;
      if(local[other]===null) {
        set('local-state',k.toUpperCase()+' loaded. Open '+other.toUpperCase()+' to compare.');
        return;
      }
      const res=LocalPair.compare(cur,local.a,local.b);
      set('local-state','Two reports checked in this tab.');
      set('local-title','Your B vs A · '+c.delta(c.pct(res.a.tps,res.b.tps)));
      set('local-text','A ran at '+rate(res.a)+' tokens/s and B at '+rate(res.b)+' tokens/s.');
      set('local-limits',(res.namesMatch?'The published filenames match. ':'The filenames differ from the published example. ')+
        'The reports cannot verify the weights or actual GPU placement. Values show the mean and sample SD across three runs.'+
        ([res.a,res.b].some(r=>r.sd>.1*r.tps)?' Variation exceeds 10% of the mean.':''));
      $('local-result').hidden=false;
    } catch (error) {
      if(token!==version[k]) return;
      set('local-state',local.a&&local.b?'Both files loaded. Replace either one or clear both.':'');
      set('local-error',error.message);
      $('local-error').hidden=false;
    }
  }

  function study() {
    const grid=c.matrix(db), table=el('table'), body=el('tbody'), head=el('thead'), top=el('tr');
    table.setAttribute('aria-label','Change in average generation speed with Q8_0 instead of F16, by model and cache depth');
    for(const name of ['Model',...grid.depths.map(c.short)]) {
      const col=el('th',name);
      col.scope='col';
      top.append(col);
    }
    head.append(top);
    for(const row of grid.rows) {
      const tr=el('tr'), th=el('th',row.name);
      th.scope='row';
      tr.append(th);
      for(const p of row.pairs) {
        const value=c.pct(p.a.tps,p.b.tps), label=c.percent(value);
        const tone=Math.abs(value)<2?'near':value>0?'faster':'slower';
        const cell=el('td'), btn=el('button',label,tone+(Math.abs(value)>=10?' strong':''));
        btn.dataset.pair=p.id;
        btn.setAttribute('aria-label',label+' for '+row.name+', '+c.short(p.a.depth)+' depth, Q8_0 compared with F16');
        btn.title=c.fmt(p.a.tps,2)+' → '+c.fmt(p.b.tps,2)+' tokens/s';
        btn.addEventListener('click',()=>jump(p));
        cell.append(btn);
        tr.append(cell);
      }
      body.append(tr);
    }
    table.append(head,body);
    $('tiles').replaceChildren(table);
    $('matrix-credit').replaceChildren(...credit(db.sources.ultra));
    $('authors').replaceChildren(...Object.values(db.sources).map(source=>{
      const item=el('li');
      item.append(link(source.author,source.homepage),' · ',link(source.title,source.source_url));
      return item;
    }));
    $('matrix').hidden=false;
  }
  function updateHash(value,push=false) {
    if(location.hash==='#'+value) return;
    try {
      if(push) history.pushState(null,'','#'+value);
      else history.replaceState(null,'','#'+value);
    } catch { location.hash=value; }
  }
  function display(p,save=false) {
    if(!p) return;
    if(cur?.id!==p.id) reset();
    closeCopy();
    cur=p;
    controls(p);
    chart(p);
    result(p);
    sourceRows(p);
    commands(p);
    $('summary').value=c.markdown(p,db.sources[p.a.source]);
    $('compare').hidden=false;
    $('issue').hidden=true;
    if(save) updateHash(p.id);
  }
  function jump(p) {
    display(p);
    updateHash(p.id,true);
    $('model-title').focus({preventScroll:true});
    $('compare').scrollIntoView();
  }
  function restore() {
    const key=location.hash.slice(1);
    const p=db.get(key);
    if(p||!cur||!key) display(p||db.get(c.examples[0]));
    const section=['local','matrix','method','compare','record'].includes(key);
    if(section) {
      if(['local','record'].includes(key)) $(key).open=true;
      $(key).scrollIntoView();
    }
    $('issue').hidden=!key||!!p||section;
    if(!$('issue').hidden) set('issue','This link does not identify a published pair. Choose a comparison below.');
  }
  function init() {
    c=SpeedPairs;
    db=c.build(SpeedPairsData);
    study();
    restore();
    window.addEventListener('hashchange',restore);
    for(const btn of document.querySelectorAll('[data-example]')) {
      btn.addEventListener('click',()=>jump(db.get(c.examples[Number(btn.dataset.example)])));
    }
    select('device',device=>display(best(db.groups.filter(g=>g.device===device)),true));
    select('model',model=>display(best(db.groups.filter(g=>g.device===cur.a.device&&g.model===model)),true));
    select('axis',axis=>display(best(db.groups.filter(g=>g.device===cur.a.device&&g.model===cur.a.model&&g.axis===axis)),true));
    select('group',id=>display(match(db.get(id).group),true));
    const swap=()=>display(db.get(cur.b.run_id+'.'+cur.a.run_id),true);
    click('swap',swap);
    select('side-a',id=>id===cur.b.run_id?swap():display(db.get(id+'.'+cur.b.run_id),true));
    select('side-b',id=>id===cur.a.run_id?swap():display(db.get(cur.a.run_id+'.'+id),true));
    select('tokens',times);
    click('csv',exportRows);
    click('share',()=>copy(c.link(cur)));
    click('post',()=>{
      $('sharebox').hidden=!$('sharebox').hidden;
      $('post').setAttribute('aria-expanded',String(!$('sharebox').hidden));
    });
    click('copy-md',()=>copy($('summary').value));
    click('dismiss',closeCopy);
    document.addEventListener('keydown',e=>{if(e.key==='Escape') closeCopy();});
    click('how',()=>{
      $('local').open=true;
      $('local').querySelector('summary').focus({preventScroll:true});
      $('local').scrollIntoView();
    });
    for(const event of ['dragover','drop']) {
      document.addEventListener(event,e=>{
        if(e.dataTransfer?.types.includes('Files')) e.preventDefault();
      });
    }
    for(const k of cols) {
      const area=$('open-'+k);
      area.addEventListener('dragover',e=>{
        if(!e.dataTransfer?.types.includes('Files')) return;
        e.preventDefault();
        area.classList.add('landing');
        e.dataTransfer.dropEffect='copy';
      });
      area.addEventListener('dragleave',()=>area.classList.remove('landing'));
      area.addEventListener('drop',e=>{
        e.preventDefault();
        area.classList.remove('landing');
        const files=e.dataTransfer?.files;
        if(files?.length===1) read(k,files[0]);
        else {
          reset();
          set('local-error','Drop one JSON file on A and the other on B.');
          $('local-error').hidden=false;
        }
      });
      click('open-'+k,()=>$('file-'+k).click());
      $('file-'+k).addEventListener('change',ev=>read(k,ev.target.files[0]));
    }
    click('clear',()=>{
      reset();
      $('open-a').focus();
      set('local-state','Local reports cleared.');
    });
  }
  try { init(); } catch {
    set('issue','We couldn’t open the benchmark data. Reload the page or use the dataset link above.');
    $('issue').hidden=false;
  }
})();
