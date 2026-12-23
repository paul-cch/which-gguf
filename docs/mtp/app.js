'use strict';

(async () => {
  const $ = id => document.getElementById(id);
  const el = (tag,text) => {const node=document.createElement(tag);node.textContent=text;return node;};
  const examples = {
    small:MTP.demo,
    qwen:['unsloth/Qwen4-35B-A3B-GGUF','UD-Q4_K_M'],
    gemma:['ggml-org/gemma-4-E2B-it-GGUF','Q4_0'],
    loose:['unsloth/Qwen3.8-27B-GGUF','UD-IQ1_S']
  };
  const page = 'https://paul-cch.github.io/which-gguf/mtp/';
  const number = n => n.toLocaleString('en-US');
  const units = n => (n / MTP.GiB).toFixed(2)+' GiB';
  const size = n => !n ? '0 B' : n >= MTP.GiB ? units(n) : (n / MTP.MiB).toFixed(n<MTP.MiB?3:1)+' MiB';
  const signed = n => (n<0?'−':n>0?'+':'')+size(Math.abs(n));
  const ctx = n => n/1024+'K';
  const mint = (id,text) => { $(id).textContent=text; };
  const label = src => src.repo.split('/')[0];
  const link = (x,text,url) => {
    x.textContent=text; x.href=url; x.target='_blank'; x.rel='noopener';
  };
  const select = (id,values,current) => {
    $(id).replaceChildren(...values.map(([value,text])=>new Option(text,String(value))));
    $(id).value=String(current);
  };
  let data,state,choices,enabled=true,timeout;
  const settings = () => MTP.encode(state);
  function showLink() {
    const hash = '#'+settings();
    if (location.hash!==hash && location.protocol!=='file:') {
      try {history.replaceState(null,'',hash);} catch { /* Sharing still works inside a sandboxed frame. */ }
    }
  }
  async function copy(text) {
    clearTimeout(timeout);
    let ok=false;
    try {await navigator.clipboard.writeText(text);ok=true;} catch {
      const area=el('textarea','');
      area.className='sr'; area.value=text;
      const prev=document.activeElement;
      document.body.append(area);
      try {area.select(); ok=document.execCommand('copy');} catch { /* Show the text instead. */ }
      area.remove(); prev?.focus();
    }
    const note=$('copy-feedback');
    note.textContent=ok?'Copied to clipboard':'Select and copy the text below.';
    if (!ok) {
      const area=el('textarea',text);area.readOnly=true;
      note.append(area); note.hidden=false; area.focus(); area.select();
    }
    note.hidden=false;
    timeout=setTimeout(()=>{note.hidden=true;},ok?1900:25000);
  }
  function launch() {
    const r=MTP.commands(data,state,enabled);
    if (!r) return;
    for (const [id,on] of [['enable',enabled],['disable',!enabled]]) $(id).setAttribute('aria-pressed',String(on));
    mint('command-info',enabled ? state.option.path ?
      'Pass the main file with -m and the separate draft with -md. The server finds any remaining model parts in the same folder.' :
      'Use --spec-type draft-mtp on the main file. No separate -md file is needed.' :
      'Run the same model with drafting off. This is the baseline for the memory comparison.');
    mint('title-download','Download · '+size(r.files.reduce((sum,f)=>sum+f.size,0)));
    mint('run',r.run); mint('download',r.download);
    const test=MTP.benchmark(data,state);
    $('test-speed').hidden=!enabled;
    mint('bench',enabled ? test.command : '');
    const fits=test.max <= (state.ram-state.reserve)*MTP.GiB;
    $('bench-size').classList.toggle('notice',!fits);
    mint('bench-size','The largest test plan needs '+units(test.max)+' of CPU buffers. '+
      (fits ? 'Keep extra space free for the runtime.' : 'It exceeds your budget. Free more memory before trying the test.'));
    $('files').replaceChildren(...r.files.map(f=>{
      const li=el('li',f.kind+' · '), a=el('a',''), digest=el('span',f.sha);
      link(a,f.name,f.link);
      digest.className='digest'; li.append(a,' · '+size(f.size),digest);
      return li;
    }));
  }
  function compare(focus=false) {
    const b=state.build;
    if (!state.option) return;
    const d=MTP.delta(data,state);
    const {off,on}=d;
    const budget=state.ram-state.reserve;
    const max=Math.max(off.total,on.total);
    mint('extra',signed(d.ram)); mint('disk',d.disk ? size(d.disk) : 'None');
    mint('off',units(off.total)); mint('on',units(on.total));
    $('bar-off').style.width=off.total/max*100+'%';
    $('bar-on').style.width=Math.min(off.total,on.total)/max*100+'%';
    $('bar-head').style.width=Math.max(0,d.ram)/max*100+'%';
    const ok=on.left>=0;
    $('fits').classList.toggle('over',!ok);
    mint('fits',(ok ? size(on.left)+' spare' : size(-on.left)+' over')+' · '+Number(budget.toFixed(2))+' GiB budget');
    mint('weights',signed(d.weights)); mint('state',signed(d.cache)); mint('work',signed(d.compute));
    const extra = b.architecture==='gemma4' ? 'The assistant shares the main model’s KV cache. These plans use llama-server’s default sliding window. Adding --swa-full needs more memory.' :
      'The draft has '+size(on.draftState)+' of its own context state.'+(on.rollback?' The main model also keeps rollback state.':'');
    mint('trade',extra+' The two contexts share compute space.');
    mint('sweep-note',state.kv.toUpperCase()+' target cache · Up to '+state.limit+' draft '+(state.limit===1?'token':'tokens')+
      '. Select a context to update the command.');
    const matrix=$('matrix');
    matrix.replaceChildren(...MTP.windows(data,b).map(n=>{
      const r=MTP.delta(data,{...state,ctx:n}), tr=el('tr','');
      const th=el('th',''), button=el('button',ctx(n));
      tr.dataset.selected=n===state.ctx?'yes':'no';
      button.type='button'; button.dataset.ctx=n;
      button.setAttribute('aria-pressed',String(n===state.ctx));
      button.onclick=()=>{state.ctx=n; $('ctx').value=n; compare(true);};
      th.scope='row'; th.append(button);
      const left=el('td',signed(r.on.left));
      if (r.on.left<0) left.className='negative';
      tr.append(th,el('td',units(r.off.total)),el('td',units(r.on.total)),el('td',signed(r.ram)),left);
      return tr;
    }));
    if (focus) matrix.querySelector('[aria-pressed=true]').focus({preventScroll:true});
    launch(); showLink();
  }
  function suggest() {
    const {src,build}=state;
    const similar=data.sources.filter(t=>t.name.toLowerCase()===src.name.toLowerCase())
      .sort((a,b)=>Number(b===src)-Number(a===src));
    const buttons=[];
    for (const other of similar) {
      const subset=other.builds.filter(b=>b.plans.length && b!==build &&
        (b.route!==build.route || !build.plans.length));
      const match=subset.find(b=>b.quant===build.quant) || subset.find(b=>b.quant==='Q4_K_M') ||
        subset.find(b=>b.quant==='UD-Q4_K_M') || subset[0];
      if (!match) continue;
      const button=el('button',label(other)+' · '+match.quant+' · '+MTP.labels[match.route]);
      button.type='button'; button.onclick=()=>jump(other,match);
      buttons.push(button);
    }
    $('suggest').hidden=buttons.length===0;
    $('choices').replaceChildren(...buttons);
  }
  function render() {
    const {src,build,option}=state;
    $('selection').hidden=false;
    $('answer').dataset.route=build.route;
    mint('route',MTP.labels[build.route]);
    mint('model-title',src.name+' · '+build.quant);
    const n=build.tensors;
    const reasons={
      embedded:'The model includes '+n+' tensors in prediction block '+build.layer+'. Turn on MTP without downloading another file.',
      separate:'The main file has no embedded prediction block. Choose a separate draft from the same revision. The smallest download is listed first.',
      unconfirmed:'No embedded NextN block or matching mtp- file in this revision. Check the publisher’s other releases before using draft-mtp.'
    };
    mint('reason',reasons[build.route]);
    const rejects=src.drafts.filter(d=>d.status==='missing_token_embedding');
    $('warn').hidden=!rejects.length;
    if (rejects.length) mint('warn','Skip the '+rejects.length+' files labelled “shared”. llama.cpp b13638 rejected them because token_embd.weight is missing.');
    const url='https://huggingface.co/'+src.repo+'/tree/'+src.revision;
    link($('origin'),src.repo+' ↗',url);
    mint('file-summary',size(build.bytes)+' · '+build.files.length+(build.files.length===1?' file':' parts')+' · '+src.revision.slice(0,8));
    $('draft-field').hidden=build.route!=='separate';
    if (build.route==='separate') {
      select('draft',build.plans.map(o=>{
        const file=MTP.draft({...state,option:o});
        return [o.path,size(file.bytes)+' · '+o.path];
      }),option.path);
    }
    suggest();
    $('with-plans').hidden=!option;
    if (option) {
      select('ctx',MTP.windows(data,build).map(n=>[n,ctx(n)+' tokens']),state.ctx);
      $('kv').value=state.kv; $('max').value=state.limit;
      $('ram').value=state.ram; $('reserve').value=state.reserve;
      validBudget();
      compare();
    } else {
      mint('run',''); mint('download',''); mint('bench',''); $('files').replaceChildren();
      showLink();
    }
  }
  function preferred(builds) {
    for (const q of [state?.build.quant,'Q4_K_M','UD-Q4_K_M','Q4_0','Q8_0']) {
      const same=builds.find(b=>b.quant===q);
      if (same) return same;
    }
    return builds[0];
  }
  function source(group,build) {
    if (!group || !group.builds.length) return;
    const selected=build || preferred(group.builds);
    select('quant',group.builds.map(b=>[b.quant,b.quant+' · '+MTP.labels[b.route]]),selected.quant);
    if (!state || state.src!==group.src || state.build!==selected) {
      state=MTP.choose(data,group.src,selected,state);
      enabled=true;
    }
    $('found-draft').hidden=!group.request;
    if (group.request) {
      state.option=selected.plans.find(p=>p.path===group.request.path);
      if (!state.option) throw Error('Draft and build do not match');
      enabled=true;
      mint('found-draft','Showing main files paired with '+group.request.path+'. '+
        (choices.length>1 ? 'Check the publisher and checksum before using your copy.' :
        'If your copy has a different name, check its SHA-256 below.'));
    }
    $('repo').value=group.src.repo;
    $('mismatch').hidden=true;
    render();
  }
  function search(keep=false) {
    const query=$('query').value;
    choices=MTP.find(data,query,$('filter').value);
    const count=choices.reduce((n,x)=>n+x.builds.length,0);
    mint('matches',number(count)+(count===1?' build':' builds')+' · '+number(choices.length)+(choices.length===1?' repository':' repositories'));
    $('miss').hidden=!!count; $('mismatch').hidden=true;
    $('repo').disabled=$('quant').disabled=!count;
    if (!count) {
      $('repo').replaceChildren(); $('quant').replaceChildren();
      $('found-draft').hidden=true;
      $('selection').hidden=true;
      const matches=MTP.matchingDrafts(data,query.trim());
      if (matches.length && matches.every(d=>d.file.status==='missing_token_embedding')) {
        mint('miss','This draft is missing token_embd.weight. llama.cpp b13638 rejected it. Try a draft without “shared” in its name.');
        return;
      }
      if (matches.length) {
        mint('miss','This draft has no matching builds under the selected filter. Choose All files.');
        return;
      }
      if (MTP.hubFile(query.trim())) {
        $('miss').hidden=true;
        $('mismatch').hidden=false;
        return;
      }
      mint('miss','No matching files. Try fewer words or change the filter.');
      return;
    }
    const group=choices.find(g=>g.src===state?.src) || choices[0];
    select('repo',choices.map(g=>[g.src.repo,g.src.repo]),group.src.repo);
    source(group,keep && group.builds.includes(state?.build) ? state.build : null);
    if (MTP.hubFile(query.trim())?.revision==='main') {
      $('miss').hidden=false;
      mint('miss','This link tracks main. Showing the saved revision '+group.src.revision.slice(0,8)+'. The publisher may have changed the file since then.');
    }
  }
  function jump(src,build) {
    $('query').value=''; $('filter').value='all';
    state=MTP.choose(data,src,build,state);
    enabled=true; search(true);
    $('answer').scrollIntoView({block:'nearest'});
  }
  function validBudget() {
    const a=$('ram'),b=$('reserve');
    const invalid=x=>x.value.trim()==='' || !x.validity.valid || !Number.isFinite(x.valueAsNumber);
    const wrong=invalid(a)||invalid(b)||a.valueAsNumber<=b.valueAsNumber;
    for (const input of [a,b]) input.setAttribute('aria-invalid',String(wrong));
    $('budget-warning').classList.toggle('invalid',wrong);
    mint('budget-warning',wrong?'Keep less than your total RAM free. Figures use the last valid budget.':'Leave room for your OS and llama.cpp overhead.');
    return !wrong;
  }
  function restore() {
    const hash=location.hash;
    if (hash==='#evidence' || hash==='#commands' || hash==='#sweep') {
      if (state) return;
    }
    const matched=MTP.parse(data,hash);
    $('found-draft').hidden=true;
    $('query').value=''; $('filter').value='all';
    state=matched||MTP.parse(data,'');
    if (!state) throw Error('Default file missing');
    enabled=true;
    if (!matched || hash==='#lookup') {
      choices=MTP.find(data,'','all');
      select('repo',[['','Choose a repository'],...choices.map(g=>[g.src.repo,g.src.repo])],'');
      $('quant').replaceChildren(); $('selection').hidden=true;
      const lookup=hash==='#lookup';
      $('mismatch').hidden=lookup; $('miss').hidden=!lookup;
      if (lookup) mint('miss','The inspector keeps local file names private. Enter the publisher and model, a draft file name or a SHA-256 to look up a plan.');
      $('repo').disabled=false;
      mint('matches',number(data.counts.builds)+' builds');
      return;
    }
    search(true);
  }

  try {
    if (window.OFFLINE_MTP) {data=window.OFFLINE_MTP; $('offline').hidden=true;}
    else {
      const resp=await fetch('plans.json',{credentials:'omit',cache:'no-cache'});
      if (!resp.ok) throw Error('Index not available');
      data=await resp.json();
    }
    const c=data.counts;
    mint('coverage','We checked metadata and tensor directories for '+number(c.builds)+' GGUF builds, including all parts of split models. '+
      number(c.embedded)+' included prediction weights. Another '+number(c.separate)+' paired with at least one separate draft. The '+number(c.plans)+' CPU plans include a baseline for each pairing.');
    $('query').oninput=()=>search(true);
    $('filter').onchange=()=>search(true);
    $('repo').onchange=()=>{$('quant').disabled=false;source(choices.find(g=>g.src.repo===$('repo').value));};
    $('quant').onchange=()=>{
      const g=choices.find(x=>x.src.repo===$('repo').value);
      if (g) source(g,g.builds.find(x=>x.quant===$('quant').value));
    };
    $('reset').onclick=()=>{state=MTP.parse(data,'');jump(state.src,state.build);};
    $('draft').onchange=()=>{
      state.option=state.build.plans.find(p=>p.path===$('draft').value); enabled=true;
      if (!$('found-draft').hidden) {
        $('query').value=''; search(true);
      } else compare();
    };
    for (const field of ['ctx','kv','max']) $(field).onchange=()=>{
      state.ctx=Number($('ctx').value); state.kv=$('kv').value; state.limit=Number($('max').value); compare();
    };
    for (const name of ['ram','reserve']) $(name).oninput=()=>{
      if (!validBudget()) return;
      state.ram=$('ram').valueAsNumber; state.reserve=$('reserve').valueAsNumber; compare();
    };
    $('enable').onclick=()=>{enabled=true;launch();};
    $('disable').onclick=()=>{enabled=false;launch();};
    $('copy-setup').onclick=()=>copy(page+'#'+settings());
    for (const button of document.querySelectorAll('[data-copy]')) button.onclick=()=>copy($(button.dataset.copy).textContent);
    for (const button of document.querySelectorAll('[data-example]')) {
      const [repo,q]=examples[button.dataset.example];
      const src=data.sources.find(s=>s.repo===repo), build=src?.builds.find(x=>x.quant===q);
      if (!build) button.hidden=true;
      else button.onclick=()=>jump(src,build);
    }
    window.addEventListener('hashchange',restore);
    restore(); $('loading').hidden=true; $('tool').hidden=false;
  } catch {
    $('tool').hidden=true;
    mint('loading','The MTP index could not open. Reload the page or use the pinned CSV and Parquet tables below.');
  }
})();
