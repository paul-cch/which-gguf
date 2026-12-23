(() => {
  'use strict';
  const N = globalThis.Nano;
  const $ = id => document.getElementById(id);
  const el = (tag,text) => {const e=document.createElement(tag);e.textContent=text;return e;};
  const link = (url,text) => {const a=el('a',text);a.href=url;a.rel='noopener';a.target='_blank';return a;};
  const tableGB = bytes => (bytes/1e9).toFixed(2);
  const gib = bytes => (bytes/N.gi).toFixed(2);
  const cacheLabel = value => ({f16:'F16',q8_0:'Q8_0',q4_0:'Q4_0'})[value];
  const option = (text,key) => new Option(text,String(key));
  const options = (key,nodes) => $(key).replaceChildren(...nodes);
  const status = (text,error=false) => {
    $('identification').hidden=!text;
    $('identification').classList.toggle('error',error);
    $('identification').textContent=text;
  };
  const timeouts = new WeakMap();
  async function copy(button,value) {
    try {
      await navigator.clipboard.writeText(value);
      const label=button.dataset.original || button.textContent;
      button.dataset.original=label;
      button.textContent='Copied';
      $('notice').textContent='Copied to the clipboard.';
      clearTimeout(timeouts.get(button));
      timeouts.set(button,setTimeout(()=>{button.textContent=label;},1800));
    } catch {
      const field=button.dataset.copy && $(button.dataset.copy);
      if (field) {
        const sel=window.getSelection();
        sel.removeAllRanges();
        sel.selectAllChildren(field);
        $('notice').textContent='Text selected. Copy it using your browser.';
      } else {
        window.prompt('Copy this link',value);
      }
    }
  }
  for(const button of document.querySelectorAll('button[data-copy]')) {
    button.addEventListener('click',()=>copy(button,$(button.dataset.copy).textContent));
  }
  async function read(name) {
    const inline=$('data-'+name);
    if (inline) return JSON.parse(inline.textContent);
    const res=await fetch(name+'.json',{credentials:'omit'});
    if (!res.ok) throw Error('Cannot read '+name);
    return res.json();
  }

  function run([checks,plans]) {
    const builds=checks.builds;
    if(checks.schema!==1 || plans.schema!==1 || builds.length!==31 || plans.models.length!==builds.length) throw Error('Incomplete file list');
    let s=N.parse(checks,plans,location.search);
    if(!s) {
      status('This link did not match a tested setup. Showing the example instead.',true);
      s=N.parse(checks,plans,'');
    }
    const pubs=[...new Set(builds.map(N.publisher))].sort((a,b)=>a.localeCompare(b));
    const formulas = [['Weights','weights'],['Context','state'],['Compute','compute'],['Extra for MTP','draft'],['Vision','vision']];
    const visionLabel = f=>N.publisher(f)+' · '+N.precision(f);
    let request=0;
    options('publisher',pubs.map(p=>option(p,p)));
    options('ctx',plans.windows.map(n=>option(N.context(n),n)));
    options('kv',plans.caches.map(k=>option(cacheLabel(k),k)));
    options('max',plans.limits.map(n=>option(n,n)));
    options('vision',[option('Off',-1),...plans.vision.map((f,i)=>option(visionLabel(f),i))]);
    options('cap',plans.caps.map(n=>option(n || 'Default (2,116)',n)));
    plans.comparison.images.forEach((v,i)=>$('photo').append(
      option(v.group==='ChartQA'?'ChartQA · row '+v.image:v.image,'one-'+i)));
    $('photo').addEventListener('change',imageChoices);
    $('images').addEventListener('toggle',()=>{ $('cap').disabled=s.vision===-1 && !$('images').open; });
    if (location.hash==='#images' || s.vision===plans.comparison.indices.fit) $('images').open=true;

    function imageChoices() {
      const sample=N.evidence(plans,$('photo').value);
      $('image-instructions').textContent='Select a file to add it to the command. Totals include your text plan and use '+
        (s.cap?'an image limit of '+s.cap:'the default image limit of 2,116')+' tokens. Select it again to turn vision off.';
      $('evidence-caption').textContent=sample.patches.toLocaleString('en-US')+' patches across '+sample.count+
        (sample.count===1?' image.':' images. Each image counts equally.')+' Changing the limit affects RAM estimates only.';
      const choices=Object.entries(plans.comparison.indices).map(([key,i])=>{
        const f=plans.vision[i];
        const r=N.measure(checks,plans,{...s,vision:i});
        const button=el('button','');
        button.type='button';
        button.dataset.image=key;
        button.setAttribute('aria-pressed',String(i===s.vision));
        button.append(el('strong',visionLabel(f)),el('span',tableGB(f.bytes)+' GB download'),
          el('span','+'+gib(r.vision)+' GiB for vision'),
          el('b',r.imageOK?gib(r.total)+' GiB total':'Needs more context'),
          el('span',key==='bf16'?'Reference':sample[key].toFixed(5)+' mean cosine'));
        button.addEventListener('click',()=>{
          s.vision=i===s.vision?-1:i;
          $('vision').value=s.vision;
          render();
          $('image-choices').querySelector('[data-image="'+key+'"]').focus({preventScroll:true});
        });
        return button;
      });
      $('image-choices').replaceChildren(...choices);
    }
    function candidates(pub) {
      return builds.filter(b=>N.publisher(b)===pub).sort((a,b)=>N.size(a)-N.size(b));
    }
    const bySize=builds.slice().sort((a,b)=>N.size(a)-N.size(b));
    for (const b of bySize) {
      const i=builds.indexOf(b);
      const row=document.createElement('tr');
      const name=document.createElement('th');
      name.scope='row';
      const pick=el('button',N.title(b));
      pick.type='button';
      pick.addEventListener('click',()=>{
        select(i);
        $('check').scrollIntoView();
        $('publisher').focus({preventScroll:true});
      });
      name.append(pick);
      row.append(name,el('td',tableGB(N.size(b))),el('td',b.defaults+'/160'),el('td',plans.models[i].length?'Yes':'Unavailable'));
      $('all-builds').append(row);
    }

    function model() {
      const b=builds[s.i],pub=N.publisher(b);
      const modes=plans.models[s.i];
      $('publisher').value=pub;
      options('quant',candidates(pub).map(x=>option(x.quant+' · '+tableGB(N.size(x))+' GB',builds.indexOf(x))));
      $('quant').value=s.i;
      $('source').replaceChildren(link('https://huggingface.co/'+b.repo+'/tree/'+b.revision,'Revision '+b.revision.slice(0,10)+' ↗'),
        ' · '+b.parts.length+(b.parts.length===1?' file':' parts')+' · '+tableGB(N.size(b))+' GB');
      $('build-title').textContent=N.title(b);
      $('before').textContent=b.defaults;
      $('after').textContent=b.override;
      $('verdict').textContent=b.template?'Keep the built-in template':'Add the Mistral template';
      $('fix').hidden=!!b.template;
      $('keep').hidden=!b.template;
      $('keep').firstElementChild.hidden=!modes.length;
      $('message').textContent=b.template ?
        (modes.length?'All 160 requests matched Mistral’s input token IDs. No override needed for these text and tool examples.':'All inputs matched. The b13638 CPU loader rejected the weights. This build targets Magnitude.') :
        'This file has no chat template. Extract the ZIP where you launch llama-server, then add these flags. Keep your existing weights.';
      $('selected').textContent=N.title(b)+' · Change ↑';
      $('need-template').hidden=!!b.template;
      $('calculator').hidden=$('commands').hidden=$('scope').hidden=!modes.length;
      $('unsupported').hidden=!!modes.length;
      if (modes.length) {
        options('draft',modes.map((d,i)=>option(N.draftLabel(d),i)));
        $('draft').disabled=modes.length===1;
        $('draft').value=s.option;
      }
    }

    function render() {
      const valid=$('ram').validity.valid && $('reserve').validity.valid;
      $('share').disabled=!valid;
      if (!plans.models[s.i].length) return;
      const r=N.measure(checks,plans,s);
      const launch=N.commands(checks,plans,s);
      $('cap').disabled=s.vision===-1 && !$('images').open;
      $('max').disabled=s.option===0;
      $('amount').textContent=gib(r.total);
      $('room').classList.toggle('over', !r.fits || !valid);
      $('room').textContent=!valid ? 'Enter valid amounts of RAM and free space.' :
        !r.imageOK ? 'Choose a lower image limit or a longer context.' :
        gib(Math.abs(r.room))+' GiB '+(r.fits?'left after reserve':'over budget');
      const parts=[],legend=[];
      for (const [label,name] of formulas) {
        const bar=document.createElement('i');
        if(r[name]) bar.style.flexGrow=String(r[name]);
        else bar.hidden=true;
        parts.push(bar);
        legend.push(el('dt',label),el('dd',gib(r[name])+' GiB'));
      }
      $('distribution').replaceChildren(...parts);
      $('sum').replaceChildren(...legend);
      const notes=[];
      if (s.option) notes.push('Extra for MTP includes draft weights, rollback space and any change to the main buffers.');
      if (!s.option && plans.models[s.i].length===1) notes.push('No built-in or same-publisher draft was confirmed for this build.');
      if (s.vision!==-1) {
        const cross=plans.vision[s.vision].repo!==builds[s.i].repo;
        notes.push((cross?'Different publishers. ':'')+'This adds a separate encoder estimate. Image tokens and row separators share the context with your text.');
        if (s.vision===plans.comparison.indices.fit) notes.push('The mixed projector is experimental. We measured image features only.');
      }
      if (s.kv!=='f16') notes.push('Compressed caches may change answers.');
      if (!notes.length) notes.push('Try another KV cache to see how much memory it saves at this context length.');
      $('warning').textContent=notes.join(' ');
      $('compare').replaceChildren(...plans.caches.map(k=>{
        const choice=N.measure(checks,plans,{...s,kv:k});
        const action=el('button',cacheLabel(k)+' · '+gib(choice.total)+' GiB');
        action.type='button';
        action.setAttribute('aria-pressed',String(s.kv===k));
        action.addEventListener('click',()=>{
          s.kv=k;
          $('kv').value=k;
          render();
          $('compare').querySelector('[aria-pressed=true]').focus({preventScroll:true});
        });
        return action;
      }));
      imageChoices();
      $('download-title').textContent='Show pinned downloads · '+tableGB(r.disk)+' GB';
      $('download').textContent=launch.download;
      $('launch').textContent=launch.cmd;
      $('files').replaceChildren(...launch.files.map(f=>{
        const box=document.createElement('div');
        box.append(link(f.link,f.kind+' · '+f.path.split('/').pop()),el('code','SHA-256 '+f.sha256));
        return box;
      }));
    }

    function select(i,local=false) {
      if(!local){request++;status('');}
      s.i=i;
      s.option=0;
      model();
      render();
    }

    async function inspect(file) {
      const token=++request;
      if (!file) return;
      status('Checking the local header…');
      try {
        const found=await N.identify(file,builds);
        if(token!==request) return;
        if(!found.length) {
          status('No exact header match. Use the first shard of a tested build or run the server check. The selection above is unchanged.',true);
          return;
        }
        select(builds.indexOf(found[0]),true);
        status(found.length===1 ?
          'Size and header matched '+N.title(found[0])+'. Weights were not checked.' :
          'Shared header. '+found.map(N.title).join(' and ')+' match. Showing the first. Use --full-hash in the Python checker to identify the file.');
      } catch {
        if(token===request) status('The header could not be read. Choose the build manually or use the Python checker.',true);
      }
    }
    $('publisher').addEventListener('change',()=>select(builds.indexOf(candidates($('publisher').value)[0])));
    $('quant').addEventListener('change',()=>select(Number($('quant').value)));
    $('local').addEventListener('change',e=>{inspect(e.target.files[0]);e.target.value='';});
    for(const ev of ['dragenter','dragover','dragleave','drop']) {
      $('drop').addEventListener(ev,e=>{
        e.preventDefault();
        $('drop').classList.toggle('drag',ev==='dragenter'||ev==='dragover');
        if(ev==='drop') inspect(e.dataTransfer.files[0]);
      });
    }
    for (const key of ['ctx','kv','draft','max','vision','cap','ram','reserve']) {
      const prop=key==='draft'?'option':key;
      const input=$(key);
      if(key!=='draft') input.value=s[prop];
      input.addEventListener(input.tagName==='SELECT'?'change':'input',()=>{
        if (input.validity.valid) s[prop]=key==='kv'?input.value:Number(input.value);
        render();
      });
    }
    $('share').addEventListener('click',()=>{
      copy($('share'),'https://paul-cch.github.io/which-gguf/mistral-5-nano/'+N.encode(checks,s));
    });
    model();
    render();
    $('check').hidden=$('memory').hidden=false;
    $('loading').hidden=true;
    if(['#check','#evidence','#memory','#server','#commands','#images'].includes(location.hash)) {
      requestAnimationFrame(()=>$(location.hash.slice(1)).scrollIntoView());
    }
  }
  Promise.all(['checks','plans'].map(read)).then(run).catch(()=>{
    $('loading').textContent='Could not load the checker. The template, summary and Python server check are still available below.';
  });
})();
