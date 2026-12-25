/* No network requests. Local file names, bytes and digests stay in this document. */
(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const all=s=>[...document.querySelectorAll(s)];
  const set=(id,value)=>{$(id).textContent=value;};
  const comma=n=>n.toLocaleString('en-US');
  const control=(list,on)=>list.forEach(e=>e.setAttribute('aria-pressed',String(on(e))));
  const types=all('[data-family]'), samples=all('[data-case]'), modes=all('[data-mode]');
  const have=$('have'), want=$('want'), upload=$('file');
  let db, api, current=null, dry=true, checked=null, work=0, fixedTarget=null;
  let copyTimer;
  const root='https://paul-cch.github.io/which-gguf/reuse/';
  const gb=n=>api.gb(n)+' GB';
  const known=f=>'https://huggingface.co/'+f.repo+'/blob/'+f.revision+'/'+f.path;
  const printed=f=>f.record.format+' · '+gb(f.record.size);
  const shard=f=>f.record.parts===1?'Standalone table':'Part '+f.record.part+' of '+f.record.parts;
  const artifact=f=>f.id.split('/')[2].startsWith('table-')?'Shared table':shard(f);
  const format=f=>api.formatTitle(f.id);

  function fail() {
    current=null;
    $('picker').hidden=true;
    $('loading').hidden=false;
    set('loading','The file index could not be verified. Reload the page or open the CSV links below.');
    for(const id of ['share','file','hash','lookup','use'])$(id).disabled=true;
  }
  async function copy(button,value) {
    if(!value)return;
    const label=button.id==='share'?'Copy link':'Copy command';
    try {
      await navigator.clipboard.writeText(value);
      clearTimeout(copyTimer);
      set('share','Copy link');set('copy','Copy command');
      button.textContent='Copied';
      copyTimer=setTimeout(()=>{button.textContent=label;},1800);
    } catch {
      $('manual-copy').value=value;
      $('manual').showModal();$('manual-copy').select();
    }
  }
  function options(select, label, rows) {
    if(!rows.length)return;
    const group=document.createElement('optgroup');
    group.label=label;
    for(const [text,value] of rows)group.append(new Option(text,value));
    select.append(group);
  }
  function names(a,b) {
    const family=api.family(b);
    const files=[...db.files.values()].filter(f=>api.family(f.id)===family);
    const publishers=[...new Set(files.map(x=>x.repo.split('/')[0]))].sort();
    have.replaceChildren();
    if(!a) {
      const empty=new Option('Choose an existing file','');
      empty.disabled=true;have.append(empty);
      const other=files.filter(f=>f.id!==b);
      const matching=other.filter(f=>db.compare(f.id,b).allowed);
      const pairs=list=>list.map(f=>[format(f),f.id]).sort(([x],[y])=>x.localeCompare(y));
      options(have,'Matching table',pairs(matching));
      options(have,'Different table',pairs(other.filter(f=>!matching.includes(f))));
      have.value='';
      want.replaceChildren(new Option(api.formatTitle(b),b));
      want.disabled=true;
      return matching;
    }
    want.disabled=false;
    for(const pub of publishers) {
      const owned=files.filter(f=>f.repo.startsWith(pub+'/')).sort((x,y)=>format(x).localeCompare(format(y)));
      options(have,pub,owned.map(f=>[format(f),f.id]));
    }
    have.value=a;
    const {matches,others}=db.alternatives(a);
    const pair=c=>[api.formatTitle(c.want.id),c.want.id];
    want.replaceChildren();
    options(want,'Reuse the table · smallest download first',matches.map(pair));
    options(want,'Different table',others.filter(x=>x.reason!=='unsupported').map(pair));
    options(want,'CPU check failed',others.filter(x=>x.reason==='unsupported').map(pair));
    want.value=b;
    return matches;
  }
  function box(side,f,title) {
    set(side+'-title',title);
    const link=$(side+'-path');
    link.textContent=f.path;
    link.href=known(f);
    link.title=f.repo+' @ '+f.revision;
    set(side+'-stats',printed(f)+' · '+comma(f.record.header_bytes)+' B header');
    const dt=document.createElement('dt'),dd=document.createElement('dd');
    dt.textContent=(side==='left'?'Existing':'Target')+' · '+shard(f);
    dd.textContent=f.sha256;
    $('digests').append(dt,dd);
  }
  function updateCommand(preview) {
    dry=preview;
    control(modes,x=>(x.dataset.mode==='preview')===dry);
    if(!current?.allowed){set('cmd','');return;}
    const {have:h,want:b,needed}=current;
    set('action-note',dry
      ? 'Ask the Hub for the list and sizes. This command downloads no weights.'
      : 'First edit the table path. This checks its SHA-256, downloads '+gb(needed)+' and prints a CPU memory plan. It won’t start the model.');
    set('cmd',db.command(h.id,b.id,dry));
    $('cmd').parentElement.scrollTop=0;
    set('copy','Copy command');
  }
  function explain(c,choices) {
    const {have:h,want:b,target:t,reason,allowed,saved,total,needed,equal,sameType}=c;
    const count=b.files.length;
    const partText=count===1?'one other file':count+' other files';
    const copy={
      file:['Exact file match','Keep the file you have. Its full SHA-256 matches the target, including the header.'],
      tensor:['Identical tensor','Keep your '+h.record.format+' table. The headers differ, but all '+comma(h.record.payload_bytes)+' tensor bytes match.'],
      format:['Different formats','Your '+h.record.format+' table and the target’s '+t.record.format+' table store different values. This check covers exact matches only.'],
      data:['Different tensor data','Both files use '+h.record.format+'. We found different tensor bytes. Keep the table that comes with the target.'],
      unsupported:['CPU plan unavailable','llama.cpp b13638 couldn’t plan the requested build on our Linux CPU. We can’t recommend this switch.']
    }[reason];
    set('kind',copy[0]);
    set('answer',allowed?'Skip '+gb(saved):reason==='unsupported'?'No verified command':'Keep them separate');
    set('explain',copy[1]);
    $('verdict').classList.toggle('warning',!allowed);
    set('need',allowed?gb(needed)+' left':gb(total)+' total');
    set('fresh',allowed?gb(total)+' in full':'Before cache reuse');
    $('solid').setAttribute('width',String(500*needed/total));
    set('saved-key','Already have '+(100*saved/total).toFixed(1)+'%');
    set('budget',allowed
      ? 'Download '+partText+'. Use --ple to point llama.cpp at the existing table.'
      : choices.length?'Your table matches '+choices.length+' other '+(choices.length===1?'build.':'builds.'):'No other verified build in this sample uses this table.');
    $('digests').replaceChildren();
    box('left',h,allowed?'Keep this file':'Existing file');
    box('right',t,allowed?'Skip this file':'Target file');
    set('details',allowed
      ? c.sameFile?'These are two paths to the same file. The other model parts can still differ.'
        :'The file hashes include header information such as the split number. Leave the existing file unchanged.'
      : !equal&&sameType?'The first 32 KiB of the two tensors already differ. File size and format alone can’t establish a match.'
        :'The memory check here uses one Linux CPU. Other variants and runtimes may behave differently.');
    $('usable').hidden=!allowed;$('blocked').hidden=allowed;
    set('command-title',allowed?'Get the remaining files':'Choose another build');
    if(allowed) {
      const split=b.layout==='separate'
        ? 'Keep all '+count+' numbered '+(count===1?'file.':'files.')+' The table is separate.'
        : 'Skip part '+t.record.part+' of '+t.record.parts+'. Keep the '+(count===1?'other part.':count+' other parts.');
      set('parts',count===1&&b.layout==='separate'?'Download the first part. The shared table stays where it is.':split);
      const [model,ctx,compute]=b.mib;
      set('plan','With --no-repack, 32K context and F16 cache, our Linux CPU plan reported '+comma(model)+' MiB for weights, '+comma(ctx)+' MiB for context and '+comma(compute)+' MiB for compute. The total includes the table, which can be read on demand. This is a buffer estimate. Actual RAM use can differ.');
    } else {
      set('stop',choices.length?'Select a match from the first group in “I want” or try the smallest remaining download.':'Try another existing file. The index covers only the releases listed here.');
      const alt=$('alternative');
      alt.hidden=!choices.length;
      if(choices.length) {
        alt.textContent=api.formatTitle(choices[0].want.id)+' · '+gb(choices[0].needed);
        alt.onclick=()=>{show(h.id,choices[0].want.id);$('answer').scrollIntoView({block:'center'});};
      }
    }
    updateCommand(true);
  }
  function show(a,b,save=true) {
    if(!a) {
      current=null;fixedTarget=b;
      const matches=names(null,b);
      const build=db.builds.get(b),table=build.target;
      $('invalid').hidden=true;$('loading').hidden=true;
      $('picker').hidden=false;$('share').disabled=true;
      control(types,x=>x.dataset.family===api.family(b));
      control(samples,()=>false);
      set('have-hint','Choose a build or check a local file below.');
      set('want-hint',printed(table)+' table · '+gb(build.needed+table.record.size)+' in full');
      set('choose',api.formatTitle(b)+' uses a '+table.record.format+' table. '+
        (matches.length?(matches.length===1?'One listed file matches.':matches.length+' listed files match.')+
        ' Select the one you have to check the file names and get a command.':
        'No other file in the index matches. Keep the table that comes with this build.'));
      $('choose').hidden=false;$('verdict').hidden=true;$('details-cards').hidden=true;
      set('cmd','');
      return;
    }
    fixedTarget=null;
    $('choose').hidden=true;$('verdict').hidden=false;$('details-cards').hidden=false;
    const selected=db.compare(a,b);
    const choices=names(a,b);
    if(have.value!==a||want.value!==b||a===b)return fail();
    current=selected;
    $('invalid').hidden=true;$('loading').hidden=true;
    $('picker').hidden=false;$('share').disabled=false;
    control(types,x=>x.dataset.family===api.family(a));
    control(samples,x=>api.examples[x.dataset.case].join('|')===[a,b].join('|'));
    const qualifier=id=>api.formatTitle(id).length>26?id.split('/')[2]+' · ':'';
    set('have-hint',qualifier(a)+artifact(selected.have)+' · '+printed(selected.have));
    set('want-hint',qualifier(b)+printed(selected.target)+' table · '+gb(selected.total)+' in full');
    explain(selected,choices);
    if(save) {
      try {history.replaceState(null,'',api.encode(a,b));}catch{/* File viewers can block history changes. */}
    }
  }
  function choose(a,keep=false) {
    const target=fixedTarget||current?.want.id;
    if(fixedTarget&&keep&&api.family(target)!==api.family(a)) {
      set('choose','This is a '+api.families[api.family(a)]+' file. It cannot replace a '+api.families[api.family(target)]+' table.');
      return;
    }
    if(target&&api.family(target)===api.family(a)) {
      if(a===target) {
        show(null,target);
        set('choose','This file belongs to the selected build. Choose a different build to compare.');
        if(db.builds.get(target).mib) {
          try {history.replaceState(null,'','#to='+encodeURIComponent(target));}catch{/* Read-only URL. */}
        }
        return;
      }
      return show(a,target);
    }
    const {matches,others}=db.alternatives(a);
    const pick=matches[0]||others[0];
    show(a,pick.want.id);
  }
  function navigate() {
    if((current||fixedTarget)&&['#verify','#compare','#method','#command'].includes(location.hash))return;
    const values=db.decode(location.hash);
    if(values)show(...values,false);
    else {
      current=null;fixedTarget=null;$('share').disabled=true;$('picker').hidden=true;
      $('loading').hidden=true;$('invalid').hidden=false;
    }
  }
  function finish(msg) {
    document.querySelector('.reading').hidden=true;
    set('local-status',msg);
    $('use').hidden=!checked;
  }
  function lookup(value,verified=false,filename='') {
    const hash=value.trim().toLowerCase();
    const matches=db.lookup(hash);
    if(!matches.length){
      checked=null;
      return finish(!/^[a-f0-9]{64}$/.test(hash)?'Use all 64 hexadecimal digits of the SHA-256.':'No file in this index has that SHA-256. Check the revision and the download.');
    }
    checked=matches.find(f=>f.path.split('/').pop()===filename)||matches[0];
    const count=matches.length;
    finish((verified?'Verified on this device. ':'Index lookup only. ')+printed(checked)+' matches '+count+(count===1?' listed path.':' listed paths. They share the same file.'));
    set('use','Use '+format(checked)+' ↑');
  }
  function cancel() {
    work++;checked=null;upload.value='';
    $('hash').value='';finish('Check cancelled.');
  }
  async function read(file) {
    work++;checked=null;$('hash').value='';
    const id=work;
    finish('');
    if(!file)return;
    if(!Object.values(db.records).some(f=>f.size===file.size)){
      return finish('No listed table has this size. Choose the table file by itself. We haven’t read any bytes.');
    }
    const progress=document.querySelector('progress');
    progress.value=0;
    document.querySelector('.reading').hidden=false;
    set('local-status','Starting the local SHA-256 check…');
    try {
      await hashGGUF(file,step=>{
        if(id!==work)return;
        if(step.error)return finish('Couldn’t read this file. You can still look up its SHA-256.');
        progress.value=step.pos/file.size;
        if(step.sha) {
          $('hash').value=step.sha;
          if(!step.gguf)return finish('The file does not start with the GGUF signature.');
          lookup(step.sha,true,file.name);
        } else set('local-status','Checked '+gb(step.pos)+' of '+gb(file.size)+'.');
      },()=>id!==work,1024**2);
    } catch { if(id===work)finish('File reading is unavailable here. Paste a SHA-256 instead.'); }
  }

  try {
    api=GGUFReuse;
    db=api.load(window.tableCatalog);
    have.onchange=()=>choose(have.value);
    want.onchange=()=>show(have.value,want.value);
    types.forEach(x=>x.onclick=()=>show(...api.examples[x.dataset.family]));
    samples.forEach(x=>x.onclick=()=>show(...api.examples[x.dataset.case]));
    modes.forEach(x=>x.onclick=()=>updateCommand(x.dataset.mode==='preview'));
    $('inspect').onclick=()=>{$('verify').scrollIntoView({block:'center'});upload.focus({preventScroll:true});};
    $('restart').onclick=()=>show(...api.examples.deepseek);
    $('copy').onclick=()=>copy($('copy'),$('cmd').textContent);
    $('share').onclick=()=>copy($('share'),root+api.encode(current.have.id,current.want.id));
    $('lookup').onclick=()=>{work++;upload.value='';lookup($('hash').value);};
    $('hash').onkeydown=e=>{if(e.key==='Enter')$('lookup').click();};
    $('hash').oninput=()=>{work++;checked=null;upload.value='';finish('');};
    $('file').onchange=()=>read(upload.files[0]);
    $('cancel').onclick=cancel;
    $('use').onclick=()=>{
      if(!checked)return;
      choose(checked.id,true);
      $('picker').scrollIntoView({block:'start'});have.focus({preventScroll:true});
    };
    for(const id of ['file','hash','lookup'])$(id).disabled=false;
    window.addEventListener('hashchange',navigate);
    navigate();
  } catch {fail();}
})();
