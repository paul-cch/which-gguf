'use strict';
(() => {
  const B=ExpertTimes;
  const $=n=>document.getElementById(n);
  const fields=['shape','clock','focus','reference','sample'];
  const defaults=['gate_up','cpu','IQ3_S','Q3_K','pinned'];
  const origin='https://paul-cch.github.io/which-gguf/expert-cpu/';
  const files={pinned:'timings.csv',runner:'runner.csv'};
  const digests={pinned:'b65f80377378c8d8180ea7dbaec567feaddedaa7a7d50adc581825db02323ba9',
    runner:'036f6c8e1a4b88dc88935c95c397cb40e2a54be37f05ec1b6e779994eb33ebcc'};
  const offline=!!window.EXPERT_BUNDLE;
  const make=(tag,cls,text)=>{
    const el=document.createElement(tag);el.className=cls;
    if(text!==undefined)el.textContent=text;
    return el;
  };
  let saved,local;
  const ms=v=>v<.005?'<0.01 ms':v.toFixed(2)+' ms';
  const weight=v=>(v/1e6).toFixed(2)+' MB';
  const factor=v=>v<.005?'<0.01×':v.toFixed(2)+'×';
  const fragment=()=>local?'':'#'+new URLSearchParams(fields.map(n=>[n,$(n).value]));
  function writeURL(){
    if(offline||location.protocol==='file:')return;
    const h=fragment();
    if(location.hash===h&&!location.search)return;
    try{history.replaceState(null,'',location.pathname+h);}catch{/* Sharing still works in sandboxed frames. */}
  }
  function options(){
    const query=new URLSearchParams(location.hash.slice(1));
    fields.forEach((name,i)=>{
      const select=$(name);
      const value=query.get(name);
      select.value=[...select.options].some(o=>o.value===value)?value:defaults[i];
    });
    render();
  }
  function showPair(a,b,label){
    $('ratio').textContent=factor(a.ratio);
    if(a.format===b.format){
      $('sentence').textContent='Both selections use '+a.format+'. Change either format to compare them.';
    }else{
      $('sentence').replaceChildren(make('span','',a.format+' vs '+b.format),make('br'),
        make('span','',label+' per call'));
    }
    $('pair').replaceChildren(...[a,b].map((r,i)=>{
      const el=make('div',i?'second':'first');
      el.append(make('strong','',r.format),make('span','',weight(r.bytes)),make('b','',ms(r.median)));
      return el;
    }));
  }
  function render(){
    const sample=$('sample').value;
    const data=local||saved?.[sample].data;
    if(!data)return;
    const [shape,mode,focus,ref]=fields.map(n=>$(n).value);
    const rows=B.compare(data,shape,mode,ref);
    const a=rows.find(x=>x.format===focus),b=rows.find(x=>x.format===ref);
    const clock=mode==='cpu'?'CPU time':'Elapsed time';
    $('workspace').hidden=false;
    $('loading').hidden=true;
    $('source-name').textContent=local?'Your CSV · Local comparison':'Linux x86-64 VM · AVX2 · 1 thread';
    $('sample-label').hidden=!!local;
    if(!local && $('download').download!==files[sample]){
      $('download').download=files[sample];
      $('download').href=saved[sample].url;
    }
    $('reset').hidden=!local;$('copy').hidden=!!local;$('download').hidden=!!local;
    $('notice').replaceChildren();$('base').textContent=ref;
    showPair(a,b,clock);
    const upper=Math.max(...rows.map(x=>x.high));
    const max=Math.ceil(upper/(upper>20?5:1))*(upper>20?5:1);
    $('scale').replaceChildren(...[0,.5,1].map(f=>make('span','',max*f+' ms')));
    const chart=$('chart'),selected=document.activeElement?.dataset?.format;
    chart.replaceChildren(...rows.map(r=>{
      const name=r.format,btn=make('button','row');
      btn.dataset.format=name;
      btn.setAttribute('aria-pressed',String(name===focus));
      btn.dataset.ref=name===ref?'yes':'no';
      const desc=name+', '+weight(r.bytes)+', median '+ms(r.median)+', middle 50% from '+ms(r.low)+' to '+ms(r.high)+', '+factor(r.ratio)+' relative to '+ref;
      btn.setAttribute('aria-description','Middle 50% from '+ms(r.low)+' to '+ms(r.high)+'. '+
        (name===ref?'Reference format.':'Paired ratio relative to '+ref+'.'));
      btn.title=desc;
      const plot=make('span','plot'),line=make('i','range'),dot=make('i','median');
      plot.append(line,dot);
      line.style.left=(r.low/max*100)+'%';
      line.style.width=((r.high-r.low)/max*100)+'%';
      dot.style.left=(r.median/max*100)+'%';
      btn.append(make('b','name',name),make('span','weight',weight(r.bytes)),plot,
        make('span','time',ms(r.median)),make('span','relative',name===ref?'Ref.':factor(r.ratio)));
      btn.onclick=()=>{$('focus').value=name;render();};
      return btn;
    }));
    if(selected)chart.querySelector('[data-format="'+selected+'"]')?.focus({preventScroll:true});
    const range=' Middle 50% for '+focus+' · '+ms(a.low)+' to '+ms(a.high)+'.';
    const ties=36-a.slower-a.faster;
    let detail='Each paired value uses '+ref+' as its reference.';
    if(focus!==ref){
      detail=focus+' took longer than '+ref+' in '+a.slower+' of 36 rounds';
      if(a.faster)detail+=' and less time in '+a.faster;
      if(ties)detail+='. The two times were equal in '+ties;
      detail+='.';
    }
    $('rounds').textContent=detail+range;
    const cautions=[];
    if(data.zeros){
      const affected=B.formats.filter(t=>B.shapes.some(s=>data.buckets[s][t].zeros));
      cautions.push('Kept '+data.zeros+' zero CPU readings in '+affected.join(', ')+'. Treat those CPU times with caution.');
    }
    if(data.major)cautions.push('This run had '+data.major+' major page fault'+(data.major===1?'':'s')+'.');
    if(!local)cautions.push('Shared VM. Elapsed time includes waiting.');
    $('warning').textContent=cautions.join(' ');
    writeURL();
  }
  async function fetchSample(sample){
    let raw=window.EXPERT_BUNDLE?.[sample];
    if(!offline){
      const res=await fetch(files[sample],{credentials:'omit',referrerPolicy:'no-referrer'});
      if(!res.ok)throw Error();
      raw=await res.text();
    }
    if(crypto.subtle){
      const h=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(raw));
      if(Array.from(new Uint8Array(h),c=>c.toString(16).padStart(2,'0')).join('')!==digests[sample])throw Error();
    }
    const data=B.parse(raw);
    const url=URL.createObjectURL(new Blob([raw],{type:'text/csv;charset=utf-8'}));
    return [sample,{data,url}];
  }
  async function restore(){
    saved=Object.fromEntries(await Promise.all(Object.keys(files).map(fetchSample)));
    if(!local)options();
  }
  async function open(){
    const file=$('open').files[0];
    if(!file)return;
    try{
      if(file.size>2**21)throw Error('The timing file must be at most 2 MiB.');
      const next=B.parse(await file.text());
      if($('open').files[0]!==file)return;
      local=next;render();
      $('message').textContent='Loaded 10,368 calls. Nothing was uploaded.';
      $('workspace').scrollIntoView();$('shape').focus({preventScroll:true});
    }catch(e){
      if($('open').files[0]===file)$('message').textContent=e.name==='Error'?e.message:'Unable to read the selected timing file.';
    }finally{if($('open').files[0]===file)$('open').value='';}
  }
  for(const name of ['focus','reference'])$(name).replaceChildren(...B.formats.map(t=>new Option(t,t)));
  fields.forEach((n,i)=>{$(n).value=defaults[i];$(n).onchange=render;});
  $('open').onchange=open;
  $('reset').onclick=()=>{
    if(!saved){$('notice').textContent='The published run could not load. Reopen this page to try again.';return;}
    local=null;$('message').textContent='';render();$('shape').focus({preventScroll:true});
  };
  $('copy').onclick=async()=>{
    if(local)return;
    const url=origin+fragment();
    try{
      await navigator.clipboard.writeText(url);
      if(!local&&url===origin+fragment())$('notice').textContent='Comparison link copied.';
    }catch{if(!local&&url===origin+fragment())$('notice').textContent=url;}
  };
  for(const n of ['files','run']){
    document.querySelectorAll('a[href="#'+n+'"]').forEach(link=>link.onclick=e=>{
      e.preventDefault();$(n).setAttribute('tabindex','-1');$(n).focus({preventScroll:true});$(n).scrollIntoView();
    });
  }
  window.addEventListener('hashchange',()=>{if(!local&&location.hash.startsWith('#shape='))options();});
  const initial=location.hash.slice(1);
  restore().then(()=>{if(['run','files','method'].includes(initial))$(initial).scrollIntoView();})
    .catch(()=>{$('loading').textContent='The sample timings could not load. You can still open a local CSV below.';});
})();
