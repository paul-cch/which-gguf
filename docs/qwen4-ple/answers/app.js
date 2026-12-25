/* This page includes verdicts only. Loading the original sentences takes a separate action. */
(() => {
  'use strict';
  const by=id=>document.getElementById(id);
  const el=(tag,text,cls)=>{
    const node=document.createElement(tag);
    if(text!=null) node.textContent=text;
    if(cls) node.className=cls;
    return node;
  };
  const set=(id,text)=>{by(id).textContent=text;};
  const alert=(id,text='')=>{set(id,text);by(id).hidden=!text;};
  const count=n=>n.toLocaleString('en-US');
  const signed=n=>n===0?'0':(n>0?'+':'−')+count(Math.abs(n));
  const two=n=>n.toFixed(2);
  const peak=kib=>two(kib/2**20);
  const size=bytes=>two(bytes/2**30);
  const delta=n=>signed(Math.round(n/1024))+' MiB';
  const C=PleCompare,data=PleAnswers;
  const offline=document.documentElement.hasAttribute('data-offline');
  const publicURL='https://paul-cch.github.io/which-gguf/qwen4-ple/answers/';
  const kinds={changed:'Changed',gained:'Gained',lost:'Lost',kept:'Both right',missed:'Both wrong',all:'All'};
  const labels={gained:'Only B got this one right',lost:'Only A got this one right',kept:'Both got this one right',missed:'Both got this one wrong'};
  const nodes=Array.from({length:data.items},(_,index)=>{
    const n=el('i');n.dataset.i=String(index);n.setAttribute('aria-hidden','true');return n;
  });
  const panels=[['First file fixed · F16 KV',['iq4','q2','ptq','q1']],
    ['On-demand loading check',['q1-on']],['Earlier cache test',['ptq-q8','ptq-q4']]];
  let catalog,current,texts=null,last=null,controller=null,request=0,copyId=0;

  function controls() {
    for(const id of ['from','to']) {
      const field=by(id);
      for(const [name,keys] of panels) {
        const group=el('optgroup');group.label=name;
        for(const key of keys) group.append(new Option(catalog.get(key).label,key));
        field.append(group);
      }
      field.onchange=()=>{
        let {a,b}=current;
        if(id==='from') {if(field.value===b) b=a;a=field.value;}
        else {if(field.value===a) a=b;b=field.value;}
        change({a,b,filter:'changed'});
      };
    }
    const show=(a,b)=>change({a,b,filter:'changed'});
    for(const button of document.querySelectorAll('[data-pair]')) button.onclick=()=>show(...button.dataset.pair.split(','));
    by('swap').onclick=()=>{
      const {a,b,row,filter}=current;
      change({a:b,b:a,row,filter:filter==='gained'?'lost':filter==='lost'?'gained':filter});
    };
    by('showOn').onclick=()=>{
      show('q1','q1-on');
      by('compare').scrollIntoView();
      by('from').focus({preventScroll:true});
    };
    by('copy').onclick=copy;
    for(const [id,label] of Object.entries(kinds)) {
      const button=el('button');
      button.type='button';button.dataset.filter=id;
      if(!['changed','all'].includes(id)) {
        const marker=el('span',null,'swatch '+id);
        marker.setAttribute('aria-hidden','true');button.append(marker);
      }
      button.append(label+' ',el('b'));
      button.onclick=()=>filter(id);
      by('filters').append(button);
    }
    const map=by('map');
    map.append(...nodes);
    map.onclick=e=>{
      if(e.target.dataset.i!==undefined) select(Number(e.target.dataset.i));
    };
    map.onkeydown=e=>{
      const moves={ArrowLeft:-1,ArrowDown:-1,ArrowRight:1,ArrowUp:1,PageUp:20,PageDown:-20};
      let row=current.row;
      if(e.key==='Home') row=0;
      else if(e.key==='End') row=data.items-1;
      else if(Object.hasOwn(moves,e.key)) row=Math.max(0,Math.min(data.items-1,row+moves[e.key]));
      else return;
      e.preventDefault();
      select(row);
    };
    for(const [id,step] of [['previous',-1],['next',1]]) {
      by(id).onclick=()=>select(C.nearby(current.pair.index[current.filter],current.row,step));
    }
    const jump=()=>{
      const field=by('row');
      if(!Number.isInteger(field.valueAsNumber)||!field.checkValidity()) {by('rowError').hidden=false;return;}
      select(field.valueAsNumber);
    };
    by('row').onchange=jump;
    by('row').onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();jump();}};
    by('fetch').hidden=offline;
    by('fetch').onclick=()=>{if(!offline) loadText();};
    by('choose').onclick=()=>by('upload').click();
    by('upload').onchange=()=>{
      const [file]=by('upload').files;
      by('upload').value='';
      if(file) loadText(file);
    };
    by('forget').onclick=()=>clearText(true);
    window.addEventListener('hashchange',()=>{
      if(!location.hash||/(?:#|&)(?:from|to|row|filter)=/.test(location.hash)) change(C.readHash(location.hash));
    });
    window.addEventListener('pagehide',()=>clearText(true));
  }

  function cancelCopy() {
    copyId++;
    set('copyStatus','');
  }
  async function copy() {
    cancelCopy();
    const id=copyId;
    const {a,b,filter,row}=current;
    const url=publicURL+'#'+new URLSearchParams({from:a,to:b,filter,row});
    try {
      if(!navigator.clipboard?.writeText) throw Error();
      await navigator.clipboard.writeText(url);
      if(id===copyId) set('copyStatus','Copied.');
    } catch {
      if(id!==copyId) return;
      const input=el('input');input.value=url;input.readOnly=true;
      input.setAttribute('aria-label','Copy this comparison link');
      by('copyStatus').replaceChildren(input);input.select();
    }
  }

  function figure(id,a,b,unit='') {
    const arrow=el('b','→');arrow.setAttribute('aria-hidden','true');
    const target=by(id);
    target.replaceChildren(el('span','A ','sr'),String(a),arrow,el('span','B ','sr'),el('span',String(b)));
    if(unit) target.append(el('small',unit));
  }

  function change(options) {
    current=C.state(catalog,options);
    const p=current.pair,{a,b,index}=p;
    by('from').value=a.id;by('to').value=b.id;
    for(const button of document.querySelectorAll('[data-pair]')) button.setAttribute('aria-pressed',String(button.dataset.pair===a.id+','+b.id));
    const [disk,ram]=C.headline(p);
    set('diskTitle',disk);set('ramTitle',ram);
    const note={
      table:'Only the lookup table changes. Both setups use automatic loading and F16 keys and values.',
      loading:'Only the Q1_0 loading mode changes. The model files, questions and F16 cache stay the same.',
      'table-loading':'Both the lookup table and loading mode change. The KV cache stays at F16.',
      cache:'Only KV precision changes. Both setups use the same PTQ1_0 table. These cache comparisons are exploratory.',
      both:'Both the table and KV precision change. This comparison cannot separate their effects.'};
    set('difference',note[p.kind]+(p.kind==='both'&&a.mode!==b.mode?' The loading mode also changes.':''));
    figure('disk',size(a.pair_bytes),size(b.pair_bytes),'GiB');
    figure('peak',peak(a.peak),peak(b.peak),'GiB');
    figure('score',a.correct,b.correct);
    set('diskNote',p.disk?size(Math.abs(p.disk))+' GiB '+(p.disk<0?'saved':'added'):'Same two files');
    set('peakNote',p.peak?count(Math.round(Math.abs(p.peak)/1024))+' MiB '+(p.peak<0?'lower':'higher'):'Same peak RSS');
    set('scoreNote',p.delta?Math.abs(p.delta)+(p.delta>0?' more correct':' fewer correct'):'Same total correct');
    const changes=count(index.changed.length);
    set('change',changes+' of 1,267 answers changed');
    set('balance',count(index.gained.length)+' gained, '+count(index.lost.length)+' lost. '+signed(p.delta)+' net.');
    set('summary',a.label+' to '+b.label+'. '+disk+'. '+ram+'. '+changes+' changed. '+signed(p.delta)+' correct overall difference.');
    drawRuns(p);
    filter(current.filter);
  }

  function filter(id) {
    const {pair}=current;
    if(!pair.index[id].length) return;
    current.filter=id;
    for(const button of document.querySelectorAll('[data-filter]')) {
      const k=button.dataset.filter;
      button.setAttribute('aria-pressed',String(id===k));
      button.querySelector('b').textContent=count(pair.index[k].length);
      button.disabled=!pair.index[k].length;
    }
    const included=new Set(pair.index[id]);
    for(const [i,node] of nodes.entries()) {
      node.className=pair.rows[i]+(included.has(i)?'':' faded');
      node.title='Row '+i+' · '+kinds[pair.rows[i]];
    }
    select(included.has(current.row)?current.row:pair.index[id][0]);
  }

  function select(index) {
    if(!Number.isInteger(index)||index<0||index>=data.items) return;
    const {pair:p}=current;
    current.row=index;
    if(!p.index[current.filter].includes(index)) return filter('all');
    cancelCopy();
    const list=p.index[current.filter];
    const role=p.rows[index];
    if(last!=null) nodes[last].classList.remove('current');
    nodes[index].classList.add('current');last=index;
    by('map').setAttribute('aria-valuenow',String(index));
    by('map').setAttribute('aria-valuetext','Row '+index+' · '+kinds[role]);
    by('row').value=index;by('rowError').hidden=true;
    set('selected','Row '+count(index)+' · '+kinds[role]);
    set('position',count(list.indexOf(index)+1)+' of '+count(list.length));
    set('outcome',labels[role]);
    by('original').href=ChoiceText.source+index;
    const question=texts?.[index];
    const sentence=by('sentence');
    sentence.replaceChildren();sentence.hidden=!question;
    if(question) sentence.append(question.sentence[0],el('mark',question.options[question.gold]),question.sentence[1]);
    for(const [dest,letter,setup] of [['first','A',p.a],['second','B',p.b]]) {
      const right=setup.bits[index]==='1';
      const title=el('span',setup.label);
      if(question) title.append(el('strong',question.options[right?question.gold:1-question.gold]));
      by(dest).replaceChildren(el('span',letter,'letter'),title,el('b',right?'Right':'Wrong',right?'right':'wrong'));
    }
  }

  function clearText(draw) {
    request++;
    controller?.abort();controller=null;
    texts=null;
    by('upload').value='';
    by('fetch').disabled=false;
    by('fetch').hidden=offline;by('choose').hidden=false;by('forget').hidden=true;
    by('source').hidden=false;
    set('fileStatus','');alert('fileError');
    set('questionHint',offline?'Open a local copy of the original 155,325-byte CSV to see the questions and options. The download link needs an internet connection.':'Load the original sentences and options from Hugging Face, or open a local copy. The page checks the file before showing it.');
    if(draw&&current) select(current.row);
  }
  async function loadText(file) {
    clearText(true);
    const id=request,abort=new AbortController();
    controller=abort;
    const timeout=setTimeout(()=>abort.abort(),20000);
    by('fetch').disabled=true;by('forget').hidden=false;
    set('fileStatus',file?'Checking the file…':'Reading from Hugging Face…');
    try {
      const rows=await (file?ChoiceText.open(file,data.sha):ChoiceText.load(abort.signal,data.sha));
      if(id!==request) return;
      texts=rows;
      by('fetch').hidden=by('choose').hidden=by('source').hidden=true;
      set('questionHint','The highlighted text is the correct choice. Answers are reconstructed from the two options and each saved verdict.');
      set('fileStatus','Verified all 1,267 questions. Text stays in this tab.');
      select(current.row);
    } catch(error) {
      if(id!==request) return;
      clearText(true);
      alert('fileError',error.publicMessage||'Could not verify the questions. Open the original CSV locally.');
    } finally {clearTimeout(timeout);}
  }

  function drawRuns(p) {
    const rows=C.blockSummary(p),table=by('blocks');
    set('runIntro','A is '+p.a.label+'. B is '+p.b.label+'. The change is B minus A.');
    table.replaceChildren();
    for(const r of rows) {
      const tr=el('tr'),th=el('th',r.id);th.scope='row';tr.append(th);
      for(const value of [r.count,r.gained,r.lost]) tr.append(el('td',value));
      tr.append(el('td',signed(r.delta),r.delta===0?'':r.delta>0?'positive':'negative'),
        el('td',peak(r.peakA)+' GiB'),el('td',peak(r.peakB)+' GiB'),el('td',delta(r.peakB-r.peakA)));
      table.append(tr);
    }
    const deltas=rows.map(r=>r.delta);
    set('variation',p.kind==='loading'?'The two loading modes produced identical score files in all six groups.':
      'The change in correct answers ranged from '+signed(Math.min(...deltas))+' to '+signed(Math.max(...deltas))+' per group. Each group contains different questions.');
    for(const [id,model] of [['A',p.a],['B',p.b]]) {
      const link=by('file'+id);
      link.textContent='Table '+id+' · '+model.publisher+' '+model.table+' ↗';
      link.href=model.url;
      link.hidden=id==='B'&&p.a.url===p.b.url;
    }
  }

  function savings() {
    const rows=data.forced.slice(0,6);
    const text=by('savings');
    const head=el('div',null,'record heading');
    for(const value of ['Group','Auto','On demand','Saved']) head.append(el('span',value));
    text.append(head);
    for(const item of rows) {
      const row=el('div',null,'record');
      row.append(el('span',item.group_id),el('span',peak(item.auto)+' GiB'),el('span',peak(item.on)+' GiB'),
        el('strong',count(Math.round((item.auto-item.on)/1024))+' MiB'));
      text.append(row);
    }
    const d=rows.map(x=>Math.round((x.auto-x.on)/1024));
    set('range','On-demand reads saved '+Math.min(...d)+' to '+Math.max(...d)+' MiB within each group.');
  }
  try {
    catalog=C.models(data);
    controls();clearText(false);savings();change(C.readHash(location.hash));
    by('interactive').hidden=false;
  } catch {
    by('interactive').hidden=true;
    by('unavailable').hidden=false;
  }
})();
