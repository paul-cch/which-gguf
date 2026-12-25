(() => {
  'use strict';
  const $ = id=>document.getElementById(id);
  const el = (name,cls,value) => {
    const n=document.createElement(name);
    if(cls) n.className=cls;
    if(value!==undefined) n.textContent=value;
    return n;
  };
  const S=KVStudy;
  const site='https://paul-cch.github.io/which-gguf/kv-precision/';
  const format=(n,d=0)=>n.toLocaleString('en-US',{maximumFractionDigits:d});
  const mb=(b,d=1)=>format(b/S.mib,d)+' MiB';
  const percent=n=>Math.abs(n)<1e-10?'0%':
    (n>0?'+':'−')+(Math.abs(n)<0.001?'<0.001':format(Math.abs(n),Math.abs(n)<0.1?3:2))+'%';
  const diff=(a,b)=>percent(S.change(a,b));
  const integer=(n,noun,plural=noun+'s')=>format(n)+' '+(n===1?noun:plural);
  let index,state,quiz,pair;
  function replaceState(fragment=S.encode(state)) {
    try { history.replaceState(null,'','#'+fragment); } catch {}
  }
  async function copy(value,button) {
    try {
      await navigator.clipboard.writeText(value);
      if(!button.dataset.label)button.dataset.label=button.textContent;
      button.textContent='Copied';
      clearTimeout(button.delay);
      button.delay=setTimeout(()=>{button.textContent=button.dataset.label;},1600);
    } catch {
      $('manual').value=value; $('fallback').showModal(); $('manual').select();
    }
  }
  function text(id,s) { $(id).textContent=s; }
  function definitions(target,rows) {
    const fields=[];
    for(const [a,b,c] of rows){
      const dt=el('dt',c,a);
      fields.push(dt,el('dd','',b));
    }
    $(target).replaceChildren(...fields);
  }
  function choices(d) {
    const node=$('options'),max=d.base.context_bytes;
    const was=node.contains(document.activeElement);
    const list=d.all.map(r=>{
      const button=el('button','cols');
      button.type='button';
      button.dataset.key=S.name(r);
      button.setAttribute('aria-pressed',String(r===d.active));
      button.setAttribute('aria-description',S.labels[S.name(r)]+', '+mb(r.context_bytes,2)+' for context, perplexity '+r.ppl.toFixed(5));
      const bar=el('span','gauge');
      const fill=el('i');
      fill.style.width=(100*r.context_bytes/max)+'%';
      bar.append(fill,el('b','',format(r.context_bytes/S.mib,2)));
      button.append(el('span','tag',S.tag(r)),bar,el('span','measure',r.ppl.toFixed(4)));
      return button;
    });
    node.replaceChildren(...list);
    if(was) node.querySelector('[aria-pressed=true]').focus({preventScroll:true});
  }
  function score(d) {
    const r=d.active, b=d.base;
    text('baseline',S.models[d.model]+' · '+S.short(d.ctx)+' · '+S.labels[d.code]+(d.code==='f16'?' reference':' compared with F16'));
    text('saved',mb(d.saved,2));
    text('budget',mb(b.context_bytes,2)+' → '+mb(r.context_bytes,2));
    const sliding=r.compact_context_bytes!==r.context_bytes;
    $('sliding').hidden=!sliding;
    text('sliding',sliding?'We scored with --swa-full. The default llama.cpp command line uses a smaller buffer. '+
      (d.code==='f16'?'F16 needs '+mb(b.compact_context_bytes,2)+' by default.':
        'With that default, switching from F16 to '+S.tag(r)+' saves '+mb(d.compactSaved,2)+
        ' ('+mb(b.compact_context_bytes,2)+' → '+mb(r.compact_context_bytes,2)+').'):'');
    const peak=row=>format(row.peak_kib/2**20,2)+' GiB';
    text('resident',d.code==='f16'?'Peak RAM for the whole process was '+peak(b)+'.':
      'Peak RAM for the whole process was '+peak(b)+' with F16 and '+peak(r)+' with this setting. '+
      'These are individual runs. The context bars exclude weights and compute buffers.');
    text('delta',percent(d.delta));
    text('prob',b.ppl.toFixed(4)+' → '+r.ppl.toFixed(4));
    text('changed',format(r.changed)+' / '+format(r.predictions));
    text('turnover',format(r.gained)+' gained · '+format(r.lost)+' lost');
    text('score','Of the '+format(r.changed)+' changes, '+format(r.gained+r.lost)+' affected whether the model picked the right token.');
    const classes=[['Newly correct',r.gained,'gains'],['Newly wrong',r.lost,'losses'],['Both wrong',d.different,'both']];
    const bars=classes.map(([label,count,cls])=>{
      const part=el('span',cls);
      part.style.width=r.changed?100*count/r.changed+'%':'0%';
      return part;
    });
    $('ribbon').replaceChildren(...bars);
    definitions('distribution',classes.map(([label,count,cls])=>[label,format(count),cls]));
    const more=r.correct-b.correct;
    text('balance',format(r.correct)+' of '+format(r.predictions)+' correct. '+
      (more?integer(Math.abs(more),more>0?'more correct prediction':'fewer correct prediction')+' than F16.':
        d.code==='f16'?'This is the reference for this model and window.':'The total matches F16.'));
    definitions('tally',[
      ['Keys',mb(r.key_bytes,3)],['Values',mb(r.value_bytes,3)],['Rotation',mb(r.rotation_bytes,3)],
      ['Recurrent state',mb(r.recurrent_bytes,3)],['Total context',mb(r.context_bytes,3)],
      ['Process peak',format(r.peak_kib/2**20,2)+' GiB']
    ]);
  }
  function chart(d) {
    const mix=d.code==='q8v'||d.code==='q8k';
    const candidate=d.code==='f16'?'q8k':d.code;
    const ref=d.code==='f16'?'q8v':d.reference;
    const rows=d.code==='f16'?index.summary({...d,code:candidate}).chart:d.chart;
    const label=S.labels[candidate], baseline=S.labels[ref];
    text('definition',(d.code==='f16'?'The chart compares the two mixed formats. ':'')+
      'Perplexity with '+label+' relative to '+baseline+'. A negative change favors '+label+'.');
    text('swap',mix||d.code==='f16'?'Reverse mixed caches':'Compare mixed caches');
    $('swap').onclick=()=>pick({code:candidate==='q8k'?'q8v':'q8k'});
    const values=rows.flatMap(row=>[row.before,row.after]).map(n=>Math.abs(n-1));
    const max=Math.max(...values,0.00001);
    const contents=[el('div','axis')],tr=[];
    contents[0].append(el('span','','Passage'),el('span','','2K'),el('span','','16K'));
    for (const {passage,before,after,ratio} of rows){
      const title=passage?'Text '+passage:'All four';
      const line=el('div',passage?'pass':'pass pooled');
      line.append(el('b','',title));
      for(const [i,n] of [before,after].entries()){
        const delta=n-1;
        const cell=el('div','track');
        const rail=el('span','rail');
        const fill=el('i',delta<=0?'gains':'losses');
        if(delta>0) fill.style.left='50%';
        else fill.style.right='50%';
        fill.style.width=(50*Math.abs(delta)/max)+'%';
        rail.append(fill);
        cell.append(rail,el('b','',percent(100*delta)));
        cell.setAttribute('aria-label',S.short(S.windows[i])+', '+diff(n,1));
        line.append(cell);
      }
      contents.push(line);
      const tableRow=el('tr');
      const th=el('th','',title);
      th.scope='row';tableRow.append(th);
      for(const n of S.windows)for(const k of [candidate,ref]){
        const r=index.get(d.model,n,k);
        const reading=passage?r.passages[passage-1]:r;
        tableRow.append(el('td','',reading.ppl.toFixed(6)));
      }
      tableRow.append(el('td','',ratio.toFixed(6)));
      tr.push(tableRow);
    }
    $('plot').replaceChildren(...contents);
    text('scale','The middle line marks zero. Both columns use the same scale, from −'+
      format(max*100,4)+'% to +'+format(max*100,4)+'%. The scale adjusts to your selection.');
    text('window-result','Across all four passages, the change in perplexity was '+diff(rows[0].before,1)+' at 2K and '+
      diff(rows[0].after,1)+' at 16K. '+(rows[0].ratio===1?'The ratios match.':
      'The 16K ratio was '+rows[0].ratio.toFixed(5)+' times the 2K ratio.'));
    text('table-caption','Perplexity for '+label+' (A) and '+baseline+' (B). Lower is better.');
    const titles=el('tr');
    for(const title of ['Passage','2K · A','2K · B','16K · A','16K · B','Ratio of ratios']){
      const th=el('th','',title);th.scope='col';titles.append(th);
    }
    $('table-head').replaceChildren(titles);$('table-body').replaceChildren(...tr);
  }
  function tableRow(label,numbers) {
    const row=el('tr'), th=el('th','',label);
    th.scope='row';row.append(th);
    for (const n of numbers) row.append(el('td','',n));
    return row;
  }
  function answers(key) {
    pair=key;
    const {row,ref,reference,candidate,net,groups,bothCorrect,bothWrong}=quiz.compare(key);
    const label=candidate+' vs '+reference;
    for(const b of document.querySelectorAll('[data-pair]')) b.setAttribute('aria-pressed',String(b.dataset.pair===key));
    text('flips',format(row.changed)+' of '+format(row.items)+' answers changed');
    text('flip-note',candidate+' got '+format(row.correct)+' right and '+reference+' got '+format(ref.correct)+'. '+
      (net?'That gave '+candidate+' '+format(Math.abs(net))+(net>0?' more':' fewer')+' correct '+(Math.abs(net)===1?'answer.':'answers.'):
        row.changed?'They got the same total right on different questions.':'They chose the same answer every time.'));
    const series=[['Only '+candidate+' correct',row.gained,'gains'], ['Only '+reference+' correct',row.lost,'losses']];
    $('flip-bar').replaceChildren(...series.map(([,ids,cls])=>{
      const part=el('span',cls);
      part.style.width=row.changed?100*ids.length/row.changed+'%':'0%';
      return part;
    }));
    $('flip-bar').hidden=row.changed===0;
    definitions('flip-counts',[...series.map(([k,a,c])=>[k,format(a.length),c]),
      ['Both correct',format(bothCorrect)],['Both wrong',format(bothWrong)]]);
    const links=$('question-links');
    links.parentElement.hidden=row.changed===0;
    links.replaceChildren();
    for(const [title,ids] of series) {
      if(!ids.length)continue;
      const box=el('div','row-links');
      box.append(el('strong','',title));
      for (const id of ids) {
        const a=el('a','',String(id));
        a.setAttribute('aria-label','Open WinoGrande row '+id+', '+title);
        a.href=WinoChoices.source+id;a.target='_blank';a.rel='noopener noreferrer';
        box.append(a);
      }
      links.append(box);
    }
    text('group-caption',label+'. Gains and losses refer to '+candidate+'.');
    $('group-rows').replaceChildren(...groups.map((g,i)=>tableRow(i,
      [g.items,g.correct,g.changed,g.gained.length,g.lost.length,g.ties.length])));
  }
  function visitAnswers(key) {
    answers(key);replaceState('answers='+key);
    $('answers').focus({preventScroll:true});$('answers').scrollIntoView();
  }
  function initAnswers() {
    const W=WinoChoices;
    quiz=W.load(window.winoStudy,index.models.qwen4,window.kvStudy.runtime);
    $('accuracy-rows').replaceChildren(...quiz.readings.map(r=>tableRow(W.names[r.cache],
      [format(r.correct),(100*r.correct/r.items).toFixed(2)+'%',r.ties.length])));
    const control=quiz.serial;
    text('control','We repeated the first '+control.items+' questions with F16 one sentence at a time. '+
      (control.changed===0?'All choices matched the batched run.':integer(control.changed,'choice')+' changed from the batched run.'));
    text('control-more','With F16, the batched run got '+control.reference_correct+' of the first '+control.items+
      ' right. The repeat got '+control.correct+' right. The largest absolute change in the log probability difference between options was '+
      control.max_abs_margin_change.toPrecision(4)+'. We left the repeat out of the totals.');
    answers('q4');
    $('answers').hidden=false;
    for(const b of document.querySelectorAll('[data-pair]')) b.onclick=()=>{
      answers(b.dataset.pair);replaceState('answers='+pair);
    };
    $('copy-answers').onclick=()=>copy(site+'#answers='+pair,$('copy-answers'));
    $('to-answers').onclick=e=>{e.preventDefault();visitAnswers(pair);};
    $('to-tokens').onclick=e=>{
      e.preventDefault();replaceState();$('question').tabIndex=-1;
      $('question').focus({preventScroll:true});$('question').scrollIntoView();
    };
  }
  function render() {
    const d=index.summary(state);
    const info=index.models[d.model];
    $('model').value=d.model;
    const menu=$('format');
    menu.replaceChildren(...index.codes[d.model].map(k=>new Option(S.labels[k],k)));
    menu.value=d.code;
    for(const b of document.querySelectorAll('[data-window]')) b.setAttribute('aria-pressed',String(Number(b.dataset.window)===d.ctx));
    $('weights').href='https://huggingface.co/'+info.repo_id+'/tree/'+info.revision;
    text('weights',info.repo_id.split('/')[0]+' · '+info.quant+' ↗');
    text('weight-note',d.model==='qwen4'?'Compact weights with the Engram table. Both shards used.':'Text only. No image projector.');
    text('window-size',S.short(d.ctx));
    text('args',d.flags);
    score(d);choices(d);chart(d);replaceState();
  }
  function pick(patch) {
    const next={...state,...patch};
    if(!index.codes[next.model].includes(next.code))next.code='q8k';
    state=next;render();
  }
  function method(){ $('method').focus({preventScroll:true});$('method').scrollIntoView(); }
  try {
    index=S.load(window.kvStudy);
    state=index.decode(location.hash);
    $('model').replaceChildren(...S.names.map(m=>new Option(S.models[m],m)));
    $('model').onchange=e=>pick({model:e.target.value});
    $('format').onchange=e=>pick({code:e.target.value});
    $('options').onclick=e=>{const b=e.target.closest('button');if(b)pick({code:b.dataset.key});};
    for (const b of document.querySelectorAll('[data-window]')) b.onclick=()=>pick({ctx:Number(b.dataset.window)});
    $('copy').onclick=()=>copy($('args').textContent,$('copy'));
    $('share').onclick=()=>copy(site+'#'+(quiz&&location.hash.startsWith('#answers=')?'answers='+pair:S.encode(state)),$('share'));
    $('jump').onclick=e=>{e.preventDefault();method();};
    const hash=location.hash;
    render();
    $('loading').hidden=true;$('explorer').hidden=false;$('share').disabled=false;
    try { initAnswers(); } catch {
      quiz=null;$('answers').hidden=true;$('answers-error').hidden=false;
      $('to-answers').href=$('answer-csv').href;
    }
    function jump(hash) {
      if(hash==='#method')method();
      else if(quiz&&hash.startsWith('#answers'))visitAnswers(quiz.decode(hash));
      else {state=index.decode(hash);render();}
    }
    if(hash==='#method'||hash.startsWith('#answers'))jump(hash);
    window.addEventListener('hashchange',()=>jump(location.hash));
  } catch {
    text('loading','The measurements could not be verified. Reload the page or download the CSV files below.');
    $('share').disabled=true;
  }
})();
