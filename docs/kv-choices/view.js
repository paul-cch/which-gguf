/* No report, private identifier or individual question goes into a network request. */
(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const el=(tag,text,kind)=>{
    const node=document.createElement(tag);
    if (text!==undefined) node.textContent=text;
    if (kind) node.className=kind;
    return node;
  };
  const write=(id,value)=>{$(id).textContent=value;};
  const hide=(id,on=true)=>{$(id).hidden=on;};
  const fmt=n=>n.toLocaleString('en-US');
  const percent=(n,total)=>(100*n/total).toFixed(2)+'%';
  const offline=document.documentElement.hasAttribute('data-offline');
  const canonical='https://paul-cch.github.io/which-gguf/kv-choices/';
  const source='https://github.com/paul-cch/which-gguf/blob/main/data/';
  const pairs=['q4','q8','pair'];
  const samples=new Map();
  const local=new Map();
  const lookup=key=>local.get(key)||samples.get(key);
  const title=example=>example.private?example.name:
    example.name+' · '+example.quant+(example.data.isMixed?' · Mixed':'')+(example.data.full?'':' · 48 questions');
  const mib=n=>n.toLocaleString('en-US',{maximumFractionDigits:2})+' MiB';
  const defaultPair=data=>data.isMixed?'pair':'q4';
  const compatible=(a,b)=>a.n===b.n&&a.isMixed===b.isMixed;
  const options=(select,items,value)=>{
    select.replaceChildren(...items.map(([id,text])=>new Option(text,id)));
    select.value=value;
  };
  const known=(n,limit)=>Number.isInteger(n)&&n>=0&&n<limit;
  let example,second,pair,diff,match,filters,filter,ids,index,questions;
  let aborter,selection=0;
  function showError(id,e) {
    write(id,e.publicMessage||'Could not open that file. Check the file type and try again.');
    hide(id,false);
  }
  function link() {
    if (example.private||second?.private) return '';
    const state=new URLSearchParams({model:example.id,cache:pair,row:String(ids[index])});
    if (second) state.set('with',second.id);
    if (filter!=='changed') state.set('show',filter);
    return canonical+'#'+state;
  }
  function clearLink() {
    write('copied','');
    hide('share',!link());
  }
  async function share() {
    const url=link();
    if (!url) return;
    try {
      await navigator.clipboard.writeText(url);
      if (url===link()) write('copied','Link copied. It opens this example without loading the questions.');
    } catch {
      if (url===link()) write('copied',url);
    }
  }
  function choose(initial=false) {
    const params=new URLSearchParams(location.hash.slice(1));
    ++selection;
    if (!initial&&!params.has('model')&&!params.has('cache')) return;
    const first=samples.get(params.get('model'))||samples.get('qwen4');
    const other=samples.get(params.get('with'));
    const cache=params.get('cache');
    const row=/^\d{1,4}$/.test(params.get('row'))?Number(params.get('row')):null;
    render(first,pairs.includes(cache)?cache:defaultPair(first.data),other,params.get('show'),row);
  }
  function render(first,cache,other=null,show=null,row=null) {
    example=first;
    pair=cache;
    const data=example.data;
    const pool=[...local.values(),...samples.values()];
    options($('model'),pool.map(e=>[e.id,title(e)]),example.id);
    for(const k of pairs) {
      const choice=data.compare(k);
      write(k,choice.to+' vs '+choice.from);
      $(k).setAttribute('aria-pressed',String(k===pair));
    }
    write('pair-label',data.isMixed?'Keys and values · K8 V4 means Q8 keys, Q4 values':'KV cache');
    $('start').classList.toggle('mixed',data.isMixed);
    hide('private',!local.size);
    write('local-info',local.size===2?'Two local reports are open in this tab.':'One local report is open in this tab.');
    diff=data.compare(pair);
    const {item,ref,to,from,net,missed,retained}=diff;
    write('change-label',from+' → '+to+' cache');
    write('changed',fmt(item.changed));
    write('change-unit',item.changed===1?'answer changed':'answers changed');
    const shift=net===0?'Both got '+fmt(ref.correct)+' right.':
      to+' got '+fmt(item.correct)+' right, '+fmt(Math.abs(net))+(net>0?' more':' fewer')+' than '+from+' ('+fmt(ref.correct)+').';
    write('net',shift);
    hide('space',!data.isMixed);
    if(data.isMixed) {
      const size=mib(diff.fromMiB)===mib(diff.toMiB)?'Both used '+mib(diff.toMiB):
        from+' used '+mib(diff.fromMiB)+' and '+to+' used '+mib(diff.toMiB);
      write('space',size+' in reported KV buffers.');
    }
    write('gain',fmt(item.gained.length));
    write('loss',fmt(item.lost.length));
    $('lost').disabled=!item.lost.length;
    $('gained').disabled=!item.gained.length;
    write('shared',fmt(retained)+' right with both · '+fmt(missed)+' wrong with both');
    write('total',fmt(data.n)+' questions · '+(100*item.changed/data.n).toFixed(1)+'% changed');
    const s=data.serial;
    write('control',s?'Running F16 one sentence at a time changed '+s.changed+' of the first 24 answers.':
      'Quick check only. The first 48 questions run in a different batch from the full test.');
    const possible=pool.filter(x=>x!==first&&compatible(x.data,data));
    second=possible.includes(other)?other:null;
    options($('match'),[['','Choose another run'],...possible.map(e=>[e.id,title(e)])],second?.id||'');
    $('match').disabled=!possible.length;
    write('compare-info',!data.full?'Open another 48-question check to compare the same rows.':
      'Choose a second full run. Each comparison uses '+to+' vs '+from+' within the same weights. The two runs may use different weights or hardware.');
    write('second-status','');
    match=second?ChoiceReport.overlap(diff,second.data.compare(pair)):null;
    hide('comparison',!match);
    if(match) {
      const both=match.both.length, opposite=match.opposite.length;
      write('overlap',fmt(both+opposite)+' questions changed in both runs. '+fmt(both)+' moved in the same direction and '+fmt(opposite)+' moved in opposite directions.');
      $('counts').replaceChildren(...[
        [match.onlyA,'First run only'],[both+opposite,'Both runs'],[match.onlyB,'Second run only'],[match.neither,'Neither run']
      ].map(([count,label])=>{
        const div=el('div');
        div.append(el('strong',fmt(count)),el('span',label));
        return div;
      }));
      $('same').disabled=!both;
      $('opposite').disabled=!opposite;
    } else {
      write('overlap','');
      $('counts').replaceChildren();
    }
    filters=ChoiceReport.filters(data,diff,match);
    displayTable();
    overview();
    moveTo(show,row);
  }
  // The axis always spans all 1,267 questions, including unchanged choices.
  function changeBar(item) {
    const svg=name=>document.createElementNS('http://www.w3.org/2000/svg',name);
    const bar=svg('svg');
    bar.setAttribute('viewBox','0 0 '+item.items+' 10');
    bar.setAttribute('preserveAspectRatio','none');
    bar.setAttribute('aria-hidden','true');
    function part(x,n,color) {
      const rect=svg('rect');
      rect.setAttribute('x',x);
      rect.setAttribute('width',n);
      rect.setAttribute('height',10);
      rect.setAttribute('fill',color);
      bar.append(rect);
    }
    part(0,item.lost.length,'#b55532');
    part(item.lost.length,item.gained.length,'#127563');
    return bar;
  }
  function overview() {
    const full=[...samples.values()].filter(e=>e.data.full&&e.data.isMixed===example.data.isMixed);
    hide('overview',!full.length);
    if(!full.length) return;
    const rows=full.map(e=>({e,...e.data.compare(pair)}));
    write('all-label',diff.from+' → '+diff.to+' · '+full.length+' files');
    if($('sort').value==='changed') rows.sort((a,b)=>b.item.changed-a.item.changed);
    if($('sort').value==='net') rows.sort((a,b)=>a.net-b.net);
    $('models').replaceChildren(...rows.map(({e,item,net})=>{
      const btn=el('button',undefined,'run');
      btn.type='button';
      if(e===example) btn.setAttribute('aria-current','true');
      const name=el('span',e.name,'weight');
      name.append(el('small',e.quant));
      const change=el('strong',fmt(item.changed)+' changed');
      const gain=item.gained.length,loss=item.lost.length;
      const parts=el('span',loss+' lost · '+gain+' gained','directions');
      const sign=net>0?'+':net<0?'−':'';
      const total=el('span',sign+Math.abs(net)+' net','net');
      btn.append(name,changeBar(item),change,parts,total);
      btn.onclick=()=>{
        ++selection;
        render(e,pair);
        $('model').focus({preventScroll:true});
        $('start').scrollIntoView({block:'start'});
      };
      return btn;
    }));
  }
  function displayTable() {
    const data=example.data;
    hide('size-col',!data.isMixed);
    hide('memory-note',!data.isMixed);
    $('results').replaceChildren(...data.rows.map((r,i)=>{
      const tr=el('tr');
      const th=el('th',data.labels[i]);
      th.scope='row';
      tr.append(th,el('td',fmt(r.correct)+' / '+fmt(data.n)),el('td',percent(r.correct,data.n)),el('td',fmt(r.ties.length)));
      if(data.isMixed) tr.append(el('td',mib(data.mib[i])));
      return tr;
    }));
    hide('report',Boolean(example.private));
    const p=$('provenance');
    p.replaceChildren();
    if(example.private) {
      p.append(example.name+'. Counts checked locally. Model identity and execution are self-reported.');
      $('report').removeAttribute('href');
    } else {
      $('report').href=source+example.file;
      const weight=el('a',title(example));
      weight.href='https://huggingface.co/'+example.repo+'/tree/'+example.revision;
      p.append(weight,'. ',example.id==='qwen4'?
        'We used the same scorer in a separate research run. The viewer reads its original gain and loss lists.':
        'We used the KV Choices CPU runner. These small models often score close to a coin toss here.');
    }
    const {decoded,scored,longest}=data.counts;
    write('tokens','Per cache · '+fmt(decoded)+' input tokens · '+fmt(scored)+' scored tokens · '+longest+' tokens in the longest sentence · '+data.threads+' CPU thread'+(data.threads===1?'':'s')+
      (data.standard?' · release scorer':' · different scorer binary'));
    const checks=[
      ['Scorer SHA-256',example.report.binary_sha256],
      ['CSV SHA-256',ChoiceReport.dataset],
      ['llama.cpp revision',ChoiceReport.revision]
    ];
    if (!example.private) checks.unshift(['Original report SHA-256',example.digest]);
    data.hashes.forEach((value,i)=>checks.push(['Weight file '+(i+1)+' SHA-256',value]));
    if (!data.hashes.length) checks.push(['Weight file','Hash omitted in this quick check.']);
    $('hashes').replaceChildren(...checks.map(([name,value])=>{
      const div=el('div',name);
      div.append(el('code',value));
      return div;
    }));
  }
  function moveTo(requested,row) {
    filter=filters.has(requested)?requested:filters.has('changed')?'changed':'all';
    if (known(row,example.data.n)&&!filters.get(filter).rows.includes(row)) filter='all';
    options($('filter'),[...filters].map(([key,v])=>[key,v.name+' ('+fmt(v.rows.length)+')']),filter);
    ids=filters.get(filter).rows;
    index=Math.max(0,ids.indexOf(row));
    displayQuestion();
  }
  function step(delta) {
    index=(index+delta+ids.length)%ids.length;
    displayQuestion();
  }
  function jump(id) {
    if(!known(id,example.data.n)) {
      write('row-status','Choose a whole number from 0 to '+(example.data.n-1)+'.');
      return;
    }
    moveTo(filter,id);
  }
  function detail(key) {
    if(!filters.has(key)) return;
    moveTo(key,null);
    $('detail').scrollIntoView({block:'start'});
    $('filter').focus({preventScroll:true});
  }
  function displayQuestion() {
    const id=ids[index], data=example.data, s=data.serial;
    const row=questions?.[id], shift=diff.turns.get(id);
    const verdicts=data.question(id);
    const changed=verdicts[0].hit!==null;
    write('row-status','');
    $('row').value=String(id);
    $('row').max=String(data.n-1);
    write('hint','Range 0–'+(data.n-1));
    write('position',fmt(index+1)+' / '+fmt(ids.length));
    $('prev').disabled=$('next').disabled=ids.length===1;
    hide('source',Boolean(offline||example.private||second?.private));
    if ($('source').hidden) $('source').removeAttribute('href');
    else $('source').href=ChoiceText.source+id;
    const text=$('sentence');
    text.replaceChildren();
    hide('sentence',!row);
    if (row) {
      text.append(row.sentence[0],el('mark',row.options[0]),el('span',' or '),el('mark',row.options[1]),row.sentence[1]);
    }
    const how=shift>0?'gained a correct answer':shift<0?'lost a correct answer':'kept the same answer';
    write('verdict','Row '+id+' · '+diff.to+' '+how+' compared with '+diff.from+'.'+(row?' The key says “'+row.options[row.gold]+'”.':''));
    $('picks').replaceChildren(...verdicts.map(v=>{
      const box=el('div',undefined,v.hit===null?'':v.hit?'hit':'miss');
      const status=v.hit===null?'Same choice':v.hit?'Correct':'Wrong';
      const word=row&&changed?row.options[v.hit?row.gold:1-row.gold]:null;
      box.append(el('b',v.cache),el('strong',word||status));
      if(word||v.tie) box.append(el('span',[word?status:'',v.tie?'Tied score':''].filter(Boolean).join(' · ')));
      return box;
    }));
    const notes=[];
    if(!changed) notes.push('All three agreed. The report omits their choice on this row, so we can’t tell if they got it right.');
    if(s&&id<24) {
      const serial=s.gained.includes(id)?'gained this answer':s.lost.includes(id)?'lost this answer':'made the same choice';
      notes.push('Run one sentence at a time, F16 '+serial+'.');
    }
    if(second) {
      const other=second.data.compare(pair).turns.get(id);
      notes.push(title(second)+' '+(other>0?'gained a correct answer.':other<0?'lost a correct answer.':'kept its original choice.'));
    }
    write('also',notes.join(' '));
    clearLink();
    draw();
  }
  // This map is a visual shortcut. Every row is also reachable by number or filter.
  const canvas=$('grid'), pad=6;
  let layout;
  function draw() {
    if(!example||!ids||!canvas.clientWidth) return;
    const w=canvas.clientWidth-2*pad,h=canvas.clientHeight-2*pad,n=example.data.n;
    const dpr=Math.min(devicePixelRatio||1,3);
    const cols=Math.ceil(Math.sqrt(n*w/h));
    const rows=Math.ceil(n/cols);
    const dx=w/cols,dy=h/rows;
    layout={dx,dy,cols};
    canvas.width=Math.round(canvas.clientWidth*dpr);
    canvas.height=Math.round(canvas.clientHeight*dpr);
    const g=canvas.getContext('2d');
    if(!g) return;
    g.scale(canvas.width/canvas.clientWidth,canvas.height/canvas.clientHeight);
    g.translate(pad,pad);
    const size=Math.min(dx,dy),box=Math.min(25,size*.83),radius=box*.5;
    for(let i=0;i<n;i++) {
      const x=dx*(i%cols+.5),y=dy*(Math.floor(i/cols)+.5);
      const change=diff.turns.get(i);
      if (change) {
        g.fillStyle=change>0?'#90eacf':'#ffb298';
        g.fillRect(x-radius,y-radius,box,box);
        g.fillStyle='#103c37';
        const length=box*.72,stroke=Math.max(.92,box*.17);
        g.fillRect(x-length/2,y-stroke/2,length,stroke);
        if(change>0) g.fillRect(x-stroke/2,y-length/2,stroke,length);
      } else {
        g.fillStyle='#69908b';
        g.beginPath();
        g.arc(x,y,Math.min(5,size*.205),0,Math.PI*2);
        g.fill();
      }
    }
    const id=ids[index],cx=dx*(id%cols+.5),cy=dy*(Math.floor(id/cols)+.5);
    const r=Math.min(size*.80,15);
    g.strokeStyle='#103c37';
    g.lineWidth=4;
    g.beginPath();
    g.arc(cx,cy,r,0,Math.PI*2);
    g.stroke();
    g.lineWidth=1.8;
    g.strokeStyle='#fff';
    g.stroke();
    hint(id);
  }
  function at(event) {
    if(!layout) return -1;
    const {cols,dx,dy}=layout,rect=canvas.getBoundingClientRect();
    const col=Math.floor((event.clientX-rect.left-pad)/dx),row=Math.floor((event.clientY-rect.top-pad)/dy);
    return col>=0&&col<cols&&row>=0?col+row*cols:-1;
  }
  function hint(id) {
    if(!known(id,example.data.n)) id=ids[index];
    const v=diff.turns.get(id);
    write('cursor','Row '+id+' · '+(v>0?'gained':v<0?'lost':'same'));
  }
  function mapJump(event) {
    const id=at(event);
    if(known(id,example.data.n)) jump(id);
  }
  async function readFile(file,asSecond) {
    if(!file) return;
    const token=++selection;
    const target=asSecond?'second-status':'error';
    hide('error');
    write('second-status','');
    try {
      if(file.size>ChoiceReport.limit) throw {publicMessage:'Select a JSON report up to 1 MiB. Keep the GGUF on disk.'};
      const text=await file.text();
      if(token!==selection) return;
      const data=ChoiceReport.parse(text);
      if(asSecond&&example.data.n!==data.n) throw {publicMessage:'Choose another '+fmt(example.data.n)+'-question run. Quick and full runs use different batches.'};
      if(asSecond&&!compatible(example.data,data)) throw {publicMessage:
        'Choose a second report with the same cache formats. Mixed and uniform caches test different pairs.'};
      const id=asSecond&&example.id!=='local2'?'local2':'local1';
      const current={id,private:true,report:JSON.parse(text),data,name:(id==='local1'?'Local A':'Local B')+' · '+fmt(data.n)+' questions'+(data.isMixed?' · Mixed':'')};
      local.set(id,current);
      if(asSecond) {
        render(example,pair,current);
        write('second-status','Second report opened locally.');
      } else {
        render(current,data.isMixed===example.data.isMixed?pair:defaultPair(data));
      }
    } catch (e) { showError(target,e); }
  }
  function clearPrivate() {
    ++selection;
    local.clear();
    hide('error');
    write('error','');
    $('input').value=$('second').value='';
    render(samples.get('qwen4'),'q4');
  }
  async function loadText(file) {
    if(aborter) {aborter.abort();return;}
    aborter=new AbortController();
    const signal=aborter.signal;
    let timed=false;
    const timer=setTimeout(()=>{timed=true;aborter.abort();},24000);
    $('csv').disabled=true;
    write('load','Cancel');
    write('csv-status',file?'Checking the local CSV…':'Downloading and checking the CSV…');
    try {
      const rows=await (file?ChoiceText.open(file,ChoiceReport.dataset):ChoiceText.load(signal,ChoiceReport.dataset));
      if(signal.aborted) throw Error();
      questions=rows;
      hide('text-options');
      write('csv-status','Question text verified · 1,267 rows from WinoGrande.');
      displayQuestion();
    } catch(e) {
      write('csv-status',timed?'The download timed out. Try opening the local CSV.':
        signal.aborted?'Download cancelled.':e.publicMessage||'Could not load the questions. Open the CSV from the guide instead.');
    } finally {
      clearTimeout(timer);
      $('csv').disabled=false;
      write('load','Load question text · 155 KB');
      aborter=null;
    }
  }
  function save() {
    const blob=new Blob([ChoiceReport.csv(example.data)],{type:'text/csv;charset=utf-8'});
    const url=URL.createObjectURL(blob),a=el('a');
    a.href=url;
    a.download='kv-choices-'+(example.private?'local':example.id)+'-rows.csv';
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),12000);
  }
  function fileButton(id,input,handler) {
    $(id).onclick=()=>$(input).click();
    $(input).onchange=()=>{
      const file=$(input).files[0];
      $(input).value='';
      if(file) handler(file);
    };
  }
  function start() {
    for(const item of ChoiceSamples) {
      if(samples.has(item.id)||!item.id.match(/^[a-z0-9-]+$/)) throw Error();
      samples.set(item.id,{...item,data:ChoiceReport.read(item.report)});
    }
    $('model').onchange=()=>{
      ++selection;
      const next=lookup($('model').value);
      const key=example.data.isMixed===next.data.isMixed?pair:defaultPair(next.data);
      render(next,key,next===second?example:second);
    };
    $('sort').onchange=overview;
    $('match').onchange=()=>{
      ++selection;
      render(example,pair,lookup($('match').value),filter,ids[index]);
    };
    $('filter').onchange=()=>moveTo($('filter').value,null);
    $('prev').onclick=()=>step(-1);
    $('next').onclick=()=>step(1);
    $('jump').onclick=()=>jump($('row').valueAsNumber);
    $('row').onkeydown=event=>{if(event.key==='Enter') $('jump').click();};
    for(const key of pairs) $(key).onclick=()=>render(example,key,second);
    for(const key of ['lost','gained','same','opposite']) $(key).onclick=()=>detail(key);
    $('share').onclick=share;
    $('clear').onclick=clearPrivate;
    $('export').onclick=save;
    fileButton('open','input',file=>readFile(file,false));
    fileButton('open-second','second',file=>readFile(file,true));
    fileButton('csv','local-csv',loadText);
    if(offline) {
      hide('load');
      hide('offline');
      hide('offline-tag',false);
      write('text-info','Open the 155,325-byte WinoGrande CSV used by the scorer. This offline reader makes no network requests.');
    } else $('load').onclick=()=>loadText();
    canvas.onclick=mapJump;
    canvas.onpointermove=e=>hint(at(e));
    canvas.onpointerleave=()=>hint(ids[index]);
    window.addEventListener('hashchange',()=>choose(false));
    window.addEventListener('resize',draw);
    if(typeof ResizeObserver!=='undefined') new ResizeObserver(draw).observe(canvas);
    hide('start',false);
    choose(true);
  }
  try { start(); }
  catch {
    hide('start');
    hide('error',false);
    write('error','The example data failed its checks. Reload the page or use the summary CSV below.');
  }
})();
