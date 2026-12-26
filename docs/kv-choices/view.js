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
    hide('save-map',!example.data.full||example.private||Boolean(second));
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
    const id=params.get('model')||(params.has('cache')?'qwen4':'mixed-qwen4');
    const first=samples.get(id)||samples.get('qwen4');
    const other=samples.get(params.get('with'));
    const cache=params.get('cache');
    const row=/^\d{1,4}$/.test(params.get('row'))?Number(params.get('row')):null;
    render(first,pairs.includes(cache)?cache:defaultPair(first.data),other,params.get('show'),row);
  }
  // Only link two public runs from the same file, question set and thread count.
  function counterpart(entry) {
    if (!entry || entry.private || !entry.data.full) return null;
    const peer=samples.get(entry.data.isMixed?entry.id.replace(/^mixed-/,''):'mixed-'+entry.id);
    if (!peer || peer.data.isMixed===entry.data.isMixed || !peer.data.full ||
        entry.repo!==peer.repo || entry.revision!==peer.revision || entry.quant!==peer.quant ||
        entry.data.threads!==peer.data.threads || !entry.data.hashes.length ||
        entry.data.hashes.length!==peer.data.hashes.length ||
        entry.data.hashes.some((v,i)=>v!==peer.data.hashes[i])) return null;
    return peer;
  }
  function showRegime(entry) {
    const peer=counterpart(entry);
    hide('regime',!peer);
    if (!peer) return;
    const active=entry.data.isMixed;
    $('uniform').setAttribute('aria-pressed',String(!active));
    $('mixed').setAttribute('aria-pressed',String(active));
    const swap=(active?entry:peer).data.compare('pair');
    const same=mib(swap.fromMiB)===mib(swap.toMiB);
    const space=same?' at '+mib(swap.toMiB):'';
    const note=active?'K8 V4 uses Q8 keys and Q4 values. K4 V8 swaps them.':
      'Swapping Q8 between keys and values changed '+fmt(swap.item.changed)+' answers'+space+'.';
    write('switch-note',note);
  }
  function switchRegime(mixed) {
    const peer=counterpart(example);
    if (!peer || peer.data.isMixed!==mixed) return;
    ++selection;
    render(peer,defaultPair(peer.data),counterpart(second));
  }
  function render(first,cache,other=null,show=null,row=null) {
    example=first;
    pair=cache;
    const data=example.data;
    const pool=[...local.values(),...samples.values()];
    const groups=[];
    for (const [label,entries] of [
      ['Your results',pool.filter(e=>e.private)],
      ['Same precision for keys and values',pool.filter(e=>!e.private&&!e.data.isMixed)],
      ['Mix Q8 and Q4',pool.filter(e=>!e.private&&e.data.isMixed)]
    ]) {
      if (!entries.length) continue;
      const group=el('optgroup');
      group.label=label;
      group.append(...entries.map(e=>new Option(title(e),e.id)));
      groups.push(group);
    }
    $('model').replaceChildren(...groups);
    $('model').value=example.id;
    showRegime(example);
    for(const k of pairs) {
      const choice=data.compare(k);
      write(k,choice.to+' vs '+choice.from);
      $(k).setAttribute('aria-pressed',String(k===pair));
    }
    write('pair-label',data.isMixed?(first.private||!data.full?'K8 V4 means Q8 keys and Q4 values':'Keys first, values second'):'KV cache');
    $('start').classList.toggle('mixed',data.isMixed);
    hide('private',!local.size);
    write('local-info',local.size===2?'Two local reports are open in this tab.':'One local report is open in this tab.');
    diff=data.compare(pair);
    const {item,ref,to,from,net,missed,retained}=diff;
    const swap=data.isMixed&&pair==='pair';
    write('change-label',swap?'Q8 keys → Q8 values':from+' → '+to+' cache');
    write('changed',fmt(item.changed));
    write('change-unit',item.changed===1?'answer changed':'answers changed');
    const change=fmt(Math.abs(net))+(net>0?' more':' fewer');
    const shift=net===0?'Both got '+fmt(ref.correct)+' right.':
      swap?'Q8 keys got '+fmt(ref.correct)+' right. Q8 values got '+fmt(item.correct)+' right, '+change+'.':
      to+' got '+fmt(item.correct)+' right, '+change+' than '+from+' ('+fmt(ref.correct)+').';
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
    hide('overview',!full.length||!example.data.full);
    if(!full.length||!example.data.full) return;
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
        example.data.threads===4?'We used the KV Choices runner on four CPU threads. Only text went into the model.':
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
  // Export one published comparison. Never read a local report or question text.
  function drawMap(entry,key) {
    const {item,ref,from,to,turns,fromMiB,toMiB,net}=entry.data.compare(key);
    const canvas=el('canvas');
    canvas.width=2400;
    canvas.height=1260;
    const g=canvas.getContext('2d',{alpha:false});
    g.scale(2,2);
    const ink='#103c37',green='#006451',muted='#4e625d',lime='#d2f98b',peach='#ffb298';
    function text(str,x,y,size,weight=550,color=ink,align='left',family='Inter') {
      g.font=weight+' '+size+'px '+family+',sans-serif';
      g.fillStyle=color;
      g.textAlign=align;
      g.fillText(str,x,y);
    }
    function box(x,y,w,h,r,c) {
      g.fillStyle=c;
      g.beginPath();
      g.roundRect(x,y,w,h,r);
      g.fill();
    }
    function mark(x,y,state) {
      g.fillStyle=state===1?lime:peach;
      g.fillRect(x-4.5,y-1.5,9,3);
      if(state===1)g.fillRect(x-1.5,y-4.5,3,9);
    }
    const label=c=>c==='K8 V4'?'Q8 keys, Q4 values':c==='K4 V8'?'Q4 keys, Q8 values':c;
    g.fillStyle='#f4f6f1';
    g.fillRect(0,0,1200,630);
    text('Which GGUF?',44,58,27,740);
    text('WinoGrande   /   '+fmt(entry.data.n)+' questions',1156,57,21,500,muted,'right','Plex');
    text(entry.name+'  ·  '+entry.quant,42,128,45,710);
    text(label(from)+'  →  '+label(to),43,175,29,610,green);
    text('KV cache',1156,174,22,540,muted,'right');

    text(fmt(item.changed),38,310,112,660,green);
    text('answers changed',45,355,36,630);
    text(fmt(ref.correct)+' → '+fmt(item.correct)+' correct',45,412,31,640);
    const delta=net===0?'Same total score':fmt(Math.abs(net))+(net>0?' more correct':' fewer correct');
    text(delta,46,449,23,520,muted);
    const note=entry.data.isMixed?'KV buffers   '+(mib(fromMiB)===mib(toMiB)?mib(toMiB)+' each':mib(fromMiB)+' → '+mib(toMiB)):
      'Same weights and questions';
    text(note,46,506,21,560,green);

    box(537,208,619,322,22,ink);
    for(let i=0;i<entry.data.n;i++) {
      const x=561+(i%53)*11, y=231+Math.floor(i/53)*10.25;
      const state=turns.get(i);
      if(state)mark(x,y,state);
      else {
        g.fillStyle='#72948c';
        g.beginPath();
        g.arc(x,y,2,0,Math.PI*2);
        g.fill();
      }
    }
    mark(565,498,1);
    text(fmt(item.gained.length)+' gained',581,505,20,590,lime);
    mark(751,498,-1);
    text(fmt(item.lost.length)+' lost',767,505,20,590,peach);
    text(fmt(entry.data.n-item.changed)+' unchanged',1132,505,20,540,'#daebe6','right');
    box(44,555,1112,1,0,'#bfcec4');
    text('llama.cpp b13638 · CPU · '+entry.data.threads+' threads',44,596,20,570,muted);
    text('paul-cch.github.io/which-gguf/kv-choices/',1156,596,20,500,green,'right','Plex');
    return canvas;
  }
  async function saveMap() {
    const entry=example,key=pair;
    if(!entry.data.full||samples.get(entry.id)!==entry||second) return;
    try {
      await document.fonts.ready;
      if(entry!==example||key!==pair||second) return;
      drawMap(entry,key).toBlob(blob=>{
        if(entry!==example||key!==pair||second) return;
        if(blob) download(blob,'kv-choices-'+entry.id+'-'+key+'.png');
        else write('copied','Could not save an image. Try the CSV download.');
      },'image/png');
    } catch {
      write('copied','Could not save an image. Try the CSV download.');
    }
  }
  function save() {
    const blob=new Blob([ChoiceReport.csv(example.data)],{type:'text/csv;charset=utf-8'});
    download(blob,'kv-choices-'+(example.private?'local':example.id)+'-rows.csv');
  }
  function download(blob,name) {
    const url=URL.createObjectURL(blob),a=el('a');
    a.href=url;
    a.download=name;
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
    $('uniform').onclick=()=>switchRegime(false);
    $('mixed').onclick=()=>switchRegime(true);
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
    $('save-map').onclick=saveMap;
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
    function followExample() {
      choose(false);
      if (!location.hash.startsWith('#model=')) return;
      $('model').focus({preventScroll:true});
      $('start').scrollIntoView({block:'start'});
    }
    window.addEventListener('hashchange',followExample);
    // A selected example may already be in the address bar even after a manual switch.
    for(const a of document.querySelectorAll('a[href^="#model="]')) {
      a.addEventListener('click',event=>{
        if (!event.ctrlKey&&!event.metaKey&&!event.shiftKey&&!event.altKey&&a.hash===location.hash) followExample();
      });
    }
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
