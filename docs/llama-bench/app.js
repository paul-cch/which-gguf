'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const show = (id,visible) => { $(id).hidden=!visible; };
  const set = (id,value) => { $(id).textContent=value; };
  const number = n => n.toLocaleString('en-US',{maximumFractionDigits:2});
  const fixed = n => n>0 && n<.01 ? n.toPrecision(2) : n>=1e5 ? n.toExponential(2) : n.toFixed(2);
  const depth = d => d===null ? 'Unknown' : number(d);
  const type = row => ({generation:'Generation',combined:'Combined test',prompt:'Prompt processing'})[Bench.kind(row)];
  const example=Bench.parse(JSON.stringify(SpeedData.sample));
  const canonical='https://paul-cch.github.io/which-gguf/llama-bench/';
  let report,group,pick,link,workloads,busy=false,reading=0,localRate=false;
  const taskKey='ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ2_XS';
  const create = (tag,str) => {
    const node=document.createElement(tag);
    if(str!==undefined) node.textContent=str;
    return node;
  };
  function duration(n) {
    if (n<.01) return '<0.01 s';
    if (n<59.95) return (n<10?n.toFixed(2):n.toFixed(1))+' s';
    const seconds=Math.round(n);
    if (seconds<3600) return Math.floor(seconds/60)+'m '+String(seconds%60).padStart(2,'0')+'s';
    const mins=Math.round(seconds/60);
    return Math.floor(mins/60).toLocaleString('en-US')+'h '+String(mins%60).padStart(2,'0')+'m';
  }
  function error(msg='') {
    show('problem',!!msg);
    set('problem',msg);
  }
  function sharePanel(on) {
    show('share-panel',on);
    $('show-share').setAttribute('aria-expanded',String(on));
    show('fallback',false);
    $('fallback').value='';
    $('preview').value='';
    link='';
    if(!on) return;
    link=canonical+Bench.share(group.points);
    const lines=['**llama-bench · '+Bench.title(pick)+'**','',
      '| Starting tokens | Tokens/s | Std. dev. |','| ---: | ---: | ---: |'];
    for(const p of group.points) lines.push('| '+(p.depth??'Unknown')+' | '+fixed(p.rate)+' | '+
      (p.sd===null?'—':fixed(p.sd))+' |');
    lines.push('','[View this chart]('+link+')');
    $('preview').value=lines.join('\n');
    $('share-panel').scrollIntoView({block:'nearest'});
  }
  function setReport(data,mode) {
    report=data;
    error();
    set('origin',mode);
    set('label',mode==='Example'?'SmolLM2 135M · Q4_K_M · Linux CPU · b13638':
      data.format+' · '+data.rows+' test'+(data.rows===1?'':'s'));
    show('reset',mode!=='Example');
    show('raw',mode==='Example');
    const unique=new Set(data.series.map(g=>Bench.title(g.points[0]))).size===data.series.length;
    const opts=data.series.map((g,i)=>{
      const r=g.points[0];
      const label=unique ? type(r)+' · '+Bench.title(r) :
        (i+1)+' · '+Bench.title(r)+' · '+g.name+(g.info?' · '+g.info:'');
      return new Option(label,i);
    });
    $('series').replaceChildren(...opts);
    const generation=data.series.findIndex(g=>Bench.kind(g.points[0])==='generation');
    $('series').selectedIndex=Math.max(0,generation);
    $('series').disabled=opts.length===1;
    set('source',mode==='Example'?'One thread on a shared machine. These figures illustrate the test.':
      mode==='Shared'?'These figures came from a link. The original measurements have not been verified.':
      data.format.includes('Markdown')?'Markdown rounds rates and omits some test settings.':'Your report stays in this tab.');
    renderSeries();
  }
  function renderSeries() {
    group=report.series[$('series').selectedIndex];
    const rows=group.points,first=rows[0],last=rows.at(-1),metric=type(first);
    sharePanel(false);
    set('config',[group.name,group.info].filter(Boolean).join(' · '));
    set('metric',metric+' · tokens/s');
    set('count',rows.length+' reading'+(rows.length===1?'':'s'));
    const max=Math.max(...rows.map(p=>p.rate));
    const nodes=rows.map((r,i)=>{
      const b=create('button');
      b.type='button';
      b.setAttribute('aria-description','Starting tokens followed by mean '+metric.toLowerCase()+' rate in tokens per second.');
      const track=create('span'),bar=create('i');
      track.className='track';
      bar.style.width=String(100*r.rate/max)+'%';
      track.append(bar);
      b.append(create('span',depth(r.depth)),track,create('span',fixed(r.rate)));
      b.onclick=()=>select(i);
      return b;
    });
    $('bars').replaceChildren(...nodes);
    $('bars').scrollTop=0;
    const repeated=rows.some((p,i)=>i && p.depth===rows[i-1].depth);
    if (repeated || first.depth===null) set('change',repeated?
      'Each row is a separate reading. Repeated depths stay separate.':'This report omits the starting depth.');
    else if (rows.length<2) set('change','Use -d 0,1024,3072 to compare three starting depths.');
    else {
      const delta=100*(last.rate-first.rate)/first.rate;
      set('change',metric+(Math.abs(delta)<.05?' changed by less than 0.05%':' was '+number(Math.abs(delta))+
        '% '+(delta<0?'slower':'faster'))+' at '+depth(last.depth)+' tokens than at '+depth(first.depth)+'.');
    }
    show('show-share',rows.length<=20 && Bench.share(rows).length<2048);
    select(0);
  }
  function select(index) {
    pick=group.points[index];
    Array.from($('bars').children).forEach((el,i)=>el.setAttribute('aria-pressed',String(i===index)));
    const task=Bench.kind(pick), mixed=task==='combined';
    set('kind',Bench.title(pick).toUpperCase()+' · '+(pick.depth===null?'DEPTH UNKNOWN':depth(pick.depth)+' IN CACHE'));
    set('rate',fixed(pick.rate));
    set('spread',[pick.sd===null?'No spread reported':'± '+fixed(pick.sd)+' SD',
      pick.repeats ? pick.repeats+' repetition'+(pick.repeats===1?'':'s'):''].filter(Boolean).join(' · '));
    show('custom',!mixed);show('mixed',mixed);show('use-rate',task==='generation');
    if (mixed) set('mixed',number(pick.pp)+' prompt tokens and '+number(pick.tg)+' generated tokens');
    else {
      set('amount-label',task==='generation'?'Reply length in tokens':'Prompt length in tokens');
      $('lengths').replaceChildren(...(task==='generation'?[128,512,1024,4096]:[512,2048,8192,32768]).map(n=>{
        const chip=create('button',number(n));chip.type='button';
        chip.onclick=()=>{$('amount').value=n;estimate();};return chip;
      }));
    }
    set('assumption',mixed?'This rate mixes reading and writing. It cannot predict generation speed alone.':
      task==='generation'?'At this constant rate, excluding prompt time. Longer replies can slow down as the cache grows.':
      'At this constant rate, excluding generation time. Prompt speed also depends on batch size.');
    estimate();
  }
  function estimate() {
    const mixed=Bench.kind(pick)==='combined',n=mixed?pick.pp+pick.tg:$('amount').valueAsNumber;
    set('elapsed',Number.isInteger(n) && n>0 && (mixed||n<=1e6)?
      'About '+duration(n/pick.rate)+(mixed?' for this test':''):'Enter 1 to 1,000,000 tokens.');
  }

  function paste(open) {
    show('paste-panel',open);
    $('paste').setAttribute('aria-expanded',String(open));
    if(open) $('pasted').focus();
    else $('pasted').value='';
  }
  function freeHash() {
    if(location.hash.startsWith('#bench=')||location.hash.startsWith('#task=')){
      try {history.replaceState(null,'',location.pathname+location.search);} catch {}
    }
  }
  function clearRate() {
    if (localRate) {
      $('throughput').value=25;localRate=false;
      set('scenario','25 tokens/s is an example. Use a rate measured with this model at a similar depth.');
      taskResult();
    }
  }
  async function importData(files,raw) {
    const seq=++reading;
    try {
      if (files.length>8 || files.reduce((total,file)=>total+file.size,0)>Bench.byteLimit)
        throw Error('Choose up to eight files and 4 MiB in total.');
      const texts=raw===undefined?await Promise.all(files.map(f=>f.text())):[raw];
      if(seq!==reading) return;
      const all=texts.map(Bench.parse);
      const rows=all.reduce((total,a)=>total+a.rows,0);
      if (!rows || rows>Bench.rowLimit) throw Error('Choose between 1 and 2,000 tests in total.');
      const format=[...new Set(all.map(a=>a.format))].join(' + ');
      const series=all.flatMap((f,i)=>f.series.map(g=>all.length===1 ? g : {...g,name:'File '+(i+1)+' · '+g.name}));
      freeHash();clearRate();paste(false);setReport({series,format,rows},'Local');
    } catch (e) {
      if(seq===reading) error((e instanceof Error && e.name==='Error'?e.message:'Could not read this file.')+
        ' The previous chart is still shown.');
    }
  }
  $('open').onclick=()=>$('file').click();
  $('file').onchange=()=>{
    const files=[...$('file').files];$('file').value='';
    if(files.length) importData(files);
  };
  $('paste').onclick=()=>paste($('paste-panel').hidden);
  $('cancel').onclick=()=>{paste(false);error();$('paste').focus();};
  $('read').onclick=()=>importData([],$('pasted').value);
  $('reset').onclick=()=>{
    ++reading;freeHash();clearRate();paste(false);setReport(example,'Example');
    $('open').focus();
  };
  $('series').onchange=renderSeries;
  $('amount').oninput=estimate;
  $('show-share').onclick=()=>sharePanel($('share-panel').hidden);
  $('close-share').onclick=()=>{sharePanel(false);$('show-share').focus();};
  for (const event of ['dragover','drop']) window.addEventListener(event,e=>e.preventDefault());
  $('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('drag');};
  $('drop').ondragleave=()=>$('drop').classList.remove('drag');
  $('drop').ondrop=e=>{
    e.preventDefault();$('drop').classList.remove('drag');
    if(e.dataTransfer.files.length) importData([...e.dataTransfer.files]);
  };

  function copy(id,value,fallback) {
    const b=$(id),label=b.textContent;
    b.onclick=async()=>{
      const text=value();
      try {
        await navigator.clipboard.writeText(text);
        b.textContent='Copied';
        setTimeout(()=>{b.textContent=label;},1800);
      } catch {
        if(fallback==='command'){
          const range=document.createRange();range.selectNodeContents($('command'));
          const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);
        }else{
          show(fallback,true);$(fallback).value=text;$(fallback).focus();$(fallback).select();
        }
        b.textContent='Select and copy';setTimeout(()=>{b.textContent=label;},2600);
      }
    };
  }
  copy('copy-md',()=>$('preview').value,'preview');
  copy('copy-chart',()=>link,'fallback');
  copy('copy-cmd',()=>$('command').textContent,'command');
  $('csv').onclick=()=>{
    const rows=['series_id,n_prompt,n_gen,n_depth,avg_ts,stddev_ts'];
    for(const [index,g] of report.series.entries()) for(const r of g.points)
      rows.push([index+1,r.pp,r.tg,r.depth,r.rate,r.sd].join(','));
    const csv=new Blob([rows.join('\n')+'\n'],{type:'text/csv'});
    const a=create('a');a.href=URL.createObjectURL(csv);a.download='llama-bench-numbers.csv';
    document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  };

  function view(tasks) {
    show('viewer',!tasks);show('tasks',tasks);
    $('bench-tab').setAttribute('aria-pressed',String(!tasks));
    $('tasks-tab').setAttribute('aria-pressed',String(tasks));
    set('title',tasks?'How fast is fast enough?':'How fast is your GGUF?');
    set('subtitle',tasks?'Budget time for the tokens a coding agent writes.':'See how generation speed changes as the chat fills up.');
  }
  $('task').replaceChildren(...SpeedData.keys.map(k=>new Option(k.replace(':',' · '),k)));
  $('task').value=taskKey;
  function taskResult() {
    const key=$('task').value,r=workloads?.get(key);
    for(const id of ['cpu','gpu']) $(id).href=$(id).href.split('#')[0]+'#'+new URLSearchParams({pick:key,all:'1'});
    show('task-data',r);show('connect',!r);
    if(!r)return;
    set('grade',number(r.grade)+'% pass rate. OpenEvals graded '+r.graded+' of 113 tasks. '+r.timedOut+
      ' of '+r.graded+' trials reached the agent time limit.');
    set('rig',r.host);
    set('ref-rate',number(r.rate)+' tokens/s median over '+number(r.responses)+' responses. The middle 80% ran at '+
      number(r.low)+'–'+number(r.high)+' tokens/s.');
    set('trials',r.terminalTimeouts+' of '+r.terminalTrials+' trials reached the time limit.');
    show('split',r.total);show('nosplit',!r.total);
    if(r.total){
      const frac=r.reasoning/r.total;
      set('tokens',number(r.total)+' output tokens per task on average');
      $('reason').style.width=(frac*100)+'%';
      set('reason-text',Math.round(frac*100)+'% reasoning');set('answer-text',(100-Math.round(frac*100))+'% answer');
    }
    const speed=$('throughput').valueAsNumber,minutes=$('budget').valueAsNumber;
    if(!r.total || !$('throughput').checkValidity() || !$('budget').checkValidity() || !speed || !minutes){
      set('result','—');set('needed','—');
      set('result-label',r.total?'Enter a speed of at least 0.01 tokens/s and 0.1 to 10,080 minutes.':'No verified count for this Pi run.');
      set('target','For the time you entered');return;
    }
    const t=Bench.timing(r.total,speed,minutes);
    set('result',duration(t.seconds));
    set('result-label','For '+number(r.total)+' tokens at '+fixed(speed)+' tokens/s.');
    set('needed',fixed(Math.ceil(t.required*100)/100));
    set('target','To write that many tokens in '+number(minutes)+' minutes. '+(r.total<=t.budget?
      'Your rate meets this budget.':'That’s faster than the rate you entered.'));
  }
  async function load() {
    if(busy||workloads)return;
    busy=true;$('fetch').disabled=true;
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),25000);
    set('request','Checking the four public files and matching the Pi runs…');
    try {
      const rows=await BenchTasks.load(SpeedData.keys,controller.signal);
      if(rows.size!==SpeedData.keys.length || [...rows.values()].some(r=>!r.total)) throw Error();
      workloads=rows;taskResult();
    } catch {
      set('request','Could not verify the OpenEvals snapshot. Check your connection and try again. Local charts still work.');
    } finally {clearTimeout(timer);busy=false;$('fetch').disabled=false;}
  }
  $('fetch').onclick=load;
  $('task').onchange=()=>{freeHash();taskResult();};
  $('throughput').oninput=()=>{
    localRate=false;set('scenario','This scenario uses the speed you entered. It stays in this tab.');taskResult();
  };
  $('budget').oninput=taskResult;
  $('use-rate').onclick=()=>{
    if(Bench.kind(pick)!=='generation')return;
    $('throughput').value=pick.rate;localRate=true;
    set('scenario','From '+Bench.title(pick)+' at '+depth(pick.depth)+' starting tokens. Treat this as a hypothetical rate unless the model, settings and hardware match.');
    view(true);taskResult();$('task').focus({preventScroll:true});$('title').scrollIntoView({block:'nearest'});
  };
  $('tasks-tab').onclick=()=>{view(true);taskResult();};
  $('bench-tab').onclick=()=>{freeHash();view(false);};
  $('back').onclick=()=>{freeHash();view(false);$('open').focus();};
  function start() {
    const hash=location.hash;
    if(hash==='#method'){$('method').open=true;return;}
    if(hash.startsWith('#bench=')){
      view(false);
      try {clearRate();setReport(Bench.shared(hash),'Shared');}
      catch {error('This chart link is invalid. The chart below has not changed.');}
    }else if(hash.startsWith('#task=')) {
      const key=new URLSearchParams(hash.slice(1)).get('task');
      if(!SpeedData.keys.includes(key)){error('Unknown coding model. Use the Coding tasks tab to choose one.');return;}
      $('task').value=key;view(true);taskResult();
    }
  }
  setReport(example,'Example');start();window.addEventListener('hashchange',start);
  for(const a of document.querySelectorAll('a[href="#method"]'))a.addEventListener('click',()=>{$('method').open=true;});
})();
