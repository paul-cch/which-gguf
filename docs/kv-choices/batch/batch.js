/* A changed row has enough information to recover all six binary decisions. */
'use strict';
const BatchView = (() => {
  const names = ['F16','Q8','Q4'];
  const pairs = {q4:[0,2],q8:[0,1],q4q8:[1,2]};
  const effects = {
    opposite:'Opposite directions',
    batched:'Only in batches',
    single:'Only one at a time',
    gain:'Gained in both',
    loss:'Lost in both'
  };
  function analyze(data, pair) {
    if (!Object.hasOwn(pairs,pair)) throw Error('Invalid comparison');
    const [a,b] = pairs[pair];
    const groups = Object.fromEntries(Object.keys(effects).map(key=>[key,[]]));
    const all = [];
    for (const [id,...r] of data.changed) {
      const first = r[b]-r[a], second = r[3+b]-r[3+a];
      if (!first && !second) continue;
      const key = !first ? 'single' : !second ? 'batched' : first!==second ? 'opposite' :
        first===1 ? 'gain' : 'loss';
      const row = {id,key,first,second,answers:[[r[a],r[b]],[r[3+a],r[3+b]]]};
      groups[key].push(row);
      all.push(row);
    }
    const cards = ['first','second'].map((side,i)=>{
      const gained = all.filter(t=>t[side]>0).length;
      const lost = all.filter(t=>t[side]<0).length;
      const before = data.correct[a+3*i], after = data.correct[b+3*i];
      if (after-before !== gained-lost) throw Error('Invalid paired totals');
      return {before,after,gained,lost};
    });
    const overlap = groups.gain.length + groups.loss.length + groups.opposite.length;
    return {a:names[a],b:names[b],groups,cards,all,overlap};
  }

  function decode(hash,data) {
    const params = new URLSearchParams(hash.replace(/^#/,''));
    const pair = Object.hasOwn(pairs,params.get('pair')) ? params.get('pair') : 'q4';
    const result = analyze(data,pair);
    const id = params.get('row');
    const match = id!==null && result.all.find(t=>String(t.id)===id);
    const key = match?.key || (Object.hasOwn(effects,params.get('effect')) ? params.get('effect') : 'opposite');
    return {pair,key,result,row:match || result.groups[key][0]};
  }

  function encode(s) {
    return '#pair='+s.pair+'&effect='+s.key+'&row='+s.row.id;
  }
  return {names,pairs,effects,analyze,decode,encode};
})();

if (typeof module!=='undefined') module.exports = BatchView;
else initBatch();

function initBatch() {
  const $ = id=>document.getElementById(id);
  const el = (tag,text,cls='')=>{
    const node=document.createElement(tag);
    if (text!==null) node.textContent=text;
    if (cls) node.className=cls;
    return node;
  };
  let s = BatchView.decode(location.hash,BatchData), questions=null;
  function bar(lost,gained) {
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox','0 0 300 16');
    svg.setAttribute('aria-hidden','true');
    const rect=(x,width,fill,y=3,height=10)=>{
      const node=document.createElementNS(svg.namespaceURI,'rect');
      for (const [k,v] of Object.entries({x,y,width,height,fill,rx:2})) node.setAttribute(k,v);
      svg.append(node);
    };
    rect(0,300,'#2d5651');
    rect(149-2*lost,2*lost,'#ffb298');
    rect(151,2*gained,'#b7ee99');
    rect(149,2,'#fff',0,16);
    return svg;
  }
  function card(row,i) {
    const {before,after,gained,lost}=row;
    const block=el('article',null);
    const delta=after-before, sign=delta>0 ? '+' : '−';
    const totals=el('div',null,'totals');
    totals.append(el('span',lost+' lost','loss'),el('span',gained+' gained','win'));
    block.append(el('h3',i ? 'One at a time' : 'Up to eight together'),
      el('p',delta===0 ? 'No net change' : sign+Math.abs(delta)+' correct','delta'),
      el('p',before+' → '+after+' correct · '+(lost+gained)+' changed','count'),
      bar(lost,gained),totals);
    return block;
  }
  function select(index,save=true) {
    const list=s.result.groups[s.key];
    s.row=list[(index+list.length)%list.length];
    const {id,answers}=s.row;
    $('item').value=String(id);
    $('position').textContent=(list.indexOf(s.row)+1)+' of '+list.length;
    $('status').textContent='';
    $('example').href=ChoiceText.source+id;
    const q=questions?.[id];
    $('question').replaceChildren();
    if (q) $('question').append(q.sentence[0],el('mark',q.options[q.gold]),q.sentence[1]);
    else $('question').textContent='Row '+id+' · '+BatchView.effects[s.key];
    $('a').textContent=s.result.a;
    $('b').textContent=s.result.b;
    $('answers').replaceChildren(...answers.map((r,i)=>{
      const tr=el('tr',null), heading=el('th',i ? 'One' : 'Up to eight');
      heading.scope='row';
      tr.append(heading);
      for (const correct of r) {
        const td=el('td',null);
        const label=correct ? '✓ Right' : '× Wrong';
        td.append(el('span',label,correct ? 'good' : 'bad'));
        if (q) td.append(el('small',q.options[correct?q.gold:1-q.gold]));
        tr.append(td);
      }
      return tr;
    }));
    if (save) {
      try {history.replaceState(null,'',BatchView.encode(s));} catch { /* Local file URLs can be immutable. */ }
    }
  }

  function group(key,id,save=true) {
    s.key=key;
    for (const b of $('filters').children) b.setAttribute('aria-pressed',String(b.dataset.effect===key));
    const list=s.result.groups[key];
    $('item').replaceChildren(...list.map(({id})=>new Option(String(id),String(id))));
    select(Math.max(0,list.findIndex(t=>t.id===id)),save);
  }
  function draw(save=true) {
    const {overlap,groups,cards,all}=s.result;
    for (const b of $('pairs').children) b.setAttribute('aria-pressed',String(s.pair===b.dataset.pair));
    $('annotation').textContent='Of the '+overlap+' questions that changed in both layouts, '+
      groups.opposite.length+' moved in opposite directions.';
    $('cards').replaceChildren(...cards.map(card));
    $('count').textContent=all.length+' questions changed in at least one layout. Choose a group to inspect the answers.';
    const filters=Object.entries(BatchView.effects).map(([key,label])=>{
      const button=el('button',null);
      button.dataset.effect=key;
      button.append(el('span',label),el('strong',groups[key].length));
      button.addEventListener('click',()=>group(key));
      return button;
    });
    $('filters').replaceChildren(...filters);
    group(s.key,s.row.id,save);
  }
  $('pairs').hidden=$('cases').hidden=false;
  for (const b of $('pairs').children) b.addEventListener('click',()=>{
    if (b.dataset.pair===s.pair) return;
    s=BatchView.decode('#pair='+b.dataset.pair+'&effect='+s.key,BatchData);
    draw();
  });
  $('item').addEventListener('change',()=>select($('item').selectedIndex));
  $('previous').addEventListener('click',()=>select($('item').selectedIndex-1));
  $('next').addEventListener('click',()=>select($('item').selectedIndex+1));

  // Links contain only public settings. The question file never enters the URL.
  $('share').addEventListener('click',async ()=>{
    const url='https://paul-cch.github.io/which-gguf/kv-choices/batch/'+BatchView.encode(s);
    try {
      await navigator.clipboard.writeText(url);
      $('status').textContent='Row link copied';
    } catch {
      const link=el('a','Row link · copy address');
      link.href=url;
      $('status').replaceChildren(link);
    }
  });
  async function load(file) {
    $('fetch').disabled=$('open').disabled=true;
    $('notice').textContent='Checking the public validation file…';
    const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),25000);
    try {
      questions=file ? await ChoiceText.open(file,BatchData.input) :
        await ChoiceText.load(controller.signal,BatchData.input);
      $('opt').hidden=true;
      select($('item').selectedIndex,false);
      $('status').textContent='1,267 rows verified';
      $('item').focus({preventScroll:true});
    } catch (error) {
      $('notice').textContent=error.publicMessage || 'Could not load the questions. Open the original CSV or try again later.';
    } finally {
      clearTimeout(timeout);
      $('fetch').disabled=$('open').disabled=false;
    }
  }
  if (location.protocol==='file:') $('fetch').hidden=true;
  $('fetch').addEventListener('click',()=>load());
  $('open').addEventListener('click',()=>$('file').click());
  $('file').addEventListener('change',()=>{
    const file=$('file').files[0];
    $('file').value='';
    if (file) load(file);
  });
  function go() {
    if (!/^#(?:pair|effect|row)=/.test(location.hash)) return;
    s=BatchView.decode(location.hash,BatchData);
    draw(false);
    if (location.hash.includes('row=')) $('cases').scrollIntoView();
  }
  draw(false);
  go();
  addEventListener('hashchange',go);
}
