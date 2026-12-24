/* Compare settings on a single file. Keep rotation-off controls out of the memory search. */
const CachePrecision = (() => {
  'use strict';
  const unit = 2 ** 20;
  const cutoffs = [0,1,2,5,10];
  const pair = r => r.k.toUpperCase() + ' / ' + r.v.toUpperCase();
  const mib = n => (n/unit).toLocaleString('en-US',{maximumFractionDigits:4});
  const slug = m => m.name.toLowerCase();
  function findBest(settings,limit) {
    if (!cutoffs.includes(limit)) throw Error('Unknown cutoff');
    const base = settings.find(r => !r.off && r.k==='f16' && r.v==='f16');
    if (!base || settings.some(r=>!Number.isFinite(r.ppl) || r.ppl<1 ||
         !Number.isSafeInteger(r.kv) || r.kv<=0 || r.kv>r.context)) throw Error('Bad measurement');
    const rows = settings.filter(r=>!r.off).sort((a,b)=>a.kv-b.kv || a.ppl-b.ppl);
    // Compare the evaluator's four displayed decimals as integers, including exact ties.
    const eligible = rows.filter(r=>Math.round(r.ppl*10000)*100<=Math.round(base.ppl*10000)*(100+limit));
    const smallest = eligible.filter(r=>r.kv===eligible[0].kv);
    return {rows,base,smallest};
  }
  function start(study,original) {
    if (study.corpus!==original.corpus || study.runtime!==original.runtime ||
        study.original!==original.protocol) throw Error('Different experiment');
    const $ = id => document.getElementById(id);
    const el = (tag,text) => {const node=document.createElement(tag);node.textContent=text;return node;};
    const choose = $('control-model'), threshold = $('control-cut');
    for (const m of study.results) {
      const file = original.results.find(row=>row.sha256===m.file_sha256);
      if (!file || file.name!==m.name || file.cells.some((r,i)=> {
        const s = m.settings[i];
        return r.ppl!==s.ppl || r.key+r.value!==s.kv || r.context!==s.context ||
          s.k!==original.formats[Math.floor(i/3)] || s.v!==original.formats[i%3];
      })) throw Error('Baseline changed');
      choose.add(new Option(m.name.replaceAll('-',' '),slug(m)));
    }
    function render() {
      const m = study.results[choose.selectedIndex];
      const limit = +threshold.value;
      const {base,rows,smallest} = findBest(m.settings,limit);
      const winner=smallest[0];
      const delta = 100*(1-winner.kv/base.kv);
      $('control-pair').textContent = smallest.map(pair).join(' or ');
      const lead = smallest.length>1 ? 'The smallest settings tie. The first uses ' : 'This setting uses ';
      $('control-result').textContent = lead + mib(winner.kv) + ' MiB of KV memory' +
        (delta>0 ? ', ' + delta.toFixed(1) + '% less than F16.' : ', the same as F16.') +
        ' Perplexity was ' + winner.ppl.toFixed(4) + ' versus ' + base.ppl.toFixed(4) + ' for F16.';
      $('control-bars').replaceChildren();
      for (const r of [base,...smallest.filter(r=>r!==base)]) {
        const line=el('div',''), track=el('div',''), bar=el('i','');
        bar.style.width = 100*r.kv/base.kv+'%';
        track.append(bar);
        line.append(el('span',pair(r)),track,el('span',mib(r.kv)+' MiB'));
        $('control-bars').append(line);
      }
      $('control-cost').textContent = 'The full context for ' + pair(winner) + ' was ' + mib(winner.context) +
        ' MiB, including ' + mib(winner.context-winner.kv) + ' MiB outside the KV buffer. Weights and compute are separate.';
      $('control-command').textContent = smallest.map(r=>'-ctk ' + r.k + ' -ctv ' + r.v).join('\n');
      $('other-formats').replaceChildren();
      for (const r of rows) {
        const tr=el('tr',''), label=el('th',pair(r));
        label.scope='row';
        if (smallest.includes(r)) {
          label.append(el('small','Smallest fit'));
          tr.className='minimum';
        }
        tr.append(label,el('td',mib(r.kv)),el('td',mib(r.context)),el('td',r.ppl.toFixed(4)));
        $('other-formats').append(tr);
      }
      $('rotations').replaceChildren();
      for (const off of m.settings.filter(r=>r.off)) {
        const normal=rows.find(r=>r.k===off.k && r.v===off.v);
        if (!normal || normal.kv!==off.kv) throw Error('Different KV buffers');
        const tr=el('tr',''),label=el('th',pair(off));
        label.scope='row';
        tr.append(label,el('td',normal.ppl.toFixed(4)),el('td',off.ppl.toFixed(4)),
          el('td',(off.ppl/normal.ppl).toFixed(3)+'×'));
        $('rotations').append(tr);
      }
      const a=m.rotation;
      $('rotation-result').textContent = 'With Q4_0 keys and F16 values, turning rotation off ' +
        (a.ratio===1?'left perplexity unchanged.': (a.ratio<1?'lowered':'raised') +
         ' perplexity by ' + Math.abs(a.ratio*100-100).toFixed(1)+'%.') +
        ' It fell on ' + a.lower + ' of the eight passages and rose on ' + a.higher + '.' +
        (a.unresolved?' Rounding left '+a.unresolved+' unresolved.':'');
      $('rotation-check').textContent = m.f16.ratio===1 ? 'F16 uses no rotation. Its final reading was unchanged.' :
        'F16 uses no rotation. Its control reading changed by a factor of '+m.f16.ratio.toFixed(4)+'.';
      $('control-link').href = 'https://paul-cch.github.io/which-gguf/kv-cache/#precision?' +
        new URLSearchParams({model:slug(m),limit});
    }
    function open() {
      const linked=location.hash.startsWith('#precision?');
      const p=new URLSearchParams(linked?location.hash.slice(11):location.search);
      const option=study.results.find(m=>slug(m)===p.get('model'));
      choose.value=slug(option||study.results[0]);
      const limit = p.get('limit');
      threshold.value = cutoffs.map(String).includes(limit) ? limit : '2';
      render();
      if (linked) $('precision').scrollIntoView();
    }
    choose.onchange=threshold.onchange=render;
    window.addEventListener('hashchange',()=>{if(location.hash.startsWith('#precision?')) open();});
    open();
  }
  return {findBest,start};
})();
if (typeof module!=='undefined') module.exports=CachePrecision;
if (typeof document!=='undefined') CachePrecision.start(window.KV_CONTROLS,window.KV_STUDY);
