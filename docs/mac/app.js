(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = text => String(text).replace(/[&<>"']/g, c =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
  const home = 'https://paul-cch.github.io/which-gguf/';
  const picker = window.OFFLINE_KIT ? 'which-gguf.html' : window.OFFLINE_MAC ? home : '../';
  const fields = ['memory','compare','reserve','ctx','kv','bits'];
  const name = kv => kv === 'f16' ? 'F16' : kv.toUpperCase();
  const context = n => n / 1024 + 'K';
  const models = n => n === 1 ? '1 model' : n + ' models';
  const quantity = n => Math.abs(n) < Fit.GiB / 10 ?
    Math.ceil(Math.abs(n) / 2**20) + ' MiB' : (Math.abs(n) / Fit.GiB).toFixed(2) + ' GiB';
  let index, s, data, visible, timer;
  function link() {
    return home+'mac/#'+Mac.encode(s);
  }
  function remember() {
    try { history.replaceState(null,'','#'+Mac.encode(s)); } catch {}
  }
  function chart() {
    $('subtitle').textContent = context(s.ctx)+' context · '+name(s.kv)+' · '+s.reserve+' GiB kept free';
    const current = document.activeElement?.dataset.size;
    const max = data.all;
    $('bars').innerHTML = data.chart.map(t => {
      const label = t.size+' GiB';
      const text = label+' '+(t.n === null ? '— No budget left after reserve' : models(t.n));
      return `<button type="button" class="${s.memory===t.size?'here':''}" data-size="${t.size}"
        aria-pressed="${s.compare===t.size}" ${t.n===null?'disabled':''} title="${text}">
        <span>${label} </span><i aria-hidden="true"><em style="width:${100*t.n/max}%"></em></i>
        <b>${t.n ?? '—'}<span class="sr"> ${t.n===null?'no budget after reserve':t.n===1?'model':'models'}</span></b></button>`;
    }).join('');
    if (current) $('bars').querySelector('[data-size="'+current+'"]')?.focus({preventScroll:true});
    const diff = data.other - data.fits;
    const suffix = diff ? models(Math.abs(diff))+(diff>0?' added':' lost') : 'No change in model count';
    $('movement').textContent = s.memory+' → '+s.compare+' GiB · '+suffix;
    $('balance').textContent = models(data.fits)+' within budget at '+s.memory+' GiB, '+data.other+' at '+s.compare+
      ' GiB. '+data.plans+' of '+data.all+' model names have a matching file and context.';
    $('review').textContent = (diff ? 'See what changes' : 'See all models')+' ↓';
  }
  function margin(plan,budget,label) {
    const diff = plan ? budget - plan.total : null;
    const text = diff === null ? 'No plan' : diff < 0 ? 'Over by' : diff < Fit.GiB / 2 ? 'Tight' : 'Fits';
    return `<div><span class="mobile">${label}</span><strong class="${diff===null?'':diff<0?'over':'ok'}">${text}</strong>
      <small>${diff===null?'—':quantity(diff)+(diff>=0?' free':'')}</small></div>`;
  }
  function result(row) {
    const cache = s.tab==='cache';
    const alt = cache && !row.here;
    const choice = alt ? row.alternative : row.smallest;
    const title = esc(row.name);
    if (!choice) {
      return `<div class="row item"><div class="desc"><b>${title}</b><small>No file for this label and context</small></div></div>`;
    }
    const p = choice.main;
    const label = s.memory+' GiB';
    const otherLabel = cache ? name(Mac.next(s.kv)) : s.compare+' GiB';
    const first = cache ? name(s.kv) : label;
    const [memory,kv] = alt ? [s.memory,Mac.next(s.kv)] :
      !cache && !row.here && row.there ? [s.compare,s.kv] : [s.memory,s.kv];
    const url = picker+'#'+Mac.picker(choice,s,memory,kv);
    const sub = choice.source.repo.split('/')[0]+' · '+choice.build.quant;
    return `<a class="row item" href="${esc(url)}" title="Open ${title} with ${memory} GiB and ${name(kv)} in the picker">
      <div class="desc"><b>${title}</b><small>${esc(sub)}</small></div>
      <div><span class="mobile">${name(s.kv)} plan</span><strong class="amount">${p ? quantity(p.total) : '—'}</strong>
        <small>${cache ? (choice.alt ? quantity(choice.alt.total) : '—') + ' ' + otherLabel : 'b' + p.version}</small></div>
      ${margin(p,Mac.cap(s),first)}${margin(cache ? choice.alt : p,Mac.cap(s,cache?s.memory:s.compare),otherLabel)}
      <span class="arrow" aria-hidden="true">→</span></a>`;
  }
  function table() {
    const cache = s.tab==='cache';
    const labels = {fits:'Fits '+s.memory+' GiB',change:'Memory changes',cache:'Cache changes',all:'All models'};
    for (const b of $('tabs').querySelectorAll('button')) {
      const tab = b.dataset.tab;
      b.setAttribute('aria-pressed',String(tab===s.tab));
      b.innerHTML = labels[tab]+' <span>'+data[tab]+'</span>';
    }
    visible = Mac.shown(data,s.tab,$('query').value);
    const main = cache ? name(s.kv) : s.memory+' GiB';
    const other = cache ? name(Mac.next(s.kv)) : s.compare+' GiB';
    $('head').innerHTML = `<span>Model and file</span><span>${name(s.kv)} plan</span><span>${main}</span><span>${other}</span><span></span>`;
    $('caption').textContent = (cache ?
      'At '+s.memory+' GiB, these models fit with only one of '+main+' and '+other+'. Both columns use the same file.' :
      s.tab === 'change' ? 'These models fit at one memory size only. The table shows the smallest plan for each model name.' :
      'Each row shows the smallest plan that meets your filters. The file label can hide a mix of precisions.')+
      ' Select a model for more files. The CSV lists all builds for these names and includes single-output chat sizes.';
    $('list').innerHTML = visible.map(result).join('') || `<div class="empty">
      <p>${$('query').value.trim()?'No matching names here.':s.tab==='cache'?'Changing the cache leaves the same models within budget.':
        s.tab==='change'?'Both memory sizes cover the same set of models.':'No file meets these settings.'}</p>
      <button type="button" id="reset">Show all model names</button></div>`;
    $('csv').disabled = !visible.some(row=>row.files.length);
    $('list').setAttribute('aria-label',models(visible.length));
  }
  function render() {
    for (const k of fields) $(k).value = String(s[k]);
    $('reserve').max = s.memory - 0.25;
    $('compare').min = Math.max(1,s.reserve+0.25);
    data = Mac.compare(index,s);
    chart(); table(); remember();
  }
  function choose(tab,scroll=false) {
    s.tab = tab;
    if (scroll) $('query').value = '';
    table(); remember();
    if (scroll) {
      const b = $('tabs').querySelector('button[aria-pressed=true]');
      b.focus({preventScroll:true});
      $('title').closest('section').scrollIntoView();
    }
  }
  function save() {
    const url = URL.createObjectURL(new Blob([Mac.csv(visible,s)],{type:'text/csv;charset=utf-8'}));
    const a = document.createElement('a');
    a.href = url; a.download = 'apple-metal-'+s.memory+'GiB-'+context(s.ctx)+'-'+s.kv+'.csv';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  async function share() {
    try {
      await navigator.clipboard.writeText(link());
      $('share').textContent = 'Copied';
      clearTimeout(timer);
      timer = setTimeout(()=>{ $('share').textContent = 'Copy link'; },1800);
    } catch {
      $('link').value = link();
      $('manual').showModal(); $('link').select();
    }
  }
  async function fetchTable(path) {
    const r = await fetch('../'+path,{credentials:'omit'});
    if (!r.ok) throw Error('Cannot read '+path);
    return path.endsWith('.gz') ? Fit.metalResponse(r) : r.json();
  }
  async function start() {
    const [builds,metal] = window.OFFLINE_MAC || await Promise.all(['catalog.json','apple-metal.json.gz'].map(fetchTable));
    index = Fit.catalog(builds);
    index.attachMetal(metal);
    s = Mac.decode(location.hash);
    $('ctx').innerHTML = Fit.contexts.map(n=>'<option value="'+n+'">'+context(n)+'</option>').join('');
    for (const k of fields) $(k).onchange = () => {
      const p = new URLSearchParams(Mac.encode(s));
      if ($(k).value.trim()) p.set(k,$(k).value);
      s = Mac.decode(p.toString());
      render();
    };
    $('bars').onclick = e => {
      const b = e.target.closest('button');
      if (b && !b.disabled) { s.compare = Number(b.dataset.size); render(); }
    };
    $('tabs').onclick = e => { const b=e.target.closest('button'); if (b) choose(b.dataset.tab); };
    $('review').onclick = () => choose(data.change?'change':'all',true);
    $('query').oninput = table;
    $('list').onclick = e => { if (e.target.id==='reset') choose('all',true); };
    $('share').onclick = share; $('share').disabled = false;
    $('csv').onclick = save;
    $('jump').onclick = e => { e.preventDefault(); $('method').focus(); $('method').scrollIntoView(); };
    window.addEventListener('hashchange',()=>{s=Mac.decode(location.hash);$('query').value='';render();});
    $('offline').hidden = !!window.OFFLINE_MAC;
    const method = location.hash === '#method';
    render();
    $('main').hidden = false;
    $('status').hidden = true;
    if (method) $('method').scrollIntoView();
  }
  start().catch(()=>{
    $('status').innerHTML = 'Could not load a complete Metal table. Reload or <a href="https://huggingface.co/datasets/paulccg/which-gguf">open the data</a>.';
  });
})();
