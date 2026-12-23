/* Each setting uses the same eight windows within a given model. */
const CacheStudy = (() => {
  'use strict';
  const MiB = 2 ** 20;
  const names = {reference:'Starting point',q8_cache:'Q8 cache',q4_cache:'Q4 cache',q3_weights:'Q3 weights'};
  function compare(model,need,from) {
    if (!Number.isFinite(need) || need < 0 || need > 9999) throw RangeError('MiB to free');
    const band = ['all','1024','2048','4096'].indexOf(from);
    if (band === -1) throw RangeError('Invalid prefix band');
    const [base,...choices] = Object.entries(names).map(([id,name]) => {
      const p = model.profiles[id];
      const stats = band ? p.bands[band-1] : p.all;
      const windows = band ? stats.window_kl : p.windows.map(w => w.kl);
      return {id,name,p,stats,windows,meets:p.saved >= need * MiB};
    });
    const ranked = [base,...choices].filter(a => a.meets)
      .sort((a,b) => a.stats.kl - b.stats.kl || b.p.saved - a.p.saved);
    return {base,choices,best:need === 0 ? base : ranked[0],max:Math.max(...choices.map(r => r.p.saved))};
  }
  return {compare,MiB};
})();
if (typeof module !== 'undefined') module.exports = CacheStudy;
if (typeof document !== 'undefined') (async () => {
  'use strict';
  const $ = id => document.getElementById('quality-' + id);
  const el = (tag,text,cls) => {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  };
  const n = x => x.toLocaleString('en-US');
  const mib = x => (x/CacheStudy.MiB).toFixed(2) + ' MiB';
  const kl = x => x === 0 ? '0' : Number(x.toPrecision(3)).toString();
  const change = x => (x > 1 ? '+' : '') + ((x - 1) * 100).toFixed(2) + '%';
  function plan(model,row) {
    const link = el('a',row.name + ' ↗');
    link.href = '../#' + new URLSearchParams({repo:model.repo,quant:row.p.quant,kv:row.p.kv,ctx:8192,device:'cpu'});
    return link;
  }
  function metric(label,value,share) {
    const m = el('div',null,'measure');
    const strip = el('div',null,'strip');
    const bar = el('div');
    bar.style.width = 100 * share + '%';
    strip.append(bar);
    m.append(el('span',label),el('b',value),strip);
    return m;
  }
  function render(model,need,from) {
    const {base,choices,best,max} = CacheStudy.compare(model,need,from);
    const top = Math.max(...choices.map(r => r.stats.kl));
    const message = $('result');
    if (!best) {
      message.replaceChildren(el('strong','None of these changes frees enough memory. '),
        'The most you can save with one of them is ' + mib(max) + '.');
    } else if (best === base) {
      message.textContent = 'The starting point fits. Keep the Q4_K_M file and F16 cache.';
    } else {
      const others = choices.filter(r => r.meets && r !== best);
      const why = others.length ? ' It has the lowest mean KL among the options that fit.' :
        ' It’s the only tested change that frees enough memory.';
      message.replaceChildren(el('strong',best.name + ' saves ' + mib(best.p.saved) + '.'),why);
    }
    const caution = best && best.stats.ppl_ratio >= 2;
    if (caution) {
      message.append(el('strong','Perplexity rose to ' + best.stats.ppl_ratio.toFixed(2) +
        '× the starting point on this sample. Consider a shorter context before using this setting.','caution'));
    }
    message.classList.toggle('short',!best || !!caution);
    $('base').replaceChildren(plan(model,base),' · Q4_K_M with F16 cache · ' + mib(base.p.bytes));
    $('chart').replaceChildren(...choices.map(row => {
      const line = el('div',null,'setting' + (row === best ? ' picked' : ''));
      const label = el('div',null,'setting-title');
      label.append(plan(model,row),el('small',row.p.quant + ' · ' + row.p.kv.toUpperCase()));
      label.append(el('small', row.meets ? mib(row.p.bytes) + ' total' : 'Short by ' + mib(need*CacheStudy.MiB-row.p.saved)));
      line.append(label,
        metric('RAM saved',mib(row.p.saved),row.p.saved / max),
        metric('Mean KL ↓',kl(row.stats.kl),top ? row.stats.kl / top : 0));
      return line;
    }));
    const repo = el('a','Pinned GGUF files ↗');
    repo.href = 'https://huggingface.co/' + model.repo + '/tree/' + model.revision;
    $('meta').replaceChildren(n(base.stats.n) + ' predictions per setting · KL in nats · ',repo);
    $('detail').replaceChildren(...[base,...choices].map(row => {
      const item = el('div',null,'quality-stats');
      item.append(el('b',row.name));
      const data = [
        ['Changed',n(row.stats.changed) + ' (' + (100*row.stats.changed/row.stats.n).toFixed(1) + '%)'],
        ['Correct',n(row.stats.correct) + ' / ' + n(row.stats.n)],
        ['Perplexity',row === base ? 'Reference' : change(row.stats.ppl_ratio)],
        ['KL range',row === base ? '0' : kl(Math.min(...row.windows)) + ' – ' + kl(Math.max(...row.windows))]
      ];
      for (const [k,v] of data) {
        const cell = el('span');
        cell.append(el('small',k),v);
        item.append(cell);
      }
      return item;
    }));
  }
  try {
    const response = await fetch('quality.json',{credentials:'omit'});
    if (!response.ok) throw Error();
    const data = await response.json();
    if (data.schema !== 1 || data.models.length !== 6) throw Error();
    const models = data.models.sort((a,b) => a.name.localeCompare(b.name,'en',{numeric:true}));
    for (const m of models) $('model').add(new Option(m.name,m.name));
    const url = new URL(location.href);
    const model = url.searchParams.get('test');
    $('model').value = models.some(m => m.name === model) ? model : 'Qwen3.5-0.8B';
    const free = url.searchParams.get('free');
    if (free && /^\d{1,4}(\.\d{1,6})?$/.test(free) && Number(free)<=9999) $('need').value = free;
    const prefix = url.searchParams.get('prefix');
    if (['1024','2048','4096'].includes(prefix)) $('prefix').value = prefix;
    function update(share) {
      if (!$('need').validity.valid) {
        $('result').textContent = 'Enter a value between 0 and 9,999 MiB.';
        $('result').classList.add('short');
        $('chart').replaceChildren();
        $('detail').replaceChildren();
        $('base').replaceChildren();
        $('meta').replaceChildren();
        return;
      }
      const m = models.find(m => m.name === $('model').value);
      const amount = $('need').valueAsNumber;
      const from = $('prefix').value;
      render(m,amount,from);
      if (share) try {
        const link = new URL(location.href);
        link.search = new URLSearchParams({test:m.name,free:amount,prefix:from});
        link.hash = 'quality-panel';
        history.replaceState(null,'',link);
      } catch {}
    }
    update(false);
    for (const id of ['model','need','prefix']) $(id).addEventListener('input',() => update(true));
    $('controls').hidden = false;
    $('fallback').hidden = true;
  } catch {
    $('fallback').firstChild.textContent = 'Could not load the prediction comparison. ';
  }
})();
