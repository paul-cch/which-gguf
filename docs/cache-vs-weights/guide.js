(() => {
  const $ = id => document.getElementById(id);
  const GiB = 2 ** 30;
  const unit = n => n / GiB < 0.1 ? (n / 2**20).toFixed(1) + ' MiB' : (n / GiB).toFixed(2) + ' GiB';
  const options = [
    ['Starting point', 'Q4_K_M', 'f16'],
    ['Compress the cache', 'Q4_K_M', 'q8_0'],
    ['Use smaller weights', 'Q3_K_M', 'f16']
  ];
  const elem = (name, value, cls) => {
    const node = document.createElement(name);
    if (value) node.textContent = value;
    if (cls) node.className = cls;
    return node;
  };
  async function load() {
    const response = await fetch('pairs.json', {credentials:'omit'});
    if (!response.ok) throw Error();
    const {contexts,rows} = await response.json();
    rows.sort((a,b) => a.name.localeCompare(b.name, 'en', {numeric:true}));
    for (const row of rows) $('model').add(new Option(row.name, row.name));
    for (const ctx of contexts) $('window').add(new Option((ctx / 1024) + 'K tokens', ctx));
    function fromLink() {
      const params = new URLSearchParams(location.hash.slice(1));
      if (!params.has('model') && !params.has('ctx') && $('scenarios').childElementCount) return;
      const name = params.get('model');
      $('model').value = rows.some(r => r.name === name) ? name : 'Qwen3.5-9B';
      const ctx = Number(params.get('ctx'));
      $('window').value = contexts.includes(ctx) ? ctx : 131072;
      render(false);
    }
    function render(share) {
      const row = rows.find(r => r.name === $('model').value);
      const ctx = Number($('window').value);
      const totals = row.totals[contexts.indexOf(ctx)];
      const [base,cache,weights] = totals;
      const scale = Math.max(...totals);
      const variants = options.map(([name,quant,kv], i) => {
        const a = elem('a',null,'choice');
        a.href = '../#' + new URLSearchParams({repo:row.repo,quant,kv,ctx});
        const label = elem('span',name);
        label.append(elem('small',quant + ' · ' + kv.toUpperCase()));
        const track = elem('span',null,'track');
        const bar = elem('i');
        bar.style.width = 100 * totals[i] / scale + '%';
        track.append(bar);
        a.append(label,track,elem('strong',unit(totals[i]) + ' ↗'));
        return a;
      });
      $('scenarios').replaceChildren(...variants);
      const difference = Math.abs(cache - weights);
      const close = difference < 100 * 2**20;
      const summary = close ? 'Within 100 MiB of each other.' :
        (cache < weights ? 'The Q8 cache' : 'The Q3 file') + ' saves ' + unit(difference) + ' more.';
      $('verdict').replaceChildren(elem('b',summary), document.createTextNode(
        ' At ' + ctx / 1024 + 'K, changing the cache saves ' + unit(base-cache) +
        ' and changing the weights saves ' + unit(base-weights) + '.'));
      const source = elem('a',row.repo + ' ↗');
      source.href = 'https://huggingface.co/' + row.repo + '/tree/' + row.revision;
      $('source').replaceChildren(document.createTextNode('CPU plans · '),source);
      if (share) try { history.replaceState(null, '', '#' + new URLSearchParams({model:row.name,ctx})); } catch {}
    }
    fromLink();
    window.addEventListener('hashchange', fromLink);
    for (const id of ['model','window']) $(id).addEventListener('change', () => render(true));
    $('interactive').hidden = false;
    $('fallback').hidden = true;
  }
  const anchor = ['#quality','#quality-panel'].includes(location.hash) ? location.hash : null;
  if (anchor && 'scrollRestoration' in history) history.scrollRestoration = 'manual';
  const pageReady = new Promise(resolve => {
    if (document.readyState === 'complete') resolve();
    else window.addEventListener('load',resolve,{once:true});
  });
  const tableReady = load().catch(() => { $('fallback').firstChild.textContent = 'The interactive table is unavailable. '; });
  // The RAM chart changes the height above both targets. Align after it settles.
  if (anchor) Promise.all([pageReady,tableReady,document.fonts.ready]).then(() => {
    requestAnimationFrame(() => {
      if (location.hash === anchor) document.querySelector(anchor).scrollIntoView();
    });
  });
})();
