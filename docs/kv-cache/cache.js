(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const el = (tag, value, cls) => {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = value;
    if (cls) node.className = cls;
    return node;
  };
  const {results,formats} = window.KV_STUDY;
  const labels = ['F16','Q8','Q4'];
  const nice = m => m.name.replace(/^gemma-3-(270m|1b)-it$/, (_,size) => 'Gemma 3 ' + size.toUpperCase() + ' IT')
    .replaceAll('-', ' ');
  const slug = m => m.name.toLowerCase();
  const bytes = n => (n / 2**20).toFixed(2) + ' MiB';
  const component = n => (n / 2**20).toLocaleString('en-US',{maximumFractionDigits:4}) + ' MiB';
  const canonical = 'https://paul-cch.github.io/which-gguf/kv-cache/';
  const params = new URLSearchParams(location.search);
  let model = results.find(m => slug(m) === params.get('model')) ??
    results.find(m => m.name === 'Qwen2.5-0.5B-Instruct') ?? results[0];
  const keyIndex = formats.indexOf(params.get('k')), valueIndex = formats.indexOf(params.get('v'));
  let selected = Math.min(keyIndex,valueIndex) < 0 ? 5 : keyIndex * 3 + valueIndex;
  let query = '';

  function choose(m, index) {
    model = m;
    selected = index;
    $('models').value = slug(m);
    $('which').textContent = nice(m) + ' · Q4_K_M weights · 2,048 tokens';
    const [a,b] = [m.cells[5],m.cells[7]];
    $('sample').textContent = 'Same file · ' + bytes(a.context) + ' for context · 8,184 predictions per setting';
    for (const [id,cell] of [['keys',a],['values',b]]) {
      $(id + '-ppl').textContent = cell.ppl.toFixed(2);
      $(id + '-bar').style.width = 100 * cell.ppl / Math.max(a.ppl,b.ppl) + '%';
      $(id + '-cost').textContent = component(cell.key) + ' keys · ' + component(cell.value) + ' values';
    }
    const {ratio,lower,higher,unresolved} = m.paired;
    const factor = Math.max(ratio,1/ratio);
    const verdict = factor < 1.01 ?
      'The two readings differ by less than 1%.' :
      'Perplexity with ' + (ratio < 1 ? 'Q4' : 'Q8') + ' keys was ' + factor.toFixed(2) +
      ' times the reading with ' + (ratio < 1 ? 'Q8' : 'Q4') + ' keys.';
    $('pair-result').textContent = verdict + ' Q8 keys gave lower perplexity in ' + lower +
      ' of ' + (lower + higher + unresolved) + ' passages.' +
      (unresolved ? ' Rounding left ' + unresolved + ' unresolved.' : '');
    const body = $('formats').tBodies[0];
    body.replaceChildren();
    for (let k=0;k<3;k++) {
      const tr = el('tr'), th = el('th',labels[k]);
      th.scope = 'row';
      tr.append(th);
      for (let v=0;v<3;v++) {
        const i = 3*k+v, cell = m.cells[i], td = el('td'), button = el('button');
        button.type = 'button';
        button.append(el('span',labels[k] + ' keys, ' + labels[v] + ' values. Perplexity and context memory ', 'sr'),
          el('strong',cell.ppl.toFixed(2)), ' ', el('small',bytes(cell.context)));
        button.onclick = () => { selected = i; render(); };
        td.append(button);
        tr.append(td);
      }
      body.append(tr);
    }
    render();
  }

  function render() {
    const m = model, cell = m.cells[selected], base = m.cells[0];
    const k = Math.floor(selected / 3), v = selected % 3;
    const key = formats[k], value = formats[v];
    $('formats').querySelectorAll('button').forEach((b,i) => b.setAttribute('aria-pressed',i===selected));
    $('active').textContent = labels[k] + ' keys / ' + labels[v] + ' values';
    const diff = (cell.ppl/base.ppl-1)*100;
    $('delta').textContent = 'Perplexity ' + cell.ppl.toFixed(4) + (selected === 0 ?
      ' with the reference cache.' : ', ' + Math.abs(diff).toFixed(2) + '% ' +
      (diff >= 0 ? 'above' : 'below') + ' F16 / F16.');
    $('memory').replaceChildren();
    $('split').replaceChildren();
    for (const [label,n,cls] of [['Keys',cell.key,'k'],['Values',cell.value,'v'],
      ['Rotation matrices',cell.rotation,'r'],['Recurrent state',m.state,'s'],['Context total',cell.context,'t']]) {
      if (n === 0 && cls === 's') continue;
      const term = el('dt',label,cls);
      const dd = el('dd',cls === 't' ? bytes(n) : component(n),cls);
      dd.title = n.toLocaleString('en-US') + ' bytes';
      $('memory').append(term,dd);
      if (cls === 't') continue;
      const segment = el('i',undefined,cls);
      segment.style.width = 100*n/cell.context + '%';
      $('split').append(segment);
    }
    const repo = 'https://huggingface.co/' + m.repo;
    const file = repo + '/blob/' + m.revision + '/' + m.path;
    $('weights').href = file;
    $('weights').textContent = m.path;
    const inspector = window.OFFLINE_KIT ? 'check-gguf.html' :
      window.OFFLINE_KV ? 'https://paul-cch.github.io/which-gguf/inspect.html' : '../inspect.html';
    $('inspect').href = inspector + '#' + new URLSearchParams({url:file,ctx:2048,kv:k===v?key:key+':'+value});
    const flags = ' -ngl 0 -fa on -t 2 -tb 2 -c 2048 -b 512 -ub 128 -ctk ' + key + ' -ctv ' + value;
    $('command').textContent = 'llama-cli --offline -m ./' + m.path + flags;
    $('replay').textContent = 'llama-perplexity --offline -m ./' + m.path + ' -f "$CORPUS" --fit off' +
      flags + ' --verbosity 4 --chunks 8';
    $('download-label').textContent = 'Get the exact test file (' + (m.bytes/1e6).toFixed(1) + ' MB)';
    $('download').textContent = 'MODEL="$(hf download --quiet ' + m.repo + ' ' + m.path +
      ' --revision ' + m.revision + ')" &&\nllama-cli --offline -m "$MODEL"' + flags;
    $('digest').textContent = m.sha256;
    $('manual').hidden = true;
    $('manual').value = '';
    $('feedback').textContent = '';
    query = '?' + new URLSearchParams({model:slug(m),k:key,v:value});
    if (!params.has('repo') && !location.hash.startsWith('#budget?') && (location.protocol === 'https:' || location.protocol === 'http:')) {
      history.replaceState(null,'',location.pathname + query + location.hash);
    }
  }

  async function copy(value) {
    $('manual').hidden = true;
    try {
      await navigator.clipboard.writeText(value);
      $('feedback').textContent = 'Copied.';
    } catch {
      const field = $('manual');
      field.hidden = false;
      field.value = value;
      field.focus();
      field.select();
      $('feedback').textContent = 'Select and copy the text below.';
    }
  }

  for (const m of results) {
    $('models').add(new Option(nice(m),slug(m)));
    const tr = el('tr'), title = el('th'), button = el('button',nice(m),'text-btn');
    title.scope = 'row';
    button.onclick = () => {
      choose(m,5);
      $('models').focus({preventScroll:true});
      $('comparison').scrollIntoView();
    };
    title.append(button);
    tr.append(title);
    for (const i of [0,5,7,8]) tr.append(el('td',m.cells[i].ppl.toFixed(2)));
    $('all-models').append(tr);
  }
  $('models').onchange = e => choose(results.find(m => slug(m) === e.target.value),selected);
  $('copy').onclick = () => copy($('command').textContent);
  $('share').onclick = () => copy(canonical + query + '#explore');
  choose(model,selected);
})();
