'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const fields = ['ram', 'reserve', 'ctx', 'k', 'v', 'variant'];
  const keys = ['iq2_mix', 'q2_k'];
  const names = ['IQ2_XS Mix', 'Q2_K'];
  const G = 2 ** 30;
  const gib = bytes => (bytes / G).toFixed(2) + ' GiB';
  const releases = [
    ['paulccg/Pack-of-Pups-IQ2_XS-GGUF', 'v1.0', 'IQ2_XS-Mix', '3'],
    ['Hugme06/Pack-of-Pups-GGUF', '364d0f8aa8e71092dfddc8c2fe13369fb9beda31', 'Q2_K', '4']
  ];
  const pending = new URLSearchParams(location.hash.slice(1));
  let plans, pendingSave;
  for (const id of fields) {
    const select = $(id);
    [...select.options].forEach(o => {
      if (!o.hasAttribute('value')) o.value = String(parseInt(o.textContent, 10));
    });
    if ([...select.options].some(o => o.value === pending.get(id))) select.value = pending.get(id);
    select.addEventListener('change', () => {
      draw();
      // WebKit throttles history writes. Batch rapid changes from the keyboard.
      clearTimeout(pendingSave);
      pendingSave = setTimeout(save, 400);
    });
  }
  function save() {
    clearTimeout(pendingSave);
    const state = new URLSearchParams(fields.map(id => [id, $(id).value]));
    if (location.hash !== '#' + state) {
      try { history.replaceState(null, '', '#' + state); } catch { /* The copied link still includes the full setup. */ }
    }
    return state;
  }
  function tableRow(target, title, values) {
    const row = target.insertRow();
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = title;
    row.append(th);
    for (const v of values) row.insertCell().textContent = String(v);
  }
  function draw() {
    const ram = Number($('ram').value);
    for (const opt of $('reserve').options) opt.disabled = Number(opt.value) >= ram;
    if (Number($('reserve').value) >= ram) $('reserve').value = '2';
    const available = ram - Number($('reserve').value);
    const budget = available * G;
    const context = Number($('ctx').value) * 1024;
    const k = $('k').value, v = $('v').value;
    const chosen = keys.indexOf($('variant').value);
    const pair = keys.map(variant => plans.find(p => p.variant === variant && p.key_type === k && p.value_type === v && p.context_tokens === context));
    const max = Math.max(pair[1].total_bytes, budget);
    const fit = pair.filter(p => p.total_bytes <= budget).length;
    $('budget').textContent = available + ' GiB available';
    $('summary').textContent = [
      'Neither full plan fits. The lookup table can load in pieces.',
      'Only the smaller model fits with the entire table in memory.',
      'Both models fit the budget with the entire lookup table in memory.'
    ][fit];
    $('buffers').textContent = 'Cache + compute · ' + gib(pair[0].context_bytes + pair[0].compute_bytes);
    const list = $('breakdown');
    list.replaceChildren();
    for (const [label, fn] of [
      ['Other weights', p => p.model_bytes - p.lazy_bytes],
      ['Lookup table', p => p.lazy_bytes],
      ['Cache and state', p => p.context_bytes],
      ['Compute', p => p.compute_bytes],
      ['Full plan', p => p.total_bytes]
    ]) tableRow(list, label, pair.map(p => gib(fn(p))));
    pair.forEach((p, i) => {
      const row = $(keys[i]);
      row.querySelector('strong').textContent = gib(p.total_bytes);
      const widths = [p.model_bytes - p.lazy_bytes, p.context_bytes + p.compute_bytes, p.lazy_bytes];
      row.querySelectorAll('i').forEach((el, j) => { el.style.width = (100 * widths[j] / max) + '%'; });
      row.querySelector('b').style.left = (100 * budget / max) + '%';
      const left = budget - p.total_bytes;
      const note = row.querySelector('p');
      note.classList.toggle('tight', left < 0);
      if (left >= 0) note.textContent = gib(left) + ' left within budget';
      else if (-left > p.lazy_bytes) note.textContent = gib(-left - p.lazy_bytes) + ' over before loading any lookup rows';
      else note.textContent = gib(-left) + ' over if the entire table is resident';
    });
    const first = pair[0];
    const allF16 = plans.find(p => p.variant === keys[0] && p.context_tokens === context && p.key_type === 'f16' && p.value_type === 'f16');
    const saved = allF16.context_bytes - first.context_bytes;
    $('cache-note').hidden = !saved;
    $('cache-note').textContent = 'This cache saves ' + (saved / 2**20).toFixed(1) + ' MiB compared with F16 at the same context.';
    const room = budget - first.total_bytes + first.lazy_bytes;
    const pct = Math.floor(room / first.lazy_bytes * 100);
    if (room >= first.lazy_bytes) {
      $('room').textContent = 'All 4.17 GiB fit';
      $('reason').textContent = 'The full plan leaves ' + gib(budget - first.total_bytes) + ' for additional overhead inside this budget. The server may load fewer rows.';
    } else if (room > 0) {
      $('room').textContent = (pct ? pct + '%' : 'Under 1%') + ' of the table';
      $('reason').textContent = 'If the other buffers stay in RAM, you could hold roughly this much of the lookup table. About ' +
        gib(first.lazy_bytes - room) + ' would need to stay on disk.';
    } else {
      $('room').textContent = 'No room for the table';
      $('reason').textContent = 'IQ2_XS Mix already needs ' + gib(first.total_bytes - first.lazy_bytes) + ' for other weights, cache and compute. Try a shorter context or a smaller model.';
    }
    const [repo, rev, suffix, count] = releases[chosen];
    const base = 'Pack-of-Pups-' + suffix;
    const file = base + '-00001-of-0000' + count + '.gguf';
    const dir = './pups-' + suffix;
    const warning = $('warning');
    warning.hidden = pair[chosen].total_bytes <= budget;
    warning.textContent = 'The full ' + names[chosen] + ' plan exceeds your budget. Check available RAM first. The process may slow down or run out of memory.';
    $('files').href = 'https://huggingface.co/' + repo + '/tree/' + rev;
    $('setup').textContent = names[chosen] + ' · ' + $('ctx').value + 'K · ' + k.toUpperCase() + ' keys · ' + v.toUpperCase() + ' values';
    const lines = [
      'hf download ' + repo + ' --revision ' + rev + ' \\',
      '  --include \'' + base + '-*.gguf\' --local-dir ' + dir + ' &&',
      'llama-server -m ' + dir + '/' + file + ' \\',
      '  --host 127.0.0.1 --port 8080 --offline --fit off --parallel 1 \\',
      '  -ngl 0 -t 4 -tb 4 -fa on -b 512 -ub 128 -c ' + context + ' -ctk ' + k + ' -ctv ' + v + ' \\',
      '  --no-repack --no-warmup --no-cache-prompt --cache-ram 0 \\',
      '  --reasoning off --chat-template-kwargs \'{"enable_thinking":false}\''
    ];
    $('commands').textContent = lines.join('\n');
  }
  function showScores(data) {
    const {chat, models, perplexity_ratio_iq2_over_q2: ratio} = data;
    if (!data.verified || data.predictions_per_model !== 4096 || !(ratio > 0)) throw new Error('test data');
    const changed = data.top1_changes.toLocaleString('en-US');
    $('comparison').textContent = 'IQ2_XS Mix saves 2.64 GB on disk. Its perplexity was ' +
      ((1 - ratio) * 100).toFixed(2) + '% lower, but its top choice matched the text ' +
      (models.q2_k.top1_correct - models.iq2_mix.top1_correct) + ' fewer times. The models disagreed on ' +
      changed + ' of 4,096 predictions.';
    const changes = data.window_ratios_iq2_over_q2.map(n => (n - 1) * 100);
    const max = Math.max(...changes.map(Math.abs));
    for (const [i,change] of changes.entries()) {
      const row = document.createElement('li');
      const bar = document.createElement('span');
      const fill = document.createElement('i');
      bar.setAttribute('aria-hidden','true');
      fill.style.width = (50 * Math.abs(change) / max) + '%';
      fill.className = change < 0 ? 'lower' : 'higher';
      bar.append(fill);
      const value = (change > 0 ? '+' : '') + change.toFixed(2) + '%';
      row.setAttribute('aria-label','Passage ' + (i + 1) + ', ' + value);
      row.append(String(i + 1),bar,value);
      $('passages').append(row);
    }
    const t = document.createElement('table');
    const head = t.createTHead().insertRow();
    for (const label of ['Test', ...names]) {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = label;
      head.append(th);
    }
    const body = t.createTBody();
    for (const [label, fn] of [
      ['Perplexity ↓', k => models[k].perplexity.toFixed(2)],
      ['Lower loss', k => models[k].lower_loss_windows + ' / 16'],
      ['Correct next token', k => models[k].top1_correct.toLocaleString('en-US')],
      ['Chat checks passed', k => chat[k].passed.length + ' / 6'],
      ['Peak server RAM', k => gib(chat[k].peak_kib * 1024)]
    ]) tableRow(body, label, keys.map(fn));
    $('study').replaceChildren(t);
    const labels = {arithmetic:'arithmetic', copy:'copy', french:'French', json:'JSON', weather:'weather call', inventory:'inventory call'};
    $('chat').textContent = keys.map((k, i) => names[i] + (chat[k].failed.length ?
      ' missed ' + chat[k].failed.map(s => labels[s]).join(', ') + '.' :
      ' passed all six checks.')).join(' ');
  }
  function copy(id, get) {
    const btn = $(id), label = btn.textContent;
    let timer;
    btn.addEventListener('click', async () => {
      const value = get();
      clearTimeout(timer);
      try {
        await navigator.clipboard.writeText(value);
        btn.textContent = 'Copied';
        $('notice').textContent = 'Copied to clipboard';
        timer = setTimeout(() => { btn.textContent = label; }, 2000);
      } catch {
        if (id === 'copy') {
          const r = document.createRange();
          r.selectNodeContents($('commands'));
          window.getSelection().removeAllRanges();
          window.getSelection().addRange(r);
          btn.textContent = 'Select Copy';
        } else {
          const f = document.createElement('input');
          f.readOnly = true;
          f.value = value;
          f.setAttribute('aria-label', 'Setup link to copy');
          btn.after(f);
          f.focus();
          f.select();
          f.addEventListener('blur', () => f.remove(), {once: true});
        }
        timer = setTimeout(() => { btn.textContent = label; }, 3000);
      }
    });
  }
  async function load() {
    try {
      const response = await fetch('plans.json', {credentials: 'omit'});
      if (!response.ok) throw new Error('plans');
      const data = await response.json();
      plans = data.plans;
      if (plans.length !== 144) throw new Error('count');
      draw();
      if (data.results) showScores(data.results);
      else {
        $('answers').hidden = true;
        document.querySelectorAll('a[href="#answers"]').forEach(a => { a.hidden = true; });
      }
      copy('share', () => 'https://paul-cch.github.io/which-gguf/pack-of-pups/#' + save());
      copy('copy', () => $('commands').textContent);
      $('share').disabled = false;
      $('status').hidden = true;
      $('interactive').hidden = false;
      const anchor = location.hash.slice(1);
      if (['plan', 'run', 'answers', 'method'].includes(anchor)) $(anchor).scrollIntoView();
    } catch {
      $('status').textContent = 'The calculator could not load its data. Reload the page or open server-memory.csv on the model card.';
    }
  }
  load();
})();
