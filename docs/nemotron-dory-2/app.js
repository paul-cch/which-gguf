'use strict';
(() => {
  const el = id => document.getElementById(id);
  const make = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const gi = 2 ** 30, mi = 2 ** 20;
  const bytes = n => n.toLocaleString('en-US') + ' bytes';
  const gib = n => (n / gi).toFixed(2) + ' GiB';
  const size = n => {
    if (n === 0) return '0 MiB';
    if (n < 1024) return n + ' B';
    if (n < mi) return +(n / 1024).toFixed(2) + ' KiB';
    if (n < gi) return +(n / mi).toFixed(2) + ' MiB';
    return +(n / gi).toFixed(2) + ' GiB';
  };
  const win = n => n / 1024 + 'K';
  const count = n => n + (n === 1 ? ' loop' : ' loops');
  const label = m => m === 'last_loop' ? 'Last loop' : 'Every loop';
  const pressed = (node, active) => node.setAttribute('aria-pressed', String(active));
  const controls = ['file', 'ctx', 'kv', 'ram', 'reserve'];
  const setControls = state => controls.forEach(k => { el(k).value = state[k]; });
  const note = el('notice');
  let planner;
  try {
    planner = new DoryPlanner(doryPlans);
  } catch {
    note.textContent = 'The saved plans are missing or invalid. Get a fresh copy from the offline calculator link below.';
    return;
  }
  const data = planner.data;
  const parsed = planner.parse(location.search);
  let state = parsed.state;
  const sorted = [...planner.files].sort((a,b) => a[1].bytes - b[1].bytes || a[0].localeCompare(b[0]));
  const rows = new Map(), bars = [];
  let reading = 0;
  const settings = document.querySelectorAll('#loops button, #mode button');
  for (const n of data.contexts) {
    const option = new Option(win(n), n);
    option.title = n.toLocaleString('en-US') + ' tokens';
    el('ctx').add(option);
  }
  for (const [key, f] of sorted) {
    const title = key.replace('/', ' · ');
    el('file').add(new Option(title, key));
    const row = make('tr'), cell = make('td'), button = make('button', title, 'text');
    button.type = 'button';
    button.dataset.file = key;
    button.title = f.path;
    cell.append(button);
    const disk = make('td', (f.bytes / 1e9).toFixed(2) + ' GB');
    disk.title = bytes(f.bytes);
    const total = make('td'), room = make('td');
    row.append(cell, make('td', count(f.loops) + ' · ' + label(f.mode)), disk, total, room);
    rows.set(key, {row, button, total, room});
    el('file-list').append(row);
  }
  for (let loops = 1; loops <= 4; loops++) {
    const row = make('div', undefined, 'chart-row');
    row.append(make('strong', count(loops)));
    for (const mode of data.modes) {
      const button = make('button', undefined, mode === 'per_loop' ? 'all' : 'last');
      button.type = 'button';
      const track = make('span', undefined, 'track'), fill = make('span', undefined, 'fill');
      const value = make('span');
      track.append(fill);
      track.setAttribute('aria-hidden', 'true');
      button.append(track, value);
      button.addEventListener('click', () => change({loops, mode}));
      row.append(button);
      bars.push({button, loops, mode, fill, value});
    }
    el('chart').append(row);
  }

  function chart() {
    const totals = bars.map(({loops, mode}) => planner.measure({...state, loops, mode}).total);
    const max = Math.max(...totals);
    bars.forEach(({button, loops, mode, fill, value}, i) => {
      const caption = count(loops) + ', ' + label(mode).toLowerCase() + ', ' + gib(totals[i]);
      button.setAttribute('aria-label', caption);
      button.title = caption + ' (' + bytes(totals[i]) + ')';
      pressed(button, loops === state.loops && mode === state.mode);
      fill.style.width = (100 * totals[i] / max) + '%';
      value.textContent = gib(totals[i]);
    });
    const every = planner.measure({...state, mode:'per_loop'});
    const last = planner.measure({...state, mode:'last_loop'});
    const difference = every.total - last.total;
    const saving = el('saving');
    saving.replaceChildren();
    if (state.loops === 1) {
      saving.textContent = 'At one loop, both modes store the same keys and values. Select two or more loops to see the difference.';
    } else {
      saving.append('Keeping only the last loop saves ', make('strong', size(difference)),
        ' at ' + win(state.ctx) + ' with ' + count(state.loops) + '. The attention cache drops from ' +
        size(every.attention) + ' to ' + size(last.attention) + '.');
    }
  }

  function breakdown(m) {
    const parts = [
      ['Model weights', m.f.weights], ['Attention KV', m.attention], ['KV rotations', m.rotations],
      ['Recurrent state', m.recurrent], ['Compute', m.compute]
    ];
    el('parts').replaceChildren(...parts.map(([name, n]) => {
      const part = make('div'), value = make('dd', size(n));
      value.title = bytes(n);
      part.append(make('dt', name), value);
      return part;
    }));
    el('fit-delta').textContent = 'For this setup, llama-fit-params plans ' + gib(m.fitTotal) +
      ' in total. Its compute buffer is ' + size(m.fitCompute) + ', ' +
      (m.fitCompute === m.compute ? 'the same as the chat server.' : size(m.fitCompute - m.compute) + ' more than the chat server’s.');
    el('expected').textContent = 'Host ' + [m.f.weights, m.context, m.fitCompute].map(n => Math.floor(n / mi)).join(' ');
    el('live-expected').textContent = [m.f.weights, m.context, m.compute].join(' ');
  }

  function table(valid) {
    let fits = 0;
    for (const [file, {row, button, total, room}] of rows) {
      const m = planner.measure({...state, file});
      if (m.fits) fits++;
      const current = file === state.file;
      pressed(button, current);
      row.setAttribute('aria-current', String(current));
      total.textContent = gib(m.total);
      total.title = bytes(m.total);
      room.textContent = valid ? size(Math.abs(m.left)) + (m.fits ? ' free' : ' over') : '—';
      room.classList.toggle('warn', valid && !m.fits);
    }
    el('file-count').textContent = valid ? fits + ' of ' + rows.size + ' downloads fit the buffer budget' : 'Compare all downloads';
    el('table-info').textContent = 'Sorted by download size. Each row uses ' + count(state.loops) +
      ', ' + label(state.mode).toLowerCase() + ', ' + win(state.ctx) + ' context and ' +
      state.kv.toUpperCase() + ' KV. Select a file to change the plan and commands.';
    const selected = planner.files.get(state.file);
    const same = sorted.filter(([key, f]) => f.sha256 === selected.sha256 && key !== state.file);
    const twins = el('twins');
    twins.replaceChildren();
    if (same.length) {
      twins.append('The same file is also at ');
      same.forEach(([key, f], i) => {
        const link = make('a', key);
        link.href = planner.commands({...state, file:key}).source;
        link.title = f.sha256;
        if (i) twins.append(' and ');
        twins.append(link);
      });
      twins.append('. Its full SHA-256 matches. One download is enough.');
    }
  }

  function instructions(m, valid, tight, limit) {
    const commands = planner.commands(state);
    for (const k of ['build', 'download', 'server', 'fit', 'overrides']) el(k).textContent = commands[k];
    el('chat').textContent = './llama.cpp-dory/chat.sh ./weights/' + m.f.path;
    el('source').href = commands.source;
    el('source').textContent = m.f.path;
    el('terms').href = 'https://huggingface.co/' + m.f.repo;
    el('flags-tip').textContent = 'Replace the existing --override-kv argument. The full command also sets ' +
      state.ctx.toLocaleString('en-US') + ' tokens and ' + state.kv.toUpperCase() + ' keys and values.';
    const warning = el('run-warning');
    warning.hidden = valid && m.fits && !tight;
    warning.textContent = !valid ? 'Correct the RAM settings before running this plan.' :
      !m.fits ? 'This plan exceeds the buffer budget by ' + size(-m.left) + '. ' +
        (limit ? 'Try ' + win(limit) + ' context or less.' : 'Try a smaller file or free more memory.') :
      tight ? 'This plan leaves little spare memory. Try a shorter context first and check your system’s free RAM.' : '';
  }

  function change(patch = {}) {
    if (Object.hasOwn(patch, 'file')) {
      reading++;
      el('match').textContent = '';
    }
    Object.assign(state, patch);
    for (const k of ['file', 'ctx', 'kv']) el(k).value = state[k];
    const ram = el('ram'), reserve = el('reserve');
    const badRam = !ram.validity.valid;
    const badReserve = !reserve.validity.valid || (!badRam && reserve.valueAsNumber >= ram.valueAsNumber);
    const valid = !badRam && !badReserve;
    ram.setAttribute('aria-invalid', String(badRam));
    reserve.setAttribute('aria-invalid', String(badReserve));
    note.textContent = badRam ? 'Enter 1 to 2,048 GiB of RAM, with up to two decimal places.' :
      badReserve ? 'Keep at least zero and less than your total RAM free. Use up to two decimal places.' : '';
    el('share').disabled = !valid;
    el('share-url').hidden = true;
    if (valid) Object.assign(state, {ram:ram.valueAsNumber, reserve:reserve.valueAsNumber});
    for (const b of settings) pressed(b, b.dataset.mode ? b.dataset.mode === state.mode : +b.dataset.loops === state.loops);
    const m = planner.measure(state);
    const tight = m.fits && (m.left < 256 * mi || state.reserve < 1);
    const limit = valid && planner.limit(state);
    el('defaults').textContent = 'File default · ' + count(m.f.loops) + ', ' +
      (m.f.mode === 'per_loop' ? 'every loop cached.' : 'only the last loop cached.');
    el('use-file').disabled = m.f.loops === state.loops && state.mode === m.f.mode;
    el('amount').textContent = (m.total / gi).toFixed(2);
    el('amount').title = bytes(m.total);
    el('short-result').textContent = gib(m.total) + ' planned ↓';
    el('room').classList.toggle('warn', !valid || tight || !m.fits);
    el('room').textContent = !valid ? 'Check your RAM settings.' : size(Math.abs(m.left)) +
      (m.fits ? ' left in your ' : ' over your ') + size(m.budget) + ' budget' +
      (tight ? ' · tight fit' : '');
    el('limit').textContent = limit ? win(limit) + ' tokens' : valid ? 'None fit' : '—';
    el('limit').disabled = !limit || limit === state.ctx;
    el('caution').textContent = (state.mode === 'last_loop' && state.loops > 1 ?
      'Reusing the last loop’s cache can change answers. ' : 'Each extra pass adds work per token. ') +
      (state.kv === 'f16' ? 'We haven’t tested answer quality at long contexts.' :
        'Quantized keys and values can also change output. Compare with F16 on your prompts.');
    chart();
    table(valid);
    breakdown(m);
    instructions(m, valid, tight, limit);
  }

  let timer;
  function feedback(message) {
    clearTimeout(timer);
    el('copied').textContent = message;
    timer = setTimeout(() => { el('copied').textContent = ''; }, 3400);
  }
  async function copy(source, share = false) {
    const text = share ? planner.url(state) : source.textContent;
    try {
      await navigator.clipboard.writeText(text);
      feedback(share ? 'Plan link copied' : 'Copied');
    } catch {
      if (share) {
        source.value = text;
        source.hidden = false;
        source.focus();
        source.select();
      } else {
        const range = document.createRange(), selection = getSelection();
        range.selectNodeContents(source);
        selection.removeAllRanges();
        selection.addRange(range);
      }
      feedback('Text selected. Use your device’s Copy command.');
    }
  }
  el('share').addEventListener('click', () => copy(el('share-url'), true));
  el('identify').addEventListener('click', () => el('local-file').click());
  el('local-file').addEventListener('change', async e => {
    const file = e.target.files[0];
    if (!file) return;
    e.target.value = '';
    const ticket = ++reading;
    const match = el('match');
    match.textContent = 'Reading the header on this device…';
    try {
      const keys = await planner.identify(file);
      if (ticket !== reading) return;
      if (!keys.length) {
        match.textContent = 'No match for this size and header. The selected file hasn’t changed.';
        return;
      }
      const best = keys.includes(state.file) ? state.file : keys[0];
      change({file:best});
      match.textContent = 'Size and header match ' + best.replace('/', ' · ') + '. ' +
        (keys.length > 1 ? keys.length + ' publishers list these same bytes. ' : '') +
        'Use step 2 to verify all weights.';
    } catch {
      if (ticket === reading) match.textContent = 'Couldn’t read this file. Select a build from the menu or try a browser that supports Web Crypto.';
    }
  });
  for (const b of document.querySelectorAll('[data-copy]')) b.addEventListener('click', () => copy(el(b.dataset.copy)));
  for (const k of ['file', 'ctx', 'kv']) {
    el(k).addEventListener('change', () => change({[k]:k === 'ctx' ? +el(k).value : el(k).value}));
  }
  for (const k of ['ram', 'reserve']) el(k).addEventListener('input', () => change());
  for (const b of settings) b.addEventListener('click', () => change(b.dataset.mode ?
    {mode:b.dataset.mode} : {loops:+b.dataset.loops}));
  el('use-file').addEventListener('click', () => {
    const {loops, mode} = planner.files.get(state.file);
    change({loops, mode});
  });
  el('use-compact').addEventListener('click', () => {
    const file = 'paulccg/LastLoop-Q4_K_M';
    const {loops, mode} = planner.files.get(file);
    change({file, loops, mode});
    el('file').focus();
  });
  el('starter').addEventListener('click', () => change({loops:2, ctx:4096, mode:'per_loop', kv:'f16'}));
  el('reset').addEventListener('click', () => {
    setControls(planner.initial);
    change(planner.initial);
  });
  el('limit').addEventListener('click', () => change({ctx:planner.limit(state)}));
  el('file-list').addEventListener('click', e => {
    const target = e.target.closest('button[data-file]');
    if (!target) return;
    change({file:target.dataset.file});
    el('file').focus();
    el('file').scrollIntoView({block:'center'});
    feedback('File selected. Commands updated.');
  });
  setControls(state);
  change();
  if (parsed.invalid.length) note.textContent = 'Check this link. We reset invalid settings for ' + [...new Set(parsed.invalid)].join(', ') + '.';
  el('tool').hidden = false;
  el('share').hidden = false;
  el('short-result').hidden = false;
})();
