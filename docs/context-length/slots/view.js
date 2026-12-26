/* Everything runs in this tab. The URL can contain only numeric calculator inputs and a layout. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const api = SlotMath, offline = document.body.dataset.offline === 'true';
  const site = document.querySelector('link[rel=canonical]').href;
  const fmt = n => n.toLocaleString('en-US', {maximumFractionDigits: 2});
  const plural = n => fmt(n) + (n === 1 ? ' slot' : ' slots');
  const element = (tag, text, cls) => {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  };
  function button(text, fn) {
    const item = element('button', text, 'link');
    item.type = 'button';
    item.addEventListener('click', fn);
    return item;
  }
  let layout = 'auto', state, goal, loadId = 0, expanded = false, timer;
  function notice(text) {
    clearTimeout(timer);
    $('notice').textContent = text;
    timer = setTimeout(() => { $('notice').textContent = ''; }, 4000);
  }
  async function copy(value, label) {
    try {
      await navigator.clipboard.writeText(value);
      notice(label + ' copied.');
    } catch {
      const field = element('textarea', undefined, 'manual');
      const old = document.activeElement;
      field.setAttribute('aria-label', label);
      field.value = value;
      document.body.append(field);
      field.focus();
      field.select();
      let done = false;
      try { done = document.execCommand('copy'); } catch { /* Offer selection instead. */ }
      if (done) {
        field.remove();
        old.focus();
        notice(label + ' copied.');
      } else {
        notice('Copy the selected text. Press Escape to close.');
        field.addEventListener('blur', () => field.remove(), {once: true});
        field.addEventListener('keydown', e => { if (e.key === 'Escape') old.focus(); });
      }
    }
  }
  function diagram(info) {
    const el = $('blocks');
    el.replaceChildren();
    el.className = info.unified ? 'pool' : 'separate';
    for (let i = 0; i < info.slots; i++) {
      const cell = element('span', info.slots < 7 && !info.unified ? String(i + 1) : '');
      el.append(cell);
    }
    if (info.unified) el.append(element('b', 'Shared pool'));
  }
  function explanation(cfg, info) {
    const parts = [];
    if (cfg.layout === 'auto') parts.push('Leaving out -np selects four slots and turns on shared KV.');
    if (cfg.ctx === null && cfg.cap) parts.push('Without -c, the server starts with ' +
      fmt(info.slots) + ' × ' + fmt(cfg.cap) + ' positions.');
    else if (!cfg.ctx) parts.push('The starting context comes from the model limit.');
    if (info.pool !== info.wanted) parts.push('Rounding to 256-token blocks changed the pool from ' +
      fmt(info.wanted) + ' to ' + fmt(info.pool) + '.');
    if (!info.unified && info.slots > 1) parts.push('Each separate stream has ' + fmt(info.sequence) +
      ' positions. Idle slots cannot lend their space to a busy chat.');
    if (cfg.train < info.sequence && (!cfg.cap || cfg.train <= cfg.cap)) {
      parts.push('The model limit caps each request at ' + fmt(info.slot) + '.');
    }
    if (cfg.cap && cfg.cap < info.sequence && cfg.cap <= cfg.train) {
      parts.push('The per-slot limit caps each request at ' + fmt(info.slot) + '.');
    } else if (cfg.cap > info.slot) parts.push('The per-slot limit is too high to take effect.');
    if (info.unified && info.slots > 1 && info.slot * info.slots > info.pool) {
      parts.push('Independent chats cannot all reach ' + fmt(info.slot) + ' tokens at once.');
    }
    if (!parts.length) parts.push(info.slots === 1 ? 'One chat has the pool to itself.' :
      'There is enough room in the pool for every slot at this limit.');
    return parts.join(' ');
  }
  function readField(id, lo = 1, high = 2147483647) {
    const n = api.tokens($(id).value, lo, high);
    if (n === null) {
      const name = {ctx:'Total context', train:'Model limit', reply:'Reply budget',
        slots:'Slots', cap:'Limit per slot', target:'Desired window'}[id];
      const e = new Error();
      e.publicMessage = name + (id === 'slots' ? ' must be a whole number from 1 to 64.' :
        ' needs a whole number' + (lo === 1 ? ' above zero' : '') + '. Try 8192 or 8K.');
      $(id).setAttribute('aria-invalid', 'true');
      throw e;
    }
    return n;
  }
  function command(cfg) {
    return ('llama-server -m ./model.gguf --fit off --no-context-shift ' + api.flags(cfg)).trim();
  }
  function target() {
    goal = null;
    $('target').removeAttribute('aria-invalid');
    try {
      if (!state) {
        $('goal').textContent = 'Check the settings above';
        $('cost').textContent = '';
        return;
      }
      const n = readField('target');
      goal = api.fixed(state.slots, n, state.train);
      $('goal').textContent = plural(goal.slots) + ' × ' + fmt(n) + ' positions';
      $('cost').textContent = 'Set -c ' + goal.ctx + ' for ' + fmt(goal.ctx) +
        ' total positions' + (goal.cap ? ', including padding' : '') + '. Check memory before running.';
    } catch (e) {
      $('goal').textContent = 'Check the window size';
      $('cost').textContent = e.publicMessage || 'Enter a smaller value.';
      $('target').setAttribute('aria-invalid', 'true');
    } finally { $('apply').disabled = goal === null; }
  }
  function sync() {
    if (offline) return;
    try {
      history.replaceState(null, '', location.pathname + location.search + (state ? api.link(state) : ''));
    } catch { /* The copy button still works in restricted frames. */ }
  }
  function render(userAction = true) {
    for (const b of $('layout').children) b.setAttribute('aria-pressed', b.value === layout ? 'true' : 'false');
    $('slots').disabled = layout === 'auto';
    if (layout === 'auto') $('slots').value = '4';
    for (const field of ['slots', 'train', 'ctx', 'reply', 'cap']) $(field).removeAttribute('aria-invalid');
    try {
      const ctx = $('ctx').value.trim() ? readField('ctx', 0) : null;
      const cfg = {layout, ctx, slots: readField('slots', 1, 64), train: readField('train'),
        reply: readField('reply'), cap: $('cap').value.trim() ? readField('cap', 0) : 0};
      const info = api.predict(cfg);
      const budget = api.budget(info, cfg.reply);
      state = cfg;
      $('maximum').textContent = fmt(info.slot);
      $('pool').textContent = fmt(info.pool) + ' positions in total';
      $('badge').textContent = plural(info.slots);
      $('qualifier').textContent = info.unified && info.slots > 1 ? 'when space is free' : '';
      diagram(info);
      $('partition').textContent = info.unified ? 'All slots draw from the same pool' :
        plural(info.slots) + ' × ' + fmt(info.sequence);
      $('extra').textContent = info.pool !== info.wanted ? 'Rounded up' : '';
      $('one').textContent = fmt(budget.single);
      $('all').textContent = fmt(budget.together);
      $('allLabel').parentElement.hidden = info.slots === 1;
      $('allLabel').textContent = 'All ' + info.slots + ' active';
      for (const id of ['one', 'all', 'maximum']) $(id).classList.toggle('wide', $(id).textContent.length > 9);
      $('reserve').textContent = !budget.single ? 'This reply budget leaves no input room. Reduce it to continue.' :
        'Includes the chat template. Leaves ' + fmt(cfg.reply) + ' for the reply and one spare.' +
        (info.unified && info.slots > 1 ? budget.together ?
          ' Equal shares are an estimate.' : ' An equal share is too small for that reply and an input.' : '');
      $('reason').textContent = explanation(cfg, info);
      $('cmd').textContent = command(cfg);
      $('invalid').hidden = true;
      $('invalid').textContent = '';
    } catch (e) {
      state = null;
      $('invalid').textContent = e.publicMessage || 'Check the inputs.';
      $('invalid').hidden = false;
      $('cmd').textContent = '';
    }
    $('answers').hidden = $('summary').hidden = $('share').disabled = state === null;
    target();
    if (userAction) sync();
  }
  function fill(cfg, userAction = true) {
    layout = cfg.layout;
    for (const k of ['ctx', 'train', 'reply', 'slots', 'cap']) $(k).value = cfg[k] === null || (k === 'cap' && !cfg[k]) ? '' : cfg[k];
    render(userAction);
  }
  function clearOutput() {
    $('observed').hidden = $('logError').hidden = true;
    for (const k of ['numbers', 'logTitle', 'logCaption', 'logError']) $(k).replaceChildren();
  }
  function clear() {
    loadId++;
    clearOutput();
    $('file').value = $('text').value = '';
  }
  function show(text) {
    clearOutput();
    try {
      const v = api.read(text);
      const layout = v.unified === null ? 'Unknown' : v.unified ? 'Shared' : 'Separate';
      $('logTitle').textContent = fmt(v.slot) + ' positions per request across ' + plural(v.slots);
      $('logCaption').textContent = v.unified === null ? 'The API leaves pool sharing unspecified. Check the startup log.' :
        v.unified && v.pool !== null && v.slot * v.slots > v.pool ?
          'This is a shared pool. The maximum for one request would not fit in every slot at the same time.' :
          v.unified ? 'These slots share a KV pool.' : 'The KV streams are separate.';
      const values = [['Total pool', v.pool], ['Per stream', v.sequence], ['Model limit', v.train], ['Layout', layout]];
      $('numbers').replaceChildren(...values.map(([k, x]) => {
        const part = element('div');
        part.append(element('dt', k), element('dd', x === null ? 'Unknown' : typeof x === 'string' ? x : fmt(x)));
        return part;
      }));
      $('observed').hidden = false;
    } catch (e) {
      $('logError').textContent = e.publicMessage || 'Use one UTF-8 startup block.';
      $('logError').hidden = false;
    }
  }
  async function load(file) {
    if (!file) return;
    clear();
    const id = loadId;
    if (file.size > api.limit) {
      $('logError').textContent = 'Choose a log excerpt or report up to 4 MiB.';
      $('logError').hidden = false;
      return;
    }
    try {
      const bytes = await file.arrayBuffer();
      if (id === loadId) show(new TextDecoder('utf-8', {fatal:true}).decode(bytes));
    } catch {
      if (id !== loadId) return;
      $('logError').textContent = 'Could not read the file as UTF-8.';
      $('logError').hidden = false;
    }
  }
  function simultaneous() {
    const chosen = SlotRuns.batches.find(row => row.test === $('workload').value);
    const labels = {auto:'Auto', separate:'Separate', shared:'Shared', capped:'Capped'};
    $('results').replaceChildren(...chosen.modes.map(row => {
      const tr = element('tr'), th = element('th', labels[row.mode]);
      th.scope = 'row';
      const reply = row.code === 400 ? 'HTTP 400' : fmt(row.output) + (row.output === 16 ? ' tokens' : ' · truncated');
      tr.append(th, element('td', fmt(row.slot)), element('td', reply),
        element('td', fmt(row.pauses)), element('td', fmt(row.replayed)));
      return tr;
    }));
    const first = chosen.modes[0];
    const message = {
      balanced: 'All four settings returned every requested token without pausing. Each prompt and reply left one position spare in a 256-position slot.',
      'full-during-reply': 'Auto paused one chat and recomputed ' + fmt(first.replayed) +
        ' tokens. All four replies finished. Separate slots and the 256-position cap cut each reply to eight tokens.',
      'full-during-input': 'Auto paused one chat while reading the inputs. It recomputed ' + fmt(first.replayed) +
        ' tokens and finished every reply. A 320-token input was too long for a 256-position slot.',
      uneven: 'The four inputs used 736 positions. There was enough room for every reply in a shared pool. The 512-token input alone exceeded a separate slot.'
    };
    $('outcome').textContent = message[chosen.test];
  }
  function table() {
    const m = SlotRuns.models.find(x => x.id === $('model').value);
    const rows = expanded ? m.rows : m.rows.slice(0, 6);
    $('table').replaceChildren(...rows.map(row => {
      const tr = element('tr');
      const th = element('th');
      th.scope = 'row';
      th.append(button(row.flags, () => {
        fill({...row.config, reply: state?.reply ?? 512});
        $('plan').scrollIntoView();
        $('layout').querySelector('[aria-pressed=true]').focus({preventScroll: true});
      }));
      tr.append(th);
      for (const n of [row.slots, row.pool, row.slot, row.unified ? 'Shared' : 'Separate', row.kv_mib, row.state_mib]) {
        tr.append(element('td', typeof n === 'number' ? fmt(n) : n));
      }
      return tr;
    }));
    $('more').textContent = expanded ? 'Show the first six' : 'Show all ' + m.rows.length + ' runs';
    $('more').setAttribute('aria-expanded', String(expanded));
    $('weights').href = m.url;
    $('detail').textContent = m.id === 'qwen35-08' ?
      'At 8,192 positions, raising the slot count from one to four took recurrent state from 19.27 to 77.06 MiB. The F16 KV allocation stayed at 96 MiB.' :
      'The automatic and four separate slots used the same ' + fmt(m.rows[0].kv_mib) +
      ' MiB of F16 KV space. This model had no separate recurrent buffer.';
  }
  function start() {
    $('offline').hidden = !offline;
    for (const b of $('layout').children) b.onclick = () => { layout = b.value; render(); };
    for (const k of ['ctx', 'train', 'cap', 'slots', 'reply']) $(k).oninput = () => render();
    $('target').oninput = target;
    $('reset').onclick = () => { $('target').value = '8192'; fill(api.defaults); };
    $('apply').onclick = () => {
      if (goal) {
        fill({...goal, reply: state.reply});
        $('plan').scrollIntoView();
        $('ctx').focus({preventScroll:true});
      }
    };
    $('share').onclick = () => { if (state) copy(site + api.link(state), 'Calculator link'); };
    $('copy').onclick = () => { if (state) copy(command(state), 'Command'); };
    for (const [i, example] of SlotRuns.examples.entries()) {
      $('examples').append(button(['Auto example', 'Separate example', 'Shared with cap'][i], () => {
        clear();
        $('text').value = example.excerpt;
        show($('text').value);
      }));
    }
    $('text').oninput = () => { loadId++; clearOutput(); };
    $('parse').onclick = () => { loadId++; show($('text').value); };
    $('clear').onclick = () => { clear(); $('text').focus(); };
    $('open').onclick = () => $('file').click();
    $('file').onchange = e => load(e.target.files[0]);
    for (const m of SlotRuns.models) $('model').add(new Option(m.name, m.id));
    $('workload').onchange = simultaneous;
    simultaneous();
    $('model').value = 'qwen35-08';
    $('model').onchange = () => { expanded = false; table(); };
    $('more').onclick = () => { expanded = !expanded; table(); };
    table();
    const restore = () => fill(api.parse(location.hash), false);
    window.addEventListener('hashchange', () => { if (location.hash.startsWith('#layout=')) restore(); });
    restore();
    $('plan').hidden = false;
  }
  start();
})();
