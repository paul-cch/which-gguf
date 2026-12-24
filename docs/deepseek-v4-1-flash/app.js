'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const number = n => n.toLocaleString('en-US');
  const gb = n => (n === 0 ? '0' : (n / 1e9).toFixed(2)) + ' GB';
  const gib = n => (n / 2**30).toFixed(2) + ' GiB';
  const mib = n => number(Math.round(n / 2**20));
  const size = n => n === 1048576 ? '1M' : (n / 1024) + 'K';
  const add = (parent, tag, content) => {
    const node = document.createElement(tag);
    if (content !== undefined) node.textContent = content;
    parent.append(node);
    return node;
  };
  const write = (id, value) => { $(id).textContent = value; };
  const link = (parent, name, href) => {
    const a = add(parent, 'a', name);
    a.href = href;
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
  };
  function setAmount(id, text, bytes) {
    write(id, text);
    $(id).title = number(bytes) + ' bytes';
  }
  function warn(message) {
    write('error', message);
    $('error').hidden = !message;
  }
  function init() {
    const d = window.ENGRAM;
    const engine = new EngramPlanner(d);
    let z, current;
    for (const q of engine.builds) $('build').add(new Option(q, q));
    for (const n of d.contexts) $('ctx').add(new Option(size(n), n));
    for (const type of d.caches) $('kv').add(new Option(type.toUpperCase(),type));
    function setTables() {
      const original = d.builds[z.build].table;
      $('table').replaceChildren();
      for (const key of engine.tables) {
        const suffix = key === original ? ' · bundled' : key === 'PTQ1_0' ? ' · experimental' : '';
        $('table').add(new Option(key + ' · ' + gb(d.tables[key].bytes) + suffix, key));
      }
    }
    function memory(p) {
      setAmount('resident',gib(p.all),p.all);
      write('resident-detail',gib(p.lazy) + ' of that is the lookup table.');
      write('ram-note','The plan counts ' + gib(p.weights) + ' of model weights, ' + mib(p.state) +
        ' MiB for context and ' + mib(p.compute) + ' MiB for computation at ' + number(p.ctx) + ' tokens.');
      const options = d.caches.map(kv => engine.plan({...z,kv}));
      write('cache-title','At ' + number(z.ctx) + ' tokens');
      for (const [i, item] of options.entries()) {
        const row = $('cache-rows').children[i];
        const active = item.kv === p.kv;
        row.classList.toggle('active',active);
        row.querySelector('button').setAttribute('aria-pressed',String(active));
        for (const [j,n] of [item.state,item.compute,item.state + item.compute].entries()) {
          row.children[j+1].textContent = mib(n);
          row.children[j+1].title = number(n) + ' bytes';
        }
      }
      const best = options.reduce((a,b) => a.all < b.all ? a : b);
      const base = options.find(o => o.kv === 'f16');
      const q8 = options.find(o => o.kv === 'q8_0');
      const diff = q8.all - base.all;
      const why = q8.state < base.state && diff > 0
        ? 'Q8_0 shrinks the context allocation but needs a larger compute buffer. '
        : '';
      write('cache-note',best.kv.toUpperCase() + ' has the smallest combined allocation here. ' + why +
        'Q8_0 uses ' + mib(Math.abs(diff)) + ' MiB ' + (diff > 0 ? 'more' : 'less') +
        ' than F16 overall. Figures are rounded separately. The weights stay the same.');
    }
    for (const kv of d.caches) {
      const row = add($('cache-rows'), 'tr');
      const heading = add(row, 'th');
      heading.scope = 'row';
      const btn = add(heading,'button',kv.toUpperCase());
      btn.type = 'button';
      btn.setAttribute('aria-label','Use ' + kv.toUpperCase() + ' cache');
      btn.onclick = () => {z.kv = kv; update();};
      for (let j = 0;j < 3;j++) add(row,'td');
    }
    function downloads(p) {
      $('experimental').hidden = p.code !== 'PTQ1_0';
      if ($('experimental').hidden) $('table').removeAttribute('aria-describedby');
      else $('table').setAttribute('aria-describedby','experimental');
      setAmount('need',gb(p.need),p.need);
      const msg = p.saved === 0 ? 'Bundled size' :
        gb(Math.abs(p.saved)) + (p.saved < 0 ? ' larger' : ' smaller');
      write('difference',msg);
      $('difference').classList.toggle('extra',p.saved < 0);
      const action = p.bundled ? 'Use the original ' + p.b.table + ' table.' :
        'Use ' + p.code + ' instead of the bundled ' + p.b.table + ' table.';
      write('explain',p.have ?
        (p.bundled ? 'You have every file you need. Use the original build.' :
          'Keep the main weights and download just the ' + p.code + ' table. Keeping both tables takes ' + gb(p.original + p.table.bytes) + ' on disk.') :
        action + ' The download includes ' + number(p.files.length) + ' files.');
      const max = Math.max(p.original, p.full);
      for (const [key, val] of [['old-main',p.mainBytes], ['old-table',p.old.bytes], ['new-main',p.mainBytes], ['new-table',p.table.bytes]]) {
        $(key).style.width = (100*val/max) + '%';
      }
      write('before-title','Original · ' + p.b.table);
      write('after-title','Selected · ' + p.code);
      for (const [key,val] of [['before-size',p.original],['after-size',p.full],['weight-size',p.mainBytes],['table-size',p.table.bytes]]) {
        setAmount(key,gb(val),val);
      }
      const part = 'part ' + p.b.slot + ' of ' + p.b.parts.length;
      write('file-summary',p.bundled ? 'Use all ' + p.files.length + ' parts' : (p.have ? 'Bypass ' : 'Skip ') + part);
      $('incompatible').hidden = p.b.table !== 'MXFP8';
      $('same-main').hidden = !['UD-Q8_K_XL','BF16','Q8_0'].includes(p.q);
      const skip = $('skip');
      skip.replaceChildren();
      add(skip,'b',p.q + ' stores its table in ' + part + '. ');
      if (p.bundled) {
        skip.append('Keep all the numbered files together. No separate table is needed.');
      } else {
        skip.append('Use ');
        link(skip,p.code + ' with --ple',p.tableUrl);
        skip.append(' to load the separate table. You can leave the old file untouched.');
      }
    }
    function disk() {
      const free = $('free').value, reserve = $('reserve').value;
      const options = $('options');
      options.replaceChildren();
      const result = $('disk-result');
      result.classList.remove('short');
      const required = gib(current.need) + ' to download';
      result.title = number(current.need) + ' bytes to download';
      if (!free.trim() && !reserve.trim()) {
        result.textContent = required;
        write('disk-detail','Enter your free space to compare tables for ' + current.q + '.');
        return;
      }
      let fit;
      try {
        fit = engine.disk(z, free, reserve);
      } catch {
        result.classList.add('short');
        result.textContent = !free.trim() ? 'Enter your free space' : 'Check the disk amounts';
        write('disk-detail','Use zero or a positive number of GiB, for example 350.5.');
        return;
      }
      const {remaining,choices} = fit;
      result.classList.toggle('short',remaining < 0);
      const delta = Math.abs(remaining) < 0.005 * 2**30 && remaining !== 0 ?
        number(Math.abs(remaining)) + ' bytes' : gib(Math.abs(remaining));
      result.textContent = remaining < 0 ? delta + ' short' : delta + ' left above your reserve';
      write('disk-detail',current.code + ' · ' + required + '. ' + (choices.length ?
        'Select a table that fits.' : 'No table fits this build within your budget.'));
      for (const p of choices) {
        const btn = add(options,'button',p.code + (p.code === 'PTQ1_0' ? ' (experimental)' : '') +
          ' · ' + gib(p.need));
        btn.type = 'button';
        btn.dataset.table = p.code;
        btn.setAttribute('aria-pressed',String(p.code === current.code));
        btn.onclick = () => {
          warn('');
          z.table = p.code;
          update();
          options.querySelector('[aria-pressed=true]').focus({preventScroll:true});
        };
      }
    }
    $('free').oninput = $('reserve').oninput = disk;
    function commands(p) {
      write('command-title',p.have ? (p.bundled ? 'Run the local build' : 'Download one table and run') : 'Download and run');
      write('setup-text',p.have ?
        'Set dir to your existing model directory. It must contain the ' + p.q + ' folder with Unsloth’s original part names from this revision.' :
        'Use a new directory and check that you have at least ' + gb(p.need) + ' free, plus space for temporary files.');
      write('commands',p.script);
      write('copy','Copy commands');
      write('fit',p.setup + '\n' + p.fit);
      write('file-count','Check all ' + p.files.length + ' files and their SHA-256 values');
      $('file-list').replaceChildren();
      for (const file of p.files) {
        const r = add($('file-list'),'div');
        link(r,file.path,file === p.table ? p.tableUrl : p.base + file.path);
        add(r,'small',number(file.bytes) + ' bytes · ' + file.sha256);
      }
    }
    function update() {
      current = engine.plan(z);
      if ($('build').value !== z.build || !$('table').options.length) setTables();
      for (const id of ['build','table','ctx','kv']) $(id).value = String(z[id]);
      $('have').checked = z.have;
      $('share').lastChild.textContent = 'Copy plan link';
      $('share-url').hidden = true;
      downloads(current);
      disk();
      memory(current);
      commands(current);
    }
    for (const id of ['build','table','ctx','kv','have']) {
      $(id).onchange = () => {
        warn('');
        z[id] = id === 'have' ? $(id).checked : id === 'ctx' ? Number($(id).value) : $(id).value;
        if (id === 'build') {
          z.table = engine.defaultTable(z.build);
          z.have = false;
          setTables();
        }
        update();
      };
    }
    const presets = {
      small:{...engine.initial,build:'UD-IQ1_S',ctx:8192},
      repair:{...engine.initial,build:'UD-Q8_K_XL',table:'Q8_0',have:true},
      q4:{...engine.initial},
      ptq:{...engine.initial,table:'PTQ1_0'}
    };
    for (const button of document.querySelectorAll('[data-preset]')) {
      button.onclick = () => {
        warn('');
        z = {...presets[button.dataset.preset]};
        update();
      };
    }
    $('share').onclick = async () => {
      const value = engine.link(z);
      try {
        await navigator.clipboard.writeText(value);
        $('share').lastChild.textContent = 'Link copied';
      } catch {
        $('share-url').hidden = false;
        $('share-url').value = value;
        $('share-url').select();
      }
    };
    $('copy').onclick = async () => {
      try {
        await navigator.clipboard.writeText(current.script);
        write('copy','Copied');
      } catch {
        const r = document.createRange();
        r.selectNodeContents($('commands'));
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(r);
        write('copy','Select Copy');
      }
    };
    $('checksums').onclick = () => {
      const url = URL.createObjectURL(new Blob([current.list], {type:'text/plain;charset=utf-8'}));
      const a = document.createElement('a');
      a.href = url;
      a.download = 'SHA256SUMS';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    };
    function restore() {
      const h = location.hash;
      if (h && !h.includes('=') && z) return;
      warn('');
      try {
        z = engine.parse(h.includes('=') ? h : '');
      } catch {
        z = {...engine.initial};
        warn('That link does not match this revision. The Q4 example is shown instead.');
      }
      update();
    }
    restore();
    window.addEventListener('hashchange',restore);
    $('calculator').hidden = $('share').hidden = false;
    if (['#run','#disk','#memory','#method','#selection'].includes(location.hash)) $(location.hash.slice(1)).scrollIntoView();
  }
  try {
    init();
  } catch {
    warn('The saved plan could not be opened. Try a fresh offline copy.');
  }
})();
