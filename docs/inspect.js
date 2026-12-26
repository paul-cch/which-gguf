(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const ctxLabel = n => n / 1024 + 'K';
  const kvLabel = kv => kv.split(':').map(x => ({f16:'F16',q8_0:'Q8',q5_1:'Q5_1',q4_0:'Q4'})[x]).join(' / ');
  const mixed = kv => kv.includes(':');
  const gib = bytes => (bytes / Fit.GiB).toFixed(2);
  const unit = n => n < 0.1 * Fit.GiB ? (n / 2**20).toFixed(1) + ' MiB' : gib(n) + ' GiB';
  const sum = numbers => numbers.reduce((a,b) => a+b,0);
  const fileExample = 'https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/blob/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_K_M.gguf';
  const inspector = 'https://paulccg-which-gguf.static.hf.space/inspect.html';
  const params = new URLSearchParams(location.hash.slice(1));
  let active, choices = [], result, selected, shared;
  let memory = Fit.parseNum(params.get('memory'),16,1,2048);
  let reserve = Fit.parseNum(params.get('reserve'),Fit.reserveFor('cpu',memory),0,memory-0.25);
  const pool = () => ({memory,reserve});
  const settings = () => ({...pool(),device:'cpu',ctx:selected.ctx,kv:selected.kv});
  const showError = msg => {
    $('failure').hidden = false;
    $('failure').textContent = msg;
  };
  function mode(name) {
    for (const id of ['local','hub']) {
      $('mode-' + id).setAttribute('aria-pressed', name === id);
      $(id).hidden = name !== id;
    }
    $('failure').hidden = true;
  }
  function stop() {
    active?.abort();
    active = null;
    $('busy').hidden = true;
    $('start').hidden = false;
    $('files').value = '';
  }
  function begin(note) {
    stop();
    active = new AbortController();
    $('failure').hidden = true;
    $('start').hidden = true;
    $('busy').hidden = false;
    $('progress').textContent = note;
    $('cancel').focus({preventScroll:true});
    return active;
  }
  function fail(job,error) {
    if (active !== job) return;
    stop();
    const text = error.constructor === Error && error.message.length < 220 ? error.message :
      'Unable to open the model. Check the connection, public link or selected files.';
    showError(text);
  }
  function analyze(parts, signal) {
    return new Promise((resolve,reject) => {
      let url;
      if (window.inspectorWorker) {
        url = URL.createObjectURL(new Blob([window.inspectorWorker],{type:'text/javascript'}));
      }
      const worker = new Worker(url || './inspect-worker.js');
      const finish = (error,data) => {
        worker.terminate();
        if (url) URL.revokeObjectURL(url);
        signal.removeEventListener('abort',cancel);
        clearTimeout(timeout);
        if (error) reject(new Error(error));
        else resolve(data);
      };
      const cancel = () => finish('Cancelled.');
      const timeout = setTimeout(() => finish('The browser took too long to plan this model. Try the native tools.'), 90000);
      signal.addEventListener('abort',cancel,{once:true});
      worker.onmessage = ({data}) => finish(data.error,data);
      worker.onerror = event => {
        event.preventDefault();
        finish('Could not start the browser planner. Try a current desktop browser or the offline inspector.');
      };
      worker.postMessage({parts}, parts.map(p => p.bytes));
    });
  }
  async function plan(local, remote) {
    const job = begin('Preparing the file…');
    const parts = [];
    let name;
    const timeout = setTimeout(() => {
      if (active === job) { stop(); showError('The request timed out. Try again or use the local file option.'); }
    },120000);
    try {
      if (local) {
        const files = GGUFInput.localFiles(local);
        name = files[0].name;
        for (const [i,file] of files.entries()) {
          // Give the worker a bounded prefix with no original path or file handle.
          const bytes = await file.slice(0, (i ? 1 : 32) * 2**20).arrayBuffer();
          if (job.signal.aborted) return;
          parts.push({size:file.size,bytes});
        }
      } else {
        name = remote.files[0].path;
        for (const [i,file] of remote.files.entries()) {
          $('progress').textContent = 'Reading public file headers · ' + (i+1) + ' of ' + remote.files.length;
          const bytes = await GGUFInput.prefix(remote,i,job.signal);
          if (job.signal.aborted) return;
          parts.push({size:file.bytes,bytes});
        }
      }
      $('progress').textContent = 'Planning CPU buffers in this browser…';
      const weights = await GGUFInput.matchingWeights(parts,typeof Repacking === 'undefined' ? null : Repacking)
        .catch(() => null);
      if (job.signal.aborted) return;
      const report = await analyze(parts,job.signal);
      if (job.signal.aborted) return;
      result = {...GGUFInput.decodePlan(report.lines),name,remote,count:parts.length,
        bytes:sum(parts.map(p => p.size)),read:report.bytesRead};
      result.nextn = GGUFInput.decodeNextn(report.draft, result.layers, result.bytes);
      if (weights && result.plans.every(p => p.model === weights.browser)) result.weights = weights;
      selected = result.plans.find(p => p.ctx === Number(params.get('ctx')) && p.kv === params.get('kv')) ??
        result.plans.find(p => p.ctx === 32768 && p.kv === 'f16') ??
        result.plans.filter(p => p.kv === 'f16' && p.ctx < 32768).at(-1) ?? result.plans[0];
      showReport();
      active = null;
    } catch (e) { fail(job,e); }
    finally { clearTimeout(timeout); }
  }
  function applyWeights(linux) {
    if (!result?.weights) return;
    const model = linux ? result.weights.linux : result.weights.browser;
    for (const p of result.plans) {
      p.model = model;
      p.total = model + p.state + p.compute;
    }
    result.linux = linux;
    $('plan-origin').textContent = linux ? 'Linux CPU plan' : 'Browser CPU plan';
    $('linux').setAttribute('aria-pressed',linux);
    $('browser-plan').setAttribute('aria-pressed',!linux);
  }
  function showReport() {
    $('files').value = '';
    $('file-name').textContent = result.name;
    $('file-meta').textContent = [unit(result.bytes) + ' on disk',result.count + (result.count===1 ? ' file':' parts'),
      result.architecture,result.layers + ' layers',result.limit.toLocaleString('en-US') + ' tokens declared'].join(' · ');
    describeDraft();
    $('command-box').hidden = true;
    hideDevice();
    $('copy-status').replaceChildren();
    for (const id of ['origin','share-file','share-table','share-badge','sharing-note']) $(id).hidden = !result.remote;
    if (result.remote) $('origin').href = 'https://huggingface.co/' + result.remote.repo + '/tree/' + result.remote.revision;
    $('alternatives').hidden = !result.weights;
    $('plan-origin').textContent = 'Browser CPU plan';
    if (result.weights) {
      const {linux,browser} = result.weights;
      const restored = result.remote && shared?.repo === result.remote.repo &&
        shared.revision === result.remote.revision && shared.path === result.name &&
        ['wasm','linux'].includes(params.get('planner'));
      $('exception').textContent = 'These headers match an indexed build. The Linux planner reserved ' +
        unit(linux) + ' for weights and the browser reserved ' + unit(browser) +
        '. The weight choice leaves the browser’s context and compute estimates unchanged. ' + (restored ?
          'The shared link chose the initial estimate.' : 'The larger estimate is selected first.');
      applyWeights(restored ? params.get('planner') === 'linux' : linux > browser);
    }
    $('report').hidden = false;
    const hasMixed = result.plans.some(p => mixed(p.kv));
    $('map').classList.toggle('mixed',hasMixed);
    $('cache-explanation').textContent = hasMixed ?
      'Read each pair as keys / values. A single format applies to both. Pick a cell to see the memory breakdown and command.' :
      'This build returned only matching key and value formats. Pick a cell to change the context or cache.';
    $('busy').hidden = true;
    $('start').hidden = true;
    render(true);
    $('file-name').focus({preventScroll:true});
    window.scrollTo(0,0);
  }
  function describeDraft() {
    const d = result.nextn;
    $('nextn').hidden = !d;
    if (!d) return;
    $('nextn').dataset.status = d.status;
    const separate = d.status === 'none' || d.status === 'empty';
    $('nextn-link').hidden = d.status !== 'embedded' && !separate;
    $('nextn-link').textContent = separate ? 'Look for a separate MTP file ↗' : 'Compare MTP memory ↗';
    const copy = {
      embedded: ['MTP block found · ' + unit(d.bytes),
        'The prediction layer has ' + d.tensors + ' tensors in block ' + result.layers +
        '. The RAM map below leaves it off. Enabling MTP adds the block and a draft cache.'],
      empty: ['MTP declared, weights absent',
        'The header declares a prediction layer, but this file has no tensors for that block. Use ordinary decoding or a compatible separate draft.'],
      none: ['No embedded NextN layer declared',
        'The header does not declare this form of MTP. Other drafting methods may still work.']
    };
    const [title,note] = Object.hasOwn(copy,d.status) ? copy[d.status] :
      ['MTP layout unclear','The directory does not match the single-block pattern. Check the publisher’s instructions before enabling drafting.'];
    $('nextn-title').textContent = title;
    $('nextn-note').textContent = note;
  }
  function render(center=false) {
    $('memory').value = memory;
    $('reserve').value = reserve;
    $('reserve').max = memory-0.25;
    const state = Fit.memoryState(selected.total,pool());
    const spare = Fit.available(pool()) - selected.total;
    const label = {fits:'Fits',tight:'Tight',over:'Too large'}[state];
    const total = el('strong',gib(selected.total) + ' ');
    total.append(el('small','GiB / ' + (memory-reserve) + ' GiB available'));
    $('decision').replaceChildren(total,el('span',label + ' · ' + unit(Math.abs(spare)) +
      (spare < 0 ? ' over':' spare'),'status '+state));
    $('active-plan').textContent = ctxLabel(selected.ctx) + ' · ' + kvLabel(selected.kv) + ' cache';
    if (!$('nextn-link').hidden && result.nextn) {
      // Only public Hub paths go in comparison links. A local file never
      // contributes a name, digest, path or size to the URL.
      const link = $('nextn-link');
      const url = window.OFFLINE_KIT ? new URL('mtp.html',location.href) :
        new URL('https://paul-cch.github.io/which-gguf/mtp/');
      if (result.remote) {
        url.hash = new URLSearchParams({repo:result.remote.repo,revision:result.remote.revision,
          file:result.name,ctx:selected.ctx,...(mixed(selected.kv) ? {} : {kv:selected.kv}),ram:memory,reserve});
      } else url.hash = 'lookup';
      link.href = url.href;
    }
    const items = [['Weights',selected.model,'#154c45'],['Context',selected.state,'#2db6a1'],
      ['Compute',selected.compute,'#ef9147'],['Kept free',Math.round(reserve*Fit.GiB),'#a4aeb1'],
      ['Spare',Math.max(0,spare),'#e7eceb']].filter(v => v[1]>0);
    const scale = sum(items.map(v => v[1]));
    $('breakdown').replaceChildren();
    $('legend').replaceChildren();
    for (const [name,n,color] of items) {
      const segment = el('i');
      segment.style.background = color;
      segment.style.width = 100 * n / scale + '%';
      $('breakdown').append(segment);
      const mark = el('i');
      mark.style.background = color;
      const label = el('span');
      label.append(mark,name,el('strong',unit(n)));
      $('legend').append(label);
    }
    const fitting = result.plans.filter(p => p.kv === selected.kv && p.total <= Fit.available(pool()));
    const longest = fitting.reduce((n,p) => Math.max(n,p.ctx),0);
    $('budget-note').textContent = (longest ? 'Longest sampled fit with this cache is ' + ctxLabel(longest) + '. ' :
      'No sampled window fits with this cache. ') + 'Actual peak memory varies.' +
      (selected.kv !== 'f16' ? ' Compressed caches can affect quality and require backend support.' : '') +
      (mixed(selected.kv) && !$('nextn-link').hidden ? ' The separate MTP calculator uses matching formats.' : '');
    compareCache();
    matrix(center);
    $('copy-status').replaceChildren();
    if (!$('command-box').hidden) command();
    if (!$('device-box').hidden) gpuCommand();
  }
  function compareCache() {
    const at = kv => result.plans.find(p => p.ctx === selected.ctx && p.kv === kv);
    const base = at('f16'), candidate = at('q8_0:q4_0');
    $('mix').hidden = !base || !candidate || base.total <= candidate.total;
    if ($('mix').hidden) return;
    const swap = selected === candidate ? base : candidate;
    $('mix-note').textContent = 'At ' + ctxLabel(selected.ctx) + ', Q8 keys and Q4 values save ' +
      unit(base.total - candidate.total) + ' compared with F16. The model file stays the same.';
    $('try-mix').textContent = swap === base ? 'Compare F16' : 'Try Q8 / Q4';
    $('try-mix').onclick = () => { selected = swap; render(true); };
  }
  function matrix(center) {
    const area = $('map').parentElement, previousX = area.scrollLeft;
    const focused = $('map').contains(document.activeElement);
    const head = el('thead'), tr = el('tr'), body = el('tbody');
    const columns = Fit.contexts.filter(n => result.plans.some(p => p.ctx === n));
    for (const text of [$('map').classList.contains('mixed') ? 'K / V' : 'Cache',...columns.map(ctxLabel)]) {
      const th = el('th',text); th.scope = 'col'; tr.append(th);
    }
    head.append(tr);
    let firstMixed = true;
    for (const kv of GGUFInput.cachePairs) {
      if (!result.plans.some(p => p.kv === kv)) continue;
      const row = el('tr'), title = el('th',kvLabel(kv));
      if (firstMixed && mixed(kv)) {
        row.className = 'start-mixed';
        firstMixed = false;
      }
      title.scope = 'row'; row.append(title);
      for (const ctx of columns) {
        const p = result.plans.find(p => p.kv === kv && p.ctx === ctx);
        const td = el('td'); row.append(td);
        if (!p) {td.textContent = '—';continue;}
        const state = Fit.memoryState(p.total,pool());
        const button = el('button',gib(p.total),'cell '+state);
        button.style.setProperty('--shade',0.10 + 0.24 * Math.max(0,1-p.total/Fit.available(pool())));
        button.setAttribute('aria-pressed',p===selected);
        const [key,value] = Fit.cachePair(kv);
        const text = ctxLabel(ctx) + ' · ' + kvLabel(key) + ' keys, ' + kvLabel(value) + ' values · ' + unit(p.total) + ' · ' +
          ({over:'over budget',tight:'tight',fits:'fits'})[state];
        button.title = text;
        button.setAttribute('aria-label',text);
        button.onclick = () => { selected = p; render(); };
        td.append(button);
      }
      body.append(row);
    }
    $('map').replaceChildren(head,body);
    const current = $('map').querySelector('[aria-pressed=true]');
    if (focused) current.focus({preventScroll:true});
    area.scrollLeft = center ? current.getBoundingClientRect().x - area.getBoundingClientRect().x +
      area.scrollLeft - area.clientWidth / 2 : previousX;
  }
  function hideDevice() {
    $('device-box').hidden = true;
    $('device-command').setAttribute('aria-expanded','false');
    $('device-text').value = '';
    $('device-note').textContent = '';
  }
  function gpuCommand() {
    const extension = $('extension').getAttribute('aria-pressed') === 'true';
    const pick = $('gpu-pick').checked;
    let plan;
    try {
      plan = GGUFInput.deviceCommand(result, selected, extension, $('gpu-range').checked, pick);
      const end = Math.min(128,result.layers + 1);
      $('gpu-range-label').textContent = 'Check every request from 0 to ' + end + ' (' + (end + 1) + ' plans)';
      $('ng-link').hidden = result.architecture!=='nanbeige' || result.layers!==44;
    } catch (e) {
      $('device-text').value = '';
      $('device-note').textContent = e.message;
      $('copy-device').disabled = true;
      $('device-download').hidden = true;
      return;
    }
    $('device-download').hidden = false;
    $('copy-device').disabled = false;
    const {placeholder, command:line} = plan;
    $('device-text').value = line;
    const link = $('device-download');
    link.href = extension ? 'https://github.com/paul-cch/hf-gguf#install' :
      'https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-device.pyz';
    link.textContent = extension ? 'Install or update hf gguf' : 'Download the Python tool';
    const setup = extension ? 'Use hf gguf 1.11 or later. ' : 'Save the tool in your working folder. Use Python 3.10 or later. ';
    const file = result.remote ? 'The command reads up to 32 MiB from part one and 1 MiB from each other part on the Hub. Only check publishers you trust.' :
      placeholder ? 'Replace ./model.gguf with the quoted path to your first file. The check runs offline.' :
        'Run this in the folder containing your GGUF. The check runs offline.';
    const note = pick ? ' The tool checks free memory and prints a command if a setting fits. It assumes shared memory. For a discrete GPU, add usable GiB with --ram and --vram.' +
      (extension ? '' : ' Outside Linux, automatic detection needs psutil.') : '';
    $('device-note').textContent = setup + file + note;
  }
  function command() {
    const s = settings();
    const warning = selected.total > Fit.available(pool()) ? 'Over budget. Reduce context or change the cache before running. ' : '';
    if (result.remote) {
      $('command-text').value = Fit.command(result.remote,result.remote,s,true);
      $('command-note').textContent = warning + 'Requires the Hugging Face CLI and a recent llama.cpp. This downloads all ' +
        unit(result.bytes) + ' at the pinned revision. Review the publisher’s terms first.';
    } else {
      const safe = GGUFInput.safePath(result.name) && !result.name.includes('/');
      const file = safe ? result.name : 'model.gguf';
      const [key,value] = Fit.cachePair(s.kv);
      $('command-text').value = 'llama-cli -m ./' + file + ' -c ' + s.ctx + ' -fa on -ctk ' + key +
        ' -ctv ' + value + ' -b 512 -ub 128 -ngl 0';
      $('command-note').textContent = warning + 'Run from the folder containing the model with a recent llama.cpp.' +
        (safe ? '' : ' Replace ./model.gguf with the quoted path to your first file.');
    }
  }
  async function copy(value, message = 'Copied.') {
    try {
      await navigator.clipboard.writeText(value);
      $('copy-status').textContent = message;
    } catch {
      const field = el('textarea');
      field.value = value; field.readOnly = true;
      field.setAttribute('aria-label','Text to copy');
      $('copy-status').replaceChildren('Select the text and copy it manually.',field);
      field.select();
    }
  }
  function save() {
    const rows = ['context_tokens,kv_type,model_bytes,context_bytes,compute_bytes,total_bytes,available_bytes,spare_bytes,planner,key_type,value_type'];
    for (const p of result.plans) {
      rows.push([p.ctx,p.kv,p.model,p.state,p.compute,p.total,Fit.available(pool()),Fit.available(pool())-p.total,
        result.linux ? 'linux-x86-64' : 'wasm',...Fit.cachePair(p.kv)].join(','));
    }
    const a = el('a');
    a.href = URL.createObjectURL(new Blob([rows.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
    a.download = 'gguf-browser-plan.csv'; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href),1000);
  }
  function estimateTransfer() {
    const item = choices[Number($('variant').value)];
    const lengths = GGUFInput.remoteBudget(item.files);
    const count = lengths.length;
    $('transfer').textContent = 'Read up to ' + unit(sum(lengths)) + ' from ' + count +
      (count===1 ? ' file':' parts') + ' · ' + unit(sum(item.files.map(f => f.bytes))) + ' total on disk.';
  }
  async function lookup(event) {
    event.preventDefault();
    let query;
    try { query = GGUFInput.parseLink($('url').value); }
    catch (e) { showError(e.message); return; }
    $('url').value = GGUFInput.publicURL(query);
    const job = begin('Looking up public files…');
    const timer = setTimeout(() => {
      if (active === job) { stop(); showError('The Hub lookup timed out. Try again or select local files.'); }
    },25000);
    try {
      const groups = await GGUFInput.fetchManifest(query,job.signal);
      if (job.signal.aborted) return;
      choices = groups;
      $('variant').replaceChildren(...choices.map((item,i) => new Option(
        item.files[0].path + ' · ' + unit(sum(item.files.map(f => f.bytes))), i)));
      const suggested = choices.findIndex(item => /[-.]Q4_K_M(?:-00001-of-\d+)?\.gguf$/i.test(item.files[0].path));
      $('variant').value = Math.max(0,suggested);
      estimateTransfer();
      $('matches').hidden = false;
      stop();
      $('variant').focus();
    } catch(e) { fail(job,e); }
    finally {clearTimeout(timer);}
  }
  $('memory').onchange = () => {
    const auto = reserve === Fit.reserveFor('cpu',memory);
    memory = Fit.parseNum($('memory').value,memory,1,2048);
    reserve = auto ? Fit.reserveFor('cpu',memory) : Math.min(reserve,memory-0.25);
    render();
  };
  $('reserve').onchange = () => { reserve = Fit.parseNum($('reserve').value,reserve,0,memory-0.25); render(); };
  $('mode-local').onclick = () => mode('local');
  $('linux').onclick = () => { applyWeights(true); render(); };
  $('browser-plan').onclick = () => { applyWeights(false); render(); };
  $('mode-hub').onclick = () => { mode('hub'); $('url').focus(); };
  $('choose').onclick = () => $('files').click();
  $('files').onchange = () => { if ($('files').files.length) plan([...$('files').files]); };
  for (const name of ['dragenter','dragover','dragleave','drop']) {
    document.addEventListener(name, e => {
      if (!e.dataTransfer.types.includes('Files')) return;
      e.preventDefault();
      if (active || $('local').hidden || $('start').hidden) return;
      $('drop').classList.toggle('drag', name === 'dragenter' || name === 'dragover');
      if (name === 'drop') plan([...e.dataTransfer.files]);
    });
  }
  $('url').oninput = () => { choices=[]; $('matches').hidden = true; $('failure').hidden = true; };
  $('example-link').onclick = () => {
    $('url').value = fileExample; $('url').oninput(); $('url').focus();
  };
  $('lookup').onsubmit = lookup;
  $('variant').onchange = estimateTransfer;
  $('inspect').onclick = () => plan(null,choices[Number($('variant').value)]);
  $('cancel').onclick = stop;
  $('reset').onclick = () => {
    result = null; selected = null;
    $('try-mix').onclick = null;
    $('map').replaceChildren();
    $('file-name').textContent = '';
    $('command-text').value = '';
    hideDevice();
    $('copy-status').replaceChildren();
    $('origin').removeAttribute('href');
    $('report').hidden = true;
    stop();
    $($('local').hidden ? 'url' : 'choose').focus();
  };
  $('device-command').onclick = () => {
    $('copy-status').replaceChildren();
    if (!$('device-box').hidden) return hideDevice();
    $('command-box').hidden = true;
    gpuCommand();
    $('device-box').hidden = false;
    $('device-command').setAttribute('aria-expanded','true');
    $('device-text').focus();
  };
  for (const id of ['standalone','extension']) {
    $(id).onclick = () => {
      $('standalone').setAttribute('aria-pressed',String(id === 'standalone'));
      $('extension').setAttribute('aria-pressed',String(id === 'extension'));
      $('copy-status').replaceChildren();
      gpuCommand();
    };
  }
  $('gpu-pick').onchange = $('gpu-range').onchange = () => {
    $('copy-status').replaceChildren();
    gpuCommand();
  };
  $('copy-device').onclick = () => copy($('device-text').value, 'GPU command copied.');
  $('command').onclick = () => {
    hideDevice();
    $('copy-status').replaceChildren();
    $('command-box').hidden = !$('command-box').hidden;
    if (!$('command-box').hidden) {
      command(); $('command-text').focus();
    }
  };
  $('copy-command').onclick = () => copy($('command-text').value);
  $('csv').onclick = save;
  function shareURL() {
    const {repo,revision,files} = result.remote;
    const url = 'https://huggingface.co/' + repo + '/blob/' + revision + '/' + files[0].path;
    const entries = {url,ctx:selected.ctx,kv:selected.kv,memory,reserve};
    if (result.weights) entries.planner = result.linux ? 'linux' : 'wasm';
    const page = mixed(selected.kv) ? 'https://paul-cch.github.io/which-gguf/inspect.html' : inspector;
    return page + '#' + new URLSearchParams(entries);
  }
  $('share-file').onclick = () => copy(shareURL());
  $('share-table').onclick = () => {
    if (!result?.remote) return;
    const table = MemoryCard.inspected(result.remote, result.plans, selected, result.linux ? 'linux' : 'wasm');
    copy(table.markdown, 'Memory table copied as Markdown. Your budget is omitted.');
  };
  $('share-badge').onclick = () => copy(Fit.badge(shareURL()));
  if (window.inspectorWorker) {
    $('offline-link').hidden = true;
    $('licenses-link').onclick = event => {
      event.preventDefault();
      const a = el('a'); a.download = 'licenses.txt';
      a.href = URL.createObjectURL(new Blob([$('licenses').textContent],{type:'text/plain'}));
      a.click(); setTimeout(() => URL.revokeObjectURL(a.href),1000);
    };
  }
  const link = params.get('url');
  if (link) {
    try {
      shared = GGUFInput.parseLink(link);
      mode('hub'); $('url').value = GGUFInput.publicURL(shared);
    } catch { showError('The link is invalid. Paste a public Hugging Face repository or file URL.'); }
  }
})();
