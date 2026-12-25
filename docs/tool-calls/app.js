/* This page keeps user data out of links, storage and network requests. */
'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const el = (tag, text, cls = '') => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const labels = {
    true: 'Boolean true', false: 'Boolean false', null: 'Null in a nullable field',
    'only-null': 'Null as the only type', 'text-true': 'The string "True"',
    'text-false': 'The string "false"', 'text-none': 'The string "None"',
    'text-null': 'The string "null"', 'nullable-text-null': '"null" in a nullable field',
    'nullable-text-none': '"None" in a nullable field', number: 'Decimal', 'long-decimal': 'Long decimal',
    negative: 'Negative integer', id: 'Numeric ID', text: 'Text and punctuation', unicode: 'Unicode text',
    list: 'List of values', nested: 'Nested object', blank: 'Empty string', spaces: 'Text with spaces',
    multiline: 'Two lines', combined: 'Nine arguments'
  };
  const names = {same:'Same', lost:'No call', changed:'Changed', invalid:'Invalid JSON'};
  const marks = {same:'✓', lost:'–', changed:'≠', invalid:'!'};
  const examples = {
    qwen:'Qwen/Qwen3.5-4B', dory:'nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF',
    coder:'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF', qwen4:'unsloth/Qwen4-35B-A3B-GGUF',
    cascade:'nvidia/Nemotron-Labs-Cascade-3-30B-A3B', echo:'unsloth/Qwen3.5-0.8B-GGUF',
    last:'paulccg/Nemotron-Dory2.0-4B-Last-Loop-GGUF'
  };
  const presets = [...document.querySelectorAll('[data-example]')];
  let data, ids, caseId, chosen, spec, fileInfo, body, extra, job, timer;
  const keys = Object.keys(labels);
  const isExample = () => chosen !== null;
  const hasSample = () => spec.sha === data.sources[ids.qwen].template;
  const canRun = () => Boolean(fileInfo) || hasSample();
  const profiles = () => fileInfo?.applied ? [spec.after] : [spec.before, spec.after].filter(Boolean);
  const title = i => i ? 'Override' : fileInfo?.applied ? 'Your override' : 'Original';
  const base = 'https://paul-cch.github.io/which-gguf/tool-calls/';

  function stop() {
    clearTimeout(timer);
    if (job) job.terminate();
    job = null;
    $('test').disabled = false;
  }
  function show(id, text) {
    $(id).textContent = text;
    $(id).hidden = !text;
  }
  function action(node, label, fn) {
    const button = el('button', label, 'outline');
    button.type = 'button';
    button.onclick = fn;
    node.append(button);
  }
  function status(text, fail = false, close = true) {
    const id = fail ? 'readError' : 'fileStatus';
    show(fail ? 'fileStatus' : 'readError', '');
    show(id, text);
    if (!fail && fileInfo?.alternative && !isExample()) {
      const link = el('a','Get the override ↓');
      link.href = '#export';
      $(id).append(link);
    }
    if (text && close) action($(id), 'Back to examples', () => select(ids.qwen, 'null'));
  }
  function save(content, filename, type) {
    const url = URL.createObjectURL(new Blob([content], {type}));
    const link = document.createElement('a');
    link.download = filename;
    link.href = url;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  async function copy(value, target) {
    try {
      await navigator.clipboard.writeText(value);
      $(target).textContent = 'Copied';
    } catch { $(target).textContent = value; }
  }
  function sourceURL(row) {
    const baseURL = row.group === 'llama.cpp' ? 'https://github.com/' : 'https://huggingface.co/';
    return baseURL + row.repo + '/blob/' + row.revision + '/' + row.path.split('/').map(encodeURIComponent).join('/');
  }
  function describe(row) {
    return row.repo.split('/')[1].replace(/-GGUF$/, '').replace(/^NVIDIA-Nemotron-Labs-/, '')
      .replace(/^Nemotron-Labs-/, '').replace('Dory2.0', 'Dory 2.0').replace('-Instruct','');
  }
  function urlKey() {
    return Object.keys(ids).find(k => ids[k] === chosen) || 's' + chosen;
  }
  function hash() {
    const params = new URLSearchParams({model:urlKey(), case:caseId});
    if ($('thinking').checked) params.set('thinking','1');
    return '#' + params.toString();
  }
  function address() {
    $('linkStatus').textContent = '';
    if (location.protocol === 'file:' || (location.hash === '#evidence' && !job)) return;
    try {
      history.replaceState(null, '', location.pathname + (isExample() && !extra ? hash() : ''));
    } catch { /* The embedding page may disable history. */ }
  }
  function catalog(open) {
    $('catalog').hidden = !open;
    $('all').setAttribute('aria-expanded', String(open));
    if (open) {
      $('filter').value = '';
      list();
      $('filter').focus();
    }
  }
  function list() {
    const words = $('filter').value.toLowerCase().trim().split(/\s+/);
    const results = document.createDocumentFragment();
    let count = 0;
    for (const [i, row] of data.sources.entries()) {
      const field = [row.repo, row.path, row.template, row.group].join(' ').toLowerCase();
      if (!words.every(w => field.includes(w))) continue;
      const button = el('button', row.repo);
      button.append(el('small', row.path));
      if (chosen === i) button.setAttribute('aria-current','true');
      button.type = 'button';
      button.onclick = () => {
        select(i,caseId);
        $('all').focus({preventScroll:true});
        $('result').scrollIntoView({block:'nearest'});
      };
      count++;
      results.append(button);
    }
    $('choices').replaceChildren(results);
    $('choices').scrollTop = 0;
    $('found').textContent = count + (count === 1 ? ' source' : ' sources');
  }
  function selection() {
    for (const b of presets) b.setAttribute('aria-pressed',String(chosen === ids[b.dataset.example]));
    $('share').hidden = !isExample() || Boolean(extra);
    const label = extra ? '' : caseId;
    for (const button of $('grid').querySelectorAll('button')) {
      const active = button.dataset.key === label;
      button.setAttribute('aria-pressed',String(active));
      button.tabIndex = button.dataset.key === caseId ? 0 : -1;
    }
  }
  function matrix() {
    $('grid').replaceChildren();
    profiles().forEach((profile, n) => {
      const group = el('div', undefined, 'matrixRow');
      const cells = el('div', undefined, 'cells');
      const summary = ToolReplay.summary(data, profile);
      const scores = data.results[profile.table];
      const buttons = keys.map((id, i) => {
        const {outcome} = scores[id];
        const b = el('button', marks[outcome], outcome);
        b.title = title(n) + ' · ' + labels[id] + ' · ' + names[outcome];
        b.setAttribute('aria-label', b.title);
        b.dataset.key = id;
        b.type = 'button';
        b.onclick = () => chooseCase(id);
        b.onkeydown = e => {
          const columns = getComputedStyle(cells).gridTemplateColumns.split(' ').length;
          const move = {ArrowLeft:-1, ArrowRight:1, ArrowDown:columns, ArrowUp:-columns,
            Home:-i, End:keys.length-i-1};
          if (!Object.hasOwn(move,e.key)) return;
          e.preventDefault();
          const index = Math.max(0, Math.min(keys.length-1, i+move[e.key]));
          chooseCase(keys[index]);
          buttons[index].focus();
        };
        return b;
      });
      cells.append(...buttons);
      group.append(el('strong',title(n)),cells,el('div',summary.same+'/'+summary.total,'total'));
      $('grid').append(group);
    });
  }
  function displayValue(row) {
    const part = row.rendered.match(/^<tool_call>\n<function=preview>\n([\s\S]*)\n<\/function>\n<\/tool_call>$/);
    if (!part) return row.rendered;
    const chunks = [...part[1].matchAll(/<parameter=([^>\n]+)>\n([\s\S]*?)\n<\/parameter>/g)];
    return chunks.length ? chunks.map(m => m[1] + ' = ' + m[2]).join('\n') : part[1];
  }
  function outcomeText(row) {
    if (!row.calls.length) return 'No tool call returned';
    if (row.calls.length === 1 && row.calls[0].name === 'preview') return row.calls[0].arguments;
    return JSON.stringify(row.calls);
  }
  function output(row, n) {
    const container = el('div', undefined, 'output');
    const header = el('div', undefined, 'panelTitle');
    header.append(el('h3', title(n)), el('span',names[row.outcome],row.outcome));
    const details = el('details');
    const prefix = row.prefix ?? profiles()[n].prefix[Number($('thinking').checked)];
    details.append(el('summary','Full text passed to the parser'), el('pre',prefix + row.rendered));
    container.append(header, el('h4','Rendered parameters'),el('pre',displayValue(row)),
      el('h4','Parsed arguments'),el('pre',outcomeText(row),row.outcome === 'same' ? 'parsed' : 'parsed different'),details);
    return container;
  }
  function explanation(rows) {
    const [before, after] = rows;
    if (rows.at(-1).outcome !== 'same') {
      const value = JSON.parse(body.messages[1].tool_calls[0].function.arguments).value;
      if (value === 'null') return 'The field accepts both strings and null. The parser reads the literal string "null" as JSON null. Restrict the field to strings if you need that word.';
      return 'The parsed call still differs. Inspect the complete text and test the schema on your own server.';
    }
    if (after && before.outcome !== 'same') {
      if (before.outcome === 'changed') return 'The original wrote None as text. The override writes JSON null and preserves the value.';
      if (spec.rule === 'coder' && /[[{]/.test(displayValue(before)))
        return 'The original used Python-style text for the collection. The override writes JSON that the parser can read.';
      return 'The parser returned no tool call for the original text. Formatting non-string values as JSON preserved this call.';
    }
    return after ? 'Both templates preserved this call, including the argument types.' :
      'This template preserved the selected call. It already formats non-string arguments as JSON.';
  }
  function paint() {
    body = extra ? extra.body : {...data.tests[caseId], chat_template_kwargs:{enable_thinking:$('thinking').checked}};
    const props = body.tools[0].function.parameters.properties;
    $('schema').textContent = props.value ? 'value · ' + [props.value.type].flat().join(' or ') : '9 fields';
    $('original').textContent = body.messages[1].tool_calls[0].function.arguments;
    const rows = extra ? extra.rows : profiles().map(p => data.results[p.table][caseId]);
    $('comparisons').replaceChildren(...rows.map(output));
    $('explain').textContent = explanation(rows);
    $('announcement').textContent = [extra ? 'Custom value' : labels[caseId],
      ...rows.map((r, i) => title(i)+' '+names[r.outcome])].join('. ');
    $('case').value = extra ? 'custom' : caseId;
    $('customOption').hidden = !extra;
    selection();
    address();
  }
  function editor(open) {
    $('editor').hidden = !open;
    $('edit').setAttribute('aria-expanded',String(open));
    show('editError','');
  }
  function chooseCase(id) {
    if (!Object.hasOwn(labels,id)) return;
    caseId = id;
    extra = null;
    editor(false);
    paint();
  }
  function provenance() {
    const box = $('provenance');
    box.replaceChildren();
    const row = isExample() ? data.sources[chosen] : null;
    if (row) {
      const link = el('a', row.repo + ' / ' + row.path);
      link.href = sourceURL(row);
      box.append(el('h3','Pinned source'),link);
    }
    box.append(el('h3',fileInfo?.applied ? 'Original template SHA-256' : 'Template SHA-256'),el('pre',spec.sha));
    if (spec.override) {
      const [old, replacement] = data.rules[spec.rule];
      box.append(el('h3','Override SHA-256'),el('pre',spec.override),el('h3','Original expression'),el('pre',old),
        el('h3','Replacement'),el('pre',replacement));
    }
    const matches = data.sources.filter(item => item.template === spec.sha);
    const n = matches.length;
    box.append(el('p',n + (n === 1 ? ' reference uses' : ' references use') + ' the original template. Only the exact template bytes were matched.'));
    if (fileInfo) box.append(el('p','Checked ' + fileInfo.length.toLocaleString('en-US') + ' template bytes from ' + fileInfo.field + '.'));
    if (matches.length > 1 || !row) {
      action(box,'Find matching sources',() => {
        catalog(true);
        $('filter').value = spec.sha;
        list();
        $('catalog').scrollIntoView({block:'start'});
      });
    }
  }
  function exportCard() {
    $('export').hidden = !fileInfo || isExample();
    if ($('export').hidden) return;
    const available = Boolean(fileInfo.alternative);
    $('useFlags').hidden = $('download').hidden = !available;
    const filename = 'tool-history-' + spec.sha.slice(0,10) + '.jinja';
    $('exportTitle').textContent = available ? 'Use the separate template' :
      fileInfo.applied ? 'The override is already in place' : 'No override needed for this change';
    $('exportNote').textContent = available ? 'Keep the GGUF unchanged. Save this file alongside your model and restart llama-server. Check the template hash before sharing it.' :
      'Keep the current template. A field that accepts strings and null can still change the literal string "null".';
    $('flags').textContent = '--jinja --chat-template-file ./' + filename;
    $('flagStatus').textContent = '';
    $('download').onclick = () => save(fileInfo.alternative, filename, 'text/plain;charset=utf-8');
    $('copyFlags').onclick = () => copy($('flags').textContent, 'flagStatus');
  }
  function render() {
    const row = isExample() ? data.sources[chosen] : null;
    $('mode').textContent = fileInfo ? 'Verified here · ' + (fileInfo.checks.length*44) + ' replays' : 'Saved replay · llama.cpp';
    $('model').textContent = row ? describe(row) : fileInfo.field === 'jinja' ? 'Your Jinja template' : 'Your GGUF template';
    $('published').textContent = row ? row.repo.split('/')[0] + ' / ' + row.path :
      fileInfo.field + ' · SHA-256 ' + fileInfo.sha.slice(0,12) + '…';
    $('run').hidden = !hasSample() || Boolean(fileInfo);
    $('edit').hidden = !canRun();
    $('result').hidden = $('details').hidden = false;
    $('case').disabled = $('thinking').disabled = false;
    matrix();
    exportCard();
    provenance();
    paint();
  }
  function reset() {
    stop();
    extra = null;
    fileInfo = null;
    $('file').value = '';
    $('value').value = 'null';
    $('nullable').checked = true;
    $('download').onclick = null;
    $('export').hidden = $('details').hidden = $('result').hidden = true;
    $('details').open = false;
    $('comparisons').replaceChildren();
    $('original').textContent = '';
    body = null;
    status('');
    catalog(false);
    editor(false);
  }
  function select(index, test) {
    reset();
    chosen = index;
    caseId = Object.hasOwn(labels,test) ? test : 'null';
    spec = data.templates.find(row => row.sha === data.sources[index].template);
    render();
  }
  async function prefix(file) {
    if (!file) return new TextEncoder().encode(ToolCases.example);
    if (!(file instanceof File) || !Number.isSafeInteger(file.size) || file.size < 4)
      throw new Error('Choose a single GGUF or .jinja file.');
    const head = new Uint8Array(await file.slice(0, 4).arrayBuffer());
    const limit = ToolReplay.magic(head) ? ToolReplay.maxPrefix : ToolReplay.maxJinja;
    if (limit === ToolReplay.maxJinja && file.size > limit)
      throw new Error('Check the file type. A Jinja template must be 96 KiB or smaller.');
    const size = Math.min(file.size, limit);
    const bytes = new Uint8Array(size);
    bytes.set(head);
    const rest = new Uint8Array(await file.slice(4, size).arrayBuffer());
    if (head.length !== 4 || rest.length !== size - 4) throw new Error('The input changed. Choose it again.');
    bytes.set(rest, 4);
    return bytes;
  }
  function makeWorker() {
    return new Worker('./worker.js');
  }
  function fail(message) {
    const wasSample = isExample();
    stop();
    fileInfo = null;
    extra = null;
    $('export').hidden = true;
    if (wasSample) render();
    else $('result').hidden = $('details').hidden = true;
    status(message, true);
  }
  function timeout() {
    clearTimeout(timer);
    timer = setTimeout(() => fail('The worker timed out. Use the offline CLI or try a smaller input.'), 45000);
  }
  async function open(file, editing = false) {
    const selected = chosen;
    const id = caseId;
    reset();
    chosen = file ? null : selected;
    caseId = file ? 'null' : id;
    if (file) address();
    selection();
    status(file ? 'Reading the local template…' : 'Checking the bundled Qwen3.5 example…');
    try {
      const worker = makeWorker();
      job = worker;
      timeout();
      worker.onerror = event => {
        event.preventDefault();
        if (job === worker) fail('Could not start the replay worker. Try the offline version or the Node CLI.');
      };
      worker.onmessage = ({data: msg}) => {
        if (job !== worker) return;
        if (msg.type === 'identified') {
          status('Template recognized. Verifying the parser and the saved calls…');
          return;
        }
        clearTimeout(timer);
        $('test').disabled = false;
        $('thinking').disabled = false;
        if (msg.type === 'error') {
          if (msg.custom) return show('editError',msg.message);
          return fail(msg.message);
        }
        if (msg.type === 'unknown') return fail(
          (msg.knownLine ? 'The expression looks familiar, but the complete template differs.' : 'This template has not been tested.') +
          ' Nothing was run or changed. Template SHA-256 ' + msg.sha);
        if (msg.type === 'verified') {
          spec = data.templates.find(s => s.sha === msg.sha || s.override === msg.sha);
          if (!spec || (isExample() && !hasSample())) return fail('Could not verify the matching template.');
          fileInfo = msg;
          if (file) status('Matched locally. Read ' + msg.read.toLocaleString('en-US') + ' bytes. ' +
            (msg.alternative ? 'Both versions verified.' : 'No template change is needed.'));
          else status('Example verified locally. Choose your own file to export an override.');
          render();
          if (editing) { editor(true); $('value').focus(); }
        }
        if (msg.type === 'tested' && !$('editor').hidden && msg.body.chat_template_kwargs.enable_thinking === $('thinking').checked) {
          extra = msg;
          show('editError','');
          paint();
        }
      };
      let bytes;
      try { bytes = await prefix(file); }
      catch (error) {
        if (worker === job) fail(error.name === 'Error' ? error.message : 'Could not read the file. Choose a local copy.');
        return;
      }
      if (worker === job) worker.postMessage({op:'open',bytes}, [bytes.buffer]);
    } catch { fail('This browser does not support the local worker. Try the Node CLI.'); }
  }
  function replay() {
    if (!fileInfo || !job || $('test').disabled) return;
    const value = $('value').value, nullable = $('nullable').checked;
    try { ToolReplay.custom(data, value, nullable); }
    catch (e) { show('editError',e.message); return; }
    $('test').disabled = $('thinking').disabled = true;
    show('editError','');
    timeout();
    job.postMessage({op:'custom',value,nullable,thinking:$('thinking').checked});
  }
  function generation() {
    const id = $('echoCase').value;
    const input = data.tests[id].messages[1].tool_calls[0].function.arguments;
    $('echoInput').textContent = input;
    const matches = data.echo[id].map((args,i) => {
      const field = $(i ? 'echoOverride' : 'echoOriginal');
      field.textContent = args;
      const kept = ToolReplay.equal(JSON.parse(args),JSON.parse(input));
      field.parentElement.className = kept ? 'kept' : 'missed';
      return kept;
    });
    $('echoText').textContent = matches[0] && matches[1] ?
      'Both templates preserved the arguments, including their types.' : matches[1] ?
      'Both files turned JSON null into the string "None" in a field that accepts text or null. The override preserved JSON null.' :
      'Both files changed the literal string "null" to JSON null with either template. The same field accepts both types.';
  }
  function loadLink() {
    const params = new URLSearchParams(location.hash.slice(1));
    const model = params.get('model');
    const number = /^s\d{1,3}$/.test(model) ? Number(model.slice(1)) : -1;
    const index = Object.hasOwn(ids,model) ? ids[model] : data.sources[number] ? number : ids.qwen;
    $('thinking').checked = params.get('thinking') === '1';
    select(index, params.get('case') || (index === ids.coder ? 'nested' : 'null'));
  }
  try {
    data = ToolCases;
    ids = Object.fromEntries(Object.entries(examples).map(([id, repo]) => [id, data.sources.findIndex(s => s.repo === repo)]));
    if (data.schema !== 1 || data.templates.length !== 26 || data.sources.length !== 237 ||
        !keys.every(key => Object.hasOwn(data.tests,key)) || Object.values(ids).some(id => id < 0)) throw Error();
    for (const id of keys) {
      $('case').add(new Option(labels[id],id));
      $('echoCase').add(new Option(labels[id],id));
    }
    $('echoCase').value = 'null';
    $('echoCase').onchange = generation;
    $('echoCase').parentElement.hidden = false;
    generation();
    const added = new Option('Your JSON value','custom');
    added.id = 'customOption';
    added.hidden = added.disabled = true;
    $('case').add(added);
    for (const button of presets) button.onclick = () => {
      const id = button.dataset.example;
      select(ids[id], id === 'coder' ? 'nested' : 'null');
    };
    $('all').onclick = () => catalog($('catalog').hidden);
    $('filter').oninput = list;
    $('filter').onkeydown = e => {
      if (e.key === 'Escape') { catalog(false); $('all').focus(); }
      if (e.key === 'Enter' && $('choices').children.length === 1) $('choices').firstChild.click();
    };
    $('case').onchange = e => chooseCase(e.target.value);
    $('thinking').onchange = () => {
      if (extra) {
        replay();
        if (!$('test').disabled) $('thinking').checked = extra.body.chat_template_kwargs.enable_thinking;
      } else paint();
    };
    $('share').onclick = () => copy(base + hash(), 'linkStatus');
    $('request').onclick = () => save(JSON.stringify(body,null,2)+'\n','preview-request.json','application/json');
    $('run').onclick = () => open(null);
    $('edit').onclick = () => {
      if (!fileInfo) return open(null,true);
      if (!$('editor').hidden) return chooseCase(caseId);
      editor(true);
      $('value').focus();
    };
    $('test').onclick = replay;
    $('reset').onclick = () => { chooseCase(caseId); $('case').focus(); };
    $('browse').onclick = () => $('file').click();
    $('file').onchange = event => { const f = event.target.files[0]; if (f) open(f); };
    for (const ev of ['dragover','drop']) document.addEventListener(ev,e => {
      if (!Array.from(e.dataTransfer?.types || []).includes('Files')) return;
      e.preventDefault();
      if (ev === 'dragover') $('drop').classList.add('over');
      else {
        $('drop').classList.remove('over');
        const files = e.dataTransfer.files;
        if (files.length === 1) open(files[0]);
        else { reset(); status('Choose one file at a time. For split GGUFs use the first part.',true); }
      }
    });
    document.addEventListener('dragleave',e => { if (!e.relatedTarget) $('drop').classList.remove('over'); });
    window.addEventListener('hashchange',() => { if (location.hash.startsWith('#model=')) loadLink(); });
    window.addEventListener('pagehide',stop);
    window.addEventListener('pageshow', event => { if (event.persisted) loadLink(); });
    loadLink();
    $('drop').hidden = $('inspect').hidden = false;
  } catch { $('unavailable').hidden = false; }
})();
