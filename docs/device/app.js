/* This page works from a local file. No uploads, persistence or network requests. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const n = value => value.toLocaleString('en-US', {maximumFractionDigits:2});
  const tokens = count => count % 1024 === 0 ? (count / 1024) + 'K' : String(count);
  const samples = Object.fromEntries(Object.entries(DeviceData.examples)
    .map(([k,value]) => [k, DeviceReport.parse(JSON.stringify(value))]));
  let personal, current, selected, batch = 0;
  const hasDevice = () => current.runs.some(run => run.rows.some(row => row.kind === 'device'));
  function margin(pool) {
    const field = $(pool.kind === 'device' ? 'vram' : 'ram');
    const limit = field.valueAsNumber;
    if (!Number.isFinite(limit) || !field.validity.valid) return el('span','Check available memory','over');
    const delta = limit * 1024 - pool.self;
    const value = Math.abs(delta) >= 1024 ? n(Math.abs(delta) / 1024) + ' GiB' : n(Math.abs(delta)) + ' MiB';
    return el('span',value + (delta < 0 ? ' over budget' : ' left'),delta < 0 ? 'over' : '');
  }

  const isLayers = () => current.runs[0].cpuExperts !== undefined;
  const metal = report => report.runs.some(run => run.rows.some(row =>
    row.kind === 'device' && /^(?:MTL|Metal)\d*$/i.test(row.name)));
  function chooseIndex(index) {
    selected = Math.min(Math.max(0,index),current.runs.length-1);
    draw();
  }
  $('prev').onclick = () => chooseIndex(selected-1);
  $('next').onclick = () => chooseIndex(selected+1);
  $('expert-index').oninput = () => chooseIndex($('expert-index').valueAsNumber);
  function expertAdvice(run,unified,notes) {
    $('pick').hidden = !isLayers();
    $('expert-range').hidden = !isLayers() || current.runs.length === 1;
    if (!isLayers()) return;
    const runs = current.runs;
    $('expert-index').max = runs.length - 1;
    $('expert-index').value = selected;
    $('expert-index').setAttribute('aria-valuetext',run.cpuExperts + ' layers');
    $('expert-count').textContent = run.cpuExperts;
    $('prev').disabled = selected === 0;
    $('next').disabled = selected === runs.length-1;
    $('range-label').textContent = runs.length + ' settings from ' + runs[0].cpuExperts + ' to ' + runs.at(-1).cpuExperts;
    if (runs.length===1) notes.push('CPU expert setting -ncmoe ' + run.cpuExperts + '.');
    const device = r => r.rows.filter(x => x.kind==='device').reduce((n,x) => n+x.model,0);
    const delta = device(runs[0]) - device(run);
    if (selected) {
      const base = ' at -ncmoe ' + runs[0].cpuExperts + '.';
      notes.push(delta === 0 ? 'Device weights use the same memory as' + base :
        'Device weights use ' + n(Math.abs(delta)) + ' MiB ' + (delta>0 ? 'less' : 'more') + ' than' + base);
    } else if (runs.length>1 && runs.every(x=>device(x)===device(run))) {
      notes.push('Device weights stay the same at every tested count. Some experts may already be on the CPU.');
    } else if (runs.length>1) notes.push('The lowest count in this report. Increase it to move more expert layers to the CPU.');
    const answer = DeviceReport.chooseExperts(current,$('ram').valueAsNumber,$('vram').valueAsNumber,unified);
    const best = answer.best;
    const text = answer.state==='invalid' ? 'Enter valid budgets in GiB.' :
      answer.state==='unknown' ? 'Unrecognized buffers prevent a reliable recommendation.' :
      !best ? 'No tested setting fits. Try a shorter context or smaller weights.' :
      runs.length===1 ? 'The tested setting fits both the allocation and rounding allowance.' :
      answer.fits + ' of ' + runs.length + ' tested settings fit. The lowest is -ncmoe ' + best.cpuExperts + '.';
    $('best').textContent = text;
    $('use-best').hidden = !best || best===run;
    $('use-best').onclick = () => { if (best) chooseIndex(runs.indexOf(best)); };
    if (best) $('use-best').textContent = 'Show -ncmoe ' + best.cpuExperts;
  }
  function draw() {
    const run = current.runs[selected];
    const unified = hasDevice() && $('unified').checked;
    $('unified-label').hidden = !hasDevice();
    $('vram-label').hidden = !hasDevice() || unified;
    $('ram-title').textContent = unified ? 'Unified' : 'RAM';
    const pools = current.runs.map(r => DeviceReport.pools(r,unified));
    const scale = Math.max(1,...pools.flatMap(p => p.budgets.map(b => b.self)));
    const {budgets,extra} = pools[selected];
    $('bars').replaceChildren(...budgets.map(b => {
      const row = el('div');
      const heading = el('div',undefined,'bar-top');
      const size = el('strong',n(b.self) + ' MiB');
      size.append(el('b',b.name));
      heading.append(size,margin(b));
      const track = el('div',undefined,'track');
      track.setAttribute('aria-hidden','true');
      for (const field of ['model','context','compute']) {
        const part = el('i');
        part.style.width = 100 * b[field] / scale + '%';
        track.append(part);
      }
      row.append(heading,track);
      return row;
    }));
    $('scale').textContent = 'Full bar = ' + n(scale) + ' MiB';
    const notes = [];
    expertAdvice(run,unified,notes);
    if (run.expertMiB !== undefined) {
      const base = current.runs.find(r => r.expertMiB === 0);
      const gpu = r => r.rows.filter(x => x.kind === 'device').reduce((n,x) => n+x.self,0);
      const delta = base && gpu(run) - gpu(base);
      notes.push('Requested ' + n(run.expertMiB) + ' MiB for experts. The context column includes cache buffers.');
      if (base && run.expertMiB) {
        notes.push(delta > 0 ? 'Device use rose by ' + n(delta) + ' MiB from the uncached plan.' :
          'No increase in device memory. Check that the backend can cache these experts.');
      }
      notes.push('Allow extra room for the runtime. These plans cannot predict speed.');
    }
    const repack = run.rows.find(r => r.name === 'CPU_REPACK');
    if (repack) notes.push('Includes ' + n(repack.self) + ' MiB of repacked CPU weights in ' +
      (unified ? 'unified memory.' : 'system RAM.'));
    if (extra.length) notes.push(n(extra.reduce((v,r) => v+r.self,0)) +
      ' MiB in unrecognized buffers are listed below and excluded from the bars.');
    if (unified) notes.push('The combined figure adds logical allocations. Shared mappings can change physical use.');
    if (!hasDevice() && current.runs.length > 1) notes.push('No offload device was reported for these settings.');
    if (!notes.length) notes.push('The bars use the largest allocation across these settings. The margins use your budgets below.');
    $('reading').textContent = notes.join(' ');
    $('rows').replaceChildren(...run.rows.map(r => {
      const tr = el('tr');
      const name = el('th',r.name);
      name.scope = 'row';
      tr.append(name,...['model','context','compute','self'].map(k => el('td',n(r[k]))));
      return tr;
    }));
    [...$('steps').children].forEach((btn,i) => btn.setAttribute('aria-pressed',String(i===selected)));
  }

  function show(which) {
    const own = which === 'user' && personal;
    current = own ? personal : samples[which];
    $('example').value = which;
    if (isLayers()) current.runs.sort((a,b) => a.cpuExperts-b.cpuExperts);
    $('unified').checked = metal(current);
    const details = [];
    if (current.ctx) details.push(tokens(current.ctx) + ' tokens');
    if (current.kv) details.push(current.kv.toUpperCase() + ' cache');
    const isCache = current.runs[0].expertMiB !== undefined;
    if (current.cpuMoe) details.push('Experts in RAM');
    if (isCache || isLayers()) details.push('Repacking off');
    if (isLayers()) details.push('All GPU layers requested');
    if (current.noKV) details.push('KV cache on CPU');
    if (own) {
      $('origin').textContent = 'Your report · processed locally';
      $('heading').textContent = current.format === 'device' ? 'Planned memory' : 'Memory breakdown';
      if (current.runs.length === 1 && current.runs[0].layers !== null)
        details.push('GPU layers ' + current.runs[0].layers);
      if (!details.length) details.push('Last memory table in the supplied log');
    } else if (which === 'metal') {
      $('origin').textContent = 'Example · llama.cpp b13368';
      $('heading').textContent = 'Qwen4 35B · UD-IQ4_XS';
      details.push('Apple M3 · Metal');
    } else {
      $('origin').textContent = 'Example · llama.cpp b13638';
      $('heading').textContent = which === 'inkling' ? 'Inkling 2 Mini · UD-IQ4_XS' : 'Qwen2.5 1.5B · Q4_K_M';
      details.push(which === 'release' ? 'Linux x86-64 CPU' : 'Software Vulkan, no physical GPU');
    }
    $('subtitle').textContent = details.join(' · ');
    selected = which === 'software' ? 2 : which === 'inkling' ? 4 : which === 'metal' ? 14 : 0;
    $('run-label').textContent = isCache ? 'Expert cache request (MiB)' : 'GPU layers (-ngl)';
    $('steps').setAttribute('aria-label', $('run-label').textContent);
    $('run').hidden = isLayers() || current.runs.length === 1;
    const steps = isLayers() ? [] : current.runs;
    $('steps').replaceChildren(...steps.map((r,i) => {
      const btn = el('button', isCache ? String(r.expertMiB) : r.layers);
      btn.addEventListener('click',() => { selected=i;draw(); });
      return btn;
    }));
    draw();
    splitLink();
  }

  function tab(plan) {
    $('paste').hidden = plan;
    $('plan').hidden = !plan;
    $('plan-tab').setAttribute('aria-pressed',String(plan));
    $('paste-tab').setAttribute('aria-pressed',String(!plan));
  }
  function issue(message) {
    $('error').textContent = message;
    $('error').hidden = !message;
  }
  function read(text) {
    $('log').value = '';
    issue('');
    try {
      personal = DeviceReport.parse(text);
    } catch (e) {
      issue(e.message);
      return;
    }
    $('personal').hidden = $('personal').disabled = $('clear').hidden = false;
    show('user');
    $('results').focus();
    if (innerWidth<=820) $('results').scrollIntoView({block:'start'});
  }
  async function load(file) {
    if (!file) return;
    tab(false);
    const id = ++batch;
    $('log').value = '';
    if (file.size>DeviceReport.maxBytes) return issue('Choose a file up to 5 MiB or paste just its memory table.');
    try {
      const text = await file.text();
      if (id===batch) read(text);
    } catch {
      issue('Could not read the file. Try pasting the table instead.');
    }
  }
  $('read').onclick = () => { batch++;read($('log').value); };
  $('choose').onclick = () => $('file').click();
  $('file').onchange = e => { load(e.target.files[0]);e.target.value=''; };
  document.addEventListener('dragover',e => {
    if (!e.dataTransfer.types.includes('Files')) return;
    e.preventDefault();
    document.querySelector('.controls').classList.add('drag');
  });
  document.addEventListener('dragleave',e => {
    if (!e.relatedTarget) document.querySelector('.controls').classList.remove('drag');
  });
  document.addEventListener('drop',e => {
    document.querySelector('.controls').classList.remove('drag');
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    load(e.dataTransfer.files[0]);
  });
  $('clear').onclick = () => {
    batch++;
    personal = null;
    $('log').value = '';
    $('personal').hidden = $('personal').disabled = $('clear').hidden = true;
    issue('');
    show('software');
    $('log').focus();
  };
  $('csv').onclick = () => {
    const a=el('a');
    a.href=URL.createObjectURL(new Blob([DeviceReport.csv(current)],{type:'text/csv;charset=utf-8'}));
    a.download='llama-memory.csv';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href),1000);
  };
  const splitRoot = $('split-link').getAttribute('href');
  function splitLink() {
    const repo=$('repo').value, quant=$('quant').value, ctx=Number($('ctx').value);
    const vram=$('vram').valueAsNumber, ram=$('ram').valueAsNumber;
    const valid = [vram,ram].every(n=>Number.isFinite(n) && n>=0 && n<=4096);
    $('split-option').hidden = !valid || !models[repo]?.[quant]?.[2] || ctx>65536 ||
      $('nocache').checked || $('unified').checked;
    if (!$('split-option').hidden) {
      const params = new URLSearchParams({repo,quant,ctx,kv:$('kv').value,vram,ram});
      if (requested !== null) params.set('cache',requested);
      $('split-link').href = splitRoot + '#' + params;
    }
  }
  for (const id of ['ram','vram','unified']) $(id).oninput = () => { draw();splitLink(); };
  $('example').onchange = () => show($('example').value);
  $('cpu-example').onclick = () => { show('release');$('results').scrollIntoView({block:'start'});$('results').focus(); };
  $('paste-tab').onclick = () => tab(false);
  $('plan-tab').onclick = () => tab(true);
  $('back').onclick = () => { tab(false);$('log').focus(); };
  $('start-plan').onclick = () => { tab(true);$('repo').focus(); };

  const inkling = 'unsloth/Inkling-2-Mini-GGUF';
  const inkQuant = 'UD-IQ4_XS';
  $('ink-example').onclick = () => {
    show('inkling');
    $('results').scrollIntoView({block:'start'});
    $('results').focus();
  };
  $('ink-plan').onclick = () => {
    requested = null;
    $('repo').value = inkling;
    $('kv').value = 'f16';
    $('sweep').value = 'expert';
    $('nocache').checked = false;
    weights(inkQuant,32768);
    tab(true);
    $('repo').focus();
  };
  const qwen = 'unsloth/Qwen4-35B-A3B-GGUF', iq4='UD-IQ4_XS';
  $('metal-example').onclick = () => {
    show('metal');
    $('results').scrollIntoView({block:'start'});
    $('results').focus();
  };
  $('metal-plan').onclick = () => {
    requested = null;
    $('repo').value = qwen;
    $('kv').value = 'q8_0';
    $('sweep').value = 'layers';
    $('nocache').checked = false;
    weights(iq4,32768);
    tab(true);
    $('repo').focus();
  };
  const helper = 'https://raw.githubusercontent.com/paul-cch/which-gguf/40228380b551e9e52b3d4609c6df6863775c4de5/which_gguf_device.py';
  const models = DeviceData.models;
  const windows = [2048,4096,8192,16384,32768,65536,131072,262144];
  function menu(id, items, wanted, label=String) {
    const input = $(id);
    input.replaceChildren(...items.map(v => new Option(label(v),v)));
    if (items.map(String).includes(String(wanted))) input.value = wanted;
  }
  const cacheOptions = [0,1024,2048,3072,4096,5120,6144,8192,12288,16384,24576];
  let requested = null;
  function build() {
    const repo=$('repo').value, quant=$('quant').value;
    if (!/^[\w.-]+\/[\w.-]+$/.test(repo) || !/^[\w.-]+$/.test(quant) || !models[repo]?.[quant]) return;
    const [layers,,expert] = models[repo][quant];
    $('expert-choice').disabled = $('expert-choice').hidden = !expert;
    $('layers-choice').disabled = $('layers-choice').hidden = !expert;
    if (!expert && ['expert','layers'].includes($('sweep').value)) $('sweep').value = 'sample';
    const sweep = $('sweep').value;
    $('expert-setting').hidden = sweep !== 'expert';
    const split = sweep === 'layers';
    $('layer-setting').hidden = !split;
    $('moe').disabled = $('moe').parentElement.hidden = split || sweep === 'expert';
    const counts = sweep === 'sample' ? [0,Math.floor(layers/4),Math.floor(layers/2),'all'].join(',') :
      (sweep==='all' || sweep==='expert' || split ? 'all' : '0');
    const prefix = split ? ($('pyz').checked ? 'python3 which_gguf_device.py' : 'uv run --no-project ' + helper) :
      $('pyz').checked ? 'python3 which-gguf-device.pyz' :
      'uvx --from git+https://github.com/paul-cch/which-gguf.git@v1.7.0 which-gguf-device';
    const args = [prefix, repo,'--quant',quant,'--context',tokens(Number($('ctx').value)).toLowerCase(),
      '--kv',$('kv').value,'--gpu-layers',counts];
    if (sweep==='none') args.push('--device','none');
    if (sweep==='expert') {
      const choices = cacheOptions.slice(0,7);
      if (requested !== null && !choices.includes(requested)) choices.push(requested);
      args.push('--moe-cache-mib',choices.join(','));
      $('expert-setting').textContent = 'Keep expert weights in system RAM. Compare GPU cache requests from 0 to ' +
        choices.at(-1)/1024 + ' GiB with repacking off. Paste the result to see which settings fit.';
    }
    else if (split) {
      args.push('--n-cpu-moe','0..' + layers);
      $('layer-setting').textContent = 'Compare 0 to ' + layers + ' CPU expert layers. This starts the planner ' +
        (layers+1) + ' times with repacking off. Paste the JSON to find the lowest count that fits.';
    }
    else if ($('moe').checked) args.push('--cpu-moe');
    if ($('nocache').checked) args.push('--no-kv-offload');
    if ($('pyz').checked) args.push('--offline');
    args.push('--json');
    $('command').value=args.join(' ');
    splitLink();
    if (!$('plan').hidden) fitCommand();
    $('copy').textContent='Copy command';
    if (split && $('pyz').checked) {
      const link=el('a','which_gguf_device.py');
      link.href=helper;
      const archive=el('a','gguf-templates.tar.xz');
      archive.href='https://huggingface.co/datasets/paulccg/which-gguf/resolve/v1.3.0/geometry/gguf-templates.tar.xz';
      $('requirements').replaceChildren('Save ',link,' and ',archive,' together. Use Python 3.10+ in that folder.');
    } else if ($('pyz').checked) {
      const link=el('a','Download the Python bundle');
      link.href='https://github.com/paul-cch/which-gguf/releases/download/v1.7.0/which-gguf-device.pyz';
      $('requirements').replaceChildren(link,' and run it with Python 3.10+ in the same folder.');
    } else {
      const link=el('a','uv');
      link.href='https://docs.astral.sh/uv/getting-started/installation/';
      link.target='_blank';
      link.rel='noopener';
      const note = split ? ' to run a pinned Python script and fetch sizing templates. No model weights.' :
        ' and Git. The first run downloads the helper and sizing templates. No model weights.';
      $('requirements').replaceChildren('Uses ',link,note);
    }
  }
  function fitCommand() {
    const box=$('command');
    box.style.height='auto';
    box.style.height=(box.scrollHeight+3)+'px';
  }
  function contexts(wanted) {
    const limit=models[$('repo').value][$('quant').value][1];
    const options=windows.filter(x=>x<=limit);
    menu('ctx',options,Math.min(Number(wanted),options.at(-1)),tokens);
    $('limit').hidden=Number(wanted)<=limit;
    $('limit').textContent='The requested ' + tokens(Number(wanted)) + ' exceeds the declared limit of ' +
      n(limit) + ' tokens. The command uses ' + tokens(Number($('ctx').value)) + '.';
    build();
  }
  function weights(quant,ctx) {
    const list=Object.keys(models[$('repo').value]).sort();
    menu('quant',list,list.includes(quant)?quant:'Q4_K_M');
    contexts(ctx);
  }
  function init() {
    const p = new URLSearchParams(location.hash.slice(1));
    const preset=location.hash === '#inkling';
    const repo=preset ? inkling : p.get('repo');
    const selectedRepo = Object.hasOwn(models,repo) ? repo : 'unsloth/Qwen3.5-9B-GGUF';
    menu('repo',Object.keys(models),selectedRepo);
    $('kv').value=['f16','q8_0','q4_0'].includes(p.get('kv')) ? p.get('kv') : 'f16';
    const ctx = windows.includes(Number(p.get('ctx'))) ? p.get('ctx') : 32768;
    const layers = !preset && p.get('ncmoe') === '1' && Object.hasOwn(models,repo);
    $('sweep').value = layers ? 'layers' : preset || p.get('moe') === '1' ? 'expert' : 'sample';
    $('nocache').checked = false;
    $('moe').checked = false;
    requested = !layers && p.get('moe') === '1' ? cacheOptions.find(n => String(n) === p.get('cache')) ?? null : null;
    weights(preset ? inkQuant : p.get('quant'),ctx);
    tab(Object.hasOwn(models,repo));
    const apple = layers && repo === qwen && p.get('quant') === iq4 && Number(ctx) === 32768 && $('kv').value==='q8_0';
    const example = preset || (!layers && repo === inkling && p.get('quant') === inkQuant &&
      p.get('moe') === '1' && Number(ctx) === 32768 && $('kv').value === 'f16');
    // A link may prefill a fresh example. Keep the reader's budgets after that.
    if (!current) {
      if (example) $('ram').value = '20';
      if (apple) $('ram').value = '30';
      for (const id of ['ram','vram']) {
        const value = p.get(id);
        if (value && value.trim() && Number(value) >= 0 && Number(value) <= 4096) $(id).value = String(Number(value));
      }
    }
    if (apple) show('metal');
    else if (example) {
      show('inkling');
      const i = current.runs.findIndex(r=>r.expertMiB === requested);
      if (i >= 0) { selected = i;draw(); }
    } else if (!current) show('software');
    splitLink();
  }
  $('repo').onchange = () => { requested=null;weights($('quant').value,$('ctx').value); };
  $('quant').onchange = () => { requested=null;contexts($('ctx').value); };
  $('ctx').onchange = () => { $('limit').hidden=true;build(); };
  for (const id of ['kv','sweep','moe','nocache','pyz']) $(id).onchange = build;
  $('copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText($('command').value);
      $('copy').textContent='Copied';
    } catch {
      $('command').focus();
      $('command').select();
      $('copy').textContent='Selected for manual copy';
    }
  };
  window.addEventListener('hashchange',init);
  new ResizeObserver(() => { if (!$('plan').hidden) fitCommand(); }).observe($('repo'));
  init();
})();
