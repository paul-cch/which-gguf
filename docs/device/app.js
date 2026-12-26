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
  const longSweep = () => current.runs.length>12 && current.runs[0].expertMiB===undefined && !isLayers();
  const metal = report => report.runs.some(run => run.rows.some(row =>
    row.kind === 'device' && /^(?:MTL|Metal)\d*$/i.test(row.name)));
  function chooseIndex(index) {
    selected = Math.min(Math.max(0,index),current.runs.length-1);
    draw();
  }
  $('prev').onclick = () => chooseIndex(selected-1);
  $('next').onclick = () => chooseIndex(selected+1);
  $('expert-index').oninput = () => chooseIndex($('expert-index').valueAsNumber);
  function expertAdvice(run,notes) {
    $('expert-range').hidden = (!isLayers() && !longSweep()) || current.runs.length === 1;
    if (!isLayers() && !longSweep()) return;
    const field = isLayers() ? 'cpuExperts' : 'layers';
    $('range-name').textContent = isLayers() ? 'CPU expert layers' : 'GPU layers requested';
    $('range-flag').textContent = isLayers() ? '-ncmoe' : '-ngl';
    const runs = current.runs;
    $('expert-index').max = runs.length - 1;
    $('expert-index').value = selected;
    $('expert-index').setAttribute('aria-valuetext',run[field] + ' layers');
    $('expert-count').textContent = run[field];
    $('prev').disabled = selected === 0;
    $('next').disabled = selected === runs.length-1;
    $('range-label').textContent = runs.length + ' settings from ' + runs[0][field] + ' to ' + runs.at(-1)[field];
    const device = r => r.rows.filter(x => x.kind==='device').reduce((n,x) => n+x.model,0);
    if (!isLayers()) {
      if (hasDevice()) {
        const first = runs.find(r => device(r)>device(runs[0]));
        notes.push(first ? 'Device weights first rise by at least 1 reported MiB at -ngl ' + first.layers + '.' :
          'Device weights never exceed the first reading in this report.');
        if (selected && device(run)===device(runs[selected-1])) {
          notes.push('The previous setting reports the same weight size. Check the context and compute columns.');
        }
      }
      return;
    }
    if (runs.length===1) notes.push('CPU expert setting -ncmoe ' + run.cpuExperts + '.');
    const delta = device(runs[0]) - device(run);
    if (selected) {
      const base = ' at -ncmoe ' + runs[0].cpuExperts + '.';
      notes.push(delta === 0 ? 'Device weights use the same memory as' + base :
        'Device weights use ' + n(Math.abs(delta)) + ' MiB ' + (delta>0 ? 'less' : 'more') + ' than' + base);
    } else if (runs.length>1 && runs.every(x=>device(x)===device(run))) {
      notes.push('Device weights stay the same at every tested count. Some experts may already be on the CPU.');
    } else if (runs.length>1) notes.push('The lowest count in this report. Increase it to move more expert layers to the CPU.');
  }
  function budgetAdvice(run,unified) {
    const answer = DeviceReport.chooseSetting(current,$('ram').valueAsNumber,$('vram').valueAsNumber,unified);
    $('pick').hidden = !answer;
    if (!answer) return;
    const {best} = answer, {runs} = current;
    const flag = best && (isLayers() ? '-ncmoe ' + best.cpuExperts :
      best.expertMiB !== undefined ? '--moe-cache-mib ' + best.expertMiB : '-ngl ' + best.layers);
    const pick = isLayers() ? 'The lowest is ' : 'The largest request in budget is ';
    const text = answer.state==='invalid' ? 'Enter valid budgets in GiB.' :
      answer.state==='unknown' ? 'Check the buffer list. A device is missing or a buffer type is unknown.' :
      !best ? 'No tested setting fits. Try a shorter context or smaller weights.' :
      runs.length===1 ? 'The tested setting fits, including the rounding allowance.' :
      answer.fits + ' of ' + runs.length + ' tested settings fit. ' + pick + flag + '.';
    $('best').textContent = text;
    $('use-best').hidden = !best || best===run;
    $('use-best').onclick = () => { if (best) chooseIndex(runs.indexOf(best)); };
    if (best) $('use-best').textContent = 'Show ' + flag;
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
    expertAdvice(run,notes);
    budgetAdvice(run,unified);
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
    if (longSweep()) {
      const byCount = r => r.layers==='all' ? Infinity : Number(r.layers);
      current.runs.sort((a,b) => byCount(a) - byCount(b));
    }
    $('unified').checked = metal(current);
    const details = [];
    if (current.ctx) details.push(tokens(current.ctx) + ' tokens');
    if (current.kv) details.push(current.kv.toUpperCase() + ' cache');
    const isCache = current.runs[0].expertMiB !== undefined;
    if (current.cpuMoe) details.push('Experts in RAM');
    if (current.noRepack) details.push('Repacking off');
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
      $('heading').textContent = which === 'glimmer' ? 'Glimmer 1.5 30B · UD-IQ3_XXS' : which === 'inkling' ? 'Inkling 2 Mini · UD-IQ4_XS' : 'Qwen2.5 1.5B · Q4_K_M';
      details.push(which === 'release' ? 'Linux x86-64 CPU' : 'Software Vulkan, no physical GPU');
    }
    $('subtitle').textContent = details.join(' · ');
    selected = which === 'glimmer' ? 26 : which === 'software' ? 2 : which === 'inkling' ? 4 : which === 'metal' ? 14 : 0;
    $('run-label').textContent = isCache ? 'Expert cache request (MiB)' : 'GPU layers (-ngl)';
    $('steps').setAttribute('aria-label', $('run-label').textContent);
    $('run').hidden = isLayers() || longSweep() || current.runs.length === 1;
    const steps = isLayers() || longSweep() ? [] : current.runs;
    $('steps').replaceChildren(...steps.map((r,i) => {
      const btn = el('button', isCache ? String(r.expertMiB) : r.layers);
      btn.addEventListener('click',() => { selected=i;draw(); });
      return btn;
    }));
    draw();
    if ($('sweep').value === 'pick') build();
    else splitLink();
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
      $('nocache').checked || $('unified').checked || $('kv').value.includes('/') || $('kv').value==='q5_1';
    if (!$('split-option').hidden) {
      const params = new URLSearchParams({repo,quant,ctx,kv:$('kv').value,vram,ram});
      if (requested !== null) params.set('cache',requested);
      $('split-link').href = splitRoot + '#' + params;
    }
  }
  for (const id of ['ram','vram','unified']) $(id).oninput = () => {
    draw();
    if ($('sweep').value === 'pick') build();
    else splitLink();
  };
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
  function glimmerPlan() {
    requested = null;
    $('repo').value = 'unsloth/Muse-Glimmer-1.5-30B-GGUF';
    $('kv').value = 'q8_0/q4_0';
    $('sweep').value = 'pick';
    $('pick-budget').value = 'manual';
    $('ram').value = '12';
    $('vram').value = '6';
    $('moe').checked = $('nocache').checked = false;
    show('glimmer');
    weights('UD-IQ3_XXS',32768);
    tab(true);
  }
  $('try-pick').onclick = $('glimmer-plan').onclick = () => {
    glimmerPlan();
    $('results').scrollIntoView({block:'start'});
    $('results').focus();
  };
  $('edit-limits').onclick = () => {
    $('ram').scrollIntoView({block:'center'});
    $('ram').focus();
  };
  const wheel = 'https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which_gguf-1.11.0-py3-none-any.whl';
  const models = DeviceData.models;
  const windows = [2048,4096,8192,16384,32768,65536,131072,262144];
  function menu(id, items, wanted, label=String) {
    const input = $(id);
    input.replaceChildren(...items.map(v => new Option(label(v),v)));
    if (items.map(String).includes(String(wanted))) input.value = wanted;
  }
  const cacheOptions = [0,1024,2048,3072,4096,5120,6144,8192,12288,16384,24576];
  let requested = null;
  function choiceFlags(args) {
    const manual = $('pick-budget').value === 'manual';
    const note = $('pick-note');
    $('edit-limits').hidden = !manual;
    note.classList.remove('invalid');
    if (!manual) {
      args.push('--pick');
      note.textContent = 'The command checks available memory locally. It sets aside at least 1 GiB or 10%, whichever is larger. It assumes shared memory when it finds a GPU.';
      if ($('pyz').checked) note.textContent += ' Outside Linux, install psutil or enter budgets.';
      return true;
    }
    const ram=$('ram').value, vram=$('vram').value;
    const gpu=current && hasDevice();
    const shared=gpu && $('unified').checked;
    const amounts=gpu && !shared ? [ram,vram] : [ram];
    if (!amounts.every(v=>/^[0-9]{1,4}(?:\.[0-9]{1,6})?$/.test(v) && v>=1/1024 && v<=4096)) {
      note.classList.add('invalid');
      note.textContent='Enter each usable budget in GiB, from 0.001 to 4096 with up to six decimal places.';
      return false;
    }
    if (shared) args.push('--unified',ram);
    else if (gpu) args.push('--ram',ram,'--vram',vram);
    else args.push('--device','none','--ram',ram);
    const description=shared ? ram+' GiB shared' : gpu ? ram+' GiB RAM and '+vram+' GiB VRAM' : ram+' GiB RAM, CPU only';
    note.textContent='Use '+description+'. Set aside space for the OS and runtime first.';
    return true;
  }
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
    $('moe').disabled = $('moe').parentElement.hidden = !expert || split || sweep === 'expert';
    const pick=sweep === 'pick';
    $('pick-mode').hidden=!pick;
    $('next-step').textContent=pick ? ($('save-pick').checked ?
      'The command saves fit.json and prints a suggestion if a setting fits. Open the file under' :
      'The command prints a suggestion if a setting fits. To open a saved file, choose') :
      'Paste the resulting JSON into';
    const end = Math.min(128,layers+1);
    $('sweep-note').hidden = sweep !== 'range';
    $('sweep-note').textContent = 'Check every request from 0 to ' + end + ' on your device. Each count runs one plan. ' +
      'Some models repeat blocks or reserve a layer for output. Change the range in the command if needed.';
    const counts = sweep === 'range' ? '0..' + end :
      sweep === 'sample' ? [0,Math.floor(layers/4),Math.floor(layers/2),'all'].join(',') :
      (sweep==='all' || sweep==='expert' || split ? 'all' : '0');
    const prefix = $('pyz').checked ? 'python3 -I which-gguf-device.pyz' :
      'uvx ' + (pick && $('pick-budget').value==='auto' ? '--with "psutil>=5.9,<8" ' : '') +
      '--from ' + wheel + ' which-gguf-device';
    const args = [prefix, repo,'--quant',quant,'--context',tokens(Number($('ctx').value)).toLowerCase(),
      '--kv',$('kv').value];
    if (!pick) args.push('--gpu-layers',counts);
    const valid=!pick || choiceFlags(args);
    if (sweep==='none') args.push('--device','none');
    if (sweep==='expert') {
      const choices = cacheOptions.slice(0,7);
      if (requested !== null && !choices.includes(requested)) choices.push(requested);
      args.push('--moe-cache-mib',choices.join(','));
      $('expert-setting').textContent = 'Keep expert weights in system RAM. Compare GPU cache requests from 0 to ' +
        choices.at(-1)/1024 + ' GiB with repacking off. Paste the result to see which settings fit.';
    }
    else if (split) {
      args.push('--n-cpu-moe','0..' + expert);
      $('layer-setting').textContent = 'Compare 0 to ' + expert + ' CPU expert layers. This tests ' +
        (expert+1) + ' settings with repacking off. Paste the JSON to find the lowest count that fits.' +
        (expert < layers ? ' The last routed expert block is ' + (expert-1) + ' (counting from zero).' : '');
    }
    else if (expert && $('moe').checked) args.push('--cpu-moe');
    if ($('nocache').checked) args.push('--no-kv-offload');
    if ($('pyz').checked) args.push('--offline');
    if (!pick) args.push('--json');
    else if ($('save-pick').checked) args.push('--save','fit.json');
    $('copy').disabled=!valid;
    $('command').value=valid ? args.join(' ') : '';
    splitLink();
    if (!$('plan').hidden) fitCommand();
    $('copy').textContent='Copy command';
    if ($('pyz').checked) {
      const link=el('a','Download the Python bundle');
      link.href='https://github.com/paul-cch/which-gguf/releases/download/v1.11.0/which-gguf-device.pyz';
      $('requirements').replaceChildren(link,' and run it with Python 3.10+ in the same folder.');
    } else {
      const link=el('a','uv');
      link.href='https://docs.astral.sh/uv/getting-started/installation/';
      link.target='_blank';
      link.rel='noopener';
      const note = ' to run the Python tool. The first run downloads the tool and sizing templates. No model weights.';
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
    if (location.hash === '#pick') {
      menu('repo',Object.keys(models),'unsloth/Muse-Glimmer-1.5-30B-GGUF');
      glimmerPlan();
      return;
    }
    const p = new URLSearchParams(location.hash.slice(1));
    const preset=location.hash === '#inkling';
    const repo=preset ? inkling : p.get('repo');
    const selectedRepo = Object.hasOwn(models,repo) ? repo : 'unsloth/Qwen3.5-9B-GGUF';
    menu('repo',Object.keys(models),selectedRepo);
    $('kv').value=[...$('kv').options].some(o=>o.value===p.get('kv')) ? p.get('kv') : 'f16';
    const ctx = windows.includes(Number(p.get('ctx'))) ? p.get('ctx') : 32768;
    const layers = !preset && p.get('ncmoe') === '1' && Object.hasOwn(models,repo);
    $('sweep').value = layers ? 'layers' : preset || p.get('moe') === '1' ? 'expert' :
      p.get('pick') === '1' && Object.hasOwn(models,repo) ? 'pick' : 'sample';
    $('pick-budget').value = 'auto';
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
  for (const id of ['kv','sweep','moe','nocache','pyz','save-pick','pick-budget']) $(id).onchange = build;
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
