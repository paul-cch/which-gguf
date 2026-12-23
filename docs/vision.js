(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = value => String(value).replace(/[&<>"']/g, c =>
    ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'})[c]);
  const home = 'https://paulccg-which-gguf.static.hf.space/';
  const hub = 'https://huggingface.co/';
  const dataset = hub + 'datasets/paulccg/which-gguf';
  const format = n => n.toLocaleString('en-US');
  const mib = n => (n / 2**20).toFixed(1) + ' MiB';
  const gib = n => (n / Fit.GiB).toFixed(2) + ' GiB';
  const unit = n => n >= Fit.GiB ? gib(n) : mib(n);
  const options = (pairs, selected) => pairs.map(([key,label]) =>
    '<option value="' + esc(key) + '"' + (key === selected ? ' selected' : '') + '>' + esc(label) + '</option>').join('');
  const link = (entry, path, text) => '<a target="_blank" rel="noopener" href="' +
    esc(hub + entry.repo + '/blob/' + entry.revision + '/' + path) + '">' + esc(text) + '</a>';
  const labels = {fits:'Fits', tight:'Tight fit', over:'Over budget'};
  const dir = window.OFFLINE_INDEX ? 'which-gguf.html' : './';
  let index, vision, state, timer;

  function message(text) {
    $('toast').textContent = text;
    $('toast').hidden = false;
    clearTimeout(timer);
    timer = setTimeout(() => { $('toast').hidden = true; }, 3300);
  }
  async function copy(text, success, command = false) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const field = document.createElement('textarea');
      field.style.cssText = 'position:fixed;inset:0 auto auto 0;opacity:0';
      field.readOnly = true;
      field.value = text;
      const previous = document.activeElement;
      document.body.append(field);
      field.select();
      let done = false;
      try { done = document.execCommand('copy'); } catch { /* Leave a selectable fallback. */ }
      field.remove();
      previous?.focus();
      if (!done) {
        if (command) {
          $('details').open = true;
          window.getSelection().selectAllChildren($('command'));
          message('Command selected. Use your browser’s copy action.');
        } else window.prompt('Copy this link',text);
        return;
      }
    }
    message(success);
  }
  function drawFiles() {
    const {file,files,build} = vision.selection(state);
    $('files-count').textContent = files.length === 1 ? 'One option' : files.length + ' options';
    $('files').innerHTML = files.map(f => {
      const id = f.sha256;
      const label = Vision.label(f) + (f.repo.startsWith('paulccg/') ? ' · padded' : '');
      const pick = f.choices[state.cap] || f.choices[0];
      const publisher = f.repo.startsWith('paulccg/') ? 'Which GGUF?' : f.repo.split('/')[0];
      return '<button class="v-file" aria-pressed="' + (file === f) + '" data-file="' + id + '" title="' + esc(f.path) + '">' +
        '<i class="v-dot" aria-hidden="true"></i><span><strong>' + esc(label) + '</strong><small>' + esc(publisher) +
        ' · ' + unit(f.bytes) + ' download</small></span><span><strong>' + unit(pick[1]) +
        '</strong><small>' + (f.choices[state.cap] ? 'encoder RAM' : 'at default') + '</small></span></button>';
    }).join('');
    const caps = Object.keys(file.choices).map(Number);
    const current = file.choices[state.cap];
    $('token-caption').textContent = current[0] > 0 ? 'Up to ' + format(current[0]) : 'Fixed by model';
    $('caps').innerHTML = caps.map(key => {
      const [limit, total] = file.choices[key];
      const label = key ? format(key) : 'Default' + (limit > 0 ? ' · ' + format(limit) : '');
      return '<button class="v-cap" data-cap="' + key + '" aria-pressed="' + (state.cap === key) + '">' + label +
        '<small>' + unit(total) + '</small></button>';
    }).join('');
    const note = caps.length === 1 ?
      'Only the default setting was available for this file.' :
      'Each option shows the encoder’s planned RAM. A lower cap can reduce detail.';
    const extra = file.non_causal ? ' The image must fit in one microbatch. The command uses ' +
      format(current[2]) + ' tokens per microbatch.' : '';
    $('caps-explain').textContent = note + extra;
    $('selected-file').innerHTML = '<p>' + link(file,file.path,file.path) + '</p><p>' + format(file.tensors) +
      ' tensors · ' + format(file.width) + ' values per image token' + (file.audio_in ? ' · includes audio input' : '') +
      '</p>' + (file.repo.startsWith('paulccg/') ?
        '<p><a href="' + hub + esc(file.repo) + '" target="_blank" rel="noopener">How this Q8 file saves 116.65 MiB ↗</a></p>' : '') +
      (Fit.bitDepth(build.quant) < 4 ? '<p>Text weights below four bits can reduce quality.</p>' : '');
  }

  function showPlan() {
    const {source, build, file} = vision.selection(state);
    const plan = vision.plan(state);
    $('commands').hidden = !plan;
    $('copy').disabled = !plan;
    const desc = source.name + ' · ' + build.quant + ' · ' + Vision.label(file);
    if (!plan) {
      $('budget').innerHTML = '<div class="card v-notes"><h2>No plan at this setting</h2>' +
        '<p class="warning">Try a shorter context or a different cache. No estimate is available for this combination.</p></div>';
      $('compact').textContent = 'No plan available at this setting';
      $('command').textContent = '';
      $('hashes').replaceChildren();
      $('announce').textContent = desc + ' · No plan available.';
      return;
    }
    const parts = [
      ['Text weights', build.model_bytes, '#88c9bb'],
      ['Context', plan.state, '#49afa0'],
      ['Text compute', plan.work, '#80b8eb'],
      ['Vision', plan.vision, '#d0f675'],
      ['Keep free', Math.round(state.reserve * Fit.GiB), '#9caca8'],
      ['Spare', Math.max(0,plan.spare), '#537971']
    ].filter(([,n]) => n > 0);
    const scale = parts.reduce((sum,[,n]) => sum + n,0);
    const marker = plan.spare >= 0 ? '' : '<i class="threshold" style="left:' + (100*state.memory*Fit.GiB/scale) + '%"></i>';
    const bar = '<div class="bar" aria-hidden="true">' + parts.map(([,bytes,c]) =>
      '<i style="width:' + (100*bytes/scale) + '%;background:' + c + '"></i>').join('') + marker + '</div>';
    const key = '<dl class="v-key">' + parts.map(([label,bytes,c]) => '<div><dt><i style="background:' + c +
      '"></i>' + label + '</dt><dd>' + unit(bytes) + '</dd></div>').join('') + '</dl>';
    const budget = state.memory - state.reserve;
    const detail = unit(file.weight_bytes) + ' weights + ' + unit(plan.visionWork) + ' work and output' +
      (plan.delta ? ' + ' + unit(plan.delta) + ' extra text buffers' : '');
    const amount = Math.abs(plan.spare);
    const gap = (amount && amount < 2**20/10 ? 'Under 0.1 MiB' : unit(amount)) + (plan.spare < 0 ? ' over' : ' spare');
    const warnings = [];
    if (plan.nearLimit) warnings.push('A large image can fill this context. Try a lower image cap or a longer context to leave room for the reply.');
    if (build.lazy_bytes) warnings.push('Includes ' + unit(build.lazy_bytes) + ' of weights llama.cpp can read on demand. Some of these pages may stay off RAM.');
    if (state.kv !== 'f16') warnings.push('Quantized KV caches can affect quality and require backend support.');
    const total = (plan.total / Fit.GiB).toFixed(2);
    $('compact').className = 'v-compact ' + plan.status;
    $('compact').innerHTML = total + ' GiB <span>' + gap + '</span>';
    $('budget').innerHTML = '<div class="v-plan"><div class="row"><h2>Text + vision on CPU</h2><span class="status ' +
      plan.status + '">' + labels[plan.status] + '</span></div><b class="v-total">' + total + ' <span>GiB</span></b>' +
      '<p class="v-spare"><b class="' + plan.status + '">' + gap + '</b> · ' + budget + ' GiB usable</p>' +
      bar + key + '<div class="v-extra"><div class="v-desc">Extra RAM for image input<small>' + detail +
      '</small></div><b>+' + unit(plan.extra) + '</b></div></div>' +
      (warnings.length ? '<p class="v-comment">' + warnings.join(' ') + '</p>' : '');
    $('announce').textContent = desc + ' · ' + total + ' GiB · ' + gap + '.';
    $('command').textContent = vision.command(state);
    $('hf-plan').textContent = Fit.hfCheck(state);
    $('copy-hf').onclick = () => copy(Fit.hfCheck(state), 'Check command copied');
    $('summary').textContent = 'View command and files · ' + unit(plan.disk) + ' on disk';
    $('hashes').innerHTML = build.files.map(f => link(source,f.path,f.path) + '<code>SHA-256 ' + f.sha256 + '</code>').join('') +
      link(file,file.path,file.path) + '<code>SHA-256 ' + file.sha256 + '</code>';
  }

  function update(focus) {
    const {source} = vision.selection(state);
    $('repo').value = state.repo;
    $('quant').innerHTML = options(source.variants.map(b => [b.quant, b.quant]),state.quant);
    $('reserve').max = state.memory - 0.25;
    for (const id of ['memory','reserve','ctx','kv']) $(id).value = state[id];
    drawFiles();
    showPlan();
    $('back').href = dir + '#' + Fit.encode(state);
    try { history.replaceState(null,'','#' + Vision.encode(state)); } catch { /* sandboxed offline files */ }
    if (focus) document.querySelector(focus)?.focus({preventScroll:true});
  }
  function load() {
    const hash = location.hash || location.search;
    const incoming = new URLSearchParams(hash.slice(1));
    state = vision.decode(hash);
    const repo = incoming.get('repo');
    let note = '';
    if (repo && !vision.byRepo.has(repo)) note = 'No vision file is indexed for the requested model. Showing the Qwen4 example.';
    else if (incoming.get('device') === 'gpu') note = 'This tool estimates system RAM. Enter your CPU memory budget below.';
    else if (incoming.get('vision') && incoming.get('vision') !== state.vision) note = 'The requested vision file is unavailable. Showing the smallest matching file.';
    else if (incoming.has('cap') && Number(incoming.get('cap')) !== state.cap) note = 'That image cap is unavailable. Showing the model default.';
    $('notice').textContent = note;
    $('notice').hidden = !note;
    update();
  }

  function bind() {
    const sources = [...vision.byRepo.keys()].map(id => index.repos.get(id));
    sources.sort((a,b) => a.name.localeCompare(b.name, 'en', {numeric:true}) || a.repo.localeCompare(b.repo));
    $('repo').innerHTML = options(sources.map(s => [s.repo, s.name + ' · ' + s.repo.split('/')[0]]));
    $('ctx').innerHTML = options(Fit.contexts.map(n => [n,n/1024 + 'K']));
    $('repo').addEventListener('change', () => {
      const next = index.repos.get($('repo').value);
      state.repo = next.repo;
      state.quant = index.choose(next,state).quant;
      state.vision = vision.byRepo.get(state.repo)[0].sha256;
      state.cap = 0;
      $('notice').hidden = true;
      update();
    });
    for (const id of ['quant','ctx','kv','memory','reserve']) {
      $(id).addEventListener('change', () => {
        const value = $(id).value;
        if (id === 'memory') {
          state.memory = Fit.parseNum(value,state.memory,1,2048);
          state.reserve = Math.min(state.reserve,state.memory - 0.25);
        } else if (id === 'reserve') state.reserve = Fit.parseNum(value,state.reserve,0,state.memory - 0.25);
        else state[id] = id === 'ctx' ? Number(value) : value;
        update();
      });
    }
    $('files').addEventListener('click', event => {
      const button = event.target.closest('button[data-file]');
      if (!button) return;
      state.vision = button.dataset.file;
      if (!vision.selection(state).file.choices[state.cap]) {
        state.cap = 0;
        message('Image tokens reset to the model default.');
      }
      update('[data-file="' + state.vision + '"]');
    });
    $('caps').addEventListener('click', event => {
      const button = event.target.closest('button[data-cap]');
      if (!button) return;
      state.cap = Number(button.dataset.cap);
      update('[data-cap="' + state.cap + '"]');
    });
    $('share').addEventListener('click', () => copy(home + 'vision.html#' + Vision.encode(state),'Link copied'));
    $('copy').addEventListener('click', () => copy(vision.command(state),'Command copied',true));
    window.addEventListener('hashchange',load);
  }

  async function read(name) {
    const remote = dataset + '/resolve/v1.4.0/' + name;
    for (const url of [remote, './' + name]) {
      const abort = new AbortController();
      const timer = setTimeout(() => abort.abort(),6500);
      try {
        const response = await fetch(url,{signal:abort.signal,credentials:'omit',cache:'force-cache'});
        if (response.ok) return await response.json();
      } catch { /* Fall back to the same snapshot shipped with the page. */ }
      finally { clearTimeout(timer); }
    }
    throw Error('Index not available');
  }
  async function start() {
    const [main,data] = await Promise.all([
      window.OFFLINE_INDEX || read('catalog.json'),
      window.OFFLINE_VISION || read('vision.json')
    ]);
    index = Fit.catalog(main);
    vision = Vision.catalog(index,data);
    bind();
    load();
    $('loading').hidden = true;
    $('share').disabled = false;
    $('tool').hidden = false;
    $('snapshot').textContent = format(data.counts.files) + ' vision files · ' + format(data.counts.builds) +
      ' text builds · ' + data.snapshot;
  }
  start().catch(() => {
    $('loading').hidden = false;
    $('loading').innerHTML = 'Could not load the plans. <a href="vision.html">Try again</a> or ' +
      '<a href="' + dataset + '/viewer/vision_plans/train" target="_blank" rel="noopener">browse the dataset</a>.';
  });
})();
