(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const url = 'https://paul-cch.github.io/which-gguf/loyal-puli-30b/';
  const wheel = 'https://github.com/paul-cch/which-gguf/releases/download/puli-cpu-v0.1.0/which_gguf_puli_cpu-0.1.0-cp312-cp312-linux_x86_64.whl';
  const repo = {
    original:'LoyalAI/Loyal-Puli-30B',
    mapped:'paulccg/Loyal-Puli-30B-AVX2',
    gguf:'paulccg/Loyal-Puli-30B-GGUF'
  };
  const labels = {original:'Original',mapped:'Mapped',gguf:'GGUF'};
  const names = {addition:'Addition',copy:'Copy code',capital:'Capital',spanish:'Spanish',quantity:'Quantity',field:'JSON field',color:'Color',sort:'Sort list'};
  const credit = {
    original:'Powered by Loyal Puli 30B by <a href="https://loyal.ai">Loyal</a>. Original packed files.',
    mapped:'Based on Loyal Puli 30B by <a href="https://loyal.ai">Loyal</a>. Which GGUF? repacked the ternary weights for AVX2 and uses quantized activations.',
    gguf:'Based on Loyal Puli 30B by <a href="https://loyal.ai">Loyal</a>. Which GGUF? restored the projections and converted them to mixed Q4_K_M.'
  };
  const intro = {
    original:'The smallest download. The CPU runner unpacks the weights each time it starts. If you have the original files, replace <code>--download</code> with <code>--model-dir ./Puli</code>.',
    mapped:'The same AVX2 calculation, with the weights already in the right order. The runner checks the files and maps them directly. Keep <code>--mapped</code> on later runs.',
    gguf:'One file for an unmodified llama.cpp build. The example uses the CPU and keeps weight repacking off. Adjust the window to see how much memory the cache needs.'
  };
  const cpu = 'Use <a href="https://docs.astral.sh/uv/">uv</a> on x86-64 Linux with AVX2, FMA, glibc 2.34 or later and GNU OpenMP. Leave at least 11 GiB of free disk space. Ask one question per line and type <code>/quit</code> to stop.';
  const gguf = 'Use the <a href="https://huggingface.co/docs/huggingface_hub/guides/cli">Hugging Face CLI</a> and <a href="https://github.com/ggml-org/llama.cpp/releases/tag/b13638">llama.cpp b13638</a> on Linux. Start in an empty directory with at least 20 GiB of free disk. The command downloads and checks one GGUF.';
  const allowed = {context:[2048,4096,8192,16384,32768,65536,131072],kv:['f16','q8_0','q4_0']};
  const valid = (n,low,high) => Number.isFinite(n) && Number.isInteger(n * 4) && n >= low && n <= high;
  const gib = n => n.toFixed(2) + ' GiB';
  let data, mode = 'mapped', link;
  function command(ctx,kv) {
    if (mode !== 'gguf') return 'wheel=' + wheel + '\nuvx --python 3.12 --from "$wheel" puli-cpu ' +
        (mode === 'mapped' ? '--mapped ' : '') + '--download -i';
    if (!allowed.context.includes(ctx) || !allowed.kv.includes(kv)) throw Error('Unsupported settings');
    return [
      'hf download ' + repo.gguf + ' Loyal-Puli-30B-Q4_K_M.gguf SHA256SUMS --revision v1.0 --local-dir ./Puli-GGUF',
      'cd ./Puli-GGUF',
      'sha256sum -c SHA256SUMS',
      "echo 'Based on Loyal Puli 30B by Loyal (https://loyal.ai). Converted to mixed Q4_K_M GGUF by Which GGUF?' >&2",
      'llama-cli -m Loyal-Puli-30B-Q4_K_M.gguf --offline --no-repack --fit off -ngl 0 -c ' + ctx +
      ' -fa on -t 4 -tb 4 -b 512 -ub 128 -ctk ' + kv + ' -ctv ' + kv +
      ' --temp 0 --seed 44 --chat-template-kwargs \'{"reasoning_strength":"low"}\''
    ].join(' &&\n');
  }
  function parameters() {
    const p = new URLSearchParams(location.hash.slice(1));
    mode = Object.hasOwn(repo,p.get('layout')) ? p.get('layout') : 'mapped';
    const ram = Number(p.get('ram'));
    $('ram').value = valid(ram,1,2048) ? ram : 16;
    const reserve = Number(p.get('reserve'));
    $('reserve').value = p.get('reserve')?.trim() && valid(reserve,0,+$('ram').value-.25) ?
      reserve : Math.min(3,Math.floor(+$('ram').value*2)/4);
    const ctx = Number(p.get('ctx'));
    $('context').value = allowed.context.includes(ctx) ? String(ctx) : '2048';
    $('kv').value = allowed.kv.includes(p.get('kv')) ? p.get('kv') : 'f16';
    render();
  }
  function render() {
    const isGguf = mode === 'gguf';
    const ctx = Number($('context').value), kv = $('kv').value;
    const ram = $('ram').valueAsNumber, reserve = $('reserve').valueAsNumber;
    const ready = valid(ram,1,2048) && valid(reserve,0,ram-.25);
    $('reserve').max = (valid(ram,1,2048) ? ram : 2048) - .25;
    for (const button of document.querySelectorAll('[data-layout]')) button.setAttribute('aria-pressed',mode===button.dataset.layout);
    $('window').hidden = $('cache').hidden = !isGguf;
    $('credit').innerHTML = credit[mode];
    $('explain').innerHTML = intro[mode];
    $('get-model').href = $('weights').href = 'https://huggingface.co/' + repo[mode];
    $('requirements').innerHTML = isGguf ? gguf : cpu;
    $('feedback').textContent = '';
    const used = isGguf ? data.plans[kv][ctx]/2**30 : data.peak_rss_kib[mode]/2**20;
    $('metric').textContent = isGguf ? 'Planned buffers' : 'Measured short-run peak';
    $('used').textContent = gib(used);
    const space = ram-reserve, delta = space-used;
    const caution = !ready || (isGguf ? delta < .5 : space < 10);
    $('usable').textContent = ready ? gib(space) : '—';
    $('margin-label').textContent = ready && delta < 0 ? 'Shortfall' : 'Difference';
    $('margin').textContent = ready ? gib(Math.abs(delta)) : '—';
    document.querySelector('.result').classList.toggle('warn',caution);
    $('command').hidden = $('copy').hidden = !ready || delta < 0;
    $('command-title').textContent = $('command').hidden ? 'Linux requirements' : 'Run on Linux';
    $('share').disabled = !ready;
    $('command').textContent = $('command').hidden ? '' : command(ctx,kv);
    if (!ready) {
      $('advice').textContent = 'Enter 1 to 2,048 GiB of RAM in quarter-GiB steps. Keep less than the total free.';
      return;
    }
    const p = new URLSearchParams({layout:mode,ram,reserve});
    if (isGguf) { p.set('ctx',ctx); p.set('kv',kv); }
    link = url + '#' + p;
    try { history.replaceState(null,'','#'+p); } catch { /* Restricted frame */ }
    if (delta < 0) {
      $('advice').textContent = isGguf ? 'The planned buffers exceed this budget. Try the original or mapped weights on a compatible Linux CPU.' :
        'This budget is below the measured peak. Use a larger machine for this run.';
    } else if (isGguf) {
      $('advice').textContent = (caution ? 'Very little room remains. ' : '') +
        'The buffer plan excludes runtime overhead. The short answer check used 2K with F16. Longer windows and compressed caches can affect quality.';
    } else {
      $('advice').textContent = (caution ? 'This is close to the observed peak. ' : '') +
        'Leave at least 10 GiB available for a first run. The peak covers eight short questions. Long prompts and other programs can use more.';
    }
  }
  function checks() {
    const panel = $('checks');
    function row(name,items,header) {
      const div = document.createElement('div');
      div.className = 'outcome' + (header ? ' names' : '');
      const title = document.createElement('b');
      title.textContent = name;
      div.append(title);
      for (const value of items) {
        const field = document.createElement(header ? 'b' : 'span');
        field.textContent = header ? value : value ? 'Match' : 'Miss';
        if (!header && !value) field.classList.add('miss');
        div.append(field);
      }
      panel.append(div);
    }
    row('Prompt',Object.values(labels),true);
    for (const [id,label] of Object.entries(names)) row(label,Object.keys(labels).map(k => data.matches[k][id]),false);
    panel.hidden = false;
    const hits = Object.values(data.matches.gguf).filter(Boolean).length;
    $('gguf-note').textContent = 'The GGUF matched ' + hits + ' of eight targets in llama-completion. Peak process memory was ' +
      gib(data.peak_rss_kib.gguf/2**20) + ' for the largest child process.';
  }
  async function copy(share) {
    const text = share ? link : $('command').textContent;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      $('feedback').textContent = share ? 'Setup link copied' : 'Command copied';
    } catch {
      if (share) return window.prompt('Copy this link',text);
      const selection = window.getSelection();
      selection.selectAllChildren($('command'));
      $('feedback').textContent = 'Selected. Use your browser’s copy action.';
    }
  }
  fetch('results.json').then(r => {
    if (!r.ok) throw Error('Missing measurements');
    return r.json();
  }).then(input => {
    data = input;
    for (const cache of allowed.kv) for (const ctx of allowed.context) {
      if (!Number.isSafeInteger(data.plans[cache][ctx]) || data.plans[cache][ctx] <= 0) throw Error('Invalid memory plan');
    }
    for (const k of Object.keys(labels)) {
      if (!Number.isSafeInteger(data.peak_rss_kib[k]) || Object.keys(names).some(q => typeof data.matches[k][q] !== 'boolean')) throw Error('Invalid results');
    }
    parameters(); checks();
    $('planner').hidden = false;
    $('message').hidden = true;
    for (const button of document.querySelectorAll('[data-layout]')) button.addEventListener('click',() => {
      mode = button.dataset.layout;render();
    });
    for (const key of ['ram','reserve','context','kv']) $(key).addEventListener('input',render);
    window.addEventListener('hashchange',parameters);
    $('copy').onclick = () => copy(false);
    $('share').onclick = () => copy(true);
  }).catch(() => { $('message').textContent = 'The measurements did not load. Use the linked CPU instructions below.'; });
})();
