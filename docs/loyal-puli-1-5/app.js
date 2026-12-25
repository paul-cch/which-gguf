(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const F = PuliPlan;
  const url = 'https://paul-cch.github.io/which-gguf/loyal-puli-1-5/';
  const model = 'https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF';
  const original = 'https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B';
  const official = original+'-GGUF';
  const presses = [...document.querySelectorAll('[data-layout]')];
  const fields = ['ram','reserve','ctx','kv','run','files'];
  const labels = {addition:'Addition',capital:'Capital city',spanish:'Spanish',quantity:'Counting',field:'JSON field',color:'Color',sort:'Sorting',copy:'Copy code'};
  const packedBook = $('notebook').href;
  const cpuBook = $('open-tq').href;
  const clientDefault = $('request').textContent;
  let layout = 'packed', data, serial = 0, matched = null;
  const gib = bytes => (bytes/F.unit).toFixed(2) + ' GiB';
  const mib = bytes => (bytes/2**20).toFixed(1) + ' MiB';
  function state() {
    const fixed = layout === 'gguf' && $('run').value === 'api';
    return {layout,ram:$('ram').valueAsNumber,reserve:$('reserve').valueAsNumber,
      ctx:fixed ? 2048 : Number($('ctx').value),kv:fixed ? 'f16' : $('kv').value,files:$('files').value,run:$('run').value};
  }
  function choose(mode) {
    layout = mode;
    const isGguf = mode !== 'packed', loyal = F.official.includes(mode);
    if (isGguf && $('files').value === 'cache') $('files').value = 'folder';
    const ternary = mode === 'TQ1_G';
    $('pairs').hidden = $('pairs').disabled = !ternary;
    if (!ternary && F.mixed.includes($('kv').value)) $('kv').value = 'f16';
    $('only-plan').hidden = $('only-plan').disabled = !ternary;
    if (!ternary && $('run').value === 'plan') $('run').value = 'check';
    $('file-guide').hidden = ternary;
    $('ternary-note').hidden = $('try-guide').hidden = !ternary;
    $('serve').disabled = loyal;
    if (loyal && $('run').value === 'api') $('run').value = 'check';
    if (isGguf) $('variant').value = mode;
    const selected = $('variant').value, own = selected === 'gguf';
    const size = own ? 19246222336 : data.official[selected].bytes;
    $('gguf-name').textContent = (own ? 'Q4_K_M' : selected)+' GGUF';
    $('gguf-size').textContent = (size/1e9).toFixed(2)+' GB';
    presses[0].querySelector('i').style.setProperty('--width',100*6984185783/size+'%');
    for (const button of presses) button.setAttribute('aria-pressed',String(button.dataset.layout === (isGguf ? 'gguf' : 'packed')));
    $('cache').hidden = $('cache').disabled = isGguf;
    $('pick-gguf').hidden = $('compare').hidden = !isGguf;
    $('official-note').hidden = !loyal;
    $('files-link').href = loyal || ternary ? official : isGguf ? model : original;
    const link = document.createElement('a');
    link.href = 'https://loyal.ai';
    link.textContent = 'Loyal';
    const credit = loyal || ternary ? ['Powered by Loyal Puli 1.5 by ','. This is Loyal’s '+mode+' file.'] :
      mode === 'gguf' ? ['Based on Loyal Puli 1.5 by ','. Which GGUF? restored the projections and quantized them to mixed Q4_K_M.'] :
      ['Powered by Loyal Puli 1.5 by ','. The CPU runner reads the packed weights in place and quantizes activations.'];
    $('credit').replaceChildren(credit[0], link, credit[1]);
  }
  function render(updateURL = true) {
    const s = state(), isGguf = s.layout !== 'packed', loyal = F.official.includes(s.layout);
    const ternary = s.layout === 'TQ1_G', split = F.mixed.includes(s.kv);
    const api = s.run === 'api', fixed = s.layout === 'gguf' && api;
    $('compare').hidden = !isGguf || split;
    $('ctx').disabled = $('kv').disabled = fixed;
    $('ctx-label').hidden = $('kv-label').hidden = !isGguf || fixed;
    $('budget').classList.toggle('four',isGguf && !fixed);
    $('notebook').hidden = (isGguf && !ternary) || api;
    $('notebook').href = ternary ? cpuBook : packedBook;
    const valid = F.validate(s);
    const planOnly = ternary && s.run === 'plan';
    $('files').disabled = planOnly;
    $('reuse-kit').hidden = !valid || !ternary || !(s.run === 'chat' || api);
    $('reuse-status').textContent = $('rerun').textContent = '';
    $('client').hidden = !api || !valid;
    $('security').hidden = !api || !valid || ternary;
    $('server-help').hidden = $('api-client-link').hidden = ternary;
    $('ternary-help').hidden = !ternary;
    $('request').textContent = ternary ? clientDefault
      .replace('"model":"loyal-puli-1.5-30b",','')
      .replace('"max_tokens":16','"max_tokens":256,"chat_template_kwargs":{"reasoning_effort":"low"},"cache_prompt":false,"stream_options":{"include_usage":true}') : clientDefault;
    $('client-status').textContent = '';
    $('feedback').textContent = '';
    $('copy').disabled = $('share').disabled = !valid;
    $('issue').hidden = valid;
    $('calculation').hidden = $('command').hidden = $('requirements').hidden = !valid;
    if (!valid) {
      $('issue').textContent = 'Enter 1 to 4,096 GiB of RAM and a nonnegative reserve below that amount.';
      $('command').textContent = '';
      return;
    }
    const b = F.budget(s,data);
    $('metric').textContent = isGguf ? 'Planned buffers' : 'Suggested free RAM';
    $('available').textContent = gib(b.available);
    $('target').textContent = gib(b.target);
    $('margin-label').textContent = b.margin < 0 ? 'Short by' : 'Remaining';
    $('margin').textContent = Math.abs(b.margin) < F.unit/200 && b.margin ? '<0.01 GiB' : gib(Math.abs(b.margin));
    $('calculation').classList.toggle('warn',b.margin < 0);
    $('breakdown').hidden = !isGguf;
    if (isGguf) {
      const table = $('other-plans');
      table.replaceChildren();
      for (const option of split ? [] : $('variant').options) {
        const name = option.value;
        const row = document.createElement('tr');
        const tally = F.budget({...s,layout:name,run:'check'},data);
        const delta = Math.abs(tally.margin);
        const gap = delta && delta < F.unit/200 ? '<0.01 GiB' : gib(delta);
        const title = document.createElement('th');
        title.scope = 'row';
        title.textContent = name === 'gguf' ? 'Our Q4_K_M' : 'Loyal '+name;
        row.appendChild(title);
        if (name === s.layout) row.classList.add('current');
        for (const value of [gib(tally.plan),gap+(tally.margin < 0 ? ' short' : ' left')]) {
          const cell = document.createElement('td');
          cell.textContent = value;
          row.appendChild(cell);
        }
        table.appendChild(row);
      }
      const blocks = [b.weights,b.kv,b.compute];
      for (let i=0;i<blocks.length;i++) {
        $('meter').children[i].style.width = (100*blocks[i]/b.plan) + '%';
        $('key').children[i].textContent = ['Weights '+gib(b.weights),'KV '+mib(b.kv),'Compute '+mib(b.compute)][i];
      }
    }
    $('switch').hidden = !(isGguf && b.margin < 0 && b.available >= (api ? 10 : 8)*F.unit);
    let tip;
    if (isGguf) {
      tip = b.margin < 0 ? 'The planned buffers exceed your budget. A shorter context or smaller cache reduces them.' :
        b.margin < F.unit ? 'Less than 1 GiB remains for other runtime allocations. Leave more headroom if you can.' :
        'The buffers fit this budget. Actual process memory also includes the tokenizer and other allocations.';
      if (b.available < b.weights) tip = 'The weights alone exceed your budget. Reducing the context won’t close that gap.';
      if (fixed) tip += ' The API uses a fixed 2K F16 context. Allow extra RAM for the server.';
      if (ternary) {
        tip += ' The estimates use the patched CPU build. Longer contexts can change the answer and take much longer to process.';
        if (split) tip += ' Choose matching keys and values to compare all six files.';
      }
      if (!loyal && !ternary && (s.ctx > 2048 || s.kv !== 'f16')) tip += ' This setting has an allocation plan only. The generation check used 2K with F16.';
    } else {
      const goal = (api ? '10 GiB for the API' : '8 GiB for short prompts');
      tip = b.margin < 0 ? 'Below the suggested ' + goal + '. Rereading weights from disk can take minutes.' :
        'This budget meets the suggested ' + goal + '. Allow extra RAM for long prompts. The limit is 8,192 tokens including the reply.';
    }
    $('advice').textContent = tip;
    let req;
    if (ternary) {
      req = 'Use x86-64 Linux with AVX2, FMA, F16C, SSE4.2, glibc 2.34+, GNU OpenMP, libstdc++ with GLIBCXX_3.4.30, curl and Python 3.10+. Start in a private folder. ';
      if (planOnly) {
        req += 'This checks your CPU and prints the memory plan. Only the installer and the 9.8 MB runtime download. You can try it without the 7.60 GB model.';
      } else {
        req += s.files === 'download' ? 'Allow 10 GB of free disk. The installer reuses a verified file in Puli. ' :
          'Keep your GGUF in Loyal-GGUF. The installer reads it in place. ';
        req += 'The 9.8 MB CPU kit goes in Puli. ' + (s.run === 'check' ? 'The check stops before inference.' :
          api ? 'Use it only on a trusted machine. The API has no password.' : 'Type /exit to end chat.');
      }
    } else if (isGguf) {
      const folder = loyal ? 'Loyal-GGUF' : 'Puli-GGUF';
      const scratch = loyal ? Math.ceil(data.official[s.layout].bytes/F.unit)+2 : 20;
      req = s.files === 'download' ? 'Install the Hugging Face CLI and allow '+scratch+' GiB of free disk. ' :
        'Run from the parent of '+folder+'. Use the original GGUF filename shown below. ';
      req += api ? 'Use Python 3.11+ with llama-server b13638 on your path. The server verifies the entire GGUF.' :
        s.run === 'check' ? 'Checks the entire file against the release hash. No inference runs.' :
        'Put llama-cli b13638 on your path. The command checks the full file before opening chat.';
    } else {
      req = 'Use uv on x86-64 Linux with AVX2, FMA, glibc 2.34+ and GNU OpenMP. ';
      req += {download:'Allow '+(api ? 11 : 9)+' GiB of free disk. For later runs choose the runner’s cache.',folder:'Run from the parent of Puli1.5 or edit the folder name.',cache:'Uses the 1.5 checkpoint already in your default cache.'}[s.files];
      if (!api) req += s.run === 'check' ? ' The runner verifies the pinned files without generating text.' :
        ' Each line starts fresh. Type /quit to exit.';
    }
    if (api) req += ' Use curl in a trusted directory. Keep port 8123 on this computer.';
    $('requirements').textContent = req;
    const cmd = F.command(s,data);
    $('command').textContent = cmd;
    if (!$('reuse-kit').hidden) $('rerun').textContent = cmd.split('\n').pop();
    if (updateURL) {
      try { history.replaceState(null,'','#'+new URLSearchParams(s)); } catch (_) { /* Static iframes can restrict history. */ }
    }
  }
  function restore(event) {
    const jumping = ['#cuda','#long','#retrieval','#tested-tq'].includes(location.hash);
    if (jumping && event) return;
    const {state:s,invalid} = F.parse(location.hash);
    for (const k of fields) $(k).value = String(s[k]);
    choose(s.layout);
    render(!jumping);
    if (invalid.length) $('feedback').textContent = 'Unsupported settings were reset. Review the command before running it.';
  }
  function setupCuda() {
    const prompt = $('cuda-prompt'), cap = $('cuda-cap'), off = $('cuda-unlimited');
    const chunk = $('cuda-chunk');
    let exampleLength = null;
    const count = n => n.toLocaleString('en-US');
    const size = n => {
      const [div,unit] = n >= F.unit ? [F.unit,'GiB'] : n >= 2**20 ? [2**20,'MiB'] : [1024,'KiB'];
      return (n/div).toLocaleString('en-US',{maximumFractionDigits:unit==='GiB'?3:2})+' '+unit;
    };
    function update() {
      $('cuda-feedback').textContent = $('cuda-command').textContent = $('cuda-replay').textContent = '';
      off.setAttribute('aria-pressed',String(cap.disabled));
      off.textContent = cap.disabled ? 'Set a cap' : 'Omit the cap';
      $('cuda-fill').disabled = !prompt.validity.valid || prompt.valueAsNumber >= 131072;
      const valid = prompt.validity.valid && (cap.disabled || cap.validity.valid);
      $('cuda-error').hidden = valid;
      $('cuda-values').hidden = !valid;
      $('cuda-example').hidden = true;
      if (!valid) {
        $('cuda-error').textContent = 'Use 1 to 1,048,575 whole prompt tokens and a reply cap of 1 to 1,048,576.';
        return;
      }
      const n = prompt.valueAsNumber, limit = cap.disabled ? null : cap.valueAsNumber;
      const b = F.cuda(n,limit);
      $('cuda-positions').textContent = count(b.positions);
      $('cuda-bytes').textContent = size(b.bytes);
      $('cuda-saved').textContent = b.saved ? size(b.saved) : '0 MiB';
      $('cuda-values').classList.toggle('warn',b.above);
      const note = b.above ? 'This exceeds Loyal’s advertised 131,072 tokens. Reduce the prompt or set a smaller cap to get a command.' :
        'Each position costs 13,312 bytes. The runner reserves the whole budget before it knows how long the reply will be.';
      $('cuda-note').textContent = (b.clipped ? 'The configured limit leaves room for '+count(b.reply)+' reply '+(b.reply===1?'token':'tokens')+'. ' : '') + note;
      const step = Number(chunk.value);
      const positions = F.prefill(n,step), repeated = positions-n;
      if (repeated) {
        $('cuda-replay').textContent = 'Prefill processes '+count(positions)+' positions, including '+count(repeated)+' repeats. If you have enough memory, select 2,048 to avoid the repeats.';
      } else if (n>1024 || step!==1024) {
        $('cuda-replay').textContent = 'Prefill processes '+count(n)+' positions with no repeats. The cache estimate excludes temporary buffers, which can grow with the step size.';
      }
      if (b.above) return;
      $('cuda-example').hidden = false;
      const useSample = n===exampleLength;
      $('cuda-run').textContent = (useSample ? 'Use the puli-'+n+'.txt file you saved with the test kit.' :
        n === 157 ? 'The example question took 157 tokens with Loyal’s template.' :
        'Save your question in prompt.txt. Include the template when estimating prompt length.') +
        ' Use the full Puli1.5 folder from Loyal and run from its parent directory.';
      $('cuda-command').textContent = F.cudaCommand(n,limit,step,useSample);
    }
    prompt.addEventListener('input',()=>{ exampleLength=null; update(); });
    cap.addEventListener('input',update);
    chunk.addEventListener('change',update);
    function setExample(n, saved=false) {
      exampleLength = saved ? n : null;
      prompt.value = String(n);
      cap.disabled = false;
      cap.value = '512';
      update();
    }
    for (const button of document.querySelectorAll('[data-prompt]')) {
      button.onclick = () => setExample(Number(button.dataset.prompt));
    }
    const sample = $('sample'), area = $('sample-command');
    function promptCommand() {
      const n = Number(sample.value);
      $('sample-status').textContent = '';
      area.textContent = [512,2048,130560,500000,1000000,1048064].includes(n) ?
        'python3 -I puli-context.pyz '+n+' --save puli-'+n+'.txt' : '';
    }
    sample.addEventListener('change',promptCommand);
    $('sample-plan').onclick = () => setExample(Number(sample.value),true);
    $('sample-copy').onclick = async () => {
      const cmd = area.textContent;
      if (!cmd) return;
      try {
        await navigator.clipboard.writeText(cmd);
        if (cmd === area.textContent) $('sample-status').textContent = 'Prompt command copied.';
      } catch (_) {
        if (cmd !== area.textContent) return;
        area.focus();
        const range = document.createRange();
        range.selectNodeContents(area);
        window.getSelection().removeAllRanges();
        window.getSelection().addRange(range);
        $('sample-status').textContent = 'Command selected. Use your device’s Copy action.';
      }
    };
    promptCommand();
    $('sample-tools').hidden = false;
    $('cuda-reset').onclick = () => {
      cap.disabled = false;
      chunk.value = '1024';
      exampleLength = null;
      for (const field of [prompt,cap]) field.value = field.defaultValue;
      update();
    };
    $('cuda-fill').onclick = () => {
      cap.disabled = false;
      cap.value = 131072 - prompt.valueAsNumber;
      update();
    };
    off.onclick = () => {
      cap.disabled = !cap.disabled;
      update();
      if (!cap.disabled) cap.focus();
    };
    $('cuda-copy').onclick = async () => {
      const block = $('cuda-command'), content = block.textContent;
      if (!content) return;
      try {
        await navigator.clipboard.writeText(content);
        if (block.textContent===content) $('cuda-feedback').textContent = 'CUDA command copied.';
      } catch (_) {
        if (block.textContent!==content) return;
        block.focus();
        const range = document.createRange();
        range.selectNodeContents(block);
        window.getSelection().removeAllRanges();
        window.getSelection().addRange(range);
        $('cuda-feedback').textContent = 'Command selected. Use your device’s Copy action.';
      }
    };
    update();
    $('cuda-tools').hidden = false;
  }
  async function copy(what) {
    const s = state();
    if (!F.validate(s)) return;
    const request = what === 'request', rerun = what === 'rerun';
    const status = $(request ? 'client-status' : rerun ? 'reuse-status' : 'feedback');
    const area = $(request ? 'request' : rerun ? 'rerun' : 'command');
    const text = what === 'share' ? url+'#'+new URLSearchParams(s) : area.textContent;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = request ? 'Request copied.' : what === 'share' ? 'Settings link copied. Only the options above are included.' : 'Command copied.';
    } catch (_) {
      if (what === 'share') {
        $('feedback').textContent = text;
      } else {
        const range = document.createRange();
        area.focus();
        range.selectNodeContents(area);
        window.getSelection().removeAllRanges();
        window.getSelection().addRange(range);
        status.textContent = 'Selected. Use your device’s Copy action.';
      }
    }
  }
  async function identify(file) {
    if (!file) return;
    const token = ++serial;
    $('identified').hidden = false;
    $('match').textContent = 'Checking the file locally…';
    $('loyal-files').hidden = $('older').hidden = $('select').hidden = true;
    matched = null;
    try {
      const result = await F.identify(file,data,window.crypto);
      if (token !== serial) return;
      if (!result) {
        $('match').textContent = 'No match for the two pinned Puli releases. Check the original file or its checksum list. Your settings are unchanged.';
        return;
      }
      matched = result;
      if (result.layout === 'loyal') {
        const stock = F.official.includes(result.kind);
        $('match').textContent = 'Loyal Puli 1.5 · '+result.kind+' GGUF. The size and first 64 KiB match. '+
          (stock ? 'Verify the full file before use.' : 'Use the patched CPU kit below to verify the whole file.');
        $('loyal-files').hidden = false;
        if (stock || result.kind === 'TQ1_G') {
          $('select').textContent = 'Verify Loyal’s '+result.kind;
          $('select').hidden = false;
        }
        return;
      }
      const title = result.layout === 'gguf' ? 'Q4_K_M GGUF' : 'original packed files';
      const detail = result.prefixOnly ? 'The size and first 64 KiB match. Check the full digest before use.' :
        'The '+(result.kind === 'gguf-SHA256SUMS' ? 'GGUF checksum list' : result.kind)+' matches. The weights still need verification.';
      $('match').textContent = 'Puli '+result.release+' · '+title+'. '+detail;
      if (result.release === '1.0') {
        $('older').href = '../loyal-puli-30b/#layout='+(result.layout === 'gguf' ? 'gguf' : 'original')+'&files=folder';
        $('older').hidden = false;
      } else {
        $('select').textContent = 'Set up '+(result.layout === 'gguf' ? 'GGUF' : 'packed')+' verification';
        $('select').hidden = false;
      }
    } catch (_) {
      if (token === serial) $('match').textContent = 'Could not check the file. Try a secure browser tab with access to the local file.';
    }
  }
  async function init() {
    const res = await fetch('results.json');
    if (!res.ok) throw Error();
    data = await res.json();
    if (Object.keys(data.checks).length !== 8 || data.signatures.length !== 18 ||
      [...F.official,'TQ1_G'].some(name=>!data.official[name]?.plans) ||
      F.caches.some(k=>F.contexts.some(n=>data.plans[k][n].length!==3))) throw Error();
    for (const [key,label] of Object.entries(labels)) {
      const li=document.createElement('li');
      const ok=data.checks[key];
      li.className=ok?'right':'miss';
      li.textContent=(ok?'✓ ':'× ')+label;
      li.setAttribute('aria-label',label+(ok?' matched':' missed'));
      $('checks').appendChild(li);
    }
    $('checks').hidden = false;
    for (const pair of F.mixed) {
      const [k,v] = pair.toUpperCase().split(':');
      $('pairs').appendChild(new Option(k+' K / '+v+' V',pair));
    }
    for (const id of fields) $(id).addEventListener('input',render);
    for (const button of presses) button.onclick=()=>{ choose(button.dataset.layout === 'gguf' ? $('variant').value : 'packed'); render(); };
    $('variant').onchange=()=>{ choose($('variant').value); render(); };
    $('switch').onclick=()=>{ choose('packed'); render(); presses[0].focus(); };
    $('copy').onclick=()=>copy('copy');
    $('share').onclick=()=>copy('share');
    $('copy-request').onclick=()=>copy('request');
    $('copy-rerun').onclick=()=>copy('rerun');
    $('open').onclick=()=>$('local').click();
    $('local').onchange=()=>{
      const file=$('local').files[0];
      $('local').value='';
      identify(file);
    };
    $('select').onclick=()=>{
      if (!matched || matched.release!=='1.5') return;
      const chosen = matched.layout === 'loyal' ? matched.kind : matched.layout;
      if (!['gguf','packed','TQ1_G',...F.official].includes(chosen)) return;
      choose(chosen);
      $('files').value='folder';
      $('run').value='check';
      render();
      if ($('command').hidden) $('ram').focus();
      else $('command').focus();
    };
    $('try-tq').onclick = event => {
      event.preventDefault();
      choose('TQ1_G');
      $('ctx').value='4096';
      render();
      $('variant').focus({preventScroll:true});
      $('choose').scrollIntoView();
    };
    window.addEventListener('hashchange',restore);
    restore();
    $('loading').hidden = true;
    $('interactive').hidden = false;
    if (['#cuda','#long','#retrieval','#tested-tq'].includes(location.hash)) {
      // WebKit can restore an old scroll position while the fonts finish loading.
      // Let the calculator take up its final space before following the fragment.
      await document.fonts.ready;
      requestAnimationFrame(() => {
        if (['#cuda','#long','#retrieval','#tested-tq'].includes(location.hash)) $(location.hash.slice(1)).scrollIntoView();
      });
    }
  }
  setupCuda();
  init().catch(()=>{
    $('loading').textContent='The calculator could not load. Use the CPU instructions and GGUF card linked below.';
  });
})();
