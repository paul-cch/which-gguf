(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const F = PuliPlan;
  const url = 'https://paul-cch.github.io/which-gguf/loyal-puli-1-5/';
  const model = 'https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF';
  const original = 'https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B';
  const presses = [...document.querySelectorAll('[data-layout]')];
  const fields = ['ram','reserve','ctx','kv','run','files'];
  const labels = {addition:'Addition',capital:'Capital city',spanish:'Spanish',quantity:'Counting',field:'JSON field',color:'Color',sort:'Sorting',copy:'Copy code'};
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
    if (mode === 'gguf' && $('files').value === 'cache') $('files').value = 'folder';
    for (const button of presses) button.setAttribute('aria-pressed',String(button.dataset.layout === mode));
    $('cache').hidden = $('cache').disabled = mode === 'gguf';
    $('files-link').href = mode === 'gguf' ? model : original;
    const link = document.createElement('a');
    link.href = 'https://loyal.ai';
    link.textContent = 'Loyal';
    const credit = mode === 'gguf' ? ['Based on Loyal Puli 1.5 by ','. Which GGUF? restored the projections and quantized them to mixed Q4_K_M.'] :
      ['Powered by Loyal Puli 1.5 by ','. The CPU runner reads the packed weights in place and quantizes activations.'];
    $('credit').replaceChildren(credit[0], link, credit[1]);
  }
  function render(updateURL = true) {
    const s = state(), isGguf = s.layout === 'gguf';
    const api = s.run === 'api', fixed = isGguf && api;
    $('ctx').disabled = $('kv').disabled = fixed;
    $('ctx-label').hidden = $('kv-label').hidden = !isGguf || fixed;
    $('budget').classList.toggle('four',isGguf && !fixed);
    $('notebook').hidden = isGguf || api;
    const valid = F.validate(s);
    $('client').hidden = $('security').hidden = !api || !valid;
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
      if (s.ctx > 2048 || s.kv !== 'f16') tip += ' This setting has an allocation plan only. The generation check used 2K with F16.';
    } else {
      const goal = (api ? '10 GiB for the API' : '8 GiB for short prompts');
      tip = b.margin < 0 ? 'Below the suggested ' + goal + '. Rereading weights from disk can take minutes.' :
        'This budget meets the suggested ' + goal + '. Allow extra RAM for long prompts. The limit is 8,192 tokens including the reply.';
    }
    $('advice').textContent = tip;
    let req;
    if (isGguf) {
      req = (s.files === 'download' ? 'Install the Hugging Face CLI and allow 20 GiB of free disk. ' :
        'Run from the parent of Puli-GGUF. Use the original GGUF filename shown below. ');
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
    $('command').textContent = F.command(s,data);
    if (updateURL) {
      try { history.replaceState(null,'','#'+new URLSearchParams(s)); } catch (_) { /* Static iframes can restrict history. */ }
    }
  }
  function restore(event) {
    const jumping = location.hash === '#cuda';
    if (jumping && event) return;
    const {state:s,invalid} = F.parse(location.hash);
    for (const k of fields) $(k).value = String(s[k]);
    choose(s.layout);
    render(!jumping);
    if (invalid.length) $('feedback').textContent = 'Unsupported settings were reset. Review the command before running it.';
  }
  function setupCuda() {
    const prompt = $('cuda-prompt'), cap = $('cuda-cap'), off = $('cuda-unlimited');
    const count = n => n.toLocaleString('en-US');
    const size = n => {
      const [div,unit] = n >= F.unit ? [F.unit,'GiB'] : n >= 2**20 ? [2**20,'MiB'] : [1024,'KiB'];
      return (n/div).toLocaleString('en-US',{maximumFractionDigits:unit==='GiB'?3:2})+' '+unit;
    };
    function update() {
      $('cuda-feedback').textContent = $('cuda-command').textContent = '';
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
      if (b.above) return;
      $('cuda-example').hidden = false;
      $('cuda-run').textContent = (n === 157 ? 'The example question took 157 tokens with Loyal’s template.' :
        'Save your question in prompt.txt. Include the template when estimating prompt length.') +
        ' Use the full Puli1.5 folder from Loyal and run from its parent directory.';
      $('cuda-command').textContent = F.cudaCommand(n,limit);
    }
    for (const field of [prompt,cap]) field.addEventListener('input',update);
    $('cuda-reset').onclick = () => {
      cap.disabled = false;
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
    const request = what === 'request', status = $(request ? 'client-status' : 'feedback');
    const text = request ? $('request').textContent : what === 'share' ? url+'#'+new URLSearchParams(s) : F.command(s,data);
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = request ? 'Request copied.' : what === 'share' ? 'Settings link copied. Only the options above are included.' : 'Command copied.';
    } catch (_) {
      if (what === 'share') {
        $('feedback').textContent = text;
      } else {
        const range = document.createRange();
        const area = $(request ? 'request' : 'command');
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
    $('older').hidden = $('select').hidden = true;
    matched = null;
    try {
      const result = await F.identify(file,data,window.crypto);
      if (token !== serial) return;
      if (!result) {
        $('match').textContent = 'No match for the two pinned Puli releases. Check the original file or its checksum list. Your settings are unchanged.';
        return;
      }
      matched = result;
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
    if (Object.keys(data.checks).length !== 8 || data.signatures.length !== 12 ||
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
    for (const id of fields) $(id).addEventListener('input',render);
    for (const button of presses) button.onclick=()=>{ choose(button.dataset.layout); render(); };
    $('switch').onclick=()=>{ choose('packed'); render(); presses[0].focus(); };
    $('copy').onclick=()=>copy('copy');
    $('share').onclick=()=>copy('share');
    $('copy-request').onclick=()=>copy('request');
    $('open').onclick=()=>$('local').click();
    $('local').onchange=()=>{
      const file=$('local').files[0];
      $('local').value='';
      identify(file);
    };
    $('select').onclick=()=>{
      if (!matched || matched.release!=='1.5') return;
      choose(matched.layout);
      $('files').value='folder';
      $('run').value='check';
      render();
      if ($('command').hidden) $('ram').focus();
      else $('command').focus();
    };
    window.addEventListener('hashchange',restore);
    restore();
    $('loading').hidden = true;
    $('interactive').hidden = false;
    if (location.hash === '#cuda') {
      // WebKit can restore an old scroll position while the fonts finish loading.
      // Let the calculator take up its final space before following the fragment.
      await document.fonts.ready;
      requestAnimationFrame(() => {
        if (location.hash === '#cuda') $('cuda').scrollIntoView();
      });
    }
  }
  setupCuda();
  init().catch(()=>{
    $('loading').textContent='The calculator could not load. Use the CPU instructions and GGUF card linked below.';
  });
})();
