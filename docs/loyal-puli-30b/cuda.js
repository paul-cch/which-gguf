(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const fields = ['prompt', 'cap', 'free'].map(byId);
  const base = 131072, bytes = 13 * 2 * 2 * 128 * 2, files = 6969237368;
  const gib = 2 ** 30, mib = 2 ** 20;
  const probe = byId('probe').textContent.split(' --prompt-tokens')[0];
  const chat = byId('chat').textContent.split(' --max-tokens')[0];
  const readable = (number, precision = 2) => number.toLocaleString('en-US', {
    minimumFractionDigits:precision, maximumFractionDigits:precision
  });
  const put = (id, value) => { byId(id).textContent = value; };
  const presets = document.querySelectorAll('[data-limit]');
  const responses = new Map();
  function update() {
    const [prompt, limit, free] = fields.map(field => field.valueAsNumber);
    const valid = fields.every(field => field.validity.valid);
    for (const field of fields) field.setAttribute('aria-invalid', String(!field.validity.valid));
    for (const button of presets) button.setAttribute('aria-pressed', String(limit === Number(button.dataset.limit)));
    byId('error').hidden = valid;
    byId('cache-result').hidden = !valid;
    for (const id of ['probe', 'chat']) {
      const section = byId(id).closest('.snippet');
      section.querySelector('button').disabled = !valid;
      if (!valid) put(id, 'Check the values in the calculator first.');
    }
    if (!valid) {
      put('error', 'Use whole numbers from 1 to 131,071 for the prompt and 1 to 131,072 for the reply. Free VRAM can be blank or 0 to 2,048 GiB.');
      return;
    }
    const total = Math.min(prompt + limit, base);
    const used = total * bytes, saved = (base - total) * bytes;
    put('use', readable(used / mib) + ' MiB');
    put('limit-label', 'With a ' + readable(limit, 0) + '-token limit');
    byId('bar').style.width = (total / base * 100) + '%';
    put('saving', saved >= gib ? readable(saved / gib) + ' GiB' : readable(saved / mib) + ' MiB');
    byId('balance').hidden = !Number.isFinite(free);
    if (Number.isFinite(free)) {
      const left = free - (files + used) / gib;
      const desc = left > 0 ? ' GiB left for everything else' : ' GiB short';
      const status = left === 0 ? 'No space left' : readable(Math.abs(left)) + desc;
      byId('balance').classList.toggle('warn', left <= 0);
      put('balance', status + ' after counting the packed file sizes (' + readable(files / gib) + ' GiB) and global cache. This is a rough comparison. Peak VRAM can be higher.');
    }
    byId('clipped').hidden = prompt + limit <= base;
    put('clipped', 'The context limit leaves ' + readable(base - prompt, 0) + (base - prompt === 1 ? ' token' : ' tokens') + ' for the reply.');
    put('probe', probe + ' --prompt-tokens ' + prompt + ' --max-tokens ' + limit);
    const folder = byId('source').value === 'repaired' ? 'Puli-checked' : 'Puli';
    put('chat', chat.replace('Puli/chat.py',folder+'/chat.py') + ' --max-tokens ' + limit);
    for (const [button, initial] of responses) button.textContent = initial;
  }
  byId('source').addEventListener('change', update);
  for (const field of fields) field.addEventListener('input', update);
  for (const button of presets) button.addEventListener('click', () => {
    byId('cap').value = button.dataset.limit;
    update();
  });
  byId('reset').addEventListener('click', () => {
    for (const field of fields) field.value = field.defaultValue;
    update();
  });
  for (const button of document.querySelectorAll('[data-copy]')) {
    responses.set(button, button.textContent);
    button.addEventListener('click', async () => {
      const block = byId(button.dataset.copy);
      const content = block.textContent;
      try {
        await navigator.clipboard.writeText(content);
        if (block.textContent === content) button.textContent = 'Copied';
      } catch {
        block.focus();
        const range = document.createRange();
        range.selectNodeContents(block);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = 'Selected for manual copy';
      }
    });
  }
  update();
})();
