'use strict';

(() => {
  const get = id => document.getElementById('m-' + id);
  const fields = ['ctx', 'kv', 'limit'];
  const params = new URLSearchParams(location.search);
  const base = get('command').textContent;
  const message = get('feedback');
  let plans;

  const gib = bytes => (bytes / 2**30).toFixed(2) + ' GiB';

  function update() {
    const [ctx, kv, limit] = fields.map(key => get(key).value);
    get('command').textContent = base
      .replace('-c 2048', '-c ' + ctx)
      .replace('-ctk f16 -ctv f16', '-ctk ' + kv + ' -ctv ' + kv)
      .replace('--spec-draft-n-max 2', '--spec-draft-n-max ' + limit);
    message.textContent = '';
    if (!plans) return;
    const profile = plans[kv][ctx];
    const totals = [profile[0], ...profile[Number(limit)]];
    ['plain', 'fused', 'separate'].forEach((key, i) => {
      const meter = get('bar' + i);
      meter.max = Math.ceil(totals[2] / 2**30);
      meter.value = totals[i] / 2**30;
      get(key).textContent = gib(totals[i]);
    });
    get('delta').textContent = 'Combining the two adds ' + gib(totals[1] - totals[0]) +
      ' to plain Loyal and saves ' + gib(totals[2] - totals[1]) + ' against a separate draft.';
    get('chart').hidden = false;
  }

  async function share(text) {
    try {
      await navigator.clipboard.writeText(text);
      message.textContent = 'Copied.';
    } catch {
      message.textContent = text;
      const selection = getSelection();
      const range = document.createRange();
      range.selectNodeContents(message);
      selection.removeAllRanges();
      selection.addRange(range);
    }
  }

  for (const key of fields) {
    const select = get(key);
    const value = params.get('mtp_' + key);
    if (Array.from(select.options).some(option => option.value === value)) select.value = value;
    select.onchange = update;
  }
  get('copy').onclick = () => share(get('command').textContent);
  get('share').onclick = () => {
    const query = new URLSearchParams(fields.map(k => ['mtp_' + k, get(k).value]));
    share('https://paul-cch.github.io/which-gguf/loyal-6gb/?' + query + '#mtp');
  };

  update();
  fetch('mtp-memory.json').then(response => {
    if (!response.ok) throw Error();
    return response.json();
  }).then(data => {
    for (const kv of get('kv').options) for (const ctx of get('ctx').options) {
      const [plain, ...profiles] = data[kv.value][ctx.value];
      if (!Number.isSafeInteger(plain) || plain <= 0 || profiles.length !== 3 ||
          profiles.some(([a, b]) => !Number.isSafeInteger(a) || !Number.isSafeInteger(b) ||
            a <= plain || b <= a)) throw Error();
    }
    plans = data;
    update();
  }).catch(() => { message.textContent = 'Server plans are unavailable. See the table above.'; });
})();
