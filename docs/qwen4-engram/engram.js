'use strict';

const $ = id => document.getElementById(id);
const formats = ['IQ4_NL', 'Q2_0', 'PTQ1_0'];
const upstream = 'unsloth/Qwen4-35B-A3B-GGUF';
const project = 'paulccg/Qwen4-35B-A3B-Engram-GGUF';
const release = 'v1.1';
const source = '3260a77d6f04ad2a5b227b1915b6a1d148140fad';
const first = { iq2: 'UD-IQ2_XXS', q3: 'UD-Q3_K_XL' };
const results = {};
const available = id => id === 'iq2' ? ['IQ4_NL', 'PTQ1_0'] : formats;
const selected = () => $('first').value;
const table = 'engram/Qwen4-35B-A3B-Engram-PTQ1_0.gguf_file';
const number = n => n.toLocaleString('en-US');
const gib = n => (n / 2 ** 30).toFixed(2) + ' GiB';
const choose = (value, list, fallback) => list.includes(value) ? value : fallback;
const options = el => Array.from(el.options, o => o.value);
let data;
const standalone = kind => selected() === 'q3' && kind === 'PTQ1_0';

function launch(kind, ctx, kv, reuse) {
  const id = selected();
  // Never interpolate free text from the URL into a command.
  if (!Object.hasOwn(first, id) || !available(id).includes(kind) ||
      !options($('ctx')).includes(ctx) || !options($('kv')).includes(kv)) {
    throw Error('Unsupported settings');
  }
  const ref = kind === 'IQ4_NL';
  const original = first[id] + '/Qwen4-35B-A3B-' + first[id] + '-00001-of-00002.gguf';
  const base = ref ? original : original.replace('-UD-', '-Engram-UD-');
  const second = standalone(kind) ? table : base.replace('00001-of', '00002-of');
  const repo = ref ? upstream : project;
  const files = reuse ? [second] : [base, second];
  const lines = [
    '(',
    'set -eu',
    reuse ? 'base=./' + original.split('/')[1] : 'base=./' + base,
    'table=./' + second,
    'hf download ' + repo + ' --revision ' + (ref ? source : release) + ' --local-dir . ' + files.join(' '),
    'printf \'%s  %s\\n\' ' + data.text_sha256 + ' "$base" ' + data.tables[kind].sha256 + ' "$table" | sha256sum -c -',
    'llama-cli -m "$base"' + (standalone(kind) || reuse ? ' --ple "$table"' : '') +
      ' --offline --lazy-mode auto --no-repack --fit off -ngl 0 -fa on -t 4 -tb 4 -b 512 -ub 128 -c ' +
      ctx + ' -ctk ' + kv + ' -ctv ' + kv,
    ')'
  ];
  return lines.join('\n');
}

function plot(kind, r, base) {
  const block = document.querySelector('.windows');
  block.hidden = kind === 'IQ4_NL';
  if (block.hidden) return;
  $('arm').textContent = kind + ' vs IQ4_NL';
  const mount = $('plot');
  mount.replaceChildren();
  const changes = r.window_nll_nats.map((loss, i) => loss - base.window_nll_nats[i]);
  changes.forEach((value, i) => {
    const button = document.createElement('button');
    const bar = document.createElement('i');
    button.type = 'button';
    bar.style.setProperty('--height', Math.abs(value) * 500 + '%');
    if (value < 0) button.classList.add('lower');
    const label = 'Passage ' + (i + 1) + ' · ' + (value > 0 ? '+' : '') + value.toFixed(4) + ' nats per token';
    button.setAttribute('aria-label', label);
    button.title = label;
    button.append(bar);
    button.onclick = () => {
      for (const b of mount.children) b.setAttribute('aria-pressed', String(b === button));
      $('detail').textContent = label + ' · ' + (value > 0 ? 'higher loss' : 'lower loss');
    };
    mount.append(button);
  });
  const absolute = changes.map(Math.abs);
  mount.children[absolute.indexOf(Math.max(...absolute))].click();
}

function selectFirst(id, kind, reuse) {
  $('first').value = id;
  const choices = available(id);
  $('table').replaceChildren(...choices.map(k => new Option(k, k)));
  $('table').value = choose(kind, choices, id === 'iq2' ? 'PTQ1_0' : 'Q2_0');
  $('reuse').checked = reuse && $('table').value !== 'IQ4_NL';
  data = results[id];
  const total = data.tables.IQ4_NL.total_bytes;
  document.querySelector('.choices').style.setProperty('--first', (100 * data.text_bytes / total) + '%');
  for (const b of document.querySelectorAll('[data-first]')) {
    b.setAttribute('aria-pressed', String(b.dataset.first === id));
  }
  for (const b of document.querySelectorAll('[data-kind]')) {
    const row = data.tables[b.dataset.kind];
    b.hidden = !row;
    if (!row) continue;
    b.querySelector('i').style.setProperty('--table', (100 * row.bytes / total) + '%');
    b.querySelector('strong').textContent = (row.total_bytes / 2 ** 30).toFixed(2);
  }
  $('existing').textContent = 'I already have Unsloth’s ' + first[id] + ' first file';
  draw();
}

function draw() {
  const kind = $('table').value;
  const reference = kind === 'IQ4_NL';
  const base = data.tables.IQ4_NL, r = data.tables[kind];
  const ctx = reference ? '2048' : $('ctx').value;
  const kv = reference ? 'f16' : $('kv').value;
  const reuse = !reference && $('reuse').checked;
  const extra = standalone(kind) || reuse;
  for (const b of document.querySelectorAll('[data-kind]')) b.setAttribute('aria-pressed', String(b.dataset.kind === kind));
  $('saved').textContent = gib(base.bytes - r.bytes);
  $('ppl').textContent = r.perplexity.toFixed(3);
  $('changed').textContent = number(r.top1_changes);
  $('correct').textContent = number(r.top1_correct);
  $('interpret').textContent = reference ? 'The original is our reference. Every version saw the same 4,096 prediction positions.' :
    kind + ' changed the top choice on ' + (100 * r.top1_changes / r.predictions).toFixed(1) +
    '% of the predictions. Perplexity rose ' + ((r.perplexity / base.perplexity - 1) * 100).toFixed(2) + '% relative to the original.';
  const model = selected() === 'iq2' ? 'IQ2' : 'Q3';
  const diff = r.top1_correct - base.top1_correct;
  const higher = r.window_nll_nats.filter((n, i) => n > base.window_nll_nats[i]).length;
  $('conclusion').textContent = 'On ' + model + ', the original got ' + number(base.top1_correct) +
    ' first choices right out of 4,096. ' + (reference ?
      'Select a smaller table to compare its choices and prediction loss with this baseline.' :
      kind + ' got ' + Math.abs(diff) + (diff < 0 ? ' fewer' : ' more') +
      ' right. Prediction loss rose on ' + higher + ' of the 16 passages.');
  plot(kind, r, base);
  for (const key of ['ctx-label', 'kv-label', 'reuse-label']) $(key).hidden = reference;
  $('estimate').textContent = 'Download ' + gib(reuse ? r.bytes : r.total_bytes) +
    (reference ? ' · Original from Unsloth · 2K context, F16 cache' :
      ' · CPU allocation estimate ' + gib(data.plan_mib[kind][kv][ctx] * 2 ** 20) +
      ' · Peak in the short 2K chat test ' + gib(data.peak_rss_kib[kind] * 1024));
  $('how').textContent = (reuse ?
    'Run this in the folder containing the original first file, with its original filename. It checks the SHA-256 of both files. ' : '') +
    (extra ? 'The --ple option loads the selected table directly. You can skip the original second file.' :
     'Keep the two numbered files together. Open the first in llama.cpp and the second loads automatically.');
  $('files').href = 'https://huggingface.co/' + (reference ? upstream : project) + '/tree/' + (reference ? source : release);
  $('command').textContent = launch(kind, ctx, kv, reuse);
  $('feedback').textContent = '';
}

function restore() {
  const params = new URLSearchParams(location.hash.slice(1));
  // Links from v1.0 only named a table and always used the Q3 first file.
  const legacy = params.has('table') && !params.has('first');
  const id = choose(params.get('first'), Object.keys(first), legacy ? 'q3' : 'iq2');
  $('ctx').value = choose(params.get('ctx'), options($('ctx')), '2048');
  $('kv').value = choose(params.get('kv'), options($('kv')), 'f16');
  selectFirst(id, params.get('table'), params.get('reuse') === '1');
}

async function copy(text, label) {
  try {
    await navigator.clipboard.writeText(text);
    $('feedback').textContent = label + ' copied.';
  } catch {
    const selection = getSelection();
    const range = document.createRange();
    const command = label === 'Command';
    const target = command ? $('command') : $('feedback');
    $('feedback').textContent = command ? 'Command selected. Use your device’s copy action.' : text;
    range.selectNodeContents(target);
    selection.removeAllRanges();
    selection.addRange(range);
  }
}

async function init() {
  await Promise.all(Object.keys(first).map(async id => {
    const response = await fetch(id === 'iq2' ? 'iq2.json' : 'results.json');
    if (!response.ok) throw Error('Unavailable');
    const info = await response.json();
    if (info.text_quant !== first[id] ||
        ![info.text_sha256, ...available(id).map(k => info.tables[k].sha256)].every(s => /^[a-f0-9]{64}$/.test(s))) {
      throw Error('Invalid measurement file');
    }
    results[id] = info;
  }));
  restore();
  for (const b of document.querySelectorAll('[data-first]')) b.onclick = () => {
    if (b.dataset.first !== selected()) selectFirst(b.dataset.first);
  };
  $('first').onchange = () => selectFirst(selected());
  for (const b of document.querySelectorAll('[data-kind]')) b.onclick = () => {
    $('table').value = b.dataset.kind;
    draw();
  };
  for (const id of ['table', 'ctx', 'kv', 'reuse']) $(id).onchange = draw;
  $('copy').onclick = () => copy($('command').textContent, 'Command');
  $('share').onclick = () => {
    const ref = $('table').value === 'IQ4_NL';
    const params = new URLSearchParams({
      first: selected(), table: $('table').value, ctx: ref ? '2048' : $('ctx').value, kv: ref ? 'f16' : $('kv').value,
      reuse: !ref && $('reuse').checked ? '1' : '0'
    });
    copy('https://paul-cch.github.io/which-gguf/qwen4-engram/#' + params, 'Link');
  };
  addEventListener('hashchange', () => { if (location.hash !== '#run') restore(); });
  $('controls').hidden = false;
  $('fallback').hidden = true;
}

init().catch(() => {
  $('fallback').prepend('The calculator could not load its measurements. ');
  for (const b of document.querySelectorAll('[data-first],[data-kind]')) b.disabled = true;
});
