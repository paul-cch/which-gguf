'use strict';

const $ = id => document.getElementById(id);
const ORIGINAL = 6163839520;
const CONVERTED = 6163725152;
const DEST = 'Loyal-6GB-TQ1_0.gguf';
const COMBINED = 6402709280;
const MTP_DEST = 'Loyal-6GB-TQ1_0-MTP.gguf';
const embedded = self !== top;
const supported = Boolean(self.isSecureContext && self.crypto?.subtle && self.Worker);
const writable = supported && !embedded && typeof self.showDirectoryPicker === 'function';
let file;
let running = false;
let worker;
let selection = 0;
let memory;

function report(message, state = '') {
  $('status').textContent = message;
  $('status').className = state;
}

function controls() {
  $('choose').disabled = $('source').disabled = running || !supported;
  $('buttons').hidden = !file;
  $('cancel').hidden = !worker;
  $('verify').hidden = running;
  $('add-mtp').hidden = $('mtp-help').hidden = running || !file || !writable || file.size === COMBINED;
  $('save').hidden = running || !writable || file?.size !== ORIGINAL;
  $('verify').textContent = file?.size === ORIGINAL && writable ? 'Verify only' : 'Verify file';
  $('frame').hidden = !embedded;
}

function select(files) {
  if (running) return;
  selection++;
  file = undefined;
  $('chosen').textContent = 'or drop one file here';
  $('length').textContent = 'Original or converted · 6.16 GB';
  $('meter').hidden = true;
  if (!supported) {
    report('File checks require a modern browser over HTTPS. See the terminal option below.', 'error');
  } else if (files.length !== 1) {
    report('Choose one GGUF file at a time.', 'error');
  } else if (![ORIGINAL, CONVERTED, COMBINED].includes(files[0].size)) {
    report('This file has a different size. Choose the original Loyal 6GB GGUF, the TQ1_0 conversion or the combined MTP file.', 'error');
  } else {
    file = files[0];
    const input = file.size === ORIGINAL;
    $('chosen').textContent = file.name;
    $('length').textContent = file.size.toLocaleString('en-US') + ' bytes';
    if (file.size === COMBINED) {
      report('Size matches Loyal 6GB with MTP. Verify the 383 chunks to confirm.');
    } else if (input && writable) {
      report('Size matches the original. Each part is checked as it converts. Choose a folder with 7 GB free.');
    } else {
      report('Size matches the ' + (input ? 'original' : 'conversion') + '. Verify the contents to confirm.');
    }
  }
  controls();
}

async function newDestination(name) {
  // A save picker can clear an existing file before returning its handle.
  // Request one folder and look up only the exact, fixed output name.
  const folder = await window.showDirectoryPicker({ mode: 'readwrite', id: 'loyal-output' });
  try {
    await folder.getFileHandle(name);
    throw Error('This folder already contains ' + name + '. Choose another folder.');
  } catch (e) {
    if (e.name !== 'NotFoundError') throw e;
  }
  const handle = await folder.getFileHandle(name, { create: true });
  if ((await handle.getFile()).size !== 0) throw Error('Choose a different output folder.');
  return handle;
}

function finish(message, state) {
  worker?.terminate();
  worker = undefined;
  running = false;
  $('meter').hidden = true;
  report(message, state);
  controls();
}

async function start(job) {
  if (!file || running || !supported) return;
  const convert = job === 'convert' || job === 'mtp';
  const combined = job === 'mtp' || file.size === COMBINED;
  const name = combined ? MTP_DEST : DEST;
  const chunks = combined ? 383 : 368;
  if (convert && (!writable || file.size === COMBINED || (job === 'convert' && file.size !== ORIGINAL))) return;
  running = true;
  controls();
  const ticket = ++selection;
  let created = false;
  try {
    const destination = convert ? await newDestination(name) : undefined;
    created = Boolean(destination);
    worker = new Worker('worker.mjs', { type: 'module' });
    $('bar').value = 0;
    $('percent').textContent = '0%';
    $('meter').hidden = false;
    report(convert ? 'Checking both sides of each chunk and writing a new GGUF…' : 'Checking every chunk…');
    controls();
    worker.onmessage = ({ data }) => {
      if (ticket !== selection || !running) return;
      if (data.type === 'progress') {
        const pct = Math.floor(100 * data.done / data.total);
        $('bar').value = pct;
        $('percent').textContent = pct + '%';
        if (data.download) report('Downloading and checking the 239 MB prediction block…');
        if (pct === 100 && convert) report('Finishing the new file…');
      } else if (data.type === 'done' && data.chunks === chunks) {
        const label = combined ? 'the combined MTP file' : data.output ? 'the published conversion' : 'Loyal’s original';
        finish(data.converted ?
          'Saved ' + name + '. All ' + chunks + ' input and output chunks matched. Choose the saved file to verify it again.' :
          'Verified. All ' + chunks + ' chunks match ' + label + '.', 'success');
      } else {
        finish((data.message || 'The checks could not finish.') +
          (convert ? ' A new, empty file may remain in the output folder.' : ''), 'error');
      }
    };
    worker.onerror = () => {
      if (ticket === selection && running) finish('Could not start the file worker. Try the offline converter.', 'error');
    };
    worker.postMessage({ job, file, destination });
  } catch (error) {
    if (!created && error.name === 'AbortError') return finish('Folder selection cancelled.');
    const msg = {
      NotAllowedError: 'The browser denied write access. Choose a dedicated output folder.',
      SecurityError: 'Open this page in its own tab and choose the folder again.',
      TypeMismatchError: 'The output name is in use. Choose another folder.'
    }[error.name] ?? (error.name === 'Error' ? error.message : 'Could not open the folder. Try the offline converter.');
    finish(msg, 'error');
  }
}

$('choose').onclick = () => $('source').click();
$('source').onchange = e => {
  if (e.target.files.length) select(e.target.files);
  e.target.value = '';
};
$('save').onclick = () => start('convert');
$('add-mtp').onclick = () => start('mtp');
$('verify').onclick = () => start('verify');
$('cancel').onclick = () => {
  if (!worker) return;
  ++selection;
  const saving = $('status').textContent.startsWith('Finishing');
  finish(saving ? 'Stopped while closing the file. Verify the saved file before use.' :
    'Stopped. If you started a conversion, an empty file may remain in the output folder.');
};
for (const name of ['dragover', 'drop']) {
  window.addEventListener(name, e => {
    e.preventDefault();
    if (name === 'drop') {
      $('drop').classList.remove('dragging');
      if (e.dataTransfer) select(e.dataTransfer.files);
    }
  });
}
$('drop').ondragover = () => { if (!running) $('drop').classList.add('dragging'); };
$('drop').ondragleave = () => $('drop').classList.remove('dragging');
window.addEventListener('beforeunload', e => {
  if (running) { e.preventDefault(); e.returnValue = true; }
});
controls();
if (!supported) select([]);
if (!writable && !embedded) {
  $('help').textContent = 'This browser can’t save a converted file here. Use desktop Chrome or Edge, download the converted GGUF or run the offline tool below.';
}

function setting(id, value, fallback) {
  const values = Array.from($(id).options, o => o.value);
  $(id).value = values.includes(value) ? value : fallback;
}

function restore() {
  const query = new URLSearchParams(location.search);
  setting('context', query.get('ctx'), '2048');
  setting('cache', query.get('kv'), 'f16');
  setting('think', query.get('think'), 'yes');
  render();
}

function render() {
  const ctx = $('context').value, kv = $('cache').value;
  const thinking = $('think').value === 'yes' ? '' : ' --reasoning off --chat-template-kwargs \'{"enable_thinking":false}\'';
  if (memory) {
    const parts = memory.plans[kv][ctx];
    const bytes = parts.reduce((a, b) => a + b, 0);
    ['model', 'state', 'compute', 'total'].forEach((id, i) => {
      $(id).textContent = ((parts[i] || bytes) / 2**30).toFixed(2) + ' GiB';
    });
    $('scale').value = bytes / 2**30;
    $('allocation').hidden = false;
  }
  $('command').textContent = 'llama-cli -m ' + DEST +
    ' --offline --fit off --no-repack -ngl 0 -fa on -t 4 -tb 4 -b 512 -ub 128 -c ' + ctx +
    ' -ctk ' + kv + ' -ctv ' + kv + ' --temp 1 --top-p 0.95 --top-k 20 --min-p 0' + thinking;
  $('feedback').textContent = '';
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    $('feedback').textContent = 'Copied.';
  } catch {
    $('feedback').textContent = text;
    const range = document.createRange();
    range.selectNodeContents($('feedback'));
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
  }
}

for (const id of ['context', 'cache', 'think']) $(id).onchange = render;
$('copy').onclick = () => copy($('command').textContent);
$('share').onclick = () => {
  const query = new URLSearchParams({ ctx: $('context').value, kv: $('cache').value, think: $('think').value });
  copy('https://paul-cch.github.io/which-gguf/loyal-6gb/?' + query + '#run');
};
restore();
fetch('memory.json').then(r => {
  if (!r.ok) throw Error('Missing plans');
  return r.json();
}).then(d => {
  for (const kv of $('cache').options) for (const ctx of $('context').options) {
    const parts = d.plans[kv.value][ctx.value];
    if (parts.length !== 3 || !parts.every(n => Number.isSafeInteger(n) && n > 0)) throw Error('Invalid plan');
  }
  memory = d;
  render();
}).catch(() => { $('feedback').textContent = 'Memory estimates could not load.'; });
