/* Compare the same published prompts. Optional local reports remain in memory. */
(function (root) {
  'use strict';
  function validate(report, hashes) {
    const safeInt = n => Number.isSafeInteger(n) && n > 0 && n <= 2147483647;
    const valid = report?.format === 'three-codes-counts-v1' &&
      safeInt(report.slot_tokens) && safeInt(report.reply_cap) && report.reply_cap <= 65536 &&
      Array.isArray(report.counts) && report.counts.length === hashes.length &&
      report.counts.every((item, index) => item?.published_prompt === hashes[index].n &&
        item.prompt_sha256 === hashes[index].hash && safeInt(item.prompt_tokens) &&
        item.fits === (item.prompt_tokens + report.reply_cap <= report.slot_tokens));
    if (!valid) throw new Error('Use JSON from three-codes.pyz --compare --json with the four fixed inputs.');
    return {slot:report.slot_tokens, reply:report.reply_cap, counts:report.counts.map(row => row.prompt_tokens)};
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {validate};
    return;
  }
  const $ = id => document.getElementById(id);
  const el = $('counter-table');
  const menu = $('compare-length');
  const options = Array.from(menu.options);
  const hashes = options.map(opt => ({n:Number(opt.value), hash:opt.dataset.hash}));
  const number = n => n.toLocaleString('en-US');
  const local = $('local-counts');
  const upload = $('counter-file');
  let generation = 0;
  let imported = null;
  let manual = false;
  function refresh() {
    const i = menu.selectedIndex;
    const limit = Number($('capacity').value);
    const reply = 512;
    const known = Array.from(el.querySelectorAll('tr[data-counts]'));
    for (const tr of known) {
      const row = tr === local ? imported?.counts : tr.dataset.counts.split(',').map(Number);
      if (!row) continue;
      const available = limit - row[i] - reply;
      tr.cells[1].textContent = number(row[i]);
      tr.cells[2].textContent = number(Math.abs(available)) + (available < 0 ? ' over' : ' left');
      tr.cells[2].className = available < 0 ? 'over' : 'spare';
    }
    const label = number(hashes[i].n);
    $('count-note').textContent = 'Same ' + number(Number(options[i].dataset.records)) +
      ' records. The table reserves 512 reply tokens for every model.';
    if (imported) {
      const delta = imported.slot - imported.counts[i] - imported.reply;
      $('actual-cap').textContent = 'Your server reported ' + number(imported.slot) +
        ' positions. With your ' + number(imported.reply) + '-token reply cap, the ' +
        label + ' test is ' + (delta === 0 ? 'an exact fit.' : number(Math.abs(delta)) +
        (delta > 0 ? ' tokens under that limit.' : ' tokens over that limit.'));
    } else {
      $('actual-cap').textContent = '';
    }
    el.querySelector('caption').textContent = 'Input counts for the ' + label +
      '-token Puli test, allowing ' + number(limit) + ' total positions';
  }
  function selectExample(n) {
    if (!manual) $('capacity').value = String({2048:4096,130560:131072,500000:524288,1000000:1048576}[n]);
    menu.value = String(n);
    refresh();
  }
  menu.addEventListener('change', () => selectExample(Number(menu.value)));
  $('capacity').addEventListener('change', () => { manual = true; refresh(); });
  $('capacity-reset').addEventListener('click', () => { manual = false; selectExample(Number(menu.value)); });
  function dropProfile() {
    generation++;
    imported = null;
    local.hidden = true;
    local.cells[1].textContent = local.cells[2].textContent = '';
    $('count-error').textContent = '';
    $('forget-counts').hidden = true;
    refresh();
  }
  $('forget-counts').addEventListener('click', () => {
    dropProfile();
    upload.value = '';
    upload.focus();
  });
  upload.addEventListener('change', async () => {
    dropProfile();
    const version = generation;
    const file = upload.files[0];
    if (!file) return;
    try {
      if (file.size > 32768) throw new Error('Use a counts report up to 32 KiB.');
      const text = await file.text();
      if (version !== generation) return;
      imported = validate(JSON.parse(text), hashes);
      local.hidden = false;
      $('forget-counts').hidden = false;
      refresh();
    } catch (e) {
      if (version !== generation) return;
      upload.value = '';
      $('count-error').textContent = file.size > 32768 ? 'Use a counts report up to 32 KiB.' :
        'Check the file. Use the JSON from three-codes.pyz --compare --json with all four fixed prompts.';
    }
  });
  selectExample(2048);
  $('counter-ui').hidden = false;
  $('upload-ui').hidden = false;
})(globalThis);
