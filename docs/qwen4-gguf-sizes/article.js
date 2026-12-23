(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const number = bytes => (bytes / 2**30).toFixed(2);
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const host = 'https://huggingface.co/';
  const app = 'https://paulccg-which-gguf.static.hf.space/';
  function show(files) {
    const eight = $('quant').value === '8', ctx = $('ctx').value;
    const rows = files.filter(f => (f.quant === 'Q8_0') === eight).sort((a,b) => a.disk - b.disk);
    const first = rows[0], last = rows.at(-1);
    const body = $('versions');
    body.replaceChildren();
    for (const f of rows) {
      const row = element('tr'), title = element('th');
      title.scope = 'row';
      const link = element('a',f.repo.split('/')[0]);
      link.href = host + f.repo + '/tree/' + f.revision;
      title.append(link,element('small',f.quant));
      const table = element('td',number(f.table));
      table.append(element('small',f.table_type));
      const disk = element('td',number(f.disk));
      disk.append(element('small',f.parts === 1 ? '1 file' : f.parts + ' parts'));
      row.append(title,table,disk,element('td',number(f.plans[ctx])));
      body.append(row);
    }
    const span = number(last.plans[ctx] - first.plans[ctx]);
    $('verdict').textContent = 'At ' + ctx / 1024 + 'K, the smallest and largest CPU plans differ by ' +
      span + ' GiB. ' + (eight ? 'All four sets carry the Q8_0 label.' :
      'This view includes three Q4_K_M sets and Unsloth’s UD-Q4_K_M variant.');
    const params = new URLSearchParams({repo:first.repo,quant:first.quant,ctx,memory:eight?64:48,
      reserve:4,kv:'f16',device:'cpu'});
    for (const f of rows) params.append('pin',f.repo + ':' + f.quant);
    $('open').href = app + '#' + params.toString().replaceAll('%2F','/').replaceAll('%3A',':');
  }
  async function load() {
    const r = await fetch('files.json',{credentials:'omit'});
    if (!r.ok) return;
    const files = await r.json();
    if (files.length !== 8 || !files.every(f => /^[\w.-]+\/Qwen4-35B-A3B-GGUF$/.test(f.repo) &&
        /^[a-f0-9]{40}$/.test(f.revision) && f.table + f.other + f.mtp + f.overhead === f.disk &&
        Object.keys(f.plans).length === 8)) return;
    const contexts = Object.keys(files[0].plans);
    for (const n of contexts) $('ctx').append(new Option((n/1024)+'K tokens',n));
    $('ctx').value = '32768';
    $('quant').onchange = $('ctx').onchange = () => show(files);
    show(files);
    $('fallback').hidden = true;
    $('interactive').hidden = false;
  }
  load().catch(() => { $('fallback').hidden = false; });
})();
