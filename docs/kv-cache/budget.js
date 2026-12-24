/* The memory table uses no model files. Keep CPU allocation separate from the six quality tests. */
const CachePlans = (() => {
  'use strict';
  const unit = 2 ** 30;
  const formats = ['f16','q8_0','q4_0'];
  const labels = ['F16','Q8','Q4'];
  const pairs = ['f16','q8_0','q8_0:q4_0','q4_0:q8_0','q4_0','f16:q8_0','f16:q4_0','q8_0:f16','q4_0:f16'];
  const format = key => labels[formats.indexOf(key)];
  const gib = bytes => (bytes/unit).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2,useGrouping:false});
  const spareLabel = bytes => Math.abs(bytes) < .005 * unit && bytes !== 0 ?
    (bytes < 0 ? '>−0.01' : '<0.01') : gib(bytes);
  function command(path,n,k,v) {
    if (!/^[A-Za-z0-9_][\w.-]*\.gguf$/.test(path) || !formats.includes(k) || !formats.includes(v) ||
        !Number.isInteger(n) || n < 2048 || n > 262144) throw Error('Invalid command fields');
    return 'llama-cli --offline -m ./' + path + ' -ngl 0 -fa on -t 2 -tb 2 -c ' + n +
      ' -b 512 -ub 128 -ctk ' + k + ' -ctv ' + v;
  }
  function index(catalog, mixed) {
    if (catalog.snapshot !== mixed.snapshot || catalog.llama_cpp !== mixed.llama_cpp ||
        catalog.profiles.length !== mixed.profiles.length ||
        catalog.counts.builds !== mixed.builds + mixed.matched_only) throw Error('Different snapshots');
    return (build, ctx) => {
      const match = catalog.profiles[build.profile], other = mixed.profiles[build.profile];
      const result = pairs.flatMap(kv => {
        const [k,v=k] = kv.split(':');
        const sizes = (k===v ? match : other)[kv]?.[ctx];
        if (!sizes) return [];
        const [state,compute] = sizes;
        const total = build.model_bytes + state + compute;
        if (![state,compute,total].every(n => Number.isSafeInteger(n) && n > 0)) throw Error('Bad allocation');
        return [{kv,k,v,label:format(k)+' / '+format(v),state,compute,total}];
      });
      if (![3,9].includes(result.length)) throw Error('Incomplete memory table');
      return result;
    };
  }
  async function load() {
    if (window.OFFLINE_KV) return window.OFFLINE_KV;
    const [main,other] = await Promise.all(['../catalog.json','memory.json'].map(url => fetch(url,{credentials:'omit'})));
    if (!main.ok || !other.ok) throw Error('Missing local plans');
    const data = await main.arrayBuffer(), mixed = await other.json();
    if (globalThis.crypto?.subtle) {
      const hash = new Uint8Array(await crypto.subtle.digest('SHA-256',data));
      const hex = Array.from(hash,b => b.toString(16).padStart(2,'0')).join('');
      if (hex !== mixed.catalog_sha256) throw Error('Different catalog');
    }
    return {catalog:JSON.parse(new TextDecoder().decode(data)),mixed};
  }
  async function boot() {
    const $ = id => document.getElementById(id);
    const {catalog,mixed} = await load();
    const plans = index(catalog,mixed);
    const deepLink = location.hash.startsWith('#budget?');
    const params = new URLSearchParams(deepLink ? location.hash.slice(8) : location.search);
    const repo = $('kv-repo'), quant = $('kv-quant'), ctx = $('kv-ctx');
    const memory = $('kv-ram'), keep = $('kv-reserve');
    const sources = [...catalog.sources].sort((a,b) => a.repo.localeCompare(b.repo));
    const find = () => sources[repo.selectedIndex];
    const current = () => find().variants[quant.selectedIndex];
    const pick = (node,key) => Array.from(node.options).some(o=>o.value===key) && (node.value=key);
    const safe = (n,low,high) => /^\d+(?:\.\d+)?$/.test(n) && +n>=low && +n<=high && +n*4===Math.round(+n*4);
    if (safe(params.get('ram'),1,2048)) memory.value = +params.get('ram');
    if (safe(params.get('keep'),0,+memory.value-.25)) keep.value = +params.get('keep');
    else if (+memory.value <= +keep.value) keep.value = Math.floor(+memory.value*2)/4;
    const cell = (tag,text) => {const e=document.createElement(tag);e.textContent=text;return e;};
    const fileBytes = b => b.files.reduce((sum,f) => sum + f.bytes,0);
    for (const s of sources) repo.add(new Option(s.repo,s.repo));
    pick(repo,params.get('repo')) || pick(repo,'unsloth/Qwen4-35B-A3B-GGUF');
    let active = 'q8_0:q4_0';
    function show() {
      const source = find(), build = current();
      const fields = [memory,keep];
      if (memory.checkValidity()) keep.max = Math.max(0,+memory.value-.25);
      const invalid = fields.find(f => !f.checkValidity());
      for (const node of fields) node.setAttribute('aria-invalid',!node.checkValidity());
      for (const id of ['sizing','plan-detail','save-plan','size-link','open-build','context-guide','size-units']) $(id).hidden = !!invalid;
      if (invalid) {
        $('status-note').textContent = invalid === memory ?
          'Use 1 to 2,048 GiB of RAM in steps of 0.25 GiB.' : 'Leave at least 0.25 GiB for the model. Use steps of 0.25 GiB.';
        return;
      }
      const n = Number(ctx.value), available = (+memory.value - +keep.value)*unit;
      const rows = plans(build,n);
      const a = rows.find(r=>r.kv==='q8_0:q4_0'), b = rows.find(r=>r.kv==='q4_0:q8_0');
      let note = 'This model requires matching key and value formats in this llama.cpp build.';
      if (a && b) {
        const gap = Math.abs(a.total-b.total);
        note = gap ? 'At ' + n/1024 + 'K, ' + (a.total > b.total ? 'Q8 keys' : 'Q4 keys') +
          ' use ' + (gap/2**20).toLocaleString('en-US',{maximumFractionDigits:3}) +
          ' MiB more when you swap Q8 and Q4.' : 'The two Q8 and Q4 arrangements use the same memory at this context.';
      }
      $('status-note').textContent = note;
      const table = $('sizing').tBodies[0];
      table.replaceChildren();
      function select(row) {
        active = row.kv;
        for (const b of table.querySelectorAll('button')) b.setAttribute('aria-pressed',b.dataset.kv===active);
        const first = build.files[0].path;
        const dir = first.split('/').slice(0,-1).join('/');
        const basename = first.split('/').at(-1);
        const over = row.total>available;
        $('plan-title').textContent = over ? 'Over budget for ' + row.label : 'Run ' + row.label + ' locally';
        $('plan-cmd').parentElement.hidden = over;
        $('plan-cmd').textContent = over ? '' : command(basename,n,row.k,row.v);
        if (over) {
          const smaller = [...ctx.options].map(o=>+o.value).reverse().find(x=>x<n &&
            plans(build,x).some(r=>r.kv===active && r.total<=available));
          $('plan-warning').textContent = smaller ?
            'Try a ' + smaller/1024 + 'K context or less for this file and cache.' :
            'Even the shortest context for this pair exceeds your budget. Try a smaller file or model.';
        } else {
          $('plan-warning').textContent = (available-row.total<unit/2 ? 'Tight fit. Leave room for runtime overhead. ' : '') +
            'Run from the folder containing ' + (build.files.length===1 ? 'this file' : 'all '+build.files.length+' parts') +
            (dir ? ' (' + dir + ')' : '') + '.';
        }
        const share = new URLSearchParams({repo:source.repo,quant:build.quant,ctx:n,ram:memory.value,keep:keep.value,pair:active});
        $('size-link').href = 'https://paul-cch.github.io/which-gguf/kv-cache/#budget?'+share;
        const guide = window.OFFLINE_KIT ? 'context-length.html' :
          window.OFFLINE_KV ? 'https://paul-cch.github.io/which-gguf/context-length/' : '../context-length/index.html';
        $('context-guide').href = guide + '#' + share;
        $('plan-files').href = 'https://huggingface.co/'+source.repo+'/tree/'+source.revision+(dir?'/'+dir:'');
      }
      for (const row of rows) {
        const tr = document.createElement('tr'), th = document.createElement('th');
        th.scope = 'row';
        const button = cell('button',row.label);
        button.type = 'button';
        button.dataset.kv = row.kv;
        button.onclick = () => select(row);
        th.append(button);
        const spare = available-row.total;
        const delta = cell('td',spareLabel(spare));
        delta.title = Math.abs(spare).toLocaleString('en-US') + (spare<0 ? ' bytes over budget' : ' bytes free');
        if (spare<0) delta.className = 'shortfall';
        tr.append(th,cell('td',gib(row.state)),cell('td',gib(row.total)),delta);
        table.append(tr);
      }
      select(rows.find(r=>r.kv===active) || rows[0]);
      const url = new URLSearchParams({repo:source.repo,quant:build.quant,ctx:n,memory:memory.value,reserve:keep.value,kv:'f16',device:'cpu'});
      const home = window.OFFLINE_KIT ? 'which-gguf.html' :
        window.OFFLINE_KV ? 'https://paul-cch.github.io/which-gguf/' : '../';
      $('open-build').href = home + '#'+url;
      $('save-plan').onclick = () => {
        const lines = ['repo_id,revision,quant,file_bytes,context_tokens,key_type,value_type,model_bytes,context_bytes,compute_bytes,total_bytes,available_bytes,spare_bytes'];
        for (const row of rows) lines.push([source.repo,source.revision,build.quant,fileBytes(build),n,row.k,row.v,
          build.model_bytes,row.state,row.compute,row.total,available,available-row.total].join(','));
        const download = document.createElement('a');
        download.href = URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
        download.download = 'gguf-cache-plans.csv';
        download.click();
        setTimeout(() => URL.revokeObjectURL(download.href),1500);
      };
    }
    function contexts(prefer) {
      const sizes = Object.keys(catalog.profiles[current().profile].f16).map(Number).sort((a,b)=>a-b);
      ctx.replaceChildren(...sizes.map(n=>new Option(n/1024+'K',n)));
      pick(ctx,prefer) || pick(ctx,String(sizes.filter(n=>n<=131072).at(-1)));
      show();
    }
    function builds(prefer,length) {
      quant.replaceChildren(...find().variants.map(b=>new Option(b.quant+' · '+gib(fileBytes(b))+' GiB',b.quant)));
      pick(quant,prefer) || pick(quant,'Q4_K_M') || pick(quant,'UD-Q4_K_M') || pick(quant,'UD-Q4_K_XL');
      contexts(length);
    }
    repo.onchange = () => builds(quant.value,ctx.value);
    quant.onchange = () => contexts(ctx.value);
    ctx.onchange = show;
    memory.oninput = keep.oninput = show;
    if (pairs.includes(params.get('pair'))) active = params.get('pair');
    builds(params.get('quant'),params.get('ctx'));
    $('size-controls').hidden = false;
    $('load-text').textContent = mixed.builds.toLocaleString('en-US') + ' builds support mixed formats. ' +
      mixed.matched_only.toLocaleString('en-US') + ' require matching formats.';
    if (deepLink) $('budget').scrollIntoView();
    window.addEventListener('hashchange',() => {
      if (location.hash.startsWith('#budget?')) location.reload();
    });
  }
  if (typeof document !== 'undefined') boot().catch(() => {
    document.getElementById('load-text').textContent = 'The memory tables could not be verified. Reload the page or use the file inspector below.';
  });
  return {index,command,spareLabel};
})();
if (typeof module !== 'undefined') module.exports = CachePlans;
