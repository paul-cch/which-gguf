/* Parse only cache allocation lines. Never reflect free-form text into a link. */
'use strict';

const CacheCheck = (() => {
  const size = n => Number(n).toLocaleString('en-US',{maximumFractionDigits:2});
  const gb = n => (n/1e9).toFixed(2) + ' GB';
  const unit = 2 ** 20;
  const families = new Map([
    ['muse-glimmer:52', {
      name:'Muse Glimmer 1.5 30B',
      note:'With F16, 13 full-attention layers take 3,328 MiB. The 39 sliding-window layers add 87.75 MiB. That comes to 3.58 GB together.'
    }],
    ['deepseek41:40', {
      name:'DeepSeek V4.1 Flash 1214',
      note:'DeepSeek shares storage. The log shows keys and no separate value bytes. At F16, the planner reports 810 MiB across three nonempty KV entries. The context also includes compressed state.'
    }],
    ['qwen4exp:40', {
      name:'Qwen4 35B A3B',
      note:'The F16 cache takes 5,120 MiB for full attention and another 1,280 MiB for indexer keys. The recurrent state adds about 63 MiB. An external n-gram table counts as weights.'
    }],
    ['lfm3:24', {
      name:'LFM3 1.7B',
      note:'This comparison includes LFM3 alone. Its own F16 context takes 3.23 GB. The 5.9 GB OpenEvals estimate also includes the DFlash2 draft model.'
    }],
    ['qwen35:64', {
      name:'Qwen3.8 27B',
      note:'These plans use the target model alone. The 18.4 GB OpenEvals estimate for F16 includes a draft layer. Here, 16 full-attention layers take 16,384 MiB at F16.'
    }],
    ['inkling2_loop:48', {
      name:'Inkling 2 Mini',
      note:'Why 8.80 GB at F16 when OpenEvals shows 4.4 GB? The estimate counts four full-attention layers. Inkling runs a 12-layer block three times. llama.cpp shares the weights and keeps separate caches for each pass, giving eight full-attention slots and 40 sliding-window slots.'
    }],
    ['nemochonk:40', {
      name:'NemoChonk Nano 95B',
      note:'For NemoChonk we used the b13464 source named in the serving recipe. With F16 the indexer keys take 512 MiB on top of 2,048 MiB for the attention cache.'
    }],
    ['qwen4exp:48', {
      name:'Qwen3.8 Flash Next',
      note:'At F16, the second cache line adds 1,536 MiB of indexer keys. It has no separate value buffer. The external n-gram table counts as weights.'
    }],
    ['flint:49', {
      name:'Flint v1.1',
      note:'Flint uses 14 full-attention layers and 35 with a sliding window. At F16 the first group takes 7,168 MiB and the second takes 52.50 MiB.'
    }],
    ['nanbeige:44', {
      name:'Nanbeige4.3 3B',
      note:'At 256K, Nanbeige runs 22 layers twice. Each pass needs its own cache. The 44 slots take 44 GiB with F16, split equally between keys and values. The weights and compute buffers need additional memory.'
    }],
  ]);
  function family(profile) {
    const info=families.get(profile.architecture+':'+profile.layers);
    if (!info) throw Error('Unknown cache layout');
    return info;
  }
  const modes = ['default','f16','q8_0','q4_0'];
  const label = mode => mode === 'default' ? 'Default' : mode.toUpperCase();
  const first = 'unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL';
  function parse(raw) {
    const found = [];
    let ignored = 0;
    for (const original of raw.slice(0,131072).split(/[\r\n]+/)) {
      const clean = original.replace(/\x1b\[[0-9;]{0,40}m/g,'');
      const start = clean.indexOf('llama_kv_cache: size');
      if (start < 0) continue;
      const line = clean.slice(start);
      if (line.length>1024) { ignored++; continue; }
      const match = /^llama_kv_cache: size\s*=\s*(\d{1,9}(?:\.\d{1,6})?) MiB \(([^)]{1,190})\),\s*K \(([A-Za-z0-9_]{1,20})\):\s*(\d{1,9}(?:\.\d{1,6})?) MiB,\s*V \(([A-Za-z0-9_]{1,20})\):\s*(\d{1,9}(?:\.\d{1,6})?) MiB\s*$/.exec(line);
      if (!match) { ignored++; continue; }
      const [,amount,shape,k,ks,v,vs] = match;
      const cells = /(?:^|,)\s*(\d{1,10}) cells\b/.exec(shape);
      const layers = /(?:^|,)\s*(\d{1,6}) layers\b/.exec(shape);
      if (Math.abs(Number(amount)-Number(ks)-Number(vs))>0.05 || !layers || !cells) {
        ignored++; continue;
      }
      if (!Number(layers[1]) || Number(amount)===0) { ignored++; continue; }
      found.push({k:k.toUpperCase(),v:v.toUpperCase(),ks:Number(ks),vs:Number(vs),
        amount:Number(amount),cells:Number(cells[1]),layers:Number(layers[1])});
      if (found.length===64) break;
    }
    return {found,ignored,limit:found.length===64 || raw.length>131072};
  }
  function select(hash, data) {
    const p = new URLSearchParams(hash.replace(/^#/,''));
    const row = data.files.find(r=>r[0]===(p.get('pick')||first)) ||
      data.files.find(r=>r[0]===first);
    return {row,mode:modes.includes(p.get('kv')) ? p.get('kv') : 'default'};
  }
  function url(row,mode) {
    const p = new URLSearchParams({pick:row[0],kv:mode});
    return p.toString().replaceAll('%2F','/').replaceAll('%3A',':');
  }
  return {parse,family,modes,label,size,gb,unit,select,url};
})();
if (typeof module!=='undefined') module.exports = CacheCheck;

if (typeof document!=='undefined') (() => {
  const {parse,family,modes,label,size,gb,unit,select,url} = CacheCheck;
  const $ = id=>document.getElementById(id);
  const text = (id,val)=>{$(id).textContent=val;};
  const make = (name,val,cls) => {
    const obj = document.createElement(name);
    if (val!==undefined) obj.textContent=val;
    if (cls) obj.className=cls;
    return obj;
  };
  const page = 'https://paul-cch.github.io/which-gguf/coding-models/cache/';
  const active = select(location.hash, CacheData);
  const buttons = new Map();
  let timer;
  function notify(message) {
    clearTimeout(timer);
    $('notice').hidden=false;
    text('notice',message);
    timer=setTimeout(()=>{$('notice').hidden=true;},2800);
  }
  function read() {
    const raw = $('paste').value;
    const {found,ignored,limit} = parse(raw);
    $('entries').replaceChildren();
    for (const c of found) {
      const line = make('div',undefined,'log-line');
      line.append(make('b','K '+c.k+' · '+size(c.ks)+' MiB  /  V '+c.v+' · '+size(c.vs)+' MiB'),
        make('span',size(c.cells)+' cells · '+c.layers+' layers','log-size'));
      $('entries').append(line);
    }
    let status = raw.trim() ? 'No complete cache allocation lines found.' : 'Waiting for cache lines.';
    if (found.length) status = found.length===1 ? 'One nonempty cache line.' : found.length+' nonempty cache lines.';
    if (new Set(found.map(r=>r.k+':'+r.v)).size>1) status+=' Several format pairs appear.';
    if (ignored) status+=' Skipped '+ignored+' empty or unrecognized.';
    if (limit) status+=' Showing up to 64 lines from the first 128 KiB of text.';
    text('message',status);
  }
  function update(save) {
    const {row,mode} = active;
    const [key,revision,id,old] = row;
    const [repo] = key.split(':');
    const profile = CacheData.profiles[id];
    const [amount,kv,state,lines] = profile[mode];
    const base=profile.default[0];
    const used=mode==='default'?'f16':mode;
    $('manual').hidden=true;
    $('family').value=String(id);
    $('build').replaceChildren(...CacheData.files.filter(r=>r[2]===id).map(([name])=>
      new Option(name.split(':').reverse().join(' · '),name)));
    $('build').value=key;
    for (const [k,b] of buttons) {
      const [n,,,logs]=profile[k];
      const first=parse(logs).found[0];
      b.replaceChildren(make('span',label(k)),make('small',first.k+' / '+first.v),make('strong',gb(n)));
      const bar=make('span',undefined,'track'),fill=make('i');
      fill.style.width=(100*n/base)+'%';
      bar.setAttribute('aria-hidden','true');
      bar.append(fill);
      b.append(bar);
      b.setAttribute('aria-pressed',String(k===mode));
    }
    text('mode',label(mode));
    text('release',old+' + b13638');
    text('amount',size(amount/unit)+' MiB');
    text('saving',amount===base ? 'Default and explicit F16 match.' :
      gb(base-amount)+' less than F16 · '+(100*(base-amount)/base).toFixed(1)+'% saved');
    $('detail').replaceChildren();
    const add=(name,value)=>{
      const part=make('div');
      part.append(make('dt',name),make('dd',value+' MiB'));
      $('detail').append(part);
    };
    for (const c of parse(lines).found) {
      const parent=c.cells===262144 && c.vs ? 'Full attention' : size(c.cells)+' cells';
      add(parent+' · '+c.layers+(c.layers===1?' layer':' layers'),size(c.amount));
    }
    if (state) add('Recurrent state',size(state));
    const rest=amount/unit-kv-state;
    if (rest>0.05) add('Other buffers (approx.)',size(rest));
    text('flags',mode==='default'?'Both -ctk and -ctv omitted.':'Requested with -ctk '+used+' -ctv '+used+'.');
    text('explain',family(profile).note);
    if (profile.architecture==='inkling2_loop') {
      const a = make('a','See how llama.cpp allocates the caches.');
      a.href='https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/models/inkling2-loop.cpp#L24-L40';
      $('explain').append(' ',a);
    }
    text('evidence',lines);
    text('command',"python3 -I coding-fit.pyz --check-cache --only '"+key+"'");
    $('weights').href='https://huggingface.co/'+repo+'/tree/'+revision;
    const target=url(row,used)+'&all=1&ctx=';
    for (const [dest,ctx] of [['cpu',262144],['gpu',65536]]) {
      const link=$(dest);
      link.href=link.href.split('#')[0]+'#'+target+ctx;
    }
    const long=$('long');
    long.href=long.href.split('#')[0]+'#'+target+'262144&kvram=1';
    if (save) {
      try {history.replaceState(null,'','#'+url(row,mode));} catch {}
    }
  }
  for(const [id,profile] of CacheData.profiles.entries()) {
    $('family').add(new Option(family(profile).name,String(id)));
  }
  for(const mode of modes) {
    const b=make('button',undefined,'cache-row');
    b.type='button';
    b.onclick=()=>{active.mode=mode;update(true);};
    $('choices').append(b);
    buttons.set(mode,b);
  }
  $('family').onchange=()=>{
    const options=CacheData.files.filter(r=>r[2]===Number($('family').value));
    active.row=options.find(r=>r[0].startsWith('unsloth/')&&r[0].endsWith(':UD-Q4_K_XL'))||options[0];
    update(true);
  };
  $('build').onchange=()=>{
    active.row=CacheData.files.find(r=>r[0]===$('build').value);
    update(true);
  };
  $('paste').oninput=read;
  $('example').onclick=()=>{
    $('paste').value=$('evidence').textContent;
    read();
  };
  $('clear').onclick=()=>{$('paste').value='';read();$('paste').focus();};
  $('share').onclick=async()=>{
    const link=page+'#'+url(active.row,active.mode);
    try {await navigator.clipboard.writeText(link);notify('Settings link copied');}
    catch {
      const fallback=$('manual');
      fallback.value=link;
      fallback.hidden=false;
      fallback.select();
    }
  };
  $('copy').onclick=async()=>{
    try {await navigator.clipboard.writeText($('command').textContent);notify('Command copied');}
    catch {
      const range=document.createRange(),selection=window.getSelection();
      range.selectNodeContents($('command'));
      selection.removeAllRanges();
      selection.addRange(range);
      notify('Command selected. Use your device’s copy action.');
    }
  };
  window.addEventListener('hashchange',()=>{
    if (location.hash.includes('pick=')) {Object.assign(active,select(location.hash,CacheData));update(false);}
  });
  update(false);
  $('app').hidden=false;
  read();
})();
