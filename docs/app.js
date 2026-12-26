(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = val => String(val).replace(/[&<>"']/g, c =>
    ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'})[c]);
  const icon = key => `<svg aria-hidden="true"><use href="#i-${key}"/></svg>`;
  const link = (href, label) => `<a href="${esc(href)}" target="_blank" rel="noopener">${esc(label)}${icon('up')}</a>`;
  const gib = (n, decimals = 2) => (n / Fit.GiB).toFixed(decimals);
  const unit = n => n > 0 && n < 0.1 * Fit.GiB ? Math.ceil(n / 2**20) + ' MiB' : gib(n) + ' GiB';
  const ctxText = n => n / 1024 + 'K';
  const kb = type => type === 'f16' ? 'F16' : type === 'q8_0' ? 'Q8' : 'Q4';
  const statuses = {fits:'Fits', tight:'Tight', over:'Over budget', unavailable:'No plan'};
  const colors = {weights:'#154c45', context:'#2db6a1', compute:'#ef9147', rounding:'#8972b2', reserve:'#a4aeb1', free:'#e7eceb'};
  const base = 'https://huggingface.co';
  const dataset = base + '/datasets/paulccg/which-gguf';
  const space = base + '/spaces/paulccg/which-gguf';
  const github = 'https://github.com/paul-cch/which-gguf';
  const shareBase = 'https://paulccg-which-gguf.static.hf.space/';
  const inspector = window.OFFLINE_INDEX ? 'check-gguf.html' : 'inspect.html';
  const snapshot = 'v1.0.0';
  const projectors = new Map();
  let index, s, showAll = false, filter = 'all', toastTimer, pinned = false;
  let types;
  const selection = () => index.keys.get(s.repo + ':' + s.quant);
  const deviceName = () => ({cpu:'CPU RAM', mac:'unified memory', gpu:'VRAM'})[s.device];
  const macUrl = () => (window.OFFLINE_KIT ? 'mac.html' :
    window.OFFLINE_INDEX ? 'https://paul-cch.github.io/which-gguf/mac/' : 'mac/index.html') +
    '#' + new URLSearchParams({memory:s.memory,reserve:s.reserve,ctx:s.ctx,kv:s.kv});
  let metalPromise, metalState = 'idle';
  function loadMetal() {
    if (metalPromise) return metalPromise;
    metalState = 'loading';
    metalPromise = (async () => {
      try {
        const data = window.OFFLINE_METAL || await getJSON(['./apple-metal.json.gz'],Fit.metalResponse, true);
        index.attachMetal(data);
        metalState = 'ready';
      } catch {
        metalState = 'failed';
      }
    })();
    return metalPromise;
  }
  const shareUrl = () => shareBase + '#' + Fit.encode(s);
  function quickCheck(source, label) {
    if (s.device === 'gpu') return '';
    const settings = Fit.encode({...s, pins:[]});
    return link('https://paul-cch.github.io/which-gguf/quick/#' + settings + '&rev=' + source.revision, label);
  }
  const deviceUrl = () => (window.OFFLINE_KIT ? 'llama-memory.html#' : 'https://paul-cch.github.io/which-gguf/device/#') +
    new URLSearchParams({repo:s.repo,quant:s.quant,ctx:s.ctx,kv:s.kv});
  function splitUrl(source) {
    const page = window.OFFLINE_KIT ? 'moe.html' :
      window.OFFLINE_INDEX ? 'https://paul-cch.github.io/which-gguf/moe/' : 'moe/index.html';
    const file = Fit.hasExperts(source) ? {repo:s.repo,quant:s.quant} : {};
    return page + '#' + new URLSearchParams({...file,ctx:s.ctx,kv:s.kv,vram:s.memory-s.reserve});
  }
  function splitPlan(source) {
    if (s.device !== 'gpu' || !Fit.hasExperts(source)) return '';
    const sample = s.repo === 'unsloth/Inkling-2-Mini-GGUF' && s.quant === 'UD-IQ4_XS' &&
      s.ctx === 32768 && s.kv === 'f16';
    const url = sample && Fit.available(s) === 7 * Fit.GiB ?
      deviceUrl().split('#')[0] + '#inkling' : deviceUrl() + '&moe=1&vram=' + (s.memory - s.reserve);
    const more = sample ? 'With a 4 GiB expert cache, the software Vulkan plan uses 6,158 MiB of VRAM and 14,415 MiB of system RAM.' :
      'Keep the expert weights in system RAM and cache frequently used experts on the GPU.';
    const planner = s.ctx <= 65536 ? link(splitUrl(source), 'Compare RAM and VRAM budgets') + ' · ' : '';
    return `<div class="split-plan"><b>Split this model across RAM and VRAM</b>
      <p>${more}</p>${planner}${link(url, 'Check on your GPU')}</div>`;
  }
  function openDialog(title, html) {
    clearTimeout(toastTimer);
    $('toast').hidden = true;
    $('modal-title').textContent = title;
    $('modal-body').innerHTML = html;
    if (!$('dialog').open) $('dialog').showModal();
    $('dialog').scrollTop = 0;
  }
  function toast(message) {
    const target = $('dialog').open ? $('dialog') : document.body;
    const t = $('toast');
    target.appendChild(t);
    t.textContent = message;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 2500);
  }
  async function copy(value, message) {
    try {
      await navigator.clipboard.writeText(value);
      toast(message);
    } catch {
      openDialog('Copy this text', '<p>Automatic copying is unavailable here. Select and copy the text below.</p><textarea id="manual-copy" readonly></textarea>');
      $('manual-copy').value = value;
      $('manual-copy').select();
    }
  }
  function controls() {
    for (const id of ['memory', 'reserve', 'ctx', 'device']) $(id).value = s[id];
    $('reserve').max = s.memory - 0.25;
    document.querySelectorAll('[data-kv]').forEach(b => b.setAttribute('aria-pressed', b.dataset.kv === s.kv));
    const note = [];
    if (s.device === 'gpu') note.push('Rough GPU estimate using CPU buffers. The grid and filters compare all buffers with VRAM alone. Larger models can still run with some weights in system RAM.');
    if (s.device === 'mac') note.push(metalState === 'ready' ?
      'Apple M3 · Metal and host allocations share one pool. Leave space for macOS and apps. Peak use can differ.' :
      metalState === 'failed' ? 'Could not load Metal plans. Reload to try again.' : 'Loading Metal plans…');
    if (s.kv !== 'f16') note.push('Compressed caches may affect quality and require backend support.');
    if (s.reserve < 0.5) note.push('Leave room for the runtime and other apps.');
    $('backend-note').hidden = !note.length;
    $('backend-note').textContent = note.join(' ');
    if (s.device !== 'cpu') {
      const a = document.createElement('a');
      a.href = deviceUrl();
      a.target = '_blank';
      a.rel = 'noopener';
      a.textContent = 'Check on your hardware';
      $('backend-note').append(' ',a);
      if (s.device === 'mac') {
        const tiers = a.cloneNode(false);
        tiers.href = macUrl();
        tiers.textContent = 'Compare Mac memory sizes';
        $('backend-note').append(' · ',tiers);
      }
      if (s.device === 'gpu' && s.ctx <= 65536) {
        const split = a.cloneNode(false);
        split.href = splitUrl(selection().source);
        split.textContent = 'Split MoE models across RAM and VRAM';
        $('backend-note').append(' · ',split);
      }
    }
    for (const a of document.querySelectorAll('.nav-inspect')) a.href = inspectorLink();
    for (const a of document.querySelectorAll('.nav-coding')) a.href =
      s.device === 'gpu' && s.ctx <= 65536 ? codingSplit() : codingLink();
    for (const a of document.querySelectorAll('.nav-split')) a.href = codingSplit();
  }

  function codingSplit() {
    const page = window.OFFLINE_INDEX ? 'https://paul-cch.github.io/which-gguf/coding-models/split/' : 'coding-models/split/index.html';
    const params = new URLSearchParams({ctx:Math.min(s.ctx,65536),kv:s.kv});
    if (s.device === 'gpu') {
      params.set('vram',s.memory);
      params.set('vfree',s.reserve);
    } else if (s.device === 'cpu') {
      params.set('memory',s.memory);
      params.set('reserve',s.reserve);
    }
    return page + '#' + params;
  }

  function codingLink() {
    const page = window.OFFLINE_INDEX ? 'https://paul-cch.github.io/which-gguf/coding-models/' : 'coding-models/index.html';
    const params = new URLSearchParams({ctx:s.ctx,kv:s.kv});
    if (s.device === 'cpu') {
      params.set('memory',s.memory);
      params.set('reserve',s.reserve);
    }
    return page + '#' + params;
  }

  function cacheLink(source, build, longest = false) {
    const page = window.OFFLINE_KIT ? 'kv-cache.html' :
      window.OFFLINE_INDEX ? 'https://paul-cch.github.io/which-gguf/kv-cache/' : 'kv-cache/index.html';
    const params = new URLSearchParams({repo:source.repo,quant:build.quant,pair:s.kv});
    if (s.ctx <= Math.min(build.context_limit,262144)) params.set('ctx',s.ctx);
    if (s.device === 'cpu') {
      params.set('ram',s.memory);
      params.set('keep',s.reserve);
    }
    if (longest) {
      const calculator = window.OFFLINE_KIT ? 'context-length.html' :
        window.OFFLINE_INDEX ? 'https://paul-cch.github.io/which-gguf/context-length/' : 'context-length/index.html';
      return calculator + '#' + params;
    }
    return page + '#budget?' + params;
  }

  function mtpLink(source, build) {
    const page = window.OFFLINE_INDEX ? 'mtp.html' : 'mtp/index.html';
    const params = new URLSearchParams({repo:source.repo,revision:source.revision,quant:build.quant,kv:s.kv});
    if (s.ctx <= Math.min(build.context_limit,262144)) params.set('ctx',s.ctx);
    if (s.device === 'cpu') {
      params.set('ram',s.memory);
      params.set('reserve',s.reserve);
    }
    return page + '#' + params;
  }

  function inspectorLink(query) {
    const params = new URLSearchParams({ctx:s.ctx,kv:s.kv});
    if (s.device === 'cpu') {
      params.set('memory',s.memory);
      params.set('reserve',s.reserve);
    }
    if (query) params.set('url',GGUFInput.publicURL(query));
    return inspector + '#' + params;
  }

  function matching(query) {
    const q = query.trim().toLowerCase();
    const clean = text => text.toLowerCase().replace(/[-_ /.:]/g, '');
    const needle = clean(q);
    const list = [];
    for (const item of index.models) {
      const sources = needle ? item.sources.filter(source =>
        [source.name, source.repo, source.base_model, ...source.variants.map(b => b.files[0].path)]
          .some(field => clean(field).includes(needle))) : item.sources;
      if (!sources.length) continue;
      const stats = index.summary(sources, s);
      if ((filter === 'fits' && !stats.count) || (filter === 'four' && !stats.standard)) continue;
      const pick = stats.recommended ?? stats.smallest;
      list.push({item, sources, stats, pick});
    }
    if ($('sort').value === 'size') list.sort((a,b) => (a.stats.smallest?.total ?? Infinity) - (b.stats.smallest?.total ?? Infinity));
    if ($('sort').value === 'az') list.sort((a,b) => a.item.name.localeCompare(b.item.name, 'en', {numeric:true}));
    return list;
  }
  function sizeButton(lookup) {
    if (!lookup) return '';
    const hint = window.OFFLINE_INDEX ? 'Uses the included file list.' :
      'Downloads a 1.86 MB catalog from GitHub once. Your search stays here.';
    return `<div class="size-option"><button class="outline" type="button" data-sizes="${esc(JSON.stringify(lookup))}">File sizes and hashes</button>
      <small>${hint}</small></div>`;
  }
  const disk = bytes => bytes<1e6 ? bytes.toLocaleString('en-US')+' bytes' :
    (bytes<1e9 ? (bytes/1e6).toFixed(2)+' MB' : (bytes/1e9).toFixed(2)+' GB')+' · '+unit(bytes);
  function savedPart({path,sha,size}) {
    return `<li>${link(GGUFIndex.link(path),path.name)}
      <small>${size.toLocaleString('en-US')} bytes</small><span class="file-hash">${sha}</span>
      <button type="button" class="text-btn" data-sha="${sha}" aria-label="Copy SHA-256 for ${esc(path.name)}">Copy SHA-256</button>
    </li>`;
  }
  function savedDetails(row, lookup, single) {
    const {parts,bytes,count,target,title,tables} = row;
    const caption = count===1 ? '1 file' : bytes===null ? parts.length+' of '+count+' parts' : count+' numbered parts';
    const summary = tables.length ? tables.map(t=>t.format+' · '+disk(t.total)).join('<br>') :
      caption+' · '+(bytes===null ? 'Total unknown' : disk(bytes));
    const sized = summary.replace(/ (GB|GiB|MiB|MB)(?=<|$| )/g,'&nbsp;$1');
    const query = SavedFiles.inspect(row,GGUFInput);
    const links = query ? `<a href="${esc(inspectorLink(query))}">Try the text model inspector →</a>` : '';
    const more = tables.length ? (parts.length===1 ? 'Keep part 1 and choose one n-gram table for part 2.' :
      'Keep all five numbered parts and add the Engram table.')+' Pass the table with <code>--ple</code>.' : '';
    const warn = tables.length ? '<p class="notice">'+more+'</p>' : bytes===null ? '<p class="notice">Some parts are missing from the list. A separate table may be required. Check the original model card.</p>' : '';
    const source = base+'/'+target.repo+'/tree/'+target.revision;
    return `<details class="saved-row" ${single ? 'open' : ''}>
      <summary><span>${esc(title)}</span>${lookup.repo ? '' : '<small>'+esc(target.repo)+'</small>'}
      <small>${sized}</small></summary>
      <p>${link(source,'Revision '+target.revision.slice(0,10))} ${links}</p>${warn}
      <ul>${parts.map(savedPart).join('')}</ul>
      ${tables.map(t=>`<div class="table-option"><b>${t.format} · ${disk(t.total)} combined</b>
        <ul>${savedPart(t)}</ul>
        ${link('https://paul-cch.github.io/which-gguf/reuse/#to='+t.id,'Check for an identical table')}</div>`).join('')}
      </details>`;
  }
  function fileResults(list, matches, lookup) {
    const limit=24;
    if (matches.length <= limit) {
      list.insertAdjacentHTML('beforeend',matches.map(row=>savedDetails(row,lookup,matches.length===1)).join(''));
      return;
    }
    list.insertAdjacentHTML('beforeend',`<label for="file-search">Filter by publisher or file name</label>
      <input id="file-search" type="search" autocomplete="off">
      <p role="status" id="file-count"></p><div id="file-page"></div>
      <button class="outline" type="button" id="next-files">Show more files</button>`);
    let filtered, shown;
    function append(focus) {
      const start = shown;
      const page = filtered.slice(shown,shown+limit);
      $('file-page').insertAdjacentHTML('beforeend',page.map(row=>savedDetails(row,lookup,false)).join(''));
      shown+=page.length;
      $('file-count').textContent=shown.toLocaleString('en-US')+' of '+filtered.length.toLocaleString('en-US')+' results';
      if (focus) $('file-page').children[start]?.querySelector('summary').focus();
      $('next-files').hidden = shown===filtered.length;
    }
    function select() {
      const text=$('file-search').value.trim().toLowerCase();
      filtered=matches.filter(r=>!text || r.target.repo.toLowerCase().includes(text) ||
        r.parts.some(part=>part.path.name.toLowerCase().includes(text)));
      $('file-page').replaceChildren();
      shown=0;
      append(false);
    }
    $('file-search').oninput=select;
    $('next-files').onclick=()=>append(true);
    select();
  }
  async function showSizes(lookup) {
    openDialog('File sizes and hashes','<div id="size-list" role="status">Opening the saved file list…</div>');
    const list = $('size-list');
    try {
      const library = await SavedFiles.load();
      if (!$('dialog').open || !list.isConnected) return;
      const matches = SavedFiles.find(library,lookup);
      const what = lookup.repo || lookup.name || lookup.path;
      const date = library.utc.slice(0,10);
      list.removeAttribute('role');
      const info = `<p><b>${esc(what)}</b><br>${esc(date)} snapshot · ${library.repos.toLocaleString('en-US')} repositories</p>`;
      if (!matches.length) {
        list.innerHTML = info+'<p>No match for that name or revision. You can still check a public link or local GGUF in the inspector.</p>';
        return;
      }
      const note = '<p>Disk sizes exclude memory for context and working space. A Hub checksum can verify a download. It cannot tell you whether the file is safe.</p>';
      list.innerHTML = info+note;
      fileResults(list,matches,lookup);
    } catch {
      list.textContent = 'Could not open the saved catalog. Check your connection or try the offline kit in a browser with Web Crypto and gzip support.';
    }
  }
  function relatedGuides(query) {
    if (query.path || query.folder || query.revision!=='main') return [];
    return Fit.familyGuides(query.repo.split('/')[1],s);
  }
  function matchedButton({source,build}) {
    const plan = index.plan(build,s);
    const status = plan?.status ?? 'unavailable';
    const current = source.repo===s.repo && build.quant===s.quant;
    const hint = plan ? unit(plan.total)+' · '+statuses[status]+(s.device==='gpu'?' in VRAM alone':'') :
      s.device==='mac' && metalState!=='ready' ? 'No Metal plan' : 'No plan at '+ctxText(s.ctx);
    const parts = build.files.length;
    return `<button class="model exact" data-repo="${esc(source.repo)}" data-exact="${esc(build.quant)}" aria-current="${current}">
      <span class="model-name">${esc(source.name)} · ${esc(build.quant)}</span>
      <span class="exact-repo">${esc(source.repo)} · ${parts} ${parts===1?'file':'parts'}</span>
      <span class="model-desc"><span class="dot ${status}"></span>${esc(hint)}</span>
      <span class="plan-action">${current?'Selected':'Open plan →'}</span></button>`;
  }
  function renderAddress(choice) {
    const {kind,query,label} = choice;
    const reset = '<button class="outline" data-action="reset-search">Back to all models</button>';
    const list = $('models');
    $('model-count').textContent = '';
    if (kind==='invalid') {
      list.innerHTML = `<div class="empty specialized"><b>Check the model link</b>
        <p>Paste a public Hugging Face model page, a GGUF file or folder, or an ID like <code>owner/repo:Q4_K_M</code>.</p>${reset}</div>`;
      return;
    }
    const items = kind==='filename' ? choice.matches : kind==='inspect' ? [] : [choice];
    if (!items.length) {
      const guides = query && !label ? relatedGuides(query) : [];
      const hint = label ? 'No exact match for '+esc(label)+' in this repository. Choose a file manually in the inspector.' :
        query?.folder ? 'No unique build in this folder. Check the files in that folder with the inspector.' :
        query?.path ? 'No memory plan for that file and revision. The inspector can read its header.' :
        query ? 'The main grid has no plan for this repository at the requested revision.' :
        'No exact filename match. Open a local file or paste its full Hugging Face link.';
      const action = label ? 'Choose a file from this repository' : query ? 'Check this Hub link' : 'Check a local file';
      list.innerHTML = `<div class="empty specialized"><b>${guides.length?'More ways to check this model':'Outside this snapshot'}</b><p>${hint}</p>
        <a href="${esc(inspectorLink(query))}">${action} ${icon('up')}</a>
        ${sizeButton(label ? null : choice.lookup || query)}
        ${guides.length ? '<p>Related tools for this model family</p>'+guides.map(g=>link(g.href,g.text)).join('') : ''}
        ${reset}</div>`;
      return;
    }
    const note = {file:'Exact file',folder:'One build in this folder',label:'Exact build label',
      repo:'Suggested build from this repository',base:'Suggested conversion of '+(query?.repo || ''),
      filename:items.length===1?'Exact filename':'Several files have this name. Check the publisher.'};
    const files = kind==='filename' ? choice.lookup : kind==='label' || kind==='base' ?
      {repo:choice.source.repo,revision:choice.source.revision,path:choice.build.files[0].path} : query;
    const detail = kind==='filename' ? 'A filename alone cannot verify the weights.' :
      query.revision==='main' ? 'The live files may have changed.' : 'The revision matches.';
    $('model-count').textContent = items.length;
    list.innerHTML = `<div class="address-note"><b>${esc(note[kind])}</b>
      <p>${index.data.snapshot} snapshot. ${detail}</p></div>
      ${items.map(matchedButton).join('')}
      ${sizeButton(files)}
      <div class="address-note">${filter!=='all' ? '<p>Direct links show the requested file even when it exceeds your budget.</p>' : ''}
      ${reset}</div>`;
  }
  function renderModels() {
    const text = $('query').value;
    const choice = HubLink.search(index,s,text,GGUFInput);
    if (choice) { renderAddress(choice); return; }
    const list = matching(text);
    const active = selection();
    const guides = list.length ? [] : Fit.familyGuides(text, s);
    $('model-count').textContent = guides.length ? '' : list.length;
    if (guides.length) {
      const note = guides[0].href.endsWith('/identify/') ?
        'Paste an ID or check a file locally. Your file stays on this device.' :
        'Open a CPU calculator in a new tab. It has its own memory settings.';
      $('models').innerHTML = `<div class="empty specialized"><b>Related tools</b>
        <p>${note}</p>
        ${guides.map(g => link(g.href, g.text)).join('')}
        <button class="outline" data-action="reset-search">Back to all models</button></div>`;
      return;
    }
    $('models').innerHTML = list.map(({item, sources, stats, pick}) => {
      const current = sources.includes(active.source);
      const selected = current && index.plan(active.build, s);
      const status = current ? selected?.status ?? 'unavailable' : pick?.status ?? 'unavailable';
      const source = pick?.source ?? sources[0];
      const hint = current ? `${esc(active.build.quant)} · ${selected ? unit(selected.total) : 'No plan'}` :
        pick ? `${esc(pick.build.quant)} · ${gib(pick.total, 1)} GiB` :
          s.device === 'mac' && metalState !== 'ready' ? 'No Metal plan' : 'Shorter context needed';
      const count = sources.reduce((n, r) => n + r.variants.length, 0);
      return `<button class="model" data-repo="${esc(source.repo)}" aria-current="${current}" title="${esc(item.name)} · ${stats.count} of ${count} builds fit${s.device === 'gpu' ? ' in VRAM alone' : ''} · select for a suggested build">
        <span class="model-name">${esc(item.name)}</span><span class="model-desc"><span class="dot ${status}"></span><span class="sr">${statuses[status]} </span>${hint}</span>
        <span class="model-count">${count} build${count === 1 ? '' : 's'}</span></button>`;
    }).join('') || `<div class="empty"><b>No matching models</b><p>Try a shorter name or clear the fit filter. This index covers ${index.data.counts.models} model names.</p><button class="outline" data-action="reset-search">Clear filters</button>
      <a href="${esc(inspectorLink())}">Check a file outside the index ${icon('up')}</a></div>`;
  }
  function budgetSegments(build, plan) {
    const free = Math.max(plan.spare, 0);
    const segments = [
      ['weights','Weights',plan.model ?? build.model_bytes], ['context','Context',plan.state],
      ['compute','Compute',plan.work],
      ...(plan.rounding ? [['rounding','Rounding',plan.rounding]] : []),
      ['reserve','Kept free',Math.round(s.reserve * Fit.GiB)],
      ['free','Spare',free]
    ];
    const scale = segments.reduce((t, v) => t + v[2], 0);
    return {segments, scale};
  }
  function bar(build, plan) {
    const {segments, scale} = budgetSegments(build, plan);
    const marker = plan.spare < 0 ? `<i class="threshold" style="left:${100 * s.memory * Fit.GiB / scale}%" title="Total memory"></i>` : '';
    return `<div class="bar" aria-hidden="true">${segments.map(([key,label,amount]) =>
      `<i style="width:${100 * amount / scale}%;background:${colors[key]}" title="${label} · ${unit(amount)}"></i>`).join('')}${marker}</div>
      <div class="legend">${segments.filter(([, , n]) => n > 0).map(([key,label,n]) =>
        `<span><i style="background:${colors[key]}"></i>${label} <strong>${unit(n)}</strong></span>`).join('')}</div>`;
  }
  function metalDetails(build, p) {
    if (!p?.version) return '';
    const cpu = index.plan(build,{...s,device:'cpu'});
    const delta = p.total - cpu.total;
    const chatFits = p.chatBytes <= Fit.available(s);
    const cpuBoundary = (p.spare < 0) !== (cpu.spare < 0);
    const boundary = cpuBoundary || (p.spare >= 0) !== chatFits;
    const saved = (p.planBytes - p.chatBytes) / 2**20;
    const direction = saved > 0 ? 'less' : 'more';
    const deltaText = Math.abs(saved) < 1 ? 'within 1 MiB of the standard plan' :
      Math.abs(saved).toFixed(1)+' MiB '+direction+' than the standard plan';
    const diff = Math.abs(delta) < 2 ** 21 ? 'Within 2 MiB of the CPU plan.' :
      unit(Math.abs(delta)) + (delta < 0 ? ' below' : ' above') + ' the CPU plan.';
    return `<details class="metal-breakdown" ${boundary ? 'open' : ''}>
      <summary>Apple M3 · b${p.version} · ${diff}</summary>
      <p>Metal and host memory share one pool. llama.cpp rounds both totals down, so we add 2 MiB.
      The individual bars also round down. The rounding bar covers both differences.</p>
      <p>${(p.metal / 2**20).toLocaleString('en-US')} MiB on Metal + ${(p.host / 2**20).toLocaleString('en-US')} MiB on the host
      + 2 MiB = ${(p.total / 2**20).toLocaleString('en-US')} MiB.</p>
      <p>For one chat without a draft, the single-output plan uses <strong>${unit(p.chatBytes)}</strong>,
      ${deltaText} before rounding. The main figure allows for output at every position in a microbatch.
      ${p.spare < 0 && chatFits ? 'Only the chat estimate fits here. Check the runtime on your machine.' : ''}</p>
      <p>The CPU plan uses ${unit(cpu.total)}. ${cpuBoundary ?
        (p.spare < 0 ? 'Only the CPU plan falls within this budget.' : 'Only the Metal plan falls within this budget.') : ''}
      The hardware and llama.cpp versions differ. These figures describe planned text buffers.
      ${link(github + '/tree/main/tools/metal', 'How we checked')}</p>
    </details>`;
  }
  function visionLink() {
    const a = $('add-vision');
    const count = projectors.get(s.repo);
    if (!a || !count) return;
    a.href = 'vision.html#' + Fit.encode({...s, pins:[]});
    a.textContent = count > 1 ? 'Compare ' + count + ' vision files on CPU →' : 'Add vision to this CPU plan →';
    if (s.device !== 'cpu') a.textContent = 'Check text + vision on CPU →';
    a.hidden = false;
  }
  async function loadProjectors() {
    const data = window.OFFLINE_VISION || await getJSON(['./vision.json']);
    if (data.schema !== 1 || data.snapshot !== index.data.snapshot) return;
    for (const file of data.files) {
      for (const repo of file.text_repos) {
        projectors.set(repo, (projectors.get(repo) || 0) + 1);
      }
    }
    visionLink();
  }
  function renderResult() {
    const {source, build} = selection();
    const guide = Fit.guide(source, build, s);
    const p = index.plan(build, s);
    const status = p?.status || 'unavailable';
    const siblings = index.models.find(m => m.name === source.name).sources;
    const pub = r => r.repo.split('/')[0];
    const publisher = siblings.length === 1 ? link(base + '/' + source.repo, pub(source)) :
      `<div class="publisher"><select id="publisher" aria-label="GGUF publisher">${siblings.map(r =>
        `<option value="${esc(r.repo)}" ${r === source ? 'selected' : ''}>${esc(pub(r))}</option>`).join('')}</select>${icon('down')}</div>`;
    const options = source.variants.map(v => `<option ${build === v ? 'selected' : ''}>${esc(v.quant)}</option>`).join('');
    const fits = Fit.contexts.filter(n => index.plan(build, s, n)?.spare >= 0);
    const max = fits.at(-1);
    const alt = index.summary([source],s).recommended;
    const key = Fit.choiceKey(source, build);
    const size = Fit.size(build);
    const rest = p ? unit(Math.abs(p.spare)) + (p.spare < 0 ? ' over' : ' spare') : '';
    const display = status === 'fits' && s.device !== 'cpu' ? 'Likely fits' :
      status === 'over' ? (s.device === 'gpu' ? 'VRAM alone' : 'Too large') : statuses[status];
    const compare = s.pins.includes(key);
    const res = s.device === 'mac' && metalState !== 'ready' ?
      `<div class="no-plan"><b>${metalState === 'loading' ? 'Loading Metal plans…' : 'Metal plans unavailable'}</b>
      <span>${metalState === 'failed' ? 'Reload or choose another memory pool.' : 'Checking the Apple M3 table.'}</span></div>` :
      p ? `<div class="numbers">
        <div><strong>${gib(p.total)}</strong> <b>GiB</b><span> / ${s.memory - s.reserve} GiB available</span></div>
        <span class="status ${status}">${icon(status === 'fits' ? 'check' : 'info')}${display} · ${rest}</span></div>
        ${bar(build,p)}` : `<div class="no-plan"><b>No ${ctxText(s.ctx)} plan for this build.</b>
          <span>The GGUF declares up to ${build.context_limit.toLocaleString('en-US')} tokens. Try a shorter context or another cache.</span></div>`;
    const fix = !p || p.spare < 0;
    const rec = fix && alt ? `<button class="suggest" data-quant="${esc(alt.build.quant)}">Try ${esc(alt.build.quant)} at ${ctxText(s.ctx)}</button>` :
      (max ? `<button class="suggest" data-ctx="${max}">${fix ? 'Try' : 'Longest fit ·'} ${ctxText(max)} context</button>` : '');
    $('result').innerHTML = `<div class="model-top row">
        <div class="title"><h2>${esc(source.name)}</h2>${publisher}</div>
        <button data-action="pin" class="outline pin" aria-label="${compare ? 'Added to comparison' : 'Compare this build'}" title="Compare this build" aria-pressed="${compare}">${icon(compare ? 'check' : 'compare')}${compare ? 'Added' : 'Compare'}</button>
      </div>
      <div class="build-info">
        <div class="quant"><select id="quant" aria-label="Quantization">${options}</select>${icon('down')}</div>
        <span>${ctxText(s.ctx)} context</span><i></i><span>${kb(s.kv)} cache</span><i class="disk-divider"></i><span>${unit(size)} on disk${build.files.length > 1 ? ' · ' + build.files.length + ' parts' : ''}</span>
      </div>
      ${res}
      ${metalDetails(build,p)}
      ${splitPlan(source)}
      <div class="result-actions">
        <button class="primary" data-action="copy" ${p ? '' : 'disabled'}>${icon('copy')}${s.device === 'gpu' && Fit.hasExperts(source) ? 'Copy auto offload' : 'Copy run command'}</button>
        <button class="outline" data-action="files">${icon('file')}Files &amp; details</button>
        ${rec}
      </div>
      <div class="related">
        ${guide ? link(guide.href,guide.text) : ''}
        ${quickCheck(source, 'Compare F16, Q8 and Q4 at up to eight context sizes')}
        <a id="add-vision" hidden></a>
        <a id="add-context-length" href="${esc(cacheLink(source,build,true))}">Find the longest chat context on CPU →</a>
        <a id="add-kv-cache" href="${esc(cacheLink(source,build))}">Compare key and value cache sizes on CPU →</a>
        <a id="add-mtp" href="${esc(mtpLink(source,build))}">Check MTP and draft files →</a>
        <a class="result-coding" href="${esc(codingLink())}">Compare coding scores on CPU →</a>
      </div>
      ${Fit.bitDepth(build.quant) < 4 ? '<p class="warning">Below four bits, quality can drop substantially. Try a smaller model at four bits or above.</p>' : ''}
      ${build.lazy_bytes ? `<p class="warning">Includes ${unit(build.lazy_bytes)} of weights that llama.cpp can read on demand. ${link(github + '#method', 'Why this matters')}</p>` : ''}`;
    visionLink();
    $('announce').textContent = `${source.name} ${build.quant} · ${display} ${p ? unit(p.total) : ''}`;
  }

  function renderMatrix(center = false) {
    const {source, build} = selection();
    const rows = showAll ? source.variants : Fit.compactRows(source, build);
    const previousX = $('grid-wrap')?.scrollLeft ?? 0;
    const columns = Fit.contexts.filter(n => n === s.ctx || source.variants.some(v => index.plan(v, s, n)));
    const grid = rows.map(v => {
      const current = v === build;
      const cells = columns.map(n => {
        const p = index.plan(v, s, n);
        if (!p) return '<td><span class="na" title="No plan at this context">—</span></td>';
        const cellText = gib(p.total, p.total < Fit.GiB ? 2 : 1);
        const hint = `${v.quant} at ${ctxText(n)} · ${gib(p.total)} GiB · ${unit(Math.abs(p.spare))} ${p.spare < 0 ? 'over' : 'spare'}`;
        const emphasis = 0.06 + Math.min(Math.max(p.spare / Fit.available(s), 0), 1) * 0.30;
        return `<td><button class="cell ${p.status}" style="--shade:${emphasis}" data-cell="${v.quant}" data-tokens="${n}"
          aria-pressed="${current && s.ctx === n}" title="${esc(hint)}" aria-label="${cellText} GiB, ${esc(hint)}">${cellText}</button></td>`;
      }).join('');
      return `<tr class="${current ? 'selected' : ''}"><th scope="row"><button data-quant="${v.quant}" title="${esc(v.files[0].path)}">${esc(v.quant)}</button></th><td class="disk">${gib(Fit.size(v),1)}</td>${cells}</tr>`;
    }).join('');
    $('matrix').innerHTML = `<div class="matrix-top row">
      <div><h2>Memory map <span>GiB</span></h2><p>Choose a cell to change the file and context.<span class="swipe"> Swipe for more.</span></p></div>
      ${source.variants.length > 9 ? `<div class="toggle" role="group" aria-label="Quantizations shown">
        <button data-all="0" aria-pressed="${!showAll}">Common</button>
        <button data-all="1" aria-pressed="${showAll}">All ${source.variants.length}</button></div>` : ''}
      </div>
      <div id="grid-wrap" tabindex="0" aria-label="Memory by context, scroll for longer contexts">
       <table class="grid"><thead><tr><th scope="col">Quant</th><th scope="col" title="Disk size, GiB">Disk</th>${columns.map(n =>
        `<th scope="col"><button data-ctx="${n}" aria-pressed="${n === s.ctx}">${ctxText(n)}</button></th>`).join('')}</tr></thead>
       <tbody>${grid}</tbody></table>
      </div>
      <div class="map-key">
        <span><i class="swatch ok"></i>Fits</span><span><i class="swatch tight"></i>Under 0.5 GiB spare</span>
        <span><i class="swatch over"></i>Over budget</span>
        <span class="method-note">${s.device === 'mac' ? 'Apple M3 · Metal' : 'CPU plan'} · text only</span>
      </div>`;
    const wrap = $('grid-wrap');
    wrap.scrollLeft = previousX;
    const selected = wrap.querySelector('thead [aria-pressed=true]');
    if (selected && center) {
      const {x, width} = wrap.getBoundingClientRect();
      const bounds = selected.getBoundingClientRect();
      if (bounds.left < x + 120 || bounds.right > x + width) wrap.scrollLeft += bounds.x - x - width / 2;
    }
  }
  function diffLink(a, b, label) {
    const page = window.OFFLINE_INDEX ? 'https://paul-cch.github.io/which-gguf/gguf-diff/' : 'gguf-diff/index.html';
    return link(page + '#' + new URLSearchParams({a, b}), label);
  }
  function otherBuild(source, build) {
    const a = Fit.choiceKey(source, build);
    const pinned = s.pins.find(k => k !== a && index.keys.get(k)?.source.name === source.name);
    if (pinned) return pinned;
    const others = source.variants.filter(v => v !== build);
    const choice = ['Q4_K_M','UD-Q4_K_XL','Q8_0','UD-Q8_K_XL'].map(q => others.find(v => v.quant === q)).find(Boolean) || others[0];
    if (choice) return Fit.choiceKey(source, choice);
    const sibling = index.models.find(m => m.name === source.name).sources.find(r => r !== source);
    return sibling && Fit.choiceKey(sibling, sibling.variants.find(v => v.quant === build.quant) || sibling.variants[0]);
  }
  function comparison() {
    $('comparison').hidden = !s.pins.length;
    if (!s.pins.length) return;
    const rows = s.pins.map(key => {
      const {source,build} = index.keys.get(key);
      const p = index.plan(build, s);
      return `<div class="compare-item"><button data-pick="${esc(key)}" class="compare-name"><b>${esc(source.name)}</b>
        <span>${esc(source.repo.split('/')[0])} · ${esc(build.quant)}</span></button>
        <b class="measure ${p?.status || ''}">${p ? unit(p.total) : '—'}</b>
        <button class="icon" data-remove="${esc(key)}" aria-label="Remove ${esc(source.name)} ${build.quant}">${icon('close')}</button></div>`;
    }).join('');
    const [a,b] = s.pins;
    const canDiff = s.pins.length === 2 && index.keys.get(a).source.name === index.keys.get(b).source.name;
    $('comparison').innerHTML = `<div class="row"><h2>Compare <span>${s.pins.length}/4</span></h2>
      <button class="quiet" data-action="unpin-all">Clear</button></div>
      <p>${ctxText(s.ctx)} context · ${kb(s.kv)} cache · ${s.memory - s.reserve} GiB available. ${s.pins.length === 1 ? 'Pick another model or file and add it here.' : 'Change the setup to compare all rows.'}</p>${rows}
      ${canDiff ? `<p>${diffLink(a, b, 'Compare tensor formats and file sizes')}</p>` : ''}`;
  }
  function render(center = false, updateAddress = true) {
    const focus = document.activeElement;
    let selector = '';
    if (focus?.matches('#quant,#publisher')) selector = '#' + focus.id;
    if (focus?.matches('[data-cell]')) selector = '.cell[aria-pressed=true]';
    if (focus?.matches('[data-ctx]')) selector = 'thead [aria-pressed=true]';
    if (focus?.matches('[data-repo]')) selector = '.model[aria-current=true]';
    if (focus?.matches('[data-all]')) selector = '[data-all][aria-pressed=true]';
    if (focus?.matches('[data-action=pin]')) selector = '[data-action=pin]';
    $('hub-arrival').hidden = true;
    controls();
    renderModels();
    renderResult();
    comparison();
    renderMatrix(center);
    if (selector) document.querySelector(selector)?.focus({preventScroll:true});
    if (!updateAddress) return;
    try { history.replaceState(null, '', '#' + Fit.encode(s)); } catch { /* Embedded read-only URL */ }
  }
  function chooseRepository(repo, quant = '') {
    const source = index.repos.get(repo);
    if (!source) return;
    if (s.repo !== repo) showAll = false;
    s.repo = repo;
    s.quant = source.variants.find(v => v.quant === quant)?.quant ?? index.choose(source, s).quant;
    render(true);
  }
  function updateNumber(key, value) {
    const oldMemory = s.memory;
    const auto = s.reserve === Fit.reserveFor(s.device, s.memory);
    s[key] = Fit.parseNum(value, s[key], key === 'memory' ? 1 : 0, key === 'memory' ? 2048 : s.memory - 0.25);
    if (s.memory !== oldMemory) {
      s.reserve = auto ? Fit.reserveFor(s.device, s.memory) : Math.min(s.reserve, s.memory - 0.25);
    }
    render();
  }
  function step(key, direction) {
    const sizes = [1,2,3,4,6,8,10,12,16,18,20,24,32,36,40,48,64,80,96,128,192,256,384,512,768,1024,1536,2048];
    const next = direction === 1 ? sizes.find(v => v > s.memory) : sizes.filter(v => v < s.memory).at(-1);
    updateNumber(key, key === 'reserve' ? s.reserve + direction * 0.5 : next ?? s.memory);
  }
  async function tensorDetails(event, source, build) {
    const area = event.target.querySelector('div');
    if (!event.target.open || area.dataset.done) return;
    area.textContent = 'Reading the tensor index…';
    try {
      types ??= window.OFFLINE_TYPES || (await getJSON(['./tensor-types.json']));
      const {rows,bytes,count,overhead} = Fit.tensorSummary(types,source,build);
      const entries = rows.map(([type,n,,howMany]) => {
        const share = 100*n/bytes;
        const label = share < 0.1 ? '&lt;0.1%' : share.toFixed(1)+'%';
        const amount = n < 104858 ? (n/1024).toFixed(1)+' KiB' : unit(n);
        return `<tr><th scope="row">${esc(type)}</th><td>${howMany}</td><td>${amount}</td>
          <td><span style="--pct:${share}%">${label}</span></td></tr>`;
      });
      area.innerHTML = `<p>${count.toLocaleString('en-US')} tensors in ${rows.length} storage ${rows.length === 1 ? 'type' : 'types'}.
        Shares use the bytes on disk, excluding ${overhead.toLocaleString('en-US')} bytes of headers and padding.</p>
        <table><thead><tr><th scope="col">Type</th><th scope="col">Count</th><th scope="col">Size</th><th scope="col">Share</th></tr></thead>
        <tbody>${entries.join('')}</tbody></table>
        <p>${link('https://paul-cch.github.io/which-gguf/qwen4-gguf-sizes/', 'Why two Q8_0 downloads differ by 10 GiB')}</p>`;
      area.dataset.done = 'true';
    } catch {
      area.innerHTML = link(dataset + '/viewer/tensor_types/train', 'View the tensor table on Hugging Face');
    }
  }
  function fileDialog() {
    const {source,build} = selection();
    const p = index.plan(build, s);
    const other = otherBuild(source, build);
    const alternative = index.keys.get(other);
    const repoUrl = base + '/' + source.repo;
    const reuse = Fit.tableGuide(source, build);
    const files = build.files.map(file => `<div class="download">
      ${link(repoUrl + '/blob/' + source.revision + '/' + file.path, file.path)}
      <span>${unit(file.bytes)}</span><code>SHA-256 · ${esc(file.sha256)}</code></div>`).join('');
    const warnings = [];
    if (!p) warnings.push('No plan for this context and cache. Choose a different configuration.');
    if (p?.spare < 0) warnings.push(s.device === 'gpu' ?
      'The estimate exceeds VRAM alone. You may be able to split the model across RAM and VRAM.' :
      'This exceeds your budget. A smaller file or context may fit.');
    if (build.files.length > 1) warnings.push('The command needs all ' + build.files.length + ' parts. llama.cpp resolves the other parts from the first filename.');
    if (s.device === 'mac' && p) warnings.push('The reference used Apple M3 with llama.cpp b' + p.version +
      ' and two CPU threads. Check for MTL0 with llama-cli --list-devices. Allow room for macOS and runtime overhead.');
    if (s.device === 'gpu') warnings.push('Automatic GPU offload can use system RAM. Check the startup report on your hardware.');
    openDialog('Files & command', `<p>${link(repoUrl, source.repo)} · ${esc(build.quant)}</p>
      ${warnings.map(t => `<p class="notice">${esc(t)}</p>`).join('')}
      ${reuse ? `<p>${link(reuse, 'Already have a table? Check which part you can skip with --ple')}</p>` : ''}
      ${p ? `<div class="toggle command-type"><button data-pinned="0" aria-pressed="${!pinned}">Latest file</button><button data-pinned="1" aria-pressed="${pinned}">Pinned revision</button></div>
      <pre><code>${esc(Fit.command(source, build, s, pinned))}</code></pre>
      <button class="primary" data-action="copy-detail">${icon('copy')}Copy command</button>
      <p>${pinned ? 'Requires the Hugging Face CLI and a recent llama.cpp. This downloads the indexed revision.' :
        'Requires a recent llama.cpp. The publisher can replace a file on the main branch. Choose Pinned revision for the exact snapshot.'} ${link('https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md', 'Installation')}</p>` : ''}
      <p>${link(deviceUrl(), 'Plan on your own hardware before downloading')}</p>
      ${p && s.device === 'cpu' ? `<details class="hf-check"><summary>Check this plan in your terminal</summary>
      <p>Install the ${link('https://github.com/paul-cch/hf-gguf#install', 'hf gguf extension')} once. This command checks RAM without downloading weights. Add <code>--cached</code> to check for a complete local copy or <code>--keep-free 20</code> to check that the download leaves 20 GiB free on the cache drive.</p>
      <code id="hf-plan">${esc(Fit.hfCheck(s))}</code>
      <button class="outline" data-action="copy-hf">Copy check command</button></details>` : ''}
      <h3>${build.files.length} file${build.files.length > 1 ? 's' : ''} · ${unit(Fit.size(build))} total</h3>${files}
      ${alternative ? `<p>${diffLink(Fit.choiceKey(source, build), other, 'Compare tensors with ' + alternative.source.repo.split('/')[0] + ' / ' + alternative.build.quant)}</p>` : ''}
      <details id="mix"><summary>Which tensor types are in this build?</summary><div role="status"></div></details>
      <h3>Source</h3>
      <p>Revision ${link(repoUrl + '/tree/' + source.revision, source.revision.slice(0,10))} · License tag ${esc(source.license || 'missing')}. Check the publisher’s terms before use.</p>
      <p>${esc(build.architecture)} · ${build.layers} layers · up to ${build.context_limit.toLocaleString('en-US')} tokens declared. Text only. Vision projector and draft weights are excluded.</p>
      ${p?.version ? `<p>Apple M3 · ${unit(p.metal)} Metal + ${unit(p.host)} host + 2 MiB rounding allowance.
      ${unit(p.total)} planned for one sequence.</p>` : p ? `<p>The plan includes ${unit(build.repacked_bytes)} in CPU repacking buffers and ${unit(build.lazy_bytes)} of weights eligible for on-demand reads. These amounts are already in the weight total.</p>` : ''}`);
    $('mix').ontoggle = event => tensorDetails(event, source, build);
  }
  function methodDialog() {
    openDialog('How the estimates work', `<p>Set the memory your computer has, then keep room for other apps. Choose a model and read across the grid. Each cell shows the memory llama.cpp plans for that file and context.</p>
    <h3>Why disk size is different</h3><p>Weights are only one part of the footprint. A longer conversation grows the context buffers. The runner also needs working space for computations. One GiB is 1,073,741,824 bytes and 1K tokens here means 1,024 tokens.</p>
    <p>We add the model, context and compute allocations for one text sequence. The amount kept free comes out of your budget. “Tight” means less than 0.5 GiB is left after that deduction.</p>
    <p>For images, use the <a href="vision.html">vision calculator</a>. It includes the matching image encoder and any change in text buffers needed for image input.</p>
    <h3>What runs on your machine</h3><p>Each row comes from llama.cpp using the GGUF headers. Batch size is 512, microbatch 128, and Flash Attention is on. The plans count buffers for one text sequence. The operating system can read some weights on demand.</p>
    <p><b>Apple silicon.</b> We requested all eligible layers on Metal with an Apple M3. We add the two whole-MiB totals for Metal and host, then allow 2 MiB for rounding. We used llama.cpp b13368 for 2,177 builds and b13638 for eight NemoChonk builds. ${link(github + '/tree/main/tools/metal', 'See the method')}</p>
    <p><b>Peak memory varies.</b> The planner excludes runtime overhead and other apps. GPU mode compares CPU plans with VRAM as a rough estimate. CUDA and partial offload can allocate memory differently.</p>
    <h3>Choosing a quantization</h3><p>The picker looks for a common four-bit file within budget. If none fits, it considers other options. Files under four bits can lose quality. The grid compares memory, without scoring speed or accuracy.</p>
    <p>The model list groups matching names across publishers. Popular order uses the most downloaded indexed repository for each name at snapshot time. The index is curated and incomplete.</p>
    <h3>Reproduce a result</h3><p>Open <b>Files &amp; details</b> for exact revisions and file hashes. ${link(dataset, 'Download the table')} or ${link(github + '#method', 'inspect the method and six CPU runs')}.</p>
    <p>Calculations and searches stay in this tab. The app reads a public data file from the Hugging Face Hub and has no trackers.</p>`);
  }

  function shortcut() {
    const target = HubLink.target(s);
    const bookmark = HubLink.bookmark(s);
    const sample = 'https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B';
    openDialog('Check a model from Hugging Face', `
      <p>Drag this button to your bookmarks bar. On a public Hugging Face model or GGUF file page, click the bookmark to check it here in a new tab.</p>
      <div class="bookmark-box">
        <a draggable="true" class="primary" id="hf-bookmark" href="${esc(bookmark)}">${icon('link')}Will it fit?</a>
        <span>${s.memory} GiB ${deviceName()} · keep ${s.reserve} GiB free<br>${ctxText(s.ctx)} context · ${kb(s.kv)} cache</span>
      </div>
      <p>Change the settings on the main page before saving the bookmark. It keeps those settings and leaves out your search and comparisons.</p>
      <p><a id="bookmark-demo" href="#${esc(target.split('#')[1]+encodeURIComponent(sample))}">Try it on the Glimmer model card</a></p>
      <p>Want to stay on the model page? ${link(github + '/tree/gguf-quick-v1.0.0/tools/quick#browser-popup','Install the offline Chromium popup')}.</p>
      <details class="bookmark-help"><summary>How it works and what it shares</summary>
        <p>This short bookmark runs only on Hugging Face. It puts the page address after the # in a Which GGUF link. It drops the query and fragment. It reads no page content or local files. Use public model links only.</p>
        <p>The picker checks its saved index. A link to a specific GGUF opens that build, even if it is too large. A model card can suggest a conversion. If the file or revision is missing, you can choose to look it up.</p>
        <pre tabindex="0" aria-label="Bookmark source code">${esc(bookmark)}</pre>
        <button type="button" class="outline" id="copy-bookmark">Copy bookmark code</button>
      </details>
      <details class="bookmark-help"><summary>Use the address bar instead</summary>
        <p>Add a custom site search in your browser. Name it <b>Which GGUF</b>, choose a keyword such as <b>fit</b> and use this URL. Then type the keyword and paste a public model link or owner/repository.</p>
        <pre tabindex="0" aria-label="Site search URL">${esc(target)}%s</pre>
        <button type="button" class="outline" id="copy-search">Copy site search URL</button>
      </details>`);
    $('hf-bookmark').onclick = e => {
      e.preventDefault();
      toast('Drag this button to your bookmarks bar, or try the example below.');
    };
    $('copy-bookmark').onclick = () => copy(bookmark,'Bookmark code copied');
    $('copy-search').onclick = () => copy(target+'%s','Site search URL copied');
  }

  async function fromAddress() {
    const hash = location.hash;
    if (hash === '#guides') {
      if ($('dialog').open) $('dialog').close();
      if (!s) {
        s = index.decode('');
        render(false, false);
      }
      // Loading the picker moves the directory below the new memory grid.
      $('guides').scrollIntoView({block:'start'});
      return;
    }
    if (hash==='#shortcut') {
      if (!s) s = index.decode('');
      render();
      shortcut();
      return;
    }
    const params = new URLSearchParams(hash.slice(1));
    if (new URLSearchParams((hash || location.search).slice(1)).get('device') === 'mac') {
      await loadMetal();
      if (location.hash !== hash) return;
    }
    s = index.decode(hash || location.search);
    if ($('dialog').open) $('dialog').close();
    if (!params.has('open')) {
      render(true);
      const scope = params.get('card');
      if (['file','repo','compare'].includes(scope)) {
        const exact = params.get('repo') === s.repo && (!params.has('quant') || params.get('quant') === s.quant);
        const pins = params.getAll('pin');
        if (exact && (scope !== 'compare' || (s.pins.length >= 2 && pins.length === s.pins.length))) {
          cardDialog(scope);
        } else {
          openDialog('Check the model selection', '<p>This link could not be matched to the saved builds. Choose the files, then use <b>Share → Model card</b> to make a new table.</p>');
        }
      }
      return;
    }
    let choice;
    try {
      choice = HubLink.resolve(index,s,params.get('open'),GGUFInput);
    } catch {
      render();
      openDialog('Check the model link', '<p>Use a public Hugging Face model page, a GGUF file link or an owner/repository name. The current link does not identify a model.</p>');
      return;
    }
    const {query,kind,source,build} = choice;
    if (kind==='inspect') {
      render();
      const guides = relatedGuides(query);
      openDialog('Outside this snapshot', `
        <p class="hub-path">${esc(query.repo)} · ${esc(query.revision)}${query.path || query.folder ? '<br>'+esc(query.path || query.folder) : ''}</p>
        <p>The index has no unique match for this ${query.path ? 'file' : query.folder ? 'folder' : 'repository'} at that revision. The inspector can check the public repository for GGUF files when you choose <b>Find files</b>.</p>
        <p><a class="primary" id="open-inspector" href="${esc(inspectorLink(query))}">Continue in the inspector ${icon('up')}</a></p>
        ${sizeButton(query)}
        ${guides.map(g=>'<p>Related guide · '+link(g.href,g.text)+'</p>').join('')}`);
      return;
    }
    s.repo = source.repo;
    s.quant = build.quant;
    showAll = false;
    searchReset();
    render(true);
    const plan = index.plan(build,s);
    const group = kind==='repo' ? 'this repository' :
      choice.publishers+' indexed '+(choice.publishers===1?'publisher':'publishers')+' for '+query.repo;
    const message = kind==='file' ? 'Matched the exact filename' :
      kind==='folder' ? 'Matched the only build in this folder' :
      !plan ? 'No plan for this context in '+group :
      plan.spare<0 ? 'The smallest plan from '+group+' is '+unit(-plan.spare)+' over budget' :
      'Suggested a build from '+group;
    const note = $('hub-arrival');
    note.innerHTML = `<span><b>${esc(message)}.</b> ${esc(source.repo)} · ${esc(build.quant)} · snapshot ${index.data.snapshot}.
      ${query.revision==='main' ? 'The live files may have changed.' : ''}</span>
      <button class="text-btn" type="button" data-action="shortcut">Save a shortcut</button>`;
    note.hidden = false;
    note.tabIndex = -1;
    note.focus({preventScroll:true});
    window.scrollTo(0,0);
  }

  function shareDialog() {
    const {source, build} = selection();
    const p = index.plan(build,s);
    const compare = s.pins.length >= 2;
    const subject = compare ? s.pins.length + ' compared builds' : esc(source.name) + ' · ' + esc(build.quant);
    openDialog('Share this setup', `<p>${subject} · ${ctxText(s.ctx)} context · ${s.memory} GiB ${deviceName()}.</p>
      <p>The link includes your memory settings, model, file and comparison list. It leaves out your search.</p>
      <p><button class="text-btn" data-action="shortcut">Save a Hugging Face bookmark with these settings</button></p>
      <input id="share-link" aria-label="Share link" readonly value="${esc(shareUrl())}">
      <div class="share-actions"><button class="primary" data-action="link">${icon('link')}Copy link</button>
      ${p || compare ? `<button class="outline" data-action="image">${icon('save')}Save PNG</button>` : ''}
      <button class="outline" data-action="card">Model card</button></div>
      ${!compare && p && s.device !== 'gpu' ? '<p>' + quickCheck(source, 'Embed the memory table for this file') + '</p>' : ''}
      <p class="card-hint">Use <b>Model card</b> for a Markdown memory table or a badge.</p>
      ${p || compare ? '<canvas width="1200" height="630" id="card-image" aria-label="Preview of the exported memory estimate"></canvas>' : ''}
      <p>${link(space, 'Open the project on Hugging Face')}</p>`);
    if (compare) drawComparison();
    else if (p) drawCard(source, build, p);
  }
  function cardDialog(scope) {
    const {source,build} = selection();
    const count = source.variants.length;
    const sizes = [
      ['file', 'This build · ' + build.quant],
      ...(s.pins.length > 1 ? [['compare', s.pins.length + ' compared builds']] : []),
      ['repo', 'All ' + count + ' indexed build' + (count === 1 ? '' : 's') + ' in this repo']
    ];
    openDialog('Memory table for a model card', `
      <label class="table-scope" for="card-scope">Include
        <select id="card-scope">${sizes.map(([value,name]) =>
          `<option value="${value}"${value === scope ? ' selected' : ''}>${esc(name)}</option>`).join('')}</select>
      </label>
      ${s.device === 'gpu' ? '<p class="notice">The grid uses CPU buffers in GPU mode. This table shows CPU RAM only.</p>' : ''}
      <div id="card-output"></div>
      <div class="card-links"><button class="text-btn" data-action="share">Back to share</button>
        <button class="text-btn" data-action="badge">Copy Markdown badge</button></div>
      <p class="card-hint">The badge links to your current setup, including your budget.</p>`);
    const select = $('card-scope');
    const renderTable = () => {
      const t = MemoryCard.indexed(index,s,select.value);
      const wide = t && (t.headers.length > 5 || t.rows.some(row => row.cells.some(cell => cell.length > 5)));
      if (!t) {
        $('card-output').innerHTML = '<p role="status">No memory plans are available for this selection. Try another build or device.</p>';
        return;
      }
      $('card-output').innerHTML = `<div class="table-preview">
        <p><b>${esc(t.title)}</b>${t.repo ? '<br>' + esc(t.repo) : ''}</p>
        <div class="table-scroll${wide ? ' wide' : ''}" tabindex="0" role="region" aria-label="Memory table preview">
          <table aria-label="${esc(t.title)}"><thead><tr>${t.headers.map(h => `<th scope="col">${esc(h)}</th>`).join('')}</tr></thead>
          <tbody>${t.rows.map(row => `<tr><th scope="row"><a href="${esc(row.file)}" target="_blank" rel="noopener">${esc(row.label)}</a>${row.parts > 1 ? ' (' + row.parts + ' parts)' : ''}</th>
          ${row.cells.map((cell,i) => `<td data-heading="${esc(t.headers[i+1])}">${esc(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table>
        </div><p>${esc(t.note)} ${link(t.url,'Change the settings in Which GGUF?')}</p>
      </div>
      <div class="share-actions"><button class="primary" id="copy-table">${icon('copy')}Copy Markdown</button>
        <button class="outline" id="save-table">${icon('save')}Save .md</button></div>
      <p class="card-hint" role="status">${t.rows.length === 1 ? 'One build' : t.rows.length + ' builds'} · File links use the checked revisions. The table leaves out your budget and search.</p>
      <details class="table-source"><summary>Show Markdown</summary><textarea aria-label="Markdown source" id="card-markdown" readonly></textarea></details>`;
      $('card-markdown').value = t.markdown;
      $('copy-table').onclick = () => copy(t.markdown,'Memory table copied');
      $('save-table').onclick = () => {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(new Blob([t.markdown + '\n'], {type:'text/markdown;charset=utf-8'}));
        a.download = 'gguf-memory.md';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href),1000);
      };
    };
    select.onchange = renderTable;
    renderTable();
    select.focus({preventScroll:true});
  }
  function drawComparison() {
    const g = $('card-image').getContext('2d');
    const label = (value, x, y, font, fill, width = 1070, align = 'left') => {
      g.fillStyle = fill; g.font = font; g.textAlign = align;
      g.fillText(value, x, y, width);
    };
    const rows = s.pins.map(key => {
      const {source, build} = index.keys.get(key);
      return {source, build, plan: index.plan(build, s)};
    });
    const available = Fit.available(s);
    const scale = Math.max(available, ...rows.map(row => row.plan?.total ?? 0));
    g.fillStyle = '#113a36'; g.fillRect(0,0,1200,630);
    label('Which GGUF?',60,76,'750 45px Inter, sans-serif','#d0f675');
    label(ctxText(s.ctx) + ' context  /  ' + kb(s.kv) + ' cache  /  ' + gib(available) + ' GiB available',
      1140,76,'500 25px Plex, monospace','#bcdbd2',705,'right');
    const spacing = 402 / rows.length;
    rows.forEach(({source,build,plan}, i) => {
      const y = 124 + spacing * (i + 0.5);
      label(source.name,60,y-8,'680 34px Inter, sans-serif','#ffffff',438);
      label(source.repo.split('/')[0] + ' · ' + build.quant + ' · ' + unit(Fit.size(build)) + ' file',
        60,y + 25,'500 21px Inter, sans-serif','#bcdbd2',437);
      const shade = !plan ? '#bcdbd2' : plan.spare < 0 ? '#ffc682' : '#d0f675';
      g.fillStyle = '#315550'; g.fillRect(520,y-18,397,32);
      if (plan) { g.fillStyle = shade; g.fillRect(520,y-18,397 * plan.total / scale,32); }
      g.fillStyle = '#fff'; g.fillRect(520 + 397 * available / scale - 2,y-25,3,46);
      label(plan ? unit(plan.total) : 'No plan',1140,y+10,'700 34px Inter, sans-serif',shade,203,'right');
    });
    label((s.device === 'cpu' ? 'CPU plan' : s.device === 'mac' ? 'Apple M3 · Metal' : 'Rough VRAM estimate from CPU plans') + ' · ' + index.data.snapshot,
      60,581,'500 22px Inter, sans-serif','#bcdbd2',525);
    label('huggingface.co/spaces/paulccg/which-gguf',1140,581,'500 21px Plex, monospace','#bcdbd2',546,'right');
  }
  function drawCard(source, build, p) {
    const g = $('card-image').getContext('2d');
    const text = (value, x, y, font, fill, max = 1070) => {
      g.fillStyle = fill; g.font = font;
      g.fillText(value, x, y, max);
    };
    g.fillStyle = '#113a36'; g.fillRect(0,0,1200,630);
    text('Which GGUF?', 64,82,'750 39px Inter, sans-serif','#d0f675');
    g.textAlign = 'right';
    text((p.version ? 'Apple M3 · b' + p.version : 'CPU memory plan') + '   /   ' + index.data.snapshot,1136,80,'500 23px Plex, monospace','#bcdbd2');
    g.textAlign = 'left';
    text(source.name,64,181,'720 64px Inter, sans-serif','#fff');
    text(source.repo.split('/')[0] + '   /   ' + build.quant + '   /   ' + ctxText(s.ctx) + ' context   /   ' + kb(s.kv) + ' cache',
      64,235,'500 27px Plex, monospace','#bcdbd2');
    text(gib(p.total) + ' GiB',64,348,'650 75px Inter, sans-serif','#fff',485);
    g.textAlign = 'right';
    text((p.spare < 0 ? 'Over by ' : 'Spare ') + unit(Math.abs(p.spare)),1136,345,'650 43px Inter, sans-serif',
      p.spare < 0 ? '#ffc682' : '#d0f675',540);
    g.textAlign = 'left';
    const {segments,scale} = budgetSegments(build,p);
    const palette = ['#d0f675','#37d6b3','#ffc17e',...(p.rounding ? ['#d4bbff'] : []),'#91a3ae','#315550'];
    const step = 1070 / segments.length;
    let x = 64;
    segments.forEach(([key,label,amount],i) => {
      const w = amount/scale * 1072;
      if (w > 0) { g.fillStyle = palette[i]; g.fillRect(x,392,Math.max(w - 3, 1),42); }
      x += w;
      g.fillStyle = palette[i]; g.fillRect(65 + i*step,468,14,14);
      text(label,87 + i*step,483,'500 21px Inter, sans-serif','#cbe3dc');
      text(unit(amount),65 + i*step,522,'600 24px Inter, sans-serif','#fbfffe');
    });
    text(s.memory + ' GiB ' + deviceName() + (s.device === 'gpu' ? ' · rough estimate' : ' · estimate'),64,590,'500 23px Inter, sans-serif','#bcdbd2',470);
    g.textAlign = 'right';
    text('huggingface.co/spaces/paulccg/which-gguf',1136,590,'500 21px Plex, monospace','#bcdbd2',575);
  }
  function showBrowser(show) {
    const mobile = window.matchMedia('(max-width: 860px)').matches;
    $('browser').classList.toggle('open', show && mobile);
    document.body.classList.toggle('browsing', show && mobile);
    for (const el of document.querySelectorAll('header,.setup,#hub-arrival,.mobile-search,.right,.guides,footer')) el.inert = show && mobile;
    if (show) $('query').focus();
    else if (mobile) document.querySelector('[data-action="browse"]').focus({preventScroll:true});
  }
  function searchReset() {
    $('query').value = '';
    filter = 'all';
    document.querySelectorAll('[data-filter]').forEach(b => b.setAttribute('aria-pressed', b.dataset.filter === filter));
    renderModels();
    $('models').scrollTop = 0;
  }
  function pickFromSearch(repo, quant) {
    chooseRepository(repo, quant);
    showBrowser(false);
    if (window.matchMedia('(max-width:860px)').matches) $('result').scrollIntoView({block:'nearest'});
  }
  function handleAction(action) {
    const {source, build} = index ? selection() : {};
    switch (action) {
      case 'method': methodDialog(); break;
      case 'guides':
        $('guides').scrollIntoView({block:'start'});
        $('guide-filter').focus({preventScroll:true});
        break;
      case 'close': $('dialog').close(); break;
      case 'reserve': openDialog('How much should I keep free?', '<p>Set aside room for the runtime, display, operating system and other apps that use this memory pool. The defaults are starting points. Adjust them if your machine is already busy.</p><p>For example, 16 GiB with 3 GiB kept free leaves 13 GiB for the model, context and compute buffers. Even a plan under budget can run out of memory.</p>'); break;
      case 'cache': openDialog('What does the KV cache do?', '<p>The key and value cache keeps information from previous tokens. A longer context usually needs a larger cache. The context column also includes recurrent state where applicable.</p><p><b>F16</b> is the baseline. <b>Q8</b> and <b>Q4</b> request q8_0 and q4_0 for both keys and values. These settings affect memory and sometimes accuracy. Savings depend on the architecture and backend. Keep the weights fixed to compare.</p>'); break;
      case 'files': pinned = false; fileDialog(); break;
      case 'copy': if (index.plan(build, s)?.spare < 0) { pinned = false; fileDialog(); } else copy(Fit.command(source, build, s), 'Run command copied'); break;
      case 'copy-detail': copy(Fit.command(source,build,s,pinned), 'Command copied'); break;
      case 'copy-hf': copy(Fit.hfCheck(s), 'Check command copied'); break;
      case 'shortcut': shortcut(); break;
      case 'share': shareDialog(); break;
      case 'card': cardDialog(s.pins.length >= 2 ? 'compare' : 'file'); break;
      case 'link': copy(shareUrl(), 'Setup link copied'); break;
      case 'badge': copy(Fit.badge(shareUrl()), 'Markdown badge copied'); break;
      case 'image': {
        const a = document.createElement('a');
        a.download = s.pins.length >= 2 ? 'which-gguf-comparison.png' : 'which-gguf-' + source.name + '-' + build.quant + '.png';
        a.href = $('card-image').toDataURL('image/png'); a.click(); break;
      }
      case 'pin': {
        const key = Fit.choiceKey(source,build);
        if (s.pins.includes(key)) s.pins = s.pins.filter(k => k !== key);
        else if (s.pins.length >= 4) return toast('Remove a build to compare another one.');
        else s.pins.push(key);
        render(); break;
      }
      case 'unpin-all': s.pins = []; render(); break;
      case 'reset-search': searchReset(); break;
      case 'browse': showBrowser(true); break;
      case 'close-browser': showBrowser(false); break;
    }
  }
  document.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button || button.disabled) return;
    const d = button.dataset;
    if (d.action) return handleAction(d.action);
    if (!index) return;
    if (d.sizes) return showSizes(JSON.parse(d.sizes));
    if (d.sha) return copy(d.sha,'SHA-256 copied');
    if (d.repo) return pickFromSearch(d.repo,d.exact);
    if (d.step) return step(d.step, Number(d.delta));
    if (d.filter) {
      filter = d.filter;
      document.querySelectorAll('[data-filter]').forEach(b => b.setAttribute('aria-pressed', b.dataset.filter === filter));
      renderModels(); $('models').scrollTop = 0; return;
    }
    if (d.pinned) { pinned = d.pinned === '1'; fileDialog(); return; }
    if (d.pick) {
      const {source,build} = index.keys.get(d.pick);
      chooseRepository(source.repo, build.quant); return;
    }
    if (d.remove) s.pins = s.pins.filter(k => k !== d.remove);
    if (d.kv) s.kv = d.kv;
    if (d.ctx) s.ctx = Number(d.ctx);
    if (d.quant) s.quant = d.quant;
    if (d.all) showAll = d.all === '1';
    if (d.cell) { s.ctx = Number(d.tokens); s.quant = d.cell; }
    render(Boolean(d.ctx || d.cell));
  });
  document.addEventListener('change', event => {
    const {id, value} = event.target;
    if (!index) return;
    switch (id) {
      case 'device':
        s.device = value; s.reserve = Fit.reserveFor(value,s.memory);
        if (value === 'mac' && metalState !== 'ready') {
          loadMetal().then(() => { if (s.device === 'mac') render(true); });
        }
        render(); break;
      case 'ctx': s.ctx = Number(value); render(true); break;
      case 'quant': s.quant = value; render(true); break;
      case 'publisher': chooseRepository(value,s.quant); break;
      case 'memory': case 'reserve': updateNumber(id, value); break;
      case 'sort': renderModels(); $('models').scrollTop = 0; break;
    }
  });
  $('query').addEventListener('input', event => {
    const field = event.target;
    // Keep URL parameters out of the input, links and browser history.
    if (/^\s*https:\/\/(?:(?:www\.)?huggingface\.co|hf\.co)\//i.test(field.value)) {
      const address = field.value.split(/[?#]/,1)[0];
      if (address!==field.value) field.value = address;
    }
    renderModels();
    $('models').scrollTop = 0;
    if (event.inputType==='insertFromPaste') {
      const choice = HubLink.search(index,s,field.value,GGUFInput);
      if (['file','folder','label'].includes(choice?.kind) || choice?.matches?.length===1) {
        $('models').querySelector('[data-exact]')?.click();
      }
    }
  });
  // Keep the guide directory usable even if the calculator index is unavailable.
  function filterGuides() {
    const clean = text => text.toLowerCase().replace(/[^a-z0-9]+/g, ' ');
    const words = clean($('guide-filter').value).split(' ').filter(Boolean);
    let count = 0;
    for (const section of document.querySelectorAll('.guide-list section')) {
      const before = count;
      for (const row of section.querySelectorAll('p')) {
        const name = clean([row.textContent, row.dataset.terms].join(' '));
        row.hidden = !words.every(word => name.includes(word));
        if (!row.hidden) count++;
      }
      section.hidden = count === before;
    }
    $('guide-total').textContent = count + (count === 1 ? ' link' : ' links');
    $('guide-empty').hidden = count !== 0;
  }
  if ($('guide-filter')) {
    $('go-guides').hidden = $('guide-search').hidden = false;
    $('guide-filter').addEventListener('input', filterGuides);
    filterGuides();
  }
  $('dialog').addEventListener('click', e => {
    if (e.target !== $('dialog')) return;
    const r = e.target.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) $('dialog').close();
  });
  document.addEventListener('keydown', e => {
    if (!index || $('dialog').open) return;
    if (e.key === 'Escape' && $('browser').classList.contains('open')) showBrowser(false);
    if (e.key === 'Enter' && e.target === $('query') && !e.isComposing) {
      e.preventDefault();
      const matches = $('models').querySelectorAll('[data-repo]');
      const target = matches[0] ?? $('models').querySelector('.empty a,.size-option button');
      target?.focus();
      if (matches.length===1 || (matches.length && !target.dataset.exact)) target.click();
    }
    if ((e.key === '/' && !['INPUT','SELECT'].includes(e.target.tagName)) || ((e.ctrlKey || e.metaKey) && e.key === 'k')) {
      e.preventDefault(); showBrowser(true); $('query').select();
    }
  });
  window.matchMedia('(max-width: 860px)').addEventListener('change', () => showBrowser(false));
  window.addEventListener('hashchange', () => { if (index) fromAddress(); });

  async function getJSON(urls, read = x => x, binary = false) {
    for (const url of urls) {
      try {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 6500);
        try {
          const r = await fetch(url, {signal: controller.signal, credentials:'omit', cache:'force-cache'});
          if (r.ok) return await read(binary ? r : await r.json());
        } finally { clearTimeout(timer); }
      } catch { /* Continue to the static copy. */ }
    }
    throw Error('Index unavailable');
  }
  async function boot() {
    const remote = dataset + '/resolve/' + snapshot + '/catalog.json';
    // Keep a same-release fallback for restricted networks and Hub outages.
    index = window.OFFLINE_INDEX ? Fit.catalog(window.OFFLINE_INDEX) :
      await getJSON([remote, './catalog.json'],Fit.catalog);
    const example = index.decode('repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=f16&device=cpu&pin=unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M&pin=unsloth/Qwen3.5-4B-GGUF:Q4_K_M');
    $('example').href = '#' + Fit.encode(example);
    $('example').addEventListener('click', e => {
      e.preventDefault();
      if (s.pins.length && s.pins.join() !== example.pins.join()) {
        openDialog('Compare two 4B models', '<p>The example uses 16 GiB of RAM, a 3 GiB reserve and 128K context. Your current comparison stays here.</p>' + link(shareBase + '#' + Fit.encode(example), 'Open the comparison in a new tab'));
        return;
      }
      s = {...example, pins:[...example.pins]}; searchReset(); render(true);
      $('result').scrollIntoView({block:'start'});
    });
    $('ctx').innerHTML = Fit.contexts.map(n => `<option value="${n}">${ctxText(n)} tokens</option>`).join('');
    if (new URLSearchParams((location.hash || location.search).slice(1)).get('device') === 'mac') await loadMetal();
    $('loading').hidden = true; $('tool').hidden = false; $('share').disabled = false;
    const c = index.data.counts;
    $('snapshot').textContent = `${c.builds.toLocaleString('en-US')} GGUF builds · ${c.plans.toLocaleString('en-US')} plans · ${index.data.snapshot}`;
    await fromAddress();
    loadProjectors().catch(() => { /* The text picker works without the vision index. */ });
  }
  boot().catch(() => {
    $('loading').hidden = false;
    $('loading').innerHTML = 'Could not load the index. <a href="./">Try again</a> or ' + link(dataset, 'open the table') + '.';
  });
})();
