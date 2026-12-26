/* Address lookup, keyboard navigation and copy actions for the same three surfaces. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const surface = document.documentElement.dataset.surface;
  const popup = surface === 'popup';
  const storageKey = 'ggufHardware1';
  const setup = {...Quick.base};
  const sourceNames = {
    example:'Example', base:'GGUF conversion', repo:'Example build', file:'File match',
    folder:'Folder match', shared:'Shared plan', label:'Build match', filename:'Filename match', picked:'Chosen build'
  };
  const kvLabel = kv => kv.toUpperCase();
  const number = bytes => Number(Quick.gib(bytes));
  const cacheLabel = () => Quick.ctxLabel(setup.ctx) + ' · ' + kvLabel(setup.kv);
  let index, metal, choice, card, timer;
  function element(tag, value) {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = value;
    return node;
  }
  function message(id, text) {
    $(id).textContent = text;
    $(id).hidden = !text;
  }
  const link = (a, url, title) => {
    a.href = url;
    a.textContent = title;
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
    return a;
  };
  function announce(text) {
    clearTimeout(timer);
    message('toast',text);
    timer = setTimeout(()=>message('toast',''),2200);
  }
  function hardware() {
    return {device:$('device').value, memory:$('memory').valueAsNumber, reserve:$('reserve').valueAsNumber};
  }
  function save() {
    if (!popup || !Quick.valid(setup)) return;
    try {
      if ($('remember').checked) {
        localStorage.setItem(storageKey,JSON.stringify(Quick.hardware(setup)));
        $('save-status').textContent = 'Only these three settings are saved in this browser.';
      } else {
        localStorage.removeItem(storageKey);
        $('save-status').textContent = 'Settings cleared.';
      }
    } catch { $('save-status').textContent = 'Storage unavailable. Check your browser settings.'; }
  }
  function prefs() {
    try {
      const current = JSON.parse(localStorage.getItem(storageKey));
      if (Quick.budget(current)) {
        Object.assign(setup, Quick.hardware(current));
        $('remember').checked = true;
      }
    } catch { /* The preset is usable with storage blocked. */ }
  }
  function enableShare(on) {
    $('share').disabled = $('embed').disabled = !on;
  }
  function problem(text) {
    card = choice = null;
    $('home').href = Quick.page;
    enableShare(false);
    $('loading').hidden = $('result').hidden = true;
    message('problem',text);
    $('example').hidden = !index;
  }
  function unknown() {
    problem('No unique match in this snapshot. Choose a file to browse the saved builds. A different file, folder or revision needs its own check.');
  }
  function accept(raw, fromTab = false) {
    const hit = Quick.resolve(index,setup,raw,fromTab);
    if (!hit) return false;
    choose(hit);
    return true;
  }
  function choose(hit) {
    if ($('dialog').open) $('dialog').close();
    choice = hit;
    const {source,build} = choice;
    if (hit.setup) Object.assign(setup,hit.setup);
    else if (build.context_limit < setup.ctx) {
      // Opening an unconfigured link starts at the largest available row up to the preset.
      setup.ctx = Fit.contexts.filter(n=>n <= build.context_limit).at(-1);
    }
    $('problem').hidden = $('loading').hidden = $('example').hidden = true;
    $('result').hidden = false;
    $('model').textContent = source.name;
    $('model').title = source.name;
    $('quant').replaceChildren(...source.variants.map(b=>new Option(b.quant,b.quant)));
    $('quant').value = build.quant;
    for (const k of ['memory','reserve','device']) $(k).value = setup[k];
    redraw();
  }
  function identity() {
    const {source,kind,build} = choice;
    const parts = build.files.length;
    const file = build.files[0];
    const auto = ['repo','base'].includes(kind);
    const label = (auto && source.variants.length === 1 && kind === 'repo' ? 'Saved build' :
      sourceNames[kind] || 'Build') + ' · ' + source.repo;
    $('origin').textContent = label;
    $('origin').title = label;
    const target = 'https://huggingface.co/' + source.repo + '/tree/' + source.revision;
    link($('disk'),target,Quick.gib(Fit.size(build)) + ' GiB · ' + parts + (parts === 1 ? ' file ↗' : ' parts ↗'));
    $('disk').title = file.path + ' · ' + source.revision;
    const runtime = source.guide === 'trellis' ? 'Custom Linux AVX2 build required. ' :
      source.guide === 'neutrino' ? 'Stock llama.cpp. ' : '';
    message('credit',runtime + (source.credit || ''));
  }
  function redraw(hardwareChanged = false) {
    if (!choice) return;
    card = null;
    $('home').href = Quick.page;
    enableShare(false);
    identity();
    $('estimates').hidden = true;
    const s = hardware();
    const ramOK = Number.isInteger(s.memory * 4) && s.memory >= 1 && s.memory <= 2048;
    const reserveOK = Number.isInteger(s.reserve * 4) && s.reserve >= 0 && (!ramOK || s.reserve < s.memory);
    $('reserve').max = ramOK ? s.memory - .25 : 2047.75;
    $('memory').setAttribute('aria-invalid',String(!ramOK));
    $('reserve').setAttribute('aria-invalid',String(!reserveOK));
    if (!Quick.budget(s)) {
      message('warning','Use 1–2,048 GiB of RAM in steps of 0.25 GiB. Keep at least 0 GiB free and less than the total.');
      return;
    }
    Object.assign(setup,s);
    if (popup && $('remember').checked && hardwareChanged) save();
    if (s.device === 'mac') {
      if (choice.source.guide) {
        message('warning','This file has CPU plans only. Choose CPU to see them, or choose another file for Apple M3.');
        return;
      }
      if (!metal) {
        message('warning','Reading the Apple M3 plans…');
        metal = resource('apple-metal.json.gz').then(Fit.metalResponse).then(pack=>{
          index.attachMetal(pack);
          return true;
        }).catch(()=>false);
        metal.then(ok=>{
          metal = ok ? 'ready' : 'error';
          redraw();
        });
        return;
      }
      if (metal !== 'ready') {
        message('warning',metal === 'error' ?
          'Could not load the Apple M3 plans. Reopen this page to try again, or choose CPU.' :
          'Reading the Apple M3 plans…');
        return;
      }
    }
    message('warning','');
    card = Quick.plan(index,choice,setup);
    $('estimates').hidden = false;
    $('budget').textContent = number(card.total) + ' GiB usable';
    $('title-ctx').textContent = Quick.ctxLabel(setup.ctx) + '?';
    card.max.forEach((v,i)=>$('max'+i).textContent = v ? Quick.ctxLabel(v) : 'None');
    $('grid').replaceChildren(...card.grid.map((row,i)=>{
      const tr = element('tr');
      const heading = element('th',Quick.ctxLabel(Fit.contexts[i]));
      heading.scope = 'row';
      tr.append(heading);
      row.forEach((item,j)=>{
        const td = element('td');
        if (item) {
          const btn = element('button');
          btn.dataset.cell = i + ',' + j;
          btn.className = item.status;
          btn.tabIndex = item === card.selected || (!card.selected && !i && !j) ? 0 : -1;
          btn.setAttribute('aria-pressed',String(item === card.selected));
          const marker = element('span',item.fits ? '✓' : '×');
          marker.className = 'mark';
          marker.setAttribute('aria-hidden','true');
          btn.append(marker, Quick.gib(item.bytes));
          const verdict = !item.fits ? 'over budget' : item.status === 'tight' ? 'within budget with little room' : 'within budget';
          btn.title = Quick.ctxLabel(item.ctx) + ' · ' + kvLabel(item.kv) + ' · ' + Quick.gib(item.bytes) + ' GiB · ' + verdict;
          btn.setAttribute('aria-label',btn.title);
          td.append(btn);
        } else {
          const blank = element('span','—');
          blank.className = 'blank';
          blank.title = 'No plan for this context';
          td.append(blank);
        }
        tr.append(td);
      });
      return tr;
    }));
    const item = card.selected;
    const msg = item ? Quick.gap(item.spare) + (item.fits ? ' GiB left' : ' GiB over') : 'no plan here. Select a cell';
    $('selected').textContent = cacheLabel() + ' · ' + msg;
    const paired = ['trellis','neutrino'].includes(choice.source.guide);
    if (card.detail) link($('full'),card.detail,paired ? 'Compare both files ↗' :
      choice.source.guide ? 'Open model guide ↗' : 'Files & command ↗');
    $('full').hidden = !card.detail;
    $('link').disabled = !item;
    enableShare(Boolean(item));
    $('home').href = item ? card.url : Quick.page;
  }
  function move(button,di,dj,focus) {
    const [i,j] = button.dataset.cell.split(',').map(Number);
    const cell = card.grid[i+di]?.[j+dj];
    if (!cell) return;
    Object.assign(setup,{ctx:cell.ctx,kv:cell.kv});
    redraw();
    if (focus) $('grid').querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  }
  function search() {
    const raw = $('search').value.trim();
    const exact = raw && Quick.resolve(index,setup,raw);
    const clean = s => s.toLowerCase().replace(/[\s._-]+/g,'');
    const term = clean(raw);
    let list;
    if (exact) {
      list = [exact];
    } else if (raw.endsWith('.gguf') && !raw.includes('://')) {
      const hit = HubLink.search(index,setup,raw,GGUFInput);
      list = hit?.kind === 'filename' ? hit.matches.map(v=>({...v,kind:'filename'})) : [];
    } else if (/[:/#?]/.test(raw) || /^(-hf|-hfr|--hf-repo)\b/.test(raw)) {
      list = [];
    } else {
      list = index.data.sources.filter(s=>clean(s.name).includes(term) || clean(s.repo).includes(term))
        .map(source=>({source,build:Quick.example(source),kind:'repo'}));
    }
    $('matches').textContent = !list.length ? 'No saved match. Check the revision and the full filename.' :
      exact ? 'One match. Check it or choose it below.' :
      list.length + ' matching ' + (list.length === 1 ? 'repository' : 'repositories') + (list.length > 30 ? ' · Showing the first 30. Type to filter.' : '');
    $('options').replaceChildren(...list.slice(0,30).map(entry=>{
      const btn = element('button',entry.source.repo);
      btn.append(element('span',entry.build.quant+' · '+Quick.gib(Fit.size(entry.build))+' GiB on disk' +
        (entry.source.guide ? ' · CPU only' : '')));
      btn.onclick = () => choose(entry);
      return btn;
    }));
    return exact || (list.length === 1 ? list[0] : null);
  }
  function check() {
    const hit = search();
    if (hit) choose(hit);
    else if ($('options').childElementCount > 1) $('matches').textContent = 'Choose a repository below.';
  }
  function showDetails() {
    const {source,build} = choice;
    const p = card.selected;
    $('breakdown').textContent = p ? cacheLabel() + ' · ' + Quick.gib(p.bytes) +
      ' GiB planned. Weights ' + Quick.gib(p.model) + ', context ' + Quick.gib(p.state) +
      ', work buffers ' + Quick.gib(p.work) + ' GiB.' : 'Select a listed context for the breakdown.';
    const overhead = p?.status === 'tight' ? ' Less than 0.5 GiB remains beyond the reserve.' : '';
    $('difference').textContent = Quick.gib(card.size) + ' GiB on disk across ' + card.files.length +
      (card.files.length === 1 ? ' file. ' : ' files. ') + 'Revision ' + source.revision + '.' + overhead;
    $('files').replaceChildren(...card.files.map(file=>link(element('a'),file.href,file.path + ' ↗')));
    let note = source.guide ? 'CPU allocation estimates for llama.cpp. The Puli examples stop at 128K. See the model guide for the build and launch settings.' :
      setup.device === 'mac' ? 'Apple M3. The estimate adds 2 MiB to the reported Metal and host totals for rounding.' :
      'CPU with Flash Attention, 512 batch and 128 microbatch. The estimates use the unrounded byte totals.';
    if (['trellis','neutrino'].includes(source.guide)) {
      note = (source.guide === 'trellis' ? 'Trellis needs a custom x86-64 Linux AVX2 build.' :
        'Q5_0 runs on stock llama.cpp b13638.') +
        ' The CPU planner truncates MiB. Work buffers include rounding and a 1 MiB allowance above the total. Plans stop at 128K.';
    }
    if (build.lazy_bytes) note += ' Includes the full lookup table. Only part of it may be resident.';
    $('method').textContent = note + ' Saved ' + (source.guide ? '26' : '23') +
      ' December 2026. A file on main may have changed.';
  }
  function share() {
    $('summary').textContent = choice.source.repo + ' · ' + choice.build.quant + ' · ' + cacheLabel();
    $('value').value = card.url;
    $('code').value = Quick.embed(card);
    $('markdown').value = QuickShare.markdown(QuickShare.describe(index,choice,setup));
    $('show-table').open = false;
    message('copy-note','');
  }
  function panel(mode) {
    if (mode === 'find' && !index) return;
    if (mode !== 'find' && !card) return;
    const id = mode === 'share' ? 'share-panel' : mode;
    for (const tab of ['find','details','share-panel']) $(tab).hidden = id !== tab;
    $('modal-title').textContent = {find:'Choose a GGUF',details:'How to read this plan',share:'Share this check'}[mode];
    if (mode === 'find') {
      $('search').value = '';
      search();
      $('options').scrollTop = 0;
    } else if (mode === 'share') share();
    else showDetails();
    $('dialog').showModal();
    $('dialog').scrollTop = 0;
    $(mode === 'find' ? 'search' : 'modal-title').focus();
  }
  async function copy(id) {
    const value = id === 'markdown' ? $('markdown').value : id === 'code' ? Quick.embed(card) : card.url;
    try {
      await navigator.clipboard.writeText(value);
      if ($('dialog').open) message('copy-note',id === 'markdown' ? 'Markdown copied.' :
        id === 'code' ? 'Embed copied.' : 'Link copied.');
      else announce('Link copied');
    } catch {
      if (!$('dialog').open) panel('share');
      if (id === 'markdown') $('show-table').open = true;
      $(id).focus();
      $(id).select();
      message('copy-note','Copy the selected text with your browser’s Copy command.');
    }
  }
  async function picture() {
    try {
      const data = QuickShare.describe(index,choice,setup);
      await Promise.all([document.fonts.load('720 34px Inter'),document.fonts.load('500 29px Plex')]);
      const canvas = QuickShare.picture(data);
      const blob = await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
      if (!blob) throw Error('Image export unavailable');
      const anchor = element('a');
      anchor.href = URL.createObjectURL(blob);
      anchor.download = data.filename;
      anchor.click();
      setTimeout(()=>URL.revokeObjectURL(anchor.href),30000);
      message('copy-note','PNG prepared. Check your browser’s downloads.');
    } catch { message('copy-note','Could not save an image. Try copying the Markdown table.'); }
  }
  function address() {
    if ($('dialog').open) $('dialog').close();
    try { choose(Quick.open(index,location.hash)); }
    catch { problem('This link does not match a saved file, revision or setting. Choose a file to start a new check.'); }
  }
  async function resource(name) {
    const data = $('offline-'+name.split('.')[0]);
    if (data) {
      const bytes = Uint8Array.from(atob(data.textContent),c=>c.charCodeAt(0));
      return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')));
    }
    const response = await fetch('../'+name,{credentials:'omit',referrerPolicy:'no-referrer'});
    if (!response.ok) throw Error('Missing local asset');
    return response;
  }
  async function init() {
    $('card-title').hidden = surface === 'page';
    $('remember-row').hidden = !popup;
    index = Quick.catalog(await (await resource('catalog.json')).json(), QuickCPU);
    $('change').disabled = $('start').disabled = false;
    if (popup) {
      prefs();
      let url;
      try {
        const [tab] = await chrome.tabs.query({active:true,currentWindow:true});
        url = tab?.url;
      } catch { /* Manual lookup remains available on restricted tabs. */ }
      if (!accept(url,true)) {
        problem('Open a public Hugging Face model page and click the icon, or choose a saved file here. Only indexed links have memory plans.');
      }
    } else {
      window.addEventListener('hashchange',address);
      address();
    }
  }
  $('grid').onclick = e=>{
    const button = e.target.closest('button');
    if (button) move(button,0,0,true);
  };
  $('grid').onkeydown = e=>{
    const change = {ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
    if (!change || !e.target.dataset.cell) return;
    e.preventDefault();
    move(e.target,...change,true);
  };
  for (const id of ['memory','reserve']) $(id).oninput = ()=>redraw(true);
  $('device').onchange = ()=>redraw(true);
  $('quant').onchange = () => {
    const build = choice.source.variants.find(x=>x.quant===$('quant').value);
    if (build) {
      choice = {source:choice.source,build,kind:'picked'};
      redraw();
    }
  };
  $('remember').onchange = save;
  $('example').onclick = () => choose(Quick.open(index,''));
  document.querySelectorAll('[data-open]').forEach(btn=>btn.onclick = ()=>panel(btn.dataset.open));
  $('close').onclick = ()=>$('dialog').close();
  $('dialog').onclose = ()=>{ $('search').value = ''; };
  $('search').oninput = search;
  $('search').onkeydown = e=>{ if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); check(); } };
  $('go').onclick = check;
  $('copy-url').onclick = $('link').onclick = ()=>copy('value');
  $('copy-html').onclick = ()=>copy('code');
  $('copy-table').onclick = ()=>copy('markdown');
  $('image').onclick = picture;
  document.addEventListener('dragover',e=>{
    e.preventDefault();
    if (!index || $('dialog').open || e.dataTransfer.types.includes('Files')) return;
    $('drop').hidden = false;
  });
  document.addEventListener('dragleave',e=>{ if (!e.relatedTarget) $('drop').hidden = true; });
  document.addEventListener('drop',e=>{
    e.preventDefault();
    $('drop').hidden = true;
    if (!index || $('dialog').open || e.dataTransfer.types.includes('Files')) return;
    const url = e.dataTransfer.getData('text/uri-list').split(/\r?\n/).find(s=>s && !s.startsWith('#'));
    if (!accept(url || e.dataTransfer.getData('text/plain'))) unknown();
    else announce('Saved build selected');
  });
  init().catch(()=>problem('Could not read the bundled index. Reopen the calculator or download the offline file again.'));
})();
