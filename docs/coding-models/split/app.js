'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const text = (id, value) => { $(id).textContent = value; };
  const show = (id, value) => { $(id).hidden = !value; };
  const gib = bytes => (bytes/Fit.GiB).toFixed(2);
  const size = bytes => gib(bytes)+' GiB';
  const gb = bytes => (bytes / 1e9).toFixed(2)+' GB';
  const fmt = n => n.toFixed(2).replace(/0$/,'');
  const label = n => n === 'experts' ? 'All · experts in RAM' : n === 'all' ? 'All' : n;
  const delta = n => n === 0 ? '0 GiB' : n < 10486 ? '<0.01 MiB' :
    n < Fit.GiB/10 ? (n/2**20).toFixed(2)+' MiB' : size(n);
  const capacities = ['memory','reserve','vram','vfree'];
  const page = 'https://paul-cch.github.io/which-gguf/coding-models/';
  const embedded = $('embedded-plans');
  const offline = !!embedded;
  const emptyFile = 'Open the report to compare the placements on your card. Its contents stay on this device.';
  const storedHint = $('source-note').cloneNode(true);
  let models, catalog, state, report, saved, verified, results, busy, timer, scoreError;
  let valid = true, readID = 0;
  function make(tag, label, cls) {
    const node = document.createElement(tag);
    if (label !== undefined) node.textContent = label;
    if (cls) node.className = cls;
    return node;
  }
  function notice(message) {
    clearTimeout(timer);
    show('notice',true);
    text('notice',message);
    timer = setTimeout(() => show('notice',false),3000);
  }
  function scroll(id, focus) {
    $(id).scrollIntoView({block:'start'});
    if (focus) $(focus).focus({preventScroll:true});
  }
  async function copy(id) {
    const sharing = id === 'share';
    if (!valid || (sharing && report)) return;
    const value = sharing ? page+'split/#'+Split.link(state) : $(id).textContent;
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      notice(sharing ? 'Settings link copied' : 'Command copied');
    } catch {
      if (sharing) {
        $('link').value = value;
        show('manual',true);
        $('link').focus();
        $('link').select();
      } else {
        const range = document.createRange();
        range.selectNodeContents($(id));
        $(id).focus();
        window.getSelection().removeAllRanges();
        window.getSelection().addRange(range);
        notice('Command selected. Use your device’s Copy action.');
      }
    }
  }
  function updateLink() {
    show('manual',false);
    if (!valid || report) return;
    try {
      history.replaceState(null,'','#'+Split.link(state));
    } catch { /* Sharing is available in restricted frames. */ }
  }
  function scoreSource() {
    if (!verified) return null;
    const ok = [...verified.values()].some(row => Number.isFinite(row[state.metric]));
    return ok ? verified : null;
  }
  function cacheControl() {
    const long = !Split.layerContexts.includes(state.ctx);
    const control = $('kvram');
    control.checked = state.kvram;
    control.disabled = !!report || long;
    const hint = report ? (state.kvram ? 'Your local plan used --no-kv-offload.' : 'Your local plan used the default KV placement.') :
      long ? 'At 128K and 256K we measured only this setting. To try the default on your GPU, remove --no-kv-offload from the local check.' :
      state.kvram ? 'Adds --no-kv-offload. Attention runs on the CPU and may be slower.' :
      'By default the cache follows the layers. Try RAM to free up VRAM.';
    text('cache-help',hint);
  }
  function inputs() {
    cacheControl();
    for (const id of [...capacities,'kv','ctx','metric','query','target','table']) $(id).value = String(state[id]);
    $('showAll').checked = state.showAll;
    $('resident').checked = state.resident;
    for (const id of ['kv','ctx','target']) $(id).disabled = !!report;
    $('share').disabled = !!report || !valid;
    $('app').classList.toggle('local',!!report);
    show('list',!report);
    show('clear-report',report);
    if (report) text('source-note','Your '+report.target+' report · '+report.points.length+
      (report.points.length === 1 ? ' placement.' : ' placements.')+' Budgets stay editable. Clear the report to change context, device or KV cache.');
    else $('source-note').replaceChildren(...Array.from(storedHint.cloneNode(true).childNodes));
  }
  function cards(scores) {
    const engineering = state.metric === 'ple', terminal = state.metric === 'tb41';
    const [all,complete] = $('coverage').options;
    all.value = engineering ? 'all' : 'official';
    all.textContent = engineering ? 'Include partial' : 'Published scores';
    complete.textContent = terminal ? 'All 50 tasks' : engineering ? 'All 29 tasks' : 'All 201 tasks';
    $('coverage').value = state.coverage;
    show('scores',verified);
    show('fallback',!scores);
    if (!scores) {
      text('problem',busy ? 'Checking the OpenEvals snapshot…' : scoreError || (verified ?
        'This score table is unavailable. Showing memory only.' :
        'Offline mode. Compare memory or connect to OpenEvals to load scores.'));
      $('retry').disabled = !!busy;
    }
    text('sort',scores ? 'Score' : 'Disk');
    text('list-note',scores ? 'Memory in GiB. Bars show the reported 95% intervals. Scores use the original benchmark settings.' :
      'Memory in GiB and download in GB. Ordered by total memory, smallest first.');
    for (const button of document.querySelectorAll('[data-memory]')) {
      button.setAttribute('aria-pressed',String(button.dataset.memory === state.vram+','+state.memory && state.vfree === 1 && state.reserve === 3));
    }
  }
  function interval(row, metric) {
    const lo = row[metric+'_ci_low'], hi = row[metric+'_ci_high'];
    const label = fmt(row[metric])+' · 95% interval '+fmt(lo)+'–'+fmt(hi);
    const el = make('span',fmt(row[metric]));
    el.setAttribute('aria-label',label);
    el.title = label;
    const lane = make('i'), bar = make('span'), dot = make('b');
    lane.setAttribute('aria-hidden','true');
    bar.style.left = lo+'%';
    bar.style.width = (hi-lo)+'%';
    dot.style.left = row[metric]+'%';
    lane.append(bar,dot); el.append(lane);
    return el;
  }
  function list(scores) {
    const {fitting,visible,item,misses} = results;
    const n = fitting.length, total = n + misses.length;
    text('room-count','('+results.room+')');
    text('heading',state.resident ? n+' of '+results.matched+' shortlisted' : n+' of '+total+' fit');
    show('room-note',state.resident);
    text('summary',state.resident && !total && results.matched ? 'Try a smaller cache or turn off the VRAM filter.' :
      !total ? 'No matching builds.' : n === 0 ?
      'Both limits matter. Showing the closest misses first.' :
      (scores ? 'Highest '+Coding.labels[state.metric]+' score first.' : 'Smallest combined allocation first.')+
      ' Select a build to change the split.');
    $('showAll').disabled = !misses.length || !n;
    show('empty',!total);
    const rows = document.createDocumentFragment();
    for (const option of visible) {
      if (option === misses[0] && n) rows.append(make('p','Over budget · closest first','group'));
      const pick = option.pick, name = make('span'), b = make('button',undefined,'choice');
      b.dataset.key = option.key;
      b.type = 'button';
      b.setAttribute('aria-pressed',String(item.key === option.key));
      b.setAttribute('aria-controls','detail');
      name.append(make('b',option.source.name),make('small',option.source.repo.split('/')[0]+' · '+option.build.quant));
      const rating = scores ? interval(option.row,state.metric) : make('span',(Fit.size(option.build)/1e9).toFixed(1));
      b.append(name,rating);
      for (const [type,pool] of [['VRAM',pick.gpuPlan],['RAM',pick.hostPlan]]) {
        const cell = make('span',gib(pool.amount),pool.short ? 'short' : '');
        if (pool.short) cell.append(make('small','over'));
        cell.title = type+' · '+delta(Math.abs(pool.spare))+(pool.short ? ' over' : ' left');
        b.append(cell);
      }
      rows.append(b);
    }
    $('rows').replaceChildren(rows);
    const active = $('rows').querySelector('[aria-pressed=true]');
    if (active && state.focus === item.key) {
      const area = $('rows').getBoundingClientRect(), pos = active.getBoundingClientRect();
      if (pos.top < area.top || pos.bottom > area.bottom) $('rows').scrollTop += pos.top - area.top;
    } else $('rows').scrollTop = 0;
  }
  function scoreNote(item,scores) {
    show('score',item.row);
    if (item.row) {
      const r = item.row, k = state.metric;
      const coverage = k === 'ple' || k === 'tb41' ? r[k+'_scored']+'/'+r[k+'_total']+' tasks graded' :
        r.deepswe_graded_tasks+'/113 coding and '+r.tb21_graded_tasks+'/88 terminal tasks graded';
      text('score',Coding.labels[k]+' '+fmt(r[k])+' · 95% interval '+fmt(r[k+'_ci_low'])+'–'+
        fmt(r[k+'_ci_high'])+'. '+coverage+'.');
    }
    const pair = item.row?.pair ? item.key :
      scores && [...scores].find(([,candidate]) => candidate.pair?.second === item.key)?.[0];
    const query = codingLink(item,pair);
    text('pair',pair ? 'Compare paired scores ↗' : 'CPU plan ↗');
    $('pair').href = page+'#'+query;
  }
  function codingLink(item,pair) {
    return Coding.encode({...state,showAll:true,query:'',place:'',focus:item.key,pair:pair || ''});
  }
  function meter(id,pool) {
    text(id+'-size',gib(pool.amount)+' / '+size(pool.limit));
    const bar = $(id+'-bar');
    bar.style.width = Math.min(100,pool.amount*100/pool.limit)+'%';
    bar.parentElement.classList.toggle('over',!!pool.short);
    $(id+'-left').classList.toggle('short',!!pool.short);
    text(id+'-left',pool.short ? delta(pool.short)+' over budget' : delta(pool.spare)+' left after reserve');
  }
  function curve(choices,position) {
    show('curve',choices.length > 1);
    if (choices.length < 2) return;
    const plot = $('plot');
    const fragment = document.createDocumentFragment();
    function draw(tag,cls,attrs) {
      const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
      el.setAttribute('class',cls);
      for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,String(v));
      fragment.append(el);
    }
    const points = choices.map(({gpuPlan:g,hostPlan:h}) => [g.amount/g.limit,h.amount/h.limit]);
    const height = 68 / Math.max(1.13,...points.flat());
    const x = i => i*480/(choices.length-1);
    const y = f => 73-height*f;
    draw('rect','zone',{x:0,y:0,width:480,height:y(1)});
    draw('line','boundary',{x1:0,x2:480,y1:y(1),y2:y(1)});
    draw('line','chosen',{x1:x(position),x2:x(position),y1:1,y2:78});
    for (const [col,id,cls] of [[0,'gpu','dev'],[1,'host','ram']]) {
      const fraction = points[position][col];
      const percent = fraction*100;
      text(id+'-ratio',percent>100 && percent<100.1 ? '>100%' : percent.toFixed(1)+'%');
      let path = '';
      for (const [i,p] of points.entries()) {
        const place = choices[i].place;
        // Local checks may skip layer counts or return them out of order.
        // Never connect a CPU-expert override to the numbered sweep.
        const connects = i && Number(place) === Number(choices[i-1].place)+1;
        path += (connects ? 'L' : 'M')+x(i)+' '+y(p[col]);
        if (!connects || points.length < 15)
          draw('circle',cls+' dot',{cx:x(i),cy:y(p[col]),r:1.75});
      }
      draw('path',cls,{d:path});
      draw('circle',cls+' dot',{cx:x(position),cy:y(fraction),r:4});
    }
    plot.replaceChildren(fragment);
  }
  function breakdown(c,item) {
    const fields = ['Weights','Context','Compute','Total'];
    const rows = [];
    for (const [i,name] of fields.entries()) {
      const tr = make('tr'), th = make('th',name);
      th.scope = 'row';
      tr.append(th);
      for (const k of ['gpu','host']) tr.append(make('td',gib(i === 3 ? c[k+'Plan'].amount : c[k][i])));
      rows.push(tr);
    }
    $('parts').replaceChildren(...rows);
    text('lazy',item.build.lazy_bytes ? size(item.build.lazy_bytes)+' of weights can be read on demand. The full plan counts them.' : '');
    show('rounding',report);
    if (report) text('rounding','The local tool truncates each value to MiB. We add up to 1 MiB per total to cover rounding.');
  }
  function commands(item,choice) {
    const usable = Split.isDevice($('target').value.trim());
    $('share').disabled = !!report || !valid || !usable;
    show('bad-device',!usable);
    show('check-area',usable);
    show('run-area',usable);
    const reusable = Coding.canReuse(item);
    const info = Coding.download(item,state);
    const {repo,revision} = item.source;
    $('files').href = 'https://huggingface.co/'+repo+'/tree/'+revision;
    $('repo').href = 'https://huggingface.co/'+repo;
    show('reuse',reusable);
    show('saving',info.local);
    if (info.local) text('saving','Keep all five ISTA parts. Run from the parent of the Unsloth folder. The command checks your local table before fetching '+gb(info.bytes)+' and saves '+gb(info.local.bytes)+' of transfers.');
    text('download',gb(info.bytes)+' to download');
    text('needs',item.source.name+' · '+item.build.quant+' · '+info.build.files.length+' file'+(info.build.files.length > 1 ? 's' : '')+
      ' · '+gb(info.bytes)+'. Use a fresh directory, the Hugging Face CLI and llama.cpp b13638. Check the model terms and leave space for temporary files.');
    const single = $('scope').value === 'single';
    text('check-model',item.key+' · '+(single ? 'GPU layers '+label(choice.place) : item.places.length+' placements'));
    const risk = [];
    if (!usable) risk.push('Check the device name above.');
    if (choice.over) risk.push('This placement exceeds your budget. Adjust the settings before downloading.');
    if (!report) risk.push('Software Vulkan leaves '+size(choice.host[0])+' of weights in RAM. Your GPU may use more VRAM. Run the local check before downloading.');
    if (state.kvram) risk.push('The KV cache stays in RAM with --no-kv-offload. Attention work on the CPU can slow generation.');
    if (state.kv !== 'f16') risk.push('A compressed cache can change the answers.');
    text('risk',risk.join(' '));
    if (usable) {
      text('check',Split.check(item,state,single ? choice.place : 'scan'));
      text('launch',Split.command(item,state,choice.place));
    } else {
      text('check','');text('launch','');
    }
  }
  function cacheImpact(item,c) {
    const compare = !report && Split.layerContexts.includes(state.ctx);
    show('swap',compare);
    if (!compare) return;
    const alternative = models.get(item.key).points(state.kv,state.ctx,!state.kvram)
      .find(row => row.place === c.place);
    const other = Split.evaluate(alternative,results.limits);
    const diff = (amount,pool) => amount === 0 ? 'the same '+pool :
      delta(Math.abs(amount))+(amount < 0 ? ' less ' : ' more ')+pool;
    const alt = state.kvram ? 'the default KV placement' : 'keeping KV in RAM';
    text('swap','With this layer count, '+alt+' would use '+
      diff(other.gpuPlan.amount-c.gpuPlan.amount,'VRAM')+' and '+
      diff(other.hostPlan.amount-c.hostPlan.amount,'RAM')+'.');
  }
  function detail(scores) {
    const {item,choice:c} = results;
    for (const id of ['panel','commands']) show(id,item);
    show('none',!item);
    if (!item) {
      text('check-model','Clear your filter to select a build.');
      text('check','');text('launch','');
      show('check-area',false);
      return;
    }
    text('publisher',(report ? report.target+' · ' : '')+item.source.repo.split('/')[0]);
    text('name',item.source.name);
    text('quant',item.build.quant);
    $('pace').href = $('pace').href.split('#')[0]+'#'+new URLSearchParams({task:item.key});
    $('precision').href = $('precision').href.split('#')[0]+'#'+new URLSearchParams({pick:item.key,kv:state.kv});
    scoreNote(item,scores);
    const tight = Math.min(c.gpuPlan.spare,c.hostPlan.spare) < Fit.GiB/2;
    const fitLabel = report ? 'Fits local plan' : 'Fits estimate';
    text('verdict',!c.fits ? 'Over budget' : fitLabel+(tight ? ' · tight' : ''));
    $('verdict').classList.toggle('short',!c.fits);
    meter('gpu',c.gpuPlan);
    meter('host',c.hostPlan);
    const choices = item.choices;
    const position = choices.indexOf(c);
    $('place').replaceChildren(...choices.map(p => new Option(label(p.place)+(p.fits ? '' : ' · over'),p.place)));
    $('place').value = c.place;
    const slider = $('slider');
    slider.max = choices.length-1;
    slider.value = position;
    slider.disabled = choices.length === 1;
    show('slider',choices.length > 1);
    show('ends',choices.length > 1);
    slider.setAttribute('aria-valuetext',label(c.place)+(c.fits ? ' · fits' : ' · over budget')+
      ' · VRAM '+size(c.gpuPlan.amount)+' · RAM '+size(c.hostPlan.amount));
    curve(choices,position);
    text('first',label(choices[0].place));
    text('last',choices.at(-1).place === 'experts' ? 'CPU experts' : label(choices.at(-1).place));
    const auto = c === item.pick;
    const intro = choices.length === 1 ? 'Your single placement. ' : auto ? item.fits ? 'Most weight bytes on the GPU within budget. ' : 'Closest tested split. ' :
      (report ? 'Manual split. ' : 'Manual split. The list shows each file’s automatic plan. ');
    const count = choices.length > 1 ? item.fits+' of '+choices.length+' tested placements fit. ' : '';
    const gpuWeights = report && !c.gpu[0] && c.place !== '0' ? 'Under 1 MiB' : delta(c.gpu[0]);
    text('why',intro + count + gpuWeights+
      ' of weights on the GPU and '+size(c.host[0])+' in RAM.');
    cacheImpact(item,c);
    let note = '';
    if (c.place === '0') note = 'Zero layers keeps the model in RAM. The GPU still needs compute buffers.';
    else if (c.gpu[0] < 2**20) note = 'This request places less than 1 MiB of weights on the GPU. Check the memory breakdown.';
    if (c.place === 'all') {
      note = '“All” requests maximum offload. ';
      if (!report && c.total > c.gpuPlan.limit) {
        note += 'This plan needs '+size(c.total)+' across both pools. Your GPU may exceed its '+size(c.gpuPlan.limit)+' budget if it moves more weights into VRAM.';
      } else {
        note += 'This plan still uses '+size(c.hostPlan.amount)+' of RAM.';
      }
    }
    if (c.place === 'experts') note = 'This requests all layers with routed experts in system RAM.';
    if (!auto) note += ' Automatic choice is '+label(item.pick.place)+'.';
    if (item.extra) note += ' Layer counts include one prediction block.';
    text('warning',note.trim());
    show('warning',note.trim());
    breakdown(c,item);
    commands(item,c);
  }
  function render(change = true) {
    try { Split.budgets(state); valid = true; }
    catch (error) {valid = false;text('invalid',error.message);}
    show('invalid',!valid);
    for (const id of ['compare','local','commands']) show(id,valid);
    $('share').disabled = !valid || !!report;
    show('manual',false);
    if (!valid) return;
    const scores = scoreSource();
    cards(scores);
    results = Split.rank(models,scores,state,report);
    if (!report) list(scores);
    detail(scores);
    if (change) updateLink();
  }
  function select(place) {
    state.focus = results.item.key;
    state.place = place;
    results.choice = results.item.choices.find(x => x.place === place);
    detail(scoreSource());
    updateLink();
  }
  function save() {
    const {item} = results;
    if (!item) return;
    const header = ['repo','quant','revision','source','context','kv','gpu_layers','cpu_moe','no_kv_offload','gpu_model_bytes','gpu_context_bytes','gpu_compute_bytes','host_model_bytes','host_context_bytes','host_compute_bytes','gpu_budgeted_bytes','host_budgeted_bytes','fits'];
    const rows = item.choices.map(p => [
      item.source.repo,item.build.quant,item.source.revision,report ? report.target : 'Software Vulkan',state.ctx,state.kv,
      p.place === 'experts' ? 'all' : p.place,p.place === 'experts',state.kvram,...p.gpu,...p.host,p.gpuPlan.amount,p.hostPlan.amount,p.fits
    ]);
    const data = [header,...rows].map(row => row.join(',')).join('\n')+'\n';
    const link = make('a');
    link.download = 'placements-'+item.build.quant+'.csv';
    const url = URL.createObjectURL(new Blob([data],{type:'text/csv;charset=utf-8'}));
    link.href = url;document.body.append(link);link.click();link.remove();
    setTimeout(() => URL.revokeObjectURL(url),1000);
  }
  function clearReport() {
    if (report) {
      for (const k of capacities) saved[k] = state[k];
      state = saved;
    }
    report = saved = null;
    readID++;
    text('file-status',emptyFile);$('file-status').classList.remove('bad');
  }
  async function open(file) {
    if (!file) return;
    const key = ++readID;
    try {
      if (file.size > 256*1024) throw Error();
      const parsed = Split.parseLocal(JSON.parse(await file.text()),models);
      if (key !== readID) return;
      if (!report) saved = {...state};
      report = parsed;
      state = {...state,ctx:parsed.ctx,kv:parsed.kv,kvram:parsed.kvram,target:parsed.target,focus:parsed.key,place:'',table:''};
      text('file-status','Showing your local report. This view cannot be shared. Clear it to go back to estimates.');
      $('file-status').classList.remove('bad');
      inputs();render(false);scroll('detail','name');
    } catch {
      if (key !== readID) return;
      text('file-status','Couldn’t open this report. Use the coding-fit.pyz command above and keep the JSON unchanged.');
      $('file-status').classList.add('bad');
    }
  }
  function bind() {
    for (const k of capacities) $(k).oninput = () => {
      state[k] = $(k).valueAsNumber;
      state.place = '';
      render();
    };
    for (const b of document.querySelectorAll('[data-memory]')) b.onclick = () => {
      const [vram,memory] = b.dataset.memory.split(',').map(Number);
      Object.assign(state,{vram,memory,vfree:1,reserve:3,place:''});
      inputs();render();
    };
    for (const id of ['ctx','kv','metric','coverage','table']) $(id).onchange = () => {
      state[id] = id === 'ctx' ? Number($(id).value) : $(id).value;
      if (id === 'ctx') {
        if (!Split.layerContexts.includes(state.ctx)) state.kvram = true;
        cacheControl();
      }
      if (id === 'metric') state.coverage = ['ple','tb41'].includes(state.metric) ? 'complete' : 'official';
      if (id !== 'table') state.place = '';
      render();
    };
    $('kvram').onchange = () => {
      state.kvram = $('kvram').checked;
      cacheControl();
      render();
    };
    $('query').oninput = () => {state.query = $('query').value;state.place = '';state.focus = '';render();};
    $('scope').onchange = () => {if (results.item && valid) commands(results.item,results.choice);};
    $('resident').onchange = () => {state.resident=$('resident').checked;state.place='';render();};
    $('clear').onclick = () => {state.resident=false;state.query='';state.metric='index';state.coverage='official';inputs();render();$('query').focus();};
    $('showAll').onchange = () => {state.showAll = $('showAll').checked;render();};
    $('reset').onclick = () => {
      clearReport();state = Split.settings('',catalog);$('scope').value='scan';inputs();render();
    };
    $('rows').onclick = e => {
      const button = e.target.closest('button[data-key]');
      if (!button) return;
      state.focus = button.dataset.key;
      state.place = '';
      render();
      if (matchMedia('(max-width:960px)').matches) scroll('detail','name');
      else $('rows').querySelector('[aria-pressed=true]').focus({preventScroll:true});
    };
    $('place').onchange = () => select($('place').value);
    $('slider').oninput = () => select(results.item.choices[$('slider').valueAsNumber].place);
    $('plot').onclick = e => {
      const box = $('plot').getBoundingClientRect();
      const fraction = Math.max(0,Math.min(1,(e.clientX-box.left)/box.width));
      const choices = results.item.choices;
      select(choices[Math.round(fraction*(choices.length-1))].place);
      $('slider').focus({preventScroll:true});
    };
    $('auto').onclick = () => select(results.item.pick.place);
    $('target').oninput = () => {
      const value = $('target').value.trim();
      $('share').disabled = !!report || !Split.isDevice(value);
      if (Split.isDevice(value)) {state.target=value; updateLink();}
      if (results.item) commands(results.item,results.choice);
    };
    $('share').onclick = () => copy('share');
    $('copy-run').onclick = () => copy('launch');
    $('copy-check').onclick = () => copy('check');
    $('dismiss').onclick = () => {show('manual',false);$('share').focus();};
    $('csv').onclick = save;
    $('open-report').onclick = () => $('file').click();
    $('file').onchange = () => {const file = $('file').files[0];$('file').value = '';open(file);};
    $('clear-report').onclick = () => {clearReport();inputs();render();scroll('detail',results.item?'name':null);};
    $('retry').onclick = request;
    for (const anchor of document.querySelectorAll('a[href^="#"]')) {
      anchor.onclick = e => {
        if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
        e.preventDefault();const id = anchor.hash.slice(1);
        scroll(id,id === 'detail' && results.item ? 'name' : null);
      };
    }
    window.addEventListener('hashchange',() => {
      if (location.hash && !location.hash.includes('=')) return;
      clearReport();
      state = Split.settings(location.hash,catalog);inputs();render(false);
    });
  }
  async function request() {
    if (busy) return;
    busy = true;scoreError = '';render(false);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(),12000);
    try {
      verified = await Coding.retrieve(catalog,controller.signal);
    } catch {
      scoreError = 'Couldn’t verify OpenEvals. Showing memory only.';
    } finally {clearTimeout(timeout);busy=false;}
    render(false);
  }
  async function data(id,path,hash) {
    let buf;
    if (offline) buf = new TextEncoder().encode($(id).textContent);
    else {
      const response = await fetch(path,{credentials:'omit',referrerPolicy:'no-referrer'});
      if (!response.ok) throw Error('Memory snapshot unavailable');
      const bytes = new Uint8Array(await response.arrayBuffer());
      // The server can decompress gzip in transit. Verify the JSON in both cases.
      if (bytes[0]===31 && bytes[1]===139) {
        const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
        buf = await new Response(stream).arrayBuffer();
      } else buf = bytes;
    }
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256',buf));
    if (Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('') !== hash) throw Error('Memory snapshot changed');
    return JSON.parse(new TextDecoder().decode(buf));
  }
  async function start() {
    const [plans,placements] = await Promise.all([
      data('embedded-plans','../plans.json','5ac7b413b9e4bcc06eef602bc583b1479f53cdbb6e2082b1f6109a516e8b62a5'),
      data('embedded-placements','placements.json.gz','9f8330f9a08977674bcfcdfe9e336b2427ae9e256913d23e2944be88ff624d16')
    ]);
    catalog = Fit.catalog(plans);
    models = Split.validate(catalog,placements);
    if (models.size !== 74 || placements.count !== 145530) throw Error('Incomplete memory snapshot');
    state = Split.settings(location.hash,catalog);
    bind();inputs();render(false);
    show('load',false);show('app',true);
    if (!offline) await request();
    if (['#method','#commands','#local','#detail'].includes(location.hash)) scroll(location.hash.slice(1));
  }
  start().catch(() => {
    text('load','The memory plans could not be verified. Reload this page or download the offline kit below.');
    show('load',true);show('app',false);$('share').disabled=true;
  });
})();
