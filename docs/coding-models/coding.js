'use strict';

const $ = id => document.getElementById(id);
const show = (id, value) => { $(id).hidden = !value; };
const text = (id, value) => { $(id).textContent = value; };
const gib = n => (n / Fit.GiB).toFixed(2);
const size = n => gib(n) + ' GiB';
const score = n => n.toFixed(2).replace(/0$/, '');
const short = name => name.replace(/-(Uncensored|Preview|Unbound|abliterated-UD|pi-adapted|super-adapter)$/, ' · $1');
const settings = ['memory','reserve','ctx','kv','metric','coverage'];
let catalog, scores, state, selected, reportTimer, verified;

function el(tag, label, cls) {
  const part = document.createElement(tag);
  if (cls) part.className = cls;
  if (label !== undefined) part.textContent = label;
  return part;
}

function read() {
  const params = new URLSearchParams(Coding.encode(state));
  for (const id of settings) params.set(id,$(id).value);
  params.set('common',$('common').checked ? '1' : '0');
  state = Coding.decode(params.toString(),catalog);
  state.focus = '';
  state.showAll = $('showAll').checked;
  state.frontier = $('frontier').checked;
  state.query = $('query').value;
}

function controls() {
  const missing = ['tb41','ple'].filter(metric =>
    !verified || ![...verified.values()].some(row => Number.isFinite(row[metric])));
  const incomplete = missing.includes(state.metric) || (state.common && missing.length);
  scores = incomplete ? null : verified;
  for (const id of settings) $(id).value = state[id];
  const engineering = state.metric === 'ple', terminal = state.metric === 'tb41';
  const [complete,other] = $('coverage').options;
  complete.textContent = terminal ? 'All 50 tasks' : engineering ? 'All 29 tasks' : 'All 201 tasks';
  other.value = engineering ? 'all' : 'official';
  $('coverage').disabled = state.common;
  $('coverage').value = state.common || state.coverage === 'complete' ? 'complete' : other.value;
  $('reserve').max = state.memory - .25;
  $('query').value = state.query;
  for (const id of ['showAll','frontier','common']) $(id).checked = state[id];
  for (const button of document.querySelectorAll('[data-gib]'))
    button.setAttribute('aria-pressed', Number(button.dataset.gib) === state.memory);
  for (const label of document.querySelectorAll('.scoreField')) label.hidden = !verified;
  $('app').classList.toggle('memoryOnly',!verified);
  show('fallback',!verified || missing.length);
  text('problem',(!verified ? 'Couldn’t verify the OpenEvals snapshot.' :
    'Couldn’t verify ' + missing.map(k => Coding.labels[k]).join(' or ') + '.') +
    (scores ? ' Other scores are still available.' : ' Showing CPU memory only, smallest first.'));
  show('shared',verified);
  show('scope',scores);
  text('scope',state.common ? 'Every build here has grades on all four tests. Change “Rank by” to compare the same files.' :
    terminal ? 'Terminal-Bench 4.1 covers 50 terminal tasks. Each graded task counts once, averaging up to two attempts.' :
    engineering ? 'Physical Engineering’s Last Exam uses 29 development tasks. Scores average the graded tasks.' :
    state.coverage === 'complete' ? 'Each build has grades for 113 coding and 88 terminal tasks.' :
    'Some runs have fewer grades. Choose “All 201 tasks” to require complete coverage on both tests.');
  show('efficient',scores);
  show('gainHelp',scores && state.frontier);
  text('legend',scores ? 'Each line shows the reported 95% interval on a 0–100 scale. Select a row for the command.' :
    'Select a file for the download command. No benchmark scores are being used.');
  text('columnScore',scores ? Coding.labels[state.metric] : 'Disk in GiB');
}

function interval(row) {
  const box = el('span',undefined,'plot');
  const low = row[state.metric+'_ci_low'], high = row[state.metric+'_ci_high'];
  const line = el('i'), dot = el('b');
  line.style.left = low + '%';
  line.style.width = (high - low) + '%';
  dot.style.left = row[state.metric] + '%';
  box.append(line,dot);
  box.title = '95% interval ' + score(low) + ' to ' + score(high);
  box.setAttribute('aria-hidden','true');
  return box;
}

function renderRows(list) {
  const fragment = document.createDocumentFragment();
  for (const item of list.visible) {
    const {source,build,row,key,points,total,spare} = item;
    const button = el('button',undefined,'benchRow entry');
    button.type = 'button';
    button.setAttribute('aria-pressed',key === list.pick.key);
    button.classList.toggle('over',spare < 0);
    button.dataset.key = key;
    const identity = el('span',undefined,'identity');
    identity.append(el('strong',short(source.name)),el('small',build.quant+' · '+source.repo.split('/')[0]));
    let caution = '';
    if (row) {
      if (state.metric === 'tb41') {
        if (row.running) caution = 'Second attempt in progress';
        else if (row.tb41_scored < 50) caution = row.tb41_scored + ' of 50 terminal tasks';
      } else if (state.metric === 'ple') {
        if (row.ple_scored < 29) caution = row.ple_scored + ' of 29 engineering tasks';
      } else {
        const n = row.deepswe_graded_tasks + row.tb21_graded_tasks;
        if (n < 201) caution = n + ' of 201 tasks graded';
      }
    }
    if (caution) identity.append(el('small',caution,'labelNote'));
    const metric = el('span',undefined,'metric');
    if (row) metric.append(interval(row),el('b',score(points)));
    else metric.append(el('b',gib(Fit.size(build))));
    const ram = el('span',undefined,'ram');
    ram.append(el('b',gib(total)));
    if (spare < 0) ram.append(el('small','over'));
    button.append(identity,metric,ram);
    const description = row ? Coding.labels[state.metric] + ' ' + score(points) +
      ', 95% interval ' + row[state.metric+'_ci_low'] + ' to ' + row[state.metric+'_ci_high'] : size(Fit.size(build)) + ' on disk';
    button.setAttribute('aria-description', [source.repo,description,size(total)+' RAM',spare < 0 ? 'over budget':'fits'].join(', '));
    fragment.append(button);
  }
  $('rows').replaceChildren(fragment);
  show('none',!list.visible.length);
  if (!list.visible.length) {
    const found = list.options.length > 0;
    text('emptyText',found ? 'No file fits this budget. The smallest needs '+size(-list.nearest.spare)+' more.' :
      'No files match this search and coverage. Try another name or include more runs.');
    text('clear',found ? 'Show over-budget files' : 'Clear filters');
    $('clear').onclick = () => {
      if (found) state.showAll = true;
      else { state.query=''; state.coverage=state.metric === 'ple' ? 'all' : 'official'; state.common=false; }
      state.focus = '';
      render();
    };
  }
}

function instructions(visible) {
  show('instructions',visible);
  text('expand',visible ? 'Hide command':'See command');
  $('expand').setAttribute('aria-expanded',visible);
}

function renderPick(list) {
  selected = list.pick;
  show('selection',selected);
  if (!selected) return;
  const {source,build,row,points,state:context,work,spare,total} = selected;
  const over = spare < 0;
  const tied = row && !over && list.maximum?.points === points &&
    list.fits.filter(x => x.points === points);
  $('selection').classList.toggle('over',over);
  text('category',over ? 'Over budget' : tied?.length > 1 ? 'Tied for highest score' : selected === list.maximum ?
    (scores ? 'Highest score that fits' : 'Smallest file by RAM') : 'Selected file');
  const repo = 'https://huggingface.co/' + source.repo;
  $('open').href = repo + '/tree/' + source.revision;
  text('name',short(source.name));
  text('publisher',source.repo.split('/')[0]);
  text('quant',build.quant);
  $('pace').href = $('pace').href.split('#')[0]+'#'+new URLSearchParams({task:selected.key});
  const planLink = new URLSearchParams({pick:selected.key,kv:state.kv});
  $('precision').href = 'cache/index.html#' + planLink;
  planLink.set('all','1');
  planLink.set('ctx',Math.min(state.ctx,65536));
  planLink.set('memory',state.memory);
  planLink.set('reserve',state.reserve);
  $('offload').href = 'split/index.html#' + planLink;
  text('offload',state.ctx>65536 ? 'Try a GPU split at 64K' : 'Try a GPU split');
  text('planned',size(total));
  text('spare',size(Math.abs(spare)) + (over ? ' over budget' : ' left in budget'));
  for (const [id,label,bytes] of [['weights','weight',build.model_bytes],['context','context',context],['compute','compute',work]]) {
    $(id).style.width = (100*bytes/total) + '%';
    text(label+'Size',size(bytes));
  }
  show('lazy',build.lazy_bytes);
  if (build.lazy_bytes) text('lazy',size(build.lazy_bytes) + ' of these weights can be read on demand. The full plan counts them all.');
  show('scoreBlock',row);
  show('subscores',row);
  show('coverageNote',false);
  if (row) {
    text('scoreLabel',Coding.labels[state.metric]);
    text('points',score(points));
    text('range','95% CI '+score(row[state.metric+'_ci_low'])+'–'+score(row[state.metric+'_ci_high']));
    for (const [id,metric] of [['deep','deepswe'],['terminal','tb21']]) {
      text(id,score(row[metric]) + ' · ' + row[metric+'_graded_tasks'] + '/' + row[metric+'_total'] + ' tasks');
    }
    for (const [id,metric] of [['newTerminal','tb41'],['engineering','ple']]) {
      text(id,Number.isFinite(row[metric]) ?
        score(row[metric]) + ' · ' + row[metric+'_scored'] + '/' + row[metric+'_total'] + ' tasks' : 'No verified score');
    }
    const notes = [];
    if (tied?.length > 1) {
      const gap = total - list.maximum.total;
      notes.push(tied.length + ' files share this reported score. ' +
        (gap > 0 ? 'The smallest plan saves ' + size(gap) + '.' : 'This one uses the least RAM.'));
    }
    if (state.metric === 'tb41') {
      notes.push('The first attempt graded ' + row.first + ' of 50 tasks. ' +
        (row.second ? 'The second graded ' + row.second + '.' : 'No second attempt contributed.'));
      if (row.running) notes.push('The second attempt was still running at this snapshot.');
    } else if (state.metric !== 'ple') {
      notes.push(attempts(row) + '.');
    }
    if (notes.length) { show('coverageNote',true); text('coverageNote',notes.join(' ')); }
  }
  const companion = row?.pair ? selected.key :
    row && [...scores].find(([,candidate]) => candidate.pair?.second === selected.key)?.[0];
  show('related',companion);
  $('related').onclick = () => {
    state.pair = companion;
    renderPair();
    $('pairSelect').focus({preventScroll:true});
    $('pairs').scrollIntoView({block:'start'});
  };
  const {build:needed,bytes,local} = Coding.download(selected,state);
  show('tableChoice',Coding.canReuse(selected));
  $('localTable').value = state.table;
  text('localNote',local ?
    'The command checks your 110.60 GB file with sha256sum before it downloads anything. If you moved it, edit the path on the first line.' :
    'The three ISTA builds share one 110.60 GB file. You can also use one of the matching Unsloth copies.');
  show('installOriginal',!local);
  show('installLocal',local);
  text('disk',(Coding.canReuse(selected) ? (bytes/1e9).toFixed(2) + ' GB (' + size(bytes) + ')' : size(bytes)) + ' to download · ' + (needed.files.length === 1 ? '1 file' : needed.files.length + ' files'));
  text('command',Coding.command(selected,state));
  $('copyCommand').disabled = over;
  $('files').replaceChildren();
  for (const part of [...needed.files,...(local ? [local] : [])]) {
    const line = el('li');
    const link = el('a',(part === local ? 'Local · ' : '') + part.path + ' · ' + size(part.bytes));
    const owner = part === local ? part : source;
    link.href = 'https://huggingface.co/' + owner.repo + '/blob/' + owner.revision + '/' + part.path;
    link.target = '_blank'; link.rel = 'noopener';
    line.append(link,el('code',part.sha256));
    $('files').append(line);
  }
  const smaller = list.fits.find(x => x.total < total && x.frontier);
  const target = selected !== list.maximum ? list.maximum : smaller;
  show('swap',scores && target);
  if (scores && target) {
    text('swap',selected !== list.maximum ?
      (tied?.length > 1 ? 'See the smallest plan at this score →' : 'Back to the highest score that fits →') :
      'Use ' + size(total - target.total) + ' less RAM for ' + score(points - target.points) + ' fewer points →');
    $('swap').onclick = () => select(target.key);
  }
}

const defaultPair = 'unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0';
const shortPair = key => {
  const {source,build} = catalog.keys.get(key);
  return source.repo.split('/')[0] + ' ' + build.quant;
};
const signed = n => (n < 0 ? '−' : n > 0 ? '+' : '') + Math.abs(n).toFixed(2);
const difference = n => n >= Fit.GiB ? size(n) : (n / 2**20).toFixed(2) + ' MiB';

function attempts(row) {
  const count = (n,name) => n + ' ' + name + (n === 1 ? ' attempt' : ' attempts');
  return count(row.deepswe_attempts,'DeepSWE') + ' and ' + count(row.tb21_attempts,'Terminal-Bench 2.1');
}

function setupPairs() {
  const choices = [...(verified || [])].filter(([,row])=>row.pair);
  show('pairs',choices.length);
  show('pairMissing',verified && !choices.length);
  const choicesBox = $('pairSelect');
  choicesBox.replaceChildren();
  const groups = new Map();
  for (const [key,row] of choices) {
    if (!groups.has(row.base_model)) {
      const group = el('optgroup');
      group.label = row.base_model;
      groups.set(row.base_model,group);
    }
    const option = el('option',row.base_model+' · '+shortPair(key)+' vs '+shortPair(row.pair.second));
    option.value = key;
    groups.get(row.base_model).append(option);
  }
  for (const name of [...groups.keys()].sort()) choicesBox.append(groups.get(name));
}

function viewPlan(key) {
  Object.assign(state,{metric:'index',coverage:'official',common:false,query:'',frontier:false,
    showAll:catalog.plan(catalog.keys.get(key).build,state).spare < 0});
  select(key);
}

function renderPair() {
  const opened = verified?.get(state.pair)?.pair;
  if (!opened && state.pair && verified && !$('pairs').hidden) state.pair = '';
  $('compare').setAttribute('aria-expanded',String(!!opened));
  show('pairPanel',opened);
  text('pairCount',opened ? 'Close comparison ↑' : 'Compare '+$('pairSelect').options.length+' pairs ↓');
  if (!opened) return;
  $('pairSelect').value = state.pair;
  for (const b of document.querySelectorAll('[data-pair]')) b.setAttribute('aria-pressed',String(b.dataset.pair === state.pair));
  const {second,diff,low,high,verdict} = opened;
  const items = [state.pair,second].map(key => {
    const {source,build} = catalog.keys.get(key);
    return {key,source,build,row:verified.get(key),...catalog.plan(build,state)};
  });
  const [a,b] = items;
  const max = Math.max(a.total,b.total);
  const host = $('pairFiles');
  host.replaceChildren();
  for (const [i,item] of items.entries()) {
    const {key,source,build,row,total,spare} = item;
    const letter = i ? 'B' : 'A';
    const button = el('button',undefined,'pairRow');
    button.type = 'button';
    const heading = el('span',undefined,'pairTitle');
    heading.append(el('strong',letter+' · '+short(source.name)),el('b',score(row.index)+' / 100'));
    const caption = el('span',undefined,'pairTitle');
    caption.append(el('span',shortPair(key)),el('b',size(total)));
    const meter = el('span',undefined,'pairMeter');
    const bar = el('i');
    bar.style.width = (100*total/max)+'%';
    meter.append(bar);
    const note = el('small',(spare < 0 ? size(-spare)+' over budget' : size(spare)+' left') +
      ' · '+(Fit.size(build)/1e9).toFixed(3)+' GB fresh · See plan →');
    note.classList.toggle('overBudget',spare < 0);
    button.append(heading,caption,meter,note);
    button.onclick = () => viewPlan(key);
    host.append(button);
  }
  const gap = a.total-b.total;
  text('savings',gap === 0 ? 'Both plans use the same RAM' :
    (gap > 0 ? 'B' : 'A') + ' needs ' + difference(Math.abs(gap)) + ' less RAM');
  text('pairFinding',verdict === 'ahead' ?
    'The 95% interval favors A on these tasks.' :
    'The 95% interval includes zero. These results leave the order uncertain.');
  // A symmetric axis keeps zero in the middle even for a negative paired estimate.
  const extent = Math.max(1,Math.ceil(Math.max(Math.abs(low),Math.abs(high))*1.12));
  const position = n => (50+50*n/extent)+'%';
  $('pairRange').style.left = position(low);
  $('pairRange').style.width = (50*(high-low)/extent)+'%';
  $('pairDot').style.left = position(diff);
  text('intervalLabel','A − B on shared tasks · '+signed(diff)+' points · 95% interval '+signed(low)+' to '+signed(high));
  const {shared,saved,addA,addB,both} = Coding.transfer(a,b);
  const gb = n => (n/1e9).toFixed(2)+' GB';
  show('reuse',saved > 0);
  if (saved) {
    text('reuseTitle','Keep both builds in '+gb(both)+' of disk space');
    text('reuseBody','Already have A? Add '+gb(addB)+' for B. Starting with B? Add '+gb(addA)+' for A.');
    text('reuseHelp','Both builds use the same '+gb(saved)+' Engram table. Run both commands from the same '+
      'folder to keep one copy. Leave extra space for temporary files.');
  }
  const links = $('pairLinks');
  links.replaceChildren();
  for (const [i,{row,source,build}] of items.entries()) {
    const group = el('div');
    group.append(el('strong',(i ? 'B' : 'A') + ' · ' + source.repo));
    group.append(el('p',row.deepswe_graded_tasks+'/113 coding and '+row.tb21_graded_tasks+
      '/88 terminal tasks graded. '+attempts(row)+'.'));
    group.append(el('p','Terminal-Bench 2.1 used '+row.serving+'.'));
    for (const f of build.files) {
      const link = el('a',f.path);
      link.href = 'https://huggingface.co/'+source.repo+'/blob/'+source.revision+'/'+f.path;
      link.target = '_blank'; link.rel = 'noopener';
      const same = shared.some(file => file.path === f.path);
      const note = f.bytes.toLocaleString('en-US')+' bytes' + (same ? ' · Shared by A and B' : '');
      group.append(link,el('small',note,same ? 'sharedFile' : undefined));
    }
    links.append(group);
  }
  const bytes = Math.abs(Fit.size(a.build)-Fit.size(b.build));
  const delta = bytes === 0 ? 'Both downloads have the same size.' :
    'The downloads differ by '+ (bytes >= 1e9 ? (bytes/1e9).toFixed(2)+' GB' :
    (bytes/1e6).toFixed(2)+' MB') + '.';
  text('pairMethod',delta + (a.source.repo === b.source.repo ?
    ' Both builds come from the same repository.' : ' These builds come from different repositories.') +
    ' Training, settings and hardware can also affect the scores.');
}


function render() {
  controls();
  const result = Coding.rank(catalog,scores,state);
  text('summary',result.fits.length + ' of ' + result.options.length + ' fit in ' + size(Fit.available(state)));
  const notes = [];
  if (state.reserve < 1) notes.push('Leave room for the runtime, OS and other apps.');
  if (state.kv !== 'f16') notes.push('Compressed caches can change output quality. Scores stay at the benchmark settings.');
  show('constraint',notes.length);
  text('constraint',notes.join(' '));
  renderPair();
  renderPick(result);
  renderRows(result);
}

function select(key) {
  state.focus = key;
  render();
  $('selection').focus({preventScroll:true});
  $('selection').scrollIntoView({block:'nearest'});
}

async function copy(value,button) {
  let message;
  try {
    await navigator.clipboard.writeText(value);
    message = button === 'copyCommand' ? 'Command copied' :
      button === 'copyPair' ? 'Comparison link copied' : 'Settings link copied';
  } catch {
    // The Space may be embedded in a frame without clipboard access.
    if (button === 'copyCommand') {
      instructions(true);
      const range = document.createRange();
      range.selectNodeContents($('command'));
      const selection = window.getSelection();
      selection.removeAllRanges(); selection.addRange(range);
      $('command').scrollIntoView({block:'nearest'});
      message = 'Command selected. Use your device’s Copy action.';
    } else {
      show('manual',true);
      $('linkText').value = value;
      $('dismiss').dataset.returnTo = button;
      $('linkText').focus();
      $('linkText').select();
      return;
    }
  }
  text('feedback',message);
  show('feedback',true);
  clearTimeout(reportTimer);
  reportTimer = setTimeout(() => show('feedback',false),3000);
}

async function loadScores() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(),10000);
  $('retry').disabled = $('retryPairs').disabled = true;
  try { verified = await Coding.retrieve(catalog,controller.signal); }
  catch { verified = null; }
  finally { clearTimeout(timeout); $('retry').disabled = $('retryPairs').disabled = false; }
  setupPairs();
  render();
}

async function main() {
  const result = await fetch('plans.json',{credentials:'omit'});
  if (!result.ok) throw Error('Memory data unavailable');
  catalog = Fit.catalog(await result.json());
  state = Coding.decode(location.hash,catalog);
  for (const id of [...settings,'frontier','showAll','common']) $(id).onchange = () => { read();render(); };
  $('localTable').onchange = () => { state.table = $('localTable').value; render(); };
  $('query').oninput = () => { state.query = $('query').value; state.focus = ''; render(); };
  $('presets').onclick = event => {
    const value = Number(event.target.dataset.gib);
    if (!value) return;
    $('memory').value = value;
    if (state.reserve >= value) $('reserve').value = 3;
    read();render();
  };
  $('rows').onclick = event => {
    const button = event.target.closest('button[data-key]');
    if (button) select(button.dataset.key);
  };
  $('reset').onclick = () => { state = Coding.decode('',catalog); instructions(false); render(); };
  $('expand').onclick = () => instructions($('instructions').hidden);
  $('copyCommand').onclick = () => copy($('command').textContent,'copyCommand');
  for (const id of ['copyLink','copyPair']) {
    $(id).onclick = () => copy('https://paul-cch.github.io/which-gguf/coding-models/#'+Coding.encode(state),id);
  }
  $('compare').onclick = () => {
    state.pair = state.pair ? '' : defaultPair;
    renderPair();
  };
  $('pairSelect').onchange = () => { state.pair = $('pairSelect').value; renderPair(); };
  for (const button of document.querySelectorAll('[data-pair]')) {
    button.onclick = () => { state.pair = button.dataset.pair; renderPair(); };
  }
  $('dismiss').onclick = () => { show('manual',false); $($('dismiss').dataset.returnTo).focus(); };
  $('retry').onclick = $('retryPairs').onclick = loadScores;
  window.addEventListener('hashchange',() => {
    if (location.hash && !location.hash.includes('=')) return;
    state = Coding.decode(location.hash,catalog);
    render();
  });
  await loadScores();
  show('load',false); show('app',true);
  $('copyLink').disabled = false;
}

main().catch(() => {
  text('load','The memory plans could not load. Check your connection and reload the page.');
});
