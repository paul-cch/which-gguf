'use strict';

const $ = id => document.getElementById(id);
const show = (id, value) => { $(id).hidden = !value; };
const text = (id, value) => { $(id).textContent = value; };
const gib = n => (n / Fit.GiB).toFixed(2);
const size = n => gib(n) + ' GiB';
const score = n => n.toFixed(2).replace(/0$/, '');
const short = name => name.replace(/-(Uncensored|Preview|Unbound|abliterated-UD|pi-adapted|super-adapter)$/, ' · $1');
const settings = ['memory','reserve','ctx','kv','metric','coverage'];
let catalog, scores, state, selected, reportTimer;

function el(tag, label, cls) {
  const part = document.createElement(tag);
  if (cls) part.className = cls;
  if (label !== undefined) part.textContent = label;
  return part;
}

function read() {
  const params = new URLSearchParams(Coding.encode(state));
  for (const id of settings) params.set(id,$(id).value);
  state = Coding.decode(params.toString(),catalog);
  state.focus = '';
  state.showAll = $('showAll').checked;
  state.frontier = $('frontier').checked;
  state.query = $('query').value;
}

function controls() {
  for (const id of settings) $(id).value = state[id];
  $('reserve').max = state.memory - .25;
  $('query').value = state.query;
  for (const id of ['showAll','frontier']) $(id).checked = state[id];
  for (const button of document.querySelectorAll('[data-gib]'))
    button.setAttribute('aria-pressed', Number(button.dataset.gib) === state.memory);
  for (const label of document.querySelectorAll('.scoreField')) label.hidden = !scores;
  $('app').classList.toggle('memoryOnly',!scores);
  show('fallback',!scores);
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
    if (row && (row.status !== 'official' || row.tb21_scored < 88))
      identity.append(el('small',row.status !== 'official' ? 'Provisional' : '87 of 88 terminal tasks','labelNote'));
    const metric = el('span',undefined,'metric');
    if (row) metric.append(interval(row),el('b',score(points)));
    else metric.append(el('b',gib(Fit.size(build))));
    const ram = el('span',undefined,'ram');
    ram.append(el('b',gib(total)));
    if (spare < 0) ram.append(el('small','over'));
    button.append(identity,metric,ram);
    const description = row ? Coding.labels[state.metric] + ' ' + score(points) +
      ', 95% interval ' + row[state.metric+'_ci_low'] + ' to ' + row[state.metric+'_ci_high'] : size(Fit.size(build)) + ' on disk';
    button.setAttribute('aria-label', [source.repo,build.quant,description,size(total)+' RAM',spare < 0 ? 'over budget':'fits'].join(', '));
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
      else { state.query=''; state.coverage='complete'; }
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
  $('selection').classList.toggle('over',over);
  text('category',over ? 'Over budget' : selected === list.maximum ?
    (scores ? 'Highest score that fits' : 'Smallest file by RAM') : 'Selected file');
  const repo = 'https://huggingface.co/' + source.repo;
  $('open').href = repo + '/tree/' + source.revision;
  text('name',short(source.name));
  text('publisher',source.repo.split('/')[0]);
  text('quant',build.quant);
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
    text('deep',row.deepswe_passed + ' / ' + row.deepswe_total + ' · ' + score(row.deepswe) + '%');
    text('terminal',score(row.tb21) + ' / 100');
    const notes = [];
    if (row.tb21_scored < 88) notes.push('One missing terminal task counts as zero.');
    if (row.status !== 'official') notes.push('Provisional DeepSWE run using '+row.deepswe_harness+'.');
    if (notes.length) { show('coverageNote',true); text('coverageNote',notes.join(' ')); }
  }
  text('disk',size(Fit.size(build)) + ' to download · ' + (build.files.length === 1 ? '1 file' : build.files.length + ' files'));
  text('command',Coding.command(selected,state));
  $('copyCommand').disabled = over;
  $('files').replaceChildren();
  for (const part of build.files) {
    const line = el('li');
    const link = el('a',part.path + ' · ' + size(part.bytes));
    link.href = repo + '/blob/' + source.revision + '/' + part.path;
    link.target = '_blank'; link.rel = 'noopener';
    line.append(link,el('code',part.sha256));
    $('files').append(line);
  }
  const smaller = list.fits.find(x => x.total < total && x.frontier);
  const target = selected !== list.maximum ? list.maximum : smaller;
  show('swap',scores && target);
  if (scores && target) {
    text('swap',selected !== list.maximum ? 'Back to the highest score that fits →' :
      'Use ' + size(total - target.total) + ' less RAM for ' + score(points - target.points) + ' fewer points →');
    $('swap').onclick = () => select(target.key);
  }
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
    message = button === 'copyLink' ? 'Settings link copied' : 'Command copied';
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
  $('retry').disabled = true;
  try { scores = await Coding.retrieve(catalog,controller.signal); }
  catch { scores = null; }
  finally { clearTimeout(timeout); $('retry').disabled = false; }
  render();
}

async function main() {
  const result = await fetch('plans.json',{credentials:'omit'});
  if (!result.ok) throw Error('Memory data unavailable');
  catalog = Fit.catalog(await result.json());
  state = Coding.decode(location.hash,catalog);
  for (const id of [...settings,'frontier','showAll']) $(id).onchange = () => { read();render(); };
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
  $('copyLink').onclick = () => copy('https://paul-cch.github.io/which-gguf/coding-models/#'+Coding.encode(state),'copyLink');
  $('dismiss').onclick = () => { show('manual',false); $('copyLink').focus(); };
  $('retry').onclick = loadScores;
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
