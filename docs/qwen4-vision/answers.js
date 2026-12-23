/* Each square compares one Q8 response with the BF16 response to the same chart. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const versions = ['standard','padded'];
  const names = {bf16:'BF16',standard:'ggml-org Q8',padded:'Padded Q8'};
  const byGroup = {human:'Human',machine:'Machine'};
  const signs = {gain:'+',loss:'−',same:'',miss:''};
  let all, rows, selected = 0;
  function matched(row, key) {
    return row[key].score >= ($('scoring').value === 'exact' ? 2 : 1);
  }
  function status(row, key) {
    const base = matched(row,'bf16');
    return matched(row,key) ? (base ? 'same' : 'gain') : (base ? 'loss' : 'miss');
  }
  function inspect(i) {
    selected = Math.min(Math.max(0,i),rows.length-1);
    const item = rows[selected];
    const label = byGroup[item.group] + ' question · Test row ' + item.row;
    $('answer-row').textContent = label;
    const desc = ['bf16',...versions].map(key => {
      const match = matched(item,key) ? 'correct' : 'incorrect';
      const changed = key === 'bf16' ? '' : item[key].changed ? ', changed' : ', unchanged';
      return names[key] + ' ' + match + changed;
    }).join(' · ');
    $('answer-detail').textContent = (item.agree ? 'The Q8 answers agree. ' : 'The Q8 answers differ. ') + desc;
    for (const key of versions) {
      const grid = $(key+'-grid');
      grid.querySelector('.selected')?.classList.remove('selected');
      grid.children[selected].classList.add('selected');
      grid.setAttribute('aria-valuenow',selected+1);
      grid.setAttribute('aria-valuetext',label+'. '+desc);
    }
  }
  function compare() {
    const group = $('questions').value;
    rows = all.filter(r => group === 'all' || r.group === group);
    const n = rows.length;
    const reference = rows.filter(r => matched(r,'bf16')).length;
    $('bf16-score').textContent = 'BF16 answered ' + reference + ' of ' + n + ' correctly. The Q8 files agreed on ' +
      rows.filter(r => r.agree).length + ' of ' + n + '.';
    for (const key of versions) {
      const grid = $(key+'-grid');
      grid.replaceChildren();
      grid.setAttribute('aria-valuemax',n);
      let gain = 0, loss = 0, changed = 0;
      rows.forEach((item,i) => {
        const result = status(item,key);
        const tile = document.createElement('span');
        tile.className = result;
        tile.dataset.i = i;
        tile.setAttribute('aria-hidden','true');
        if (result === 'gain') gain++;
        if (result === 'loss') loss++;
        if (item[key].changed) changed++;
        tile.textContent = signs[result] || (item[key].changed ? '·' : '');
        grid.append(tile);
      });
      $(key+'-score').textContent = (reference + gain - loss) + ' / ' + n;
      $(key+'-summary').textContent = changed + ' changed · ' + gain + ' gained · ' + loss + ' lost';
    }
    const first = rows.findIndex(r => versions.some(k => ['gain','loss'].includes(status(r,k))));
    inspect(Math.max(first,0));
    $('next-change').disabled = !rows.some(r => versions.some(k => r[k].changed));
  }
  function init(data) {
    if (data.length !== 100 || data.filter(x => x.group === 'human').length !== 50 ||
        new Set(data.map(r => r.row)).size !== 100) throw Error('Incomplete question data');
    all = data;
    for (const key of versions) {
      const grid = $(key+'-grid');
      function point(event) {
        const i = event.target.dataset.i;
        if (i !== undefined && Number(i) !== selected) inspect(Number(i));
      }
      grid.addEventListener('pointerover',point);
      grid.addEventListener('click',point);
      grid.addEventListener('keydown',e => {
        const next = {Home:0,End:rows.length-1,ArrowUp:selected-10,ArrowDown:selected+10,
          ArrowLeft:selected-1,ArrowRight:selected+1};
        if (!Object.hasOwn(next,e.key)) return;
        e.preventDefault();
        inspect(next[e.key]);
      });
    }
    $('questions').addEventListener('change',compare);
    $('scoring').addEventListener('change',compare);
    $('next-change').addEventListener('click',() => {
      for (let n = 1; n <= rows.length; n++) {
        const i = (selected+n)%rows.length;
        if (versions.some(k => rows[i][k].changed)) { inspect(i); return; }
      }
    });
    compare();
    $('answer-explorer').hidden = false;
  }
  fetch('questions.json').then(r => {
    if (!r.ok) throw Error('Question data unavailable');
    return r.json();
  }).then(init).catch(() => { $('answer-explorer').hidden = true; });
})();
