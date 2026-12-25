/* Only the explicit download links leave this page. Prompt creation and grading stay local. */
(function () {
  'use strict';
  const reg = window.ParcelTest;
  const $ = id => document.getElementById(id);
  const number = n => n.toLocaleString('en-US');
  const fixed = new Map(Array.from(document.querySelectorAll('[data-test-input]')).map(a =>
    [Number(a.dataset.testInput), a.getAttribute('href')]));
  if (!reg || fixed.size !== 4) return;
  const expected = $('published-key').textContent.trim().split(/\s+/);
  const context = $('length');
  let sample = null;
  let previousURL = '';
  let lastScore = '';
  let version = 0;
  let round = 0;
  const tell = message => { $('notice').textContent = message; };
  const clearResult = () => {
    lastScore = '';
    $('scorecard').hidden = true;
    $('answer-error').textContent = '';
    $('grade').disabled = !$('answer').value.trim();
  };

  function bindDownload(text, filename) {
    if (previousURL) URL.revokeObjectURL(previousURL);
    previousURL = URL.createObjectURL(new Blob([text], {type:'text/plain;charset=utf-8'}));
    $('save').href = previousURL;
    $('save').download = filename;
  }

  function reset() {
    version += 1;
    sample = null;
    $('answer').value = '';
    $('reveal').open = false;
    $('key').textContent = '';
    $('manual').hidden = true;
    $('prompt').value = '';
    $('trial-actions').hidden = true;
    $('response').hidden = true;
    $('copy').disabled = false;
    $('save').removeAttribute('href');
    if (previousURL) URL.revokeObjectURL(previousURL);
    previousURL = '';
    clearResult();
    tell('');
    const n = Number(context.value);
    const plan = reg.layout(n);
    const published = $('mode').value === 'original';
    $('size').textContent = number(plan.count) + ' records';
    $('budget').textContent = number(n + 512) + ' positions with a 512-token reply';
    $('outside').hidden = n + 512 <= 131072;
    $('build').hidden = published;
    $('build').textContent = 'Make a prompt';
    $('mode-help').textContent = published ?
      'Use one of the four original files. All four have the same three codes.' :
      'Create new codes on this device. Save or copy the prompt before leaving the page.';
    $('steps').textContent = published ? 'Download the text file. Send its contents in a new chat.' :
      'Send the whole prompt in a new chat. Use plain text and turn off search or file indexing.';
    if (published) {
      sample = {tokens:n, expected, count:plan.count, targets:plan.targets, original:true};
      $('save').href = fixed.get(n);
      $('save').removeAttribute('download');
      $('copy').hidden = true;
      showSample();
    }
  }

  function setMode(value, n) {
    $('mode').value = value;
    for (const opt of context.options) {
      opt.disabled = value === 'original' && !fixed.has(Number(opt.value));
      opt.hidden = opt.disabled;
    }
    context.value = String(value === 'original' && !fixed.has(n) ? 2048 : n);
    reset();
  }

  function showSample() {
    $('trial-actions').hidden = false;
    $('response').hidden = false;
    $('key').textContent = sample.expected.join(' ');
    $('identifier').textContent = sample.original ? 'Published test' : 'Fresh test ' + round;
    $('save').textContent = 'Save ' + number(sample.count) + ' rows (.txt)';
    $('rows').textContent = reg.names.map((name,i) => name + ' on row ' + number(1 + sample.targets[i])).join(' · ');
  }

  $('build').addEventListener('click', () => {
    reset();
    try {
      sample = reg.make(Number(context.value));
      round += 1;
      bindDownload(sample.text, 'parcels-' + sample.tokens + '-test-' + round + '.txt');
      $('build').textContent = 'New codes';
      $('copy').hidden = false;
      showSample();
      tell('Ready. Save or copy this prompt, then keep the page open to check the answer.');
    } catch (error) {
      tell('Could not generate the file. Try a current browser or select the published test.');
    }
  });

  async function copy(value, message, tag) {
    const current = version;
    try {
      await navigator.clipboard.writeText(value);
      if (current === version && (tag === 'prompt' || lastScore === value)) {
        if (tag === 'prompt') tell(message);
        else $('copied').textContent = message;
      }
    } catch {
      if (current !== version) return;
      if (tag === 'prompt') {
        $('manual').hidden = false;
        $('prompt').value = value;
        $('prompt').focus();
        $('prompt').select();
        tell('Clipboard unavailable. Copy the selected text or save the file.');
      } else if (lastScore === value) {
        $('copied').textContent = value;
      }
    }
  }

  function showResult() {
    if (!sample || !$('answer').value.trim()) return;
    clearResult();
    const text = $('answer').value;
    try {
      const result = reg.grade(text, sample.expected);
      const n = result.found.filter(Boolean).length;
      const label = result.exact ? 'Exact answer' :
        result.codes_in_order ? 'Right codes with extra text' :
        n === 3 ? 'Check order or extra codes' : n + ' of 3 codes found';
      $('verdict').textContent = label;
      $('explanation').textContent = result.exact ? 'All three codes in order, with no extra text.' :
        result.codes_in_order ? 'The three six-digit numbers match in order. The instruction asked for numbers alone.' :
        'Finding a code anywhere in a reply counts as a hit. For an exact answer, give only the three codes in order.';
      $('outcomes').replaceChildren(...reg.names.map((name,i) => {
        const node = document.createElement('span');
        node.className = result.found[i] ? 'ok' : 'miss';
        node.textContent = name + (result.found[i] ? ' ✓ found' : ' × missing');
        return node;
      }));
      lastScore = 'Three-code retrieval · ' + (sample.original ? 'published' : 'fresh') + ' register · ' +
        number(sample.count) + ' rows · ' + n + '/3 codes present · ' +
        (result.exact ? 'exact answer' : 'no exact match') + '\nhttps://paul-cch.github.io/which-gguf/recall/#try';
      $('copied').textContent = '';
      $('scorecard').hidden = false;
    } catch (error) {
      $('answer-error').textContent = error.message;
    }
  }
  $('copy').addEventListener('click', () => {
    if (sample && !sample.original) copy(sample.text,'Prompt copied. Paste it into a fresh chat.','prompt');
  });
  $('summary').addEventListener('click', () => {
    if (lastScore) copy(lastScore,'Copied the score and test link. Your answer stays here.','score');
  });
  $('mode').addEventListener('change', () => setMode($('mode').value,Number(context.value)));
  context.addEventListener('change', reset);
  $('answer').addEventListener('input',clearResult);
  $('grade').addEventListener('click',showResult);
  $('clear').addEventListener('click', () => {
    $('answer').value = '';
    $('reveal').open = false;
    clearResult();
    $('answer').focus();
  });
  for (const n of reg.lengths) {
    const option = new Option(number(n) + ' tokens',String(n));
    context.add(option);
  }
  for(const a of document.querySelectorAll('[data-open]')) {
    a.addEventListener('click', () => setMode('original',Number(a.dataset.open)));
  }
  setMode('new',7680);
  $('build-panel').hidden = false;
  $('loading').hidden = true;
})();
