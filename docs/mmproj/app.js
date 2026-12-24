'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const number = n => n.toLocaleString('en-US');
  const put = (id,text) => { $(id).textContent = text; };
  function add(host,tag,text) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    host.append(el);
    return el;
  }
  let catalog;
  try {
    catalog = Projectors.index(QwenVisionFiles);
    if (catalog.byKey.size !== 54 || catalog.bySHA.size !== 34 ||
        Object.values(catalog.examples).flat().some(item => !item)) throw Error();
  } catch {
    put('loading','The file list could not load. Reload the page or check the pinned files below.');
    return;
  }
  const inputs = [$('first'),$('second')];
  for (const item of catalog.byKey.values()) {
    const dir = item.path.includes('/') ? ' · '+item.path.split('/')[0] : '';
    for (const input of inputs) input.add(new Option(item.repo+dir,item.key));
  }
  function read() {
    return inputs.map(input => catalog.byKey.get(input.value));
  }
  function render(pair) {
    const [a,b] = pair;
    const {exact,reordered,result} = Projectors.compare(a,b);
    $('digests').replaceChildren();
    for (const [i,item] of pair.entries()) {
      inputs[i].value = item.key;
      const letter = i ? 'B' : 'A';
      const link = $('open'+letter);
      link.href = item.link;
      link.textContent = item.path+' ↗';
      link.setAttribute('aria-label','Open '+item.repo+' at revision '+item.rev.slice(0,8)+', '+item.path);
      const record = add($('digests'),'div');
      add(record,'b',letter+' · '+item.repo);
      add(record,'p',number(item.bytes)+' bytes · '+number(item.header)+' in the header');
      add(record,'code',item.sha);
    }
    put('whole',exact ? 'Identical' : 'Different');
    put('order',reordered ? 'Different' : 'Matches');
    put('result',result);
    for (const button of document.querySelectorAll('[data-choice]')) {
      const [x,y] = catalog.examples[button.dataset.choice];
      button.setAttribute('aria-pressed',String(x === a && y === b));
    }
    $('manual').hidden = true;
  }
  for (const input of inputs) input.onchange = () => render(read());
  for (const btn of document.querySelectorAll('[data-choice]')) {
    btn.onclick = () => render(catalog.examples[btn.dataset.choice]);
  }
  window.addEventListener('hashchange',() => {
    if (!location.hash || location.hash.includes('=')) render(catalog.decode(location.hash));
  });
  let timer;
  $('copy').onclick = async () => {
    const link = 'https://paul-cch.github.io/which-gguf/mmproj/#'+Projectors.encode(...read());
    try {
      await navigator.clipboard.writeText(link);
      put('message','Comparison link copied');
      $('message').hidden = false;
      clearTimeout(timer);
      timer = setTimeout(() => { $('message').hidden = true; },2500);
    } catch {
      $('manual').hidden = false;
      $('toCopy').value = link;
      $('toCopy').focus();
      $('toCopy').select();
    }
  };
  $('dismiss').onclick = () => { $('manual').hidden = true; $('copy').focus(); };
  let ticket = 0;
  function status(message,loading=false) {
    put('status',message);
    $('status').hidden = false;
    $('reading').hidden = $('cancel').hidden = !loading;
    $('choose').disabled = $('lookup').disabled = loading;
    $('hits').hidden = true;
    $('hits').replaceChildren();
  }
  function found(sha,size) {
    let matches;
    try {
      matches = catalog.lookup(sha,size);
    } catch (error) {
      status(error.message);
      return;
    }
    if (!matches.length) {
      status('No exact match among these 54 files. This alone doesn’t tell you if the file works.');
      return;
    }
    const suffix = matches.length === 1 ? 'one listed file.' : matches.length+' listed files.';
    status((size ? 'Your file matches ' : 'That hash matches ')+suffix+' All 334 vision tensors match the other listed projectors.');
    const area = $('hits');
    area.hidden = false;
    add(area,'code',matches[0].sha);
    add(area,'p','Select a match to use it as file A.');
    for (const item of matches) {
      const button = add(area,'button',item.repo+' · '+item.path);
      button.type = 'button';
      button.onclick = () => {
        render([item,read()[1]]);
        $('first').focus({preventScroll:true});
        $('pairing').scrollIntoView({block:'start'});
      };
    }
  }
  $('lookup').onclick = () => found($('sha').value);
  $('sha').onkeydown = event => {
    if (event.key === 'Enter' && !$('lookup').disabled) $('lookup').click();
  };
  $('choose').onclick = () => $('file').click();
  $('cancel').onclick = () => {
    ticket++;
    status('Check stopped. No file was uploaded.');
    $('choose').focus();
  };
  $('file').onchange = async () => {
    const file = $('file').files[0];
    $('file').value = '';
    if (!file) return;
    const id = ++ticket;
    if (!catalog.lengths.has(file.size)) {
      status('This size doesn’t match a listed BF16 projector. No file contents were read.');
      return;
    }
    $('progress').value = 0;
    status('Checking the entire file on this device…',true);
    if (typeof hashGGUF !== 'function') {
      status('The local reader could not load. You can still look up a full SHA-256 below.');
      return;
    }
    await hashGGUF(file,data => {
      if (ticket !== id) return;
      if (data.error) {
        status('Couldn’t read this file. You can still look up a full SHA-256 below.');
      } else if (data.sha) {
        found(data.sha,file.size);
      } else {
        $('progress').value = data.pos/file.size;
      }
    },() => ticket !== id,2**21);
  };
  render(catalog.decode(location.hash));
  $('copy').disabled = false;
  $('loading').hidden = true;
  $('tool').hidden = false;
})();
