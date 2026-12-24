'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const number = n => n.toLocaleString('en-US');
  const bytes = n => number(n) + ' bytes';
  const short = n => n < 1048576 ? bytes(n) : n < 1e9 ? (n / 1e6).toFixed(1) + ' MB' : (n / 1e9).toFixed(2) + ' GB';
  const noun = (n, one, many) => number(n) + ' ' + (n === 1 ? one : many);
  const roleName = {model: 'Model', projector: 'Vision projector', draft: 'Draft'};
  // Match the exact shard, even if a publisher or user has renamed it.
  const mxfp8 = 'bf9480107e99f7ed867aa116468d6339433b62d9f39d222b05f18d73d6321d97';
  let index, active, finished = [], sequence = 0;

  function add(parent, kind, value, css) {
    const node = document.createElement(kind);
    if (value !== undefined) node.textContent = value;
    if (css) node.className = css;
    parent.append(node);
    return node;
  }
  function link(parent, text, url) {
    const a = add(parent, 'a', text);
    a.href = url;
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
    return a;
  }
  function fail(message) {
    $('error').textContent = message;
    $('error').hidden = !message;
  }
  function mode(local) {
    if (active) return;
    $('picker').hidden = !local;
    $('by-id').hidden = local;
    $('pick-mode').setAttribute('aria-pressed', String(local));
    $('lookup-mode').setAttribute('aria-pressed', String(!local));
    $('privacy').textContent = local
      ? 'The check reads all bytes in small chunks. Large files can take a few minutes. Nothing is uploaded.'
      : 'This lookup only searches the saved index. Choose local files to verify the bytes on your device.';
    fail('');
    if (!local) $('query').focus();
  }
  function reset() {
    finished = [];
    $('cards').replaceChildren();
    $('groups').replaceChildren();
    $('notice').textContent = '';
    $('results').hidden = $('download').hidden = true;
    $('outcome').textContent = $('caveat').textContent = '';
    fail('');
  }
  function heading(kind, title, note, focus = true) {
    $('kind').textContent = kind;
    $('outcome').textContent = title;
    $('caveat').textContent = note;
    $('results').hidden = false;
    $('notice').textContent = title;
    if (focus) {
      $('outcome').focus({preventScroll: true});
      $('results').scrollIntoView({block: 'start'});
    }
  }
  function digest(parent, sha, label) {
    const row = add(parent, 'div', undefined, 'digest');
    const text = add(row, 'b', sha);
    const button = add(row, 'button', 'Copy', 'outline');
    button.type = 'button';
    button.setAttribute('aria-label', 'Copy ' + label + ' SHA-256');
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(sha);
        button.textContent = 'Copied';
        $('notice').textContent = 'Checksum copied';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(text);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = 'Select Copy';
      }
      setTimeout(() => { button.textContent = 'Copy'; }, 2600);
    });
  }
  function more(parent, items, cap, label, append) {
    items.slice(0, cap).forEach(item => append(parent, item));
    if (items.length <= cap) return;
    const details = add(parent, 'details');
    add(details, 'summary', 'Show ' + number(items.length - cap) + ' more ' + label);
    details.addEventListener('toggle', () => {
      items.slice(cap).forEach(item => append(details, item));
    }, {once: true});
  }
  function tableWarning(node) {
    node.replaceChildren();
    add(node, 'strong', 'Using stock llama.cpp? ');
    node.append('Part 8 of DeepSeek V4.1 Flash 1214 UD-Q8_K_XL is an MXFP8 table that stock llama.cpp can’t read correctly. Keep Q8_0 if you already have it, or use ');
    add(node, 'code', '--ple');
    node.append(' with a Q8_0 or BF16 table. ');
    link(node, 'Read Unsloth’s instructions', 'https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/README.md#mxfp8-note');
  }
  function sources(parent, file, includeTags = true) {
    if (file.sha === mxfp8) tableWarning(add(parent, 'p', undefined, 'warning'));
    if (file.paths.length) {
      add(parent, 'h4', 'Hugging Face · ' + noun(file.paths.length, 'path', 'paths'));
      more(parent, file.paths, 3, 'paths', (target, path) => {
        const row = add(target, 'div', undefined, 'origin');
        const a = link(row, path.repo, GGUFIndex.link(path));
        add(a, 'small', path.name);
        const ref = add(row, 'code', path.revision.slice(0, 10));
        ref.title = 'Revision ' + path.revision;
      });
    } else {
      add(parent, 'p', 'No identical Hugging Face file in this index.');
    }
    if (includeTags && file.layers.length) {
      add(parent, 'h4', 'Ollama layers');
      const tags = add(parent, 'div', undefined, 'tags');
      for (const layer of file.layers) {
        link(tags, layer.tag + ' · ' + roleName[layer.role], 'https://ollama.com/library/' + layer.tag);
      }
    }
  }
  function card(title, flag, tone = 'ok', parent = $('cards')) {
    const section = add(parent, 'article', undefined, 'box');
    const row = add(section, 'div', undefined, 'head-row');
    add(row, 'h3', title);
    add(row, 'span', flag, tone);
    return section;
  }
  function presentManifest(result, partial) {
    const title = result.tags[0];
    const section = card(title, partial ? 'Possible manifest' : 'Ollama manifest', 'uncertain');
    const tags = add(section, 'div', undefined, 'tags');
    for (const tag of result.tags) link(tags, tag, 'https://ollama.com/library/' + tag);
    add(section, 'p', 'Manifest SHA-256 · the first 12 characters form the short ID.');
    digest(section, result.id, 'manifest');
    for (const [role, sha, size] of result.layers) {
      const file = index.check(sha, size);
      const layer = add(section, 'section', undefined, 'layer');
      add(layer, 'h4', roleName[role] + ' layer · ' + short(size));
      add(layer, 'p', bytes(size) + ' · SHA-256');
      digest(layer, sha, role);
      sources(layer, file, false);
    }
  }
  function search(query) {
    if (!index || active) return;
    reset();
    const result = index.lookup(query);
    if (!result) {
      fail('Use a SHA-256 checksum, a 12–64 character hexadecimal ID or an Ollama tag such as gemma4:12b.');
      $('query').focus();
      return;
    }
    const {type, files, manifests} = result;
    const count = files.length + manifests.length;
    const partial = type === 'digest' && result.query.length < 64;
    let title, note;
    if (!count) {
      title = 'No match in this snapshot';
      note = 'The model might be newer or outside the selected repositories. A missing result says nothing about file integrity. To check a download, choose the local file and supply the publisher’s full SHA-256.';
    } else if (partial) {
      title = noun(count, 'possible match', 'possible matches');
      note = 'A prefix is a clue. Check the full digest before relying on a match. No local bytes were read.';
    } else if (type === 'tag') {
      title = result.query;
      note = 'This snapshot lists ' + noun(manifests[0].layers.length, 'weight layer', 'weight layers') +
        ' for this tag. The tag can change. Compare the manifest ID with your installed version.';
    } else {
      title = 'Checksum found';
      note = 'These records list that full digest. Choose a local file to verify its contents.';
    }
    for (const m of manifests) presentManifest(m, partial);
    for (const file of files) {
      const section = card(file.paths[0]?.name || file.layers[0].tag, partial ? 'Possible file' : 'Listed checksum', 'uncertain');
      add(section, 'p', bytes(file.size) + ' · SHA-256');
      digest(section, file.sha, 'file');
      sources(section, file);
    }
    heading('Index lookup', title, note);
  }

  function showFile(item) {
    const {name, sha, size, record, expected, gguf} = item;
    const mismatch = expected && expected !== sha;
    const label = mismatch ? 'Checksum differs' : expected ? 'Checksum matches' :
      record ? 'File matches' : gguf ? 'Outside this index' : 'No known match';
    const section = card(name || 'Local file', label, mismatch ? 'bad' : expected || record ? 'ok' : 'uncertain');
    add(section, 'p', bytes(size) + ' · SHA-256');
    digest(section, sha, 'file');
    if (mismatch) add(section, 'p', 'This file differs from the checksum you supplied. Check the source and selected file before using it.');
    if (record) {
      if (!gguf) add(section, 'p', 'The listed bytes match, but the file lacks the GGUF signature. This can be another model format.');
      sources(section, record);
    } else if (!gguf) {
      add(section, 'p', 'This file does not start with the GGUF signature. It may be another format, a partial download or a metadata file.');
    } else {
      add(section, 'p', 'The file starts with GGUF. Its checksum is absent from the snapshot. A different revision or a damaged download can both lead to this result.');
    }
  }
  function showGroups() {
    const groups = index.groups(finished.map(item => item.sha));
    if (!groups.length) return;
    more($('groups'), groups, 2, 'split sets', (parent, group) => {
      const {repo, revision, prefix, present, total, missing, unlisted} = group;
      const section = add(parent, 'article', undefined, 'set');
      const h = add(section, 'div', undefined, 'head-row');
      add(h, 'h3', prefix);
      add(h, 'span', number(present) + ' of ' + number(total) + ' parts matched', present === total ? 'ok' : 'uncertain');
      const line = add(section, 'p');
      link(line, repo + ' · ' + revision.slice(0, 10), 'https://huggingface.co/' + repo + '/tree/' + revision);
      if (present === total) add(section, 'p', 'All numbered parts have matching bytes. Use the original filenames in one folder to load them together.');
      if (unlisted) add(section, 'p', noun(unlisted, 'part is', 'parts are') + ' absent from this index. The set cannot be confirmed.');
      if (!unlisted && missing.length) {
        const remaining = missing.reduce((n, path) => n + group.parts.get(path.part).size, 0);
        add(section, 'p', short(remaining) + ' still needed for this set.').title = bytes(remaining);
      }
      if (present === total && total > 1) {
        const best = index.alternatives(group)[0];
        if (best) {
          const button = add(section, 'button', 'Find other downloads with matching parts', 'outline');
          button.type = 'button';
          button.onclick = () => {
            const current = index.sets.get(group.parts.get(1).path.key);
            compareDownloads(current, best.group);
            $('matches').focus({preventScroll: true});
            $('reuse').scrollIntoView();
          };
        }
      }
      if (missing.length) {
        const extra = add(section, 'details');
        add(extra, 'summary', 'See the other parts in this revision');
        for (const path of missing) link(extra, path.name, GGUFIndex.link(path));
      }
    });
  }
  function reader() {
    let aborted = false;
    return {
      terminate() { aborted = true; },
      postMessage(file) {
        hashGGUF(file, data => {
          if (!aborted) this.onmessage({data});
        }, () => aborted, 1024 * 1024);
      }
    };
  }
  function running(yes) {
    $('reading').hidden = !yes;
    $('target').hidden = $('manual').hidden = yes;
    for (const btn of document.querySelectorAll('.switch button, [data-query], #choose, #find, .part button')) btn.disabled = yes;
  }
  function complete(stopped, reason) {
    active?.terminate();
    active = null;
    sequence++;
    running(false);
    $('stage').textContent = $('rate').textContent = '';
    if (reason) fail(reason);
    if (!finished.length) {
      if (stopped) $('notice').textContent = 'File check stopped';
      $('choose').focus();
      return;
    }
    showGroups();
    const matches = finished.filter(f => f.record).length;
    const expected = finished[0].expected;
    const title = expected ? (expected === finished[0].sha ? 'The checksum matches' : 'The checksum differs') :
      (matches + ' of ' + noun(finished.length, 'file', 'files') + ' matched');
    const duplicates = finished.length - new Set(finished.map(x => x.sha)).size;
    const extra = duplicates ? ' ' + noun(duplicates, 'repeated file', 'repeated files') + ' by content.' : '';
    const note = expected ? 'The app calculated a SHA-256 for the entire file and compared it with the one you supplied.' :
      'A file match requires the full SHA-256 and length. Check the publisher and license before using any model.';
    $('download').hidden = false;
    heading(stopped ? 'Stopped · completed checks only' : 'Local check', title, note + extra, !reason);
  }
  function scan(input) {
    if (!index || active || !input.length) return;
    mode(true);
    reset();
    const files = Array.from(input);
    const expectedText = $('expected').value.trim();
    const expected = expectedText && GGUFIndex.parse(expectedText);
    if (expectedText && (files.length !== 1 || expected?.type !== 'digest' || expected.query.length !== 64)) {
      $('manual').open = true;
      fail('Use one file and a complete 64-character SHA-256, or clear the expected checksum for a batch.');
      $('expected').focus();
      return;
    }
    let i = 0, prior = 0;
    const sum = files.reduce((total, file) => total + file.size, 0);
    if (!Number.isSafeInteger(sum) || files.some(f => !f.size || !Number.isSafeInteger(f.size))) {
      fail('Choose nonempty files with a readable size. Folders and empty files cannot be checked.');
      return;
    }
    const id = ++sequence;
    const start = performance.now();
    const failRead = () => {
      if (sequence === id) complete(true, 'The browser could not finish reading the file. Check access and try again, or use the offline Python tool.');
    };
    function update(pos) {
      const read = prior + pos;
      const elapsed = (performance.now() - start) / 1000;
      $('progress').value = read / sum;
      $('rate').textContent = Math.floor(100 * read / sum) + '% · ' + short(read) + ' of ' + short(sum) +
        (elapsed > 1 ? ' · ' + Math.round(read / elapsed / 1e6) + ' MB/s' : '');
    }
    function next() {
      const file = files[i];
      if (!file) return complete(false);
      $('stage').textContent = (i + 1) + ' of ' + files.length + ' · ' + file.name;
      update(0);
      try { active.postMessage(file); }
      catch { failRead(); }
    }
    try {
      active = reader();
      active.onmessage = ({data}) => {
        if (sequence !== id) return;
        const {name, size} = files[i];
        if (data.error || !Number.isSafeInteger(data.pos) || data.pos < 0 || data.pos > size) return failRead();
        update(data.pos);
        if (!data.sha) return;
        if (data.pos !== size || !/^[a-f0-9]{64}$/.test(data.sha)) return failRead();
        try {
          const record = index.check(data.sha, size);
          const item = {name, size, sha: data.sha, gguf: data.gguf, record, expected: expected?.query};
          finished.push(item);
          showFile(item);
        } catch { return failRead(); }
        prior += size;
        i++;
        next();
      };
      running(true);
      $('cancel').focus();
      next();
    } catch { failRead(); }
  }

  function save() {
    // Follow the escaping rules used by GNU sha256sum for filenames.
    const lines = finished.map(({name, sha}) => {
      const escaped = name.replaceAll('\\', '\\\\').replaceAll('\n', '\\n').replaceAll('\r', '\\r');
      return (name === escaped ? '' : '\\') + sha + '  ' + escaped + '\n';
    });
    const blob = new Blob(lines, {type: 'text/plain;charset=utf-8'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'SHA256SUMS';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }
  let compareDownloads;
  function comparison() {
    const choices = index.choices();
    const from = $('have'), to = $('want'), publisher = $('publisher'), target = $('target-publisher');
    const matches = $('matches');
    const presets = [
      ['unsloth/Qwen4-35B-A3B-GGUF', 'UD-IQ2_XXS/', 'UD-Q4_K_M/'],
      ['unsloth/DeepSeek-V4.1-Flash-1214-GGUF', 'Q8_0/', 'UD-Q8_K_XL/'],
      ['nokeepai/Qwen4-35B-A3B-Unbound-GGUF', 'IQ2_M-Paired/', 'UD-Q4_K_M/', 'unsloth/Qwen4-35B-A3B-GGUF'],
      ['ggml-org-dev/stories15M', 'split/stories15M-q8_0', 'tinyllamas/split/stories15M-q8_0', 'ggml-org/models-moved']
    ];
    const option = (parent, text, value) => parent.add(new Option(text, value));
    const keyOf = group => group.repo + '@' + group.revision;
    const first = group => group.parts.get(1).path;
    const gigabytes = value => value === 0 ? '0 GB' : short(value);
    const selected = el => choices.get(el === from ? publisher.value : target.value)[el.selectedIndex];
    const all = Array.from(choices.values()).flat();
    const labels = new Map();
    for (const [key, items] of choices) {
      for (const field of [publisher, target]) option(field, items[0].repo, key);
      const shortNames = items.map(({prefix}) => {
        const parts = prefix.split('/');
        const folder = parts.slice(0, -1).join('/');
        return folder && parts.at(-1).endsWith('-' + parts.at(-2)) ? folder : prefix;
      });
      const unique = new Set(shortNames).size === items.length;
      items.forEach((item, i) => labels.set(item, unique ? shortNames[i] : first(item).name));
    }
    function choose(field, group) {
      const repo = field === from ? publisher : target;
      repo.value = keyOf(group);
      field.replaceChildren();
      for (const item of choices.get(repo.value)) option(field, labels.get(item), first(item).name);
      field.value = first(group).name;
    }
    function fill(a, b) {
      choose(from, a);
      choose(to, b);
      draw();
    }
    compareDownloads = fill;
    function preset(n) {
      const [repo, left, right, other = repo] = presets[n];
      const a = all.find(g => g.repo === repo && g.prefix.startsWith(left));
      const b = all.find(g => g.repo === other && g.prefix.startsWith(right));
      if (a && b && a !== b) fill(a, b);
      else fill(all[0], all[1]);
    }
    let previous, alternatives;
    function matching(have, want) {
      if (previous !== have) {
        previous = have;
        alternatives = index.alternatives(have);
        matches.replaceChildren();
        const n = alternatives.length;
        const elsewhere = alternatives.filter(x => x.group.repo !== have.repo).length;
        matches.disabled = !n;
        option(matches, n ? 'Choose a match by remaining download size' : 'No other complete sets share a file', '');
        alternatives.forEach(({group, need}, i) => {
          option(matches, gigabytes(need) + ' needed · ' + group.repo + ' · ' + labels.get(group), String(i));
        });
        $('match-summary').textContent = n
          ? noun(n, 'matching set', 'matching sets') + ' in the index, including ' + number(elsewhere) + ' in other repositories. Sorted by how much you’d still need.'
          : 'This snapshot has no other complete set with a matching part. You can still compare sizes.';
      }
      const i = alternatives.findIndex(x => x.group === want);
      matches.value = i < 0 ? '' : String(i);
    }
    function draw() {
      $('link-error').hidden = true;
      const have = selected(from), want = selected(to);
      const plan = GGUFIndex.compare(have, want);
      matching(have, want);
      const warning = $('table-warning');
      warning.hidden = ![have, want].some(group => group.parts.get(8)?.sha === mxfp8);
      if (!warning.hidden) tableWarning(warning);
      const kept = plan.parts.filter(p => p.old).length;
      const cost = [plan.reuse, plan.need, plan.total];
      ['shared', 'needed', 'whole'].forEach((id, i) => {
        $(id).textContent = gigabytes(cost[i]);
        $(id).title = bytes(cost[i]);
      });
      $('fill').style.width = 100 * plan.reuse / plan.total + '%';
      const cross = publisher.value !== target.value;
      const describe = g => (cross ? g.repo + ' · ' : '') + g.prefix;
      $('build-note').textContent = describe(have) + ' → ' + describe(want);
      $('cross-note').hidden = !cross;
      $('switch-explain').textContent = !kept ? 'No whole files match. Every part in the second set has a different checksum.' :
        kept + ' of ' + want.total + ' target parts match. ' + (kept === want.total
          ? 'You already have every target part if your local files pass verification.'
          : 'You can reuse ' + bytes(plan.reuse) + ' if your local copies match.');
      $('source-revision').hidden = !cross;
      $('source-revision').href = 'https://huggingface.co/' + have.repo + '/tree/' + have.revision;
      $('revision').href = 'https://huggingface.co/' + want.repo + '/tree/' + want.revision;
      $('part-list').replaceChildren();
      for (const {file, old} of plan.parts) {
        const row = add($('part-list'), 'div', undefined, 'part');
        const info = add(row, 'div');
        link(info, file.path.name, GGUFIndex.link(file.path));
        const line = add(info, 'p');
        if (old) link(line, 'Matches current part ' + old.path.part, GGUFIndex.link(old.path));
        else line.append('New download');
        line.append(' · ' + bytes(file.size));
        add(info, 'code', file.sha);
        const button = add(row, 'button', 'Check this file', 'outline');
        button.type = 'button';
        button.disabled = Boolean(active);
        button.onclick = () => {
          if (active) return;
          reset();
          mode(true);
          $('manual').open = true;
          $('expected').value = file.sha;
          $('choose').focus();
          $('drop').scrollIntoView({block: 'center'});
        };
      }
      const safe = first(want).name.split('/').every(part =>
        /^[a-zA-Z0-9_][a-zA-Z0-9_ .()+@-]*$/.test(part) && !/[. ]$/.test(part));
      $('local-reuse').hidden = !kept || !safe;
      $('dry-run').textContent = safe
        ? "python3 -I gguf-id.pyz --target '" + GGUFIndex.link(first(want)) + "' ./current/*.gguf" : '';
      $('copy-link').textContent = 'Copy comparison link';
      $('switch-url')?.remove();
    }
    function change(field) {
      if (selected(from) === selected(to)) {
        const g = selected(field);
        // Keep the user's choice and move the other side. A one-set
        // repository can only be compared with a different repository.
        const next = choices.get(keyOf(g)).find(x => x !== g) ||
          index.alternatives(g)[0]?.group || all.find(x => x !== g);
        choose(field === from ? to : from, next);
      }
      draw();
    }
    function changeRepo(field, repo) {
      const keep = selected(field === from ? to : from);
      const items = choices.get(repo.value);
      choose(field, items.find(x => x !== keep) || items[0]);
      change(field);
    }
    publisher.onchange = () => changeRepo(from, publisher);
    target.onchange = () => changeRepo(to, target);
    from.onchange = () => change(from);
    to.onchange = () => change(to);
    matches.onchange = () => {
      if (matches.value !== '') choose(to, alternatives[Number(matches.value)].group);
      draw();
    };
    $('swap').onclick = () => fill(selected(to), selected(from));
    $('example-qwen').onclick = () => preset(0);
    $('example-deep').onclick = () => preset(1);
    $('example-cross').onclick = () => preset(2);
    $('example-mirror').onclick = () => preset(3);
    $('copy-link').onclick = async () => {
      const params = new URLSearchParams({repo: publisher.value, have: from.value, want: to.value});
      if (publisher.value !== target.value) params.set('target', target.value);
      const address = 'https://paul-cch.github.io/which-gguf/identify/#reuse?' + params;
      try {
        await navigator.clipboard.writeText(address);
        $('copy-link').textContent = 'Link copied';
        $('notice').textContent = 'Comparison link copied';
      } catch {
        let field = $('switch-url');
        if (!field) {
          field = add($('copy-link').parentElement, 'input');
          field.id = 'switch-url';
          field.readOnly = true;
          field.setAttribute('aria-label', 'Copy comparison URL');
        }
        field.value = address;
        field.select();
      }
    };
    function restore() {
      const params = new URLSearchParams(location.hash.slice('#reuse?'.length));
      const key = params.get('repo');
      const a = choices.get(key)?.find(g => first(g).name === params.get('have'));
      const b = choices.get(params.get('target') ?? key)?.find(g => first(g).name === params.get('want'));
      if (!a || !b || a === b) return false;
      fill(a, b);
      return true;
    }
    if (!location.hash.startsWith('#reuse?')) preset(0);
    else if (!restore()) {
      preset(0);
      $('link-error').textContent = 'This comparison link does not match the saved snapshot. The Qwen4 example is shown instead.';
      $('link-error').hidden = false;
    }
    $('reuse').hidden = false;
    if (location.hash === '#reuse' || location.hash.startsWith('#reuse?')) $('reuse').scrollIntoView();
    window.addEventListener('hashchange', () => {
      if (!location.hash.startsWith('#reuse?')) return;
      if (!restore()) {
        $('link-error').textContent = 'This comparison link does not match the saved snapshot. Your previous selection is still shown.';
        $('link-error').hidden = false;
      }
      $('reuse').scrollIntoView();
    });
  }
  async function main() {
    const packed = Uint8Array.from(atob(window.ggufData), c => c.charCodeAt(0));
    delete window.ggufData;
    const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
    index = new GGUFIndex(await new Response(stream).json());
    const date = new Date(index.utc).toLocaleDateString('en-GB', {day:'numeric', month:'short', year:'numeric', timeZone:'UTC'});
    $('date').textContent = 'Snapshot · ' + date;
    add($('count'), 'strong', number(index.paths));
    $('count').append(' Hugging Face paths');
    add($('tag-count'), 'strong', number(index.tags.size));
    $('tag-count').append(' Ollama tags');
    $('scope').textContent = 'The ' + date + ' snapshot covers ' + number(index.hubDigests) +
      ' unique digests from ' + number(index.repos) + ' public Hugging Face repositories and ' +
      number(index.tags.size) + ' selected Ollama tags. A tag can move to a new manifest. Private repositories, gated models and many public uploads are outside the index.';
    $('pick-mode').onclick = () => mode(true);
    $('lookup-mode').onclick = () => mode(false);
    $('choose').onclick = () => $('files').click();
    $('files').onchange = e => { scan(e.target.files); e.target.value = ''; };
    $('lookup').onsubmit = e => { e.preventDefault(); search($('query').value); };
    $('cancel').onclick = () => complete(true);
    $('clear').onclick = () => {
      reset();
      $('query').value = $('expected').value = '';
      $('manual').open = false;
      ($('by-id').hidden ? $('choose') : $('query')).focus();
    };
    $('download').onclick = save;
    for (const button of document.querySelectorAll('[data-query]')) {
      button.onclick = () => {
        mode(false);
        $('query').value = button.dataset.query;
        search(button.dataset.query);
      };
    }
    document.addEventListener('dragover', e => {
      if (!Array.from(e.dataTransfer?.types || []).includes('Files')) return;
      e.preventDefault();
      if (active) return;
      if ($('picker').hidden) mode(true);
      $('drop').classList.add('dragging');
    });
    document.addEventListener('dragleave', e => { if (!e.relatedTarget) $('drop').classList.remove('dragging'); });
    document.addEventListener('drop', e => {
      e.preventDefault();
      $('drop').classList.remove('dragging');
      if (!active && e.dataTransfer?.files.length) scan(e.dataTransfer.files);
    });
    comparison();
    running(false);
  }
  main().catch(() => {
    $('load-warning').textContent = 'This browser could not open the saved index. Try a current browser or the Python download linked below.';
    $('load-warning').hidden = false;
    $('workspace').hidden = $('coverage').hidden = true;
  });
})();
