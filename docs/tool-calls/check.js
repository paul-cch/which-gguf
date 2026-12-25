/* Shared by the browser worker, offline HTML and Node CLI. No model or tool runs here. */
'use strict';
const ToolReplay = (() => {
  const maxPrefix = 24 * 1024 * 1024, maxJinja = 96 * 1024;
  const encoder = new TextEncoder();
  const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
  const shaPattern = /^[a-f0-9]{64}$/;
  function expect(condition, message = 'Could not verify the replay. No override was made.') {
    if (!condition) throw new Error(message);
  }
  async function digest(bytes) {
    expect(globalThis.crypto?.subtle, 'Use a secure browser context or a current version of Node.');
    const hash = new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', bytes));
    return Array.from(hash, n => n.toString(16).padStart(2, '0')).join('');
  }
  function text(bytes) {
    try { return decoder.decode(bytes); }
    catch { throw new Error('The template or its metadata is not valid UTF-8.'); }
  }
  function magic(bytes) {
    return bytes.length >= 4 && bytes[0] === 71 && bytes[1] === 71 && bytes[2] === 85 && bytes[3] === 70;
  }

  // Read only the metadata directory. A first shard may contain zero tensors.
  function extract(bytes) {
    const bad = 'Incomplete or invalid GGUF metadata. Use the first shard or the original .jinja file.';
    expect(bytes instanceof Uint8Array && bytes.length && bytes.length <= maxPrefix, bad);
    if (!magic(bytes)) {
      expect(bytes.length <= maxJinja && text(bytes).includes('{%') && !bytes.includes(0),
        'Choose a GGUF v3 first shard or a UTF-8 Jinja template up to 96 KiB.');
      return { bytes, field: 'jinja' };
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let at = 0, strings = 0;
    function take(n) {
      expect(Number.isSafeInteger(n) && n >= 0 && at + n <= bytes.length, bad);
      at += n;
      return at - n;
    }
    const u32 = () => view.getUint32(take(4), true);
    function size(max) {
      const n = u32();
      expect(u32() === 0 && n <= max, bad);
      return n;
    }
    function raw(max) {
      const start = take(size(max));
      return bytes.subarray(start, at);
    }
    take(4);
    expect(u32() === 3, 'Only little-endian GGUF v3 files are supported.');
    size(1000000);
    const count = size(16384);
    const widths = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
    const seen = new Set(), templates = new Map();
    const key = 'tokenizer.chat_template', named = key + '.tool_use';
    for (let i = 0; i < count; i++) {
      const name = text(raw(1024)), kind = u32();
      expect(name && !name.includes('\0') && !seen.has(name) && kind < widths.length, bad);
      seen.add(name);
      if (name === named || name === key) {
        expect(kind === 8, bad);
        const value = raw(maxJinja);
        expect(!value.includes(0), bad);
        if (value.length) templates.set(name, value);
      } else if (kind === 8) {
        take(size(maxPrefix));
      } else if (kind === 9) {
        const type = u32(), n = size(2000000);
        expect(type < widths.length && type !== 9, bad);
        if (type !== 8) take(n * widths[type]);
        else {
          strings += n;
          expect(strings <= 1200000, bad);
          for (let j = 0; j < n; j++) take(size(maxPrefix));
        }
      } else if (kind === 7) expect(bytes[take(1)] <= 1, bad);
      else take(widths[kind]);
    }
    expect(templates.size, 'No chat template found. Use the first shard or your separate .jinja file.');
    const field = templates.has(named) ? named : key;
    return { bytes: templates.get(field), field };
  }

  async function identify(data, bytes) {
    const extracted = extract(bytes);
    const sha = await digest(extracted.bytes);
    const current = text(extracted.bytes);
    const spec = data.templates.find(row => row.sha === sha || row.override === sha);
    const item = { sha, field: extracted.field, length: extracted.bytes.length, spec: spec || null };
    if (!spec) {
      const knownLine = Object.values(data.rules).some(([old]) => current.includes(old));
      return { ...item, knownLine };
    }
    const applied = spec.override === sha;
    if (!applied) expect(extracted.bytes.length === spec.size);
    let alternative = null;
    if (spec.override && !applied) {
      const [old, replacement] = data.rules[spec.rule];
      const parts = current.split(old);
      expect(parts.length === 2);
      alternative = parts.join(replacement);
      expect(await digest(encoder.encode(alternative)) === spec.override);
    }
    return { ...item, applied, current, alternative };
  }

  function equal(a, b) {
    if (a === b) return true;
    if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
    if (Array.isArray(a) !== Array.isArray(b)) return false;
    const keys = Object.keys(a);
    return keys.length === Object.keys(b).length &&
      keys.every(k => Object.hasOwn(b, k) && equal(a[k], b[k]));
  }
  function score(body, result) {
    const expected = body.messages[1].tool_calls[0].function;
    const calls = result.calls;
    if (!calls.length) return 'lost';
    if (calls.length !== 1 || calls[0].name !== expected.name) return 'changed';
    try {
      return equal(JSON.parse(expected.arguments), JSON.parse(calls[0].arguments)) ? 'same' : 'changed';
    } catch { return 'invalid'; }
  }
  function custom(data, raw, nullable) {
    expect(typeof raw === 'string' && raw.length <= 2048, 'Use at most 2,048 characters.');
    let value;
    try { value = JSON.parse(raw); }
    catch { throw new Error('Enter one JSON value. Use double quotes around strings.'); }
    let count = 0;
    function validate(item, level) {
      expect(++count <= 128 && level <= 6, 'Use up to 128 values and six nested levels.');
      if (typeof item === 'string') {
        expect(!/[<>\0]/.test(item) && text(encoder.encode(item)) === item,
          'Use ordinary text without angle brackets, lone surrogates or NUL.');
      } else if (typeof item === 'number') {
        expect(Number.isFinite(item) && Math.abs(item) <= Number.MAX_SAFE_INTEGER,
          'Use a finite number within the safe integer range.');
      } else if (Array.isArray(item)) item.forEach(v => validate(v, level + 1));
      else if (item && typeof item === 'object') {
        for (const [k, v] of Object.entries(item)) {
          expect(/^[A-Za-z][A-Za-z0-9_]{0,62}$/.test(k) && !['constructor','prototype'].includes(k),
            'Use simple object keys starting with a letter. Avoid constructor and prototype.');
          validate(v, level + 1);
        }
      }
    }
    validate(value, 0);
    const body = JSON.parse(JSON.stringify(data.tests.true));
    let type;
    if (value === null) type = 'null';
    else if (Array.isArray(value)) type = 'array';
    else if (Number.isInteger(value)) type = 'integer';
    else type = typeof value;
    const prop = {type};
    if (type === 'array') prop.items = {};
    if (nullable) prop.type = [value === null ? 'string' : type, 'null'];
    body.tools[0].function.parameters.properties.value = prop;
    body.messages[1].tool_calls[0].function.arguments = JSON.stringify({value});
    return body;
  }
  function invoke(mod, template, body) {
    const input = encoder.encode(JSON.stringify({template, body}));
    expect(input.byteLength < 131072, 'The fixture is too large for this worker.');
    mod.HEAPU8.set(input, mod._history_input());
    const length = mod._history_run(input.byteLength);
    expect(length > 0 && length < 131072, 'llama.cpp could not replay this particular input.');
    const address = mod._history_output();
    const json = text(mod.HEAPU8.subarray(address, address + length));
    const reply = JSON.parse(json);
    expect(reply.format === 'peg-native' && typeof reply.rendered === 'string' && Array.isArray(reply.calls));
    return { json, reply, outcome: score(body, reply) };
  }
  async function engine(loader, data, bytes) {
    expect(bytes.length === data.engine.size && await digest(bytes) === data.engine.sha,
      'The llama.cpp worker differs from the tested build. Reload or use the offline file.');
    const silent = () => {};
    return loader({ wasmBinary: bytes, print: silent, printErr: silent });
  }
  async function verify(mod, data, template, digestExpected, profile) {
    expect(shaPattern.test(digestExpected) && await digest(encoder.encode(template)) === digestExpected);
    let output = '';
    for (const enable_thinking of [false, true]) {
      for (const [key, request] of Object.entries(data.tests)) {
        const body = {...request, chat_template_kwargs: {enable_thinking}};
        const { json, reply, outcome } = invoke(mod, template, body);
        const saved = data.results[profile.table][key];
        expect(saved.outcome === outcome && equal(saved.calls, reply.calls) && saved.rendered === reply.rendered);
        output += json + '\n';
      }
    }
    expect(await digest(encoder.encode(output)) === profile.check);
    return profile.check;
  }
  async function audit(mod, data, match) {
    const {sha, spec, current, alternative, applied} = match;
    expect(spec && data.templates.some(row => row === spec), 'Unknown template. Nothing was run.');
    const reference = applied ? spec.after : spec.before;
    expect(sha === (applied ? spec.override : spec.sha));
    const checks = [await verify(mod, data, current, sha, reference)];
    if (alternative) checks.push(await verify(mod, data, alternative, spec.override, spec.after));
    return checks;
  }
  function summary(data, profile) {
    const items = Object.values(data.results[profile.table]);
    return { same: items.filter(r => r.outcome === 'same').length, total: items.length };
  }
  function customCheck(mod, data, match, raw, nullable, thinking) {
    expect(match.spec && data.templates.includes(match.spec));
    const body = custom(data, raw, nullable);
    body.chat_template_kwargs.enable_thinking = Boolean(thinking);
    const rows = [match.current, match.alternative].filter(Boolean).map(template => {
      const {reply, outcome} = invoke(mod, template, body);
      return { ...reply, outcome };
    });
    return {body, rows};
  }
  return { maxPrefix, maxJinja, digest, magic, extract, identify, equal, score, summary, custom, engine, audit, customCheck };
})();
if (typeof module !== 'undefined') module.exports = ToolReplay;
