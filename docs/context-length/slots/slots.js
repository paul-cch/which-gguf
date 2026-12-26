/* llama-server b13638 for text-only decoder models. See tools/slots/README.md. */
const SlotMath = (() => {
  'use strict';
  const limit = 4 * 1024 ** 2;
  const max = 2147483647;
  const layouts = ['auto', 'split', 'shared'];
  function check(condition, message = 'Check the slot, context and token counts.') {
    if (!condition) {
      const error = new Error(message);
      error.publicMessage = message;
      throw error;
    }
  }
  const int = (n, low = 1, high = max) => Number.isSafeInteger(n) && n >= low && n <= high;
  const pad = n => Math.ceil(n / 256) * 256;
  function tokens(text, low = 1, high = max) {
    const m = /^([0-9]{1,10})\s*([kKmM]?)$/.exec(String(text).trim());
    if (!m) return null;
    const value = Number(m[1]) * ({'': 1, k: 1024, m: 1048576})[m[2].toLowerCase()];
    return int(value, low, high) ? value : null;
  }

  function predict(cfg) {
    const {layout, ctx, train, cap} = cfg;
    check(layouts.includes(layout) && int(cfg.slots, 1, 64));
    check((ctx === null || int(ctx, 0)) && int(train) && int(cap, 0));
    const slots = layout === 'auto' ? 4 : cfg.slots;
    const unified = layout !== 'split';
    // Omitted -c with a cap is distinct from an explicit -c 0.
    const wanted = ctx === null && cap ? slots * cap : (ctx || train);
    check(int(wanted), 'The total context is too large for this server.');
    const total = pad(wanted);
    const sequence = unified ? total : pad(Math.floor(total / slots));
    const pool = unified ? total : sequence * slots;
    check(int(pool) && int(sequence), 'The padded allocation is outside the supported range.');
    const slot = Math.min(sequence, train, cap || sequence);
    return {wanted, pool, sequence, train, slots, slot, unified};
  }
  function budget(info, reply) {
    check(int(reply));
    const {pool, slot, slots, unified} = info;
    const single = Math.max(0, slot - reply - 1);
    let even = null;
    if (slots === 1 || unified === false) even = slot;
    else if (unified && pool !== null) even = Math.min(slot, Math.floor(pool / slots));
    return {single, even, together: even === null ? null : Math.max(0, even - reply - 1)};
  }
  function flags(cfg) {
    predict(cfg);
    const text = [];
    if (cfg.ctx !== null) text.push('-c', cfg.ctx);
    if (cfg.layout !== 'auto') text.push('-np', cfg.slots, cfg.layout === 'shared' ? '--kv-unified' : '--no-kv-unified');
    if (cfg.cap) text.push('--kv-unified-per-slot', cfg.cap);
    return text.join(' ');
  }
  function fixed(slots, per, train) {
    check(int(slots, 1, 64) && int(per) && int(train));
    check(per <= train, 'The requested window exceeds the model limit.');
    const ctx = slots * pad(per);
    const plan = {ctx, layout: 'split', slots, train, cap: per % 256 ? per : 0};
    check(int(ctx) && predict(plan).slot === per, 'These windows need too many positions.');
    return plan;
  }
  function settings(value) {
    const keys = ['format', 'slots', 'slot', 'pool', 'sequence', 'train', 'unified'];
    check(value && typeof value === 'object' && !Array.isArray(value) &&
      Object.keys(value).length === keys.length && keys.every(k => Object.hasOwn(value, k)) &&
      value.format === 'llama-slots-v1', 'Use JSON from check-slots.py --json or paste the startup lines.');
    const {slots, slot, pool, sequence, train, unified} = value;
    check(int(slots, 1, 4096) && int(slot));
    for (const n of [pool, sequence, train]) check(n === null || (int(n) && n >= slot));
    check(unified === null || typeof unified === 'boolean');
    if (pool !== null && sequence !== null && unified !== null) {
      check(pool === sequence * (unified ? 1 : slots), 'Allocation and slots disagree. Try one startup block.');
    }
    if (pool !== null && unified === false) check(slot * slots <= pool);
    return {format: 'llama-slots-v1', slots, slot, pool, sequence, train, unified};
  }
  function read(text) {
    check(typeof text === 'string' && text.length <= limit && new TextEncoder().encode(text).length <= limit,
      'Choose a UTF-8 log excerpt or report up to 4 MiB.');
    const source = text.trim();
    if (source.startsWith('{')) {
      let obj;
      try { obj = JSON.parse(source); }
      catch { check(false, 'Could not read the file as JSON. Try check-slots.py --json.'); }
      return settings(obj);
    }
    const fields = new Map();
    const pattern = /\b(llama_context|print_info):\s+(n_seq_max|n_ctx|n_ctx_seq|n_ctx_train|kv_unified)\s*=\s*(\d{1,10}|true|false)$/;
    const final = /\binitializing, n_slots = (\d{1,4}), n_ctx_slot = (\d{1,10}), kv_unified = '(true|false)'$/;
    let end = null;
    for (let line of source.replace(/\x1b\[[\d;]*m/g, '').split(/[\n\r]+/)) {
      if (line.length > 8192) continue;
      line = line.trim();
      const m = pattern.exec(line);
      if (m) {
        const [, section, key, value] = m;
        check((key === 'n_ctx_train') === (section === 'print_info'));
        check(!fields.has(key), 'Found several startup blocks. Use one model load.');
        if (key === 'kv_unified') check(value === 'true' || value === 'false');
        else check(int(Number(value)));
        fields.set(key, key === 'kv_unified' ? value === 'true' : Number(value));
      }
      if (line.includes('initializing, n_slots =')) {
        const selected = final.exec(line);
        check(!end && selected, 'Use one final slot initialization line.');
        end = selected;
      }
    }
    check(end, 'Include the line with initializing, n_slots and n_ctx_slot.');
    const slots = Number(end[1]), slot = Number(end[2]), unified = end[3] === 'true';
    check((fields.get('n_seq_max') ?? slots) === slots && (fields.get('kv_unified') ?? unified) === unified,
      'The context and slot lines disagree. Use one complete startup block.');
    return settings({format: 'llama-slots-v1', slots, slot, unified, pool: fields.get('n_ctx') ?? null,
      sequence: fields.get('n_ctx_seq') ?? null, train: fields.get('n_ctx_train') ?? null});
  }
  const defaults = {layout: 'auto', ctx: 8192, slots: 4, train: 8192, cap: 0, reply: 512};
  function parse(link) {
    const q = new URLSearchParams(link.replace(/^#/, ''));
    const layout = q.get('layout');
    if (!layouts.includes(layout)) return {...defaults};
    const cfg = {layout};
    for (const key of ['ctx', 'slots', 'train', 'cap', 'reply']) {
      const value = q.get(key);
      if (key === 'ctx' && value === 'omit') cfg[key] = null;
      else {
        const num = tokens(value ?? defaults[key], ['ctx', 'cap'].includes(key) ? 0 : 1, key === 'slots' ? 64 : max);
        if (num === null) return {...defaults};
        cfg[key] = num;
      }
    }
    try { predict(cfg); } catch { return {...defaults}; }
    return cfg;
  }
  function link(cfg) {
    predict(cfg);
    check(int(cfg.reply));
    const params = new URLSearchParams();
    for (const k of Object.keys(defaults)) params.set(k, cfg[k] === null ? 'omit' : cfg[k]);
    return '#' + params;
  }
  return {predict, budget, flags, fixed, settings, read, parse, link, defaults, limit, tokens};
})();
if (typeof module !== 'undefined') module.exports = SlotMath;
