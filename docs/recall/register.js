/* Generate a fresh synthetic parcel register. See tools/puli/context/long_prompt.py. */
(function (root) {
  'use strict';
  const names = ['Cedar', 'Orchid', 'Sparrow'];
  const first = 'Find the three named parcels in this register. Each parcel has a six-digit code.\n';
  const last = 'End of register.\nGive the codes for Cedar, Orchid and Sparrow in that order. Reply with only the three six-digit codes separated by spaces.';
  const lengths = [1536, 2048, 3584, 7680, 15872, 32256, 65024, 130560, 261632, 500000, 1000000, 1048064];

  function layout(tokens) {
    if (!lengths.includes(tokens)) throw new Error('Choose a listed register length.');
    // Measured with the 25 December Puli 1.5 low-effort template.
    const count = Math.floor((tokens - 198) / 10);
    const n = Math.floor(count / 20);
    return {count, pad: (tokens - 198) % 10, targets: [n, Math.floor(count / 2), count - 1 - n]};
  }

  function sampler(crypto) {
    const pool = new Uint32Array(2048);
    let at = pool.length;
    return function pick(range, lower, seen) {
      const bound = Math.floor(4294967296 / range) * range;
      for (;;) {
        if (at === pool.length) {
          crypto.getRandomValues(pool);
          at = 0;
        }
        const u = pool[at++];
        const value = u % range + lower;
        if (u < bound && !seen.has(value)) {
          seen.add(value);
          return value;
        }
      }
    };
  }

  function make(tokens, crypto = root.crypto) {
    const {count, pad, targets} = layout(tokens);
    const pick = sampler(crypto);
    const codes = new Set(), labels = new Set();
    const rows = new Array(count);
    const expected = [];
    for (let i = 0; i < count; i++) {
      const j = targets.indexOf(i);
      const label = j < 0 ? pick(400000, 100000, labels) : names[j];
      const code = pick(500000, 500000, codes);
      if (j >= 0) expected.push(String(code));
      rows[i] = 'Record ' + label + ' | code ' + code + '.\n';
    }
    const text = first + rows.join('') + 'Marks' + ' x'.repeat(pad) + '.\n' + last;
    return {tokens, count, targets, text, expected};
  }

  function grade(answer, expected) {
    if (typeof answer !== 'string' || new TextEncoder().encode(answer).length > 65536) {
      throw new Error('Use up to 64 KiB of plain text.');
    }
    if (!Array.isArray(expected) || expected.length !== 3 || new Set(expected).size !== 3 ||
        !expected.every(x => typeof x === 'string' && /^[0-9]{6}$/.test(x))) {
      throw new Error('Create a test before scoring an answer.');
    }
    const words = answer.split(/[\p{White_Space}\x1c-\x1f]+/u).filter(Boolean);
    const numbers = (answer.match(/\p{Decimal_Number}+/gu) || []).filter(s => Array.from(s).length === 6);
    return {
      found: expected.map(value => numbers.includes(value)),
      codes_in_order: numbers.join(' ') === expected.join(' '),
      exact: words.join(' ') === expected.join(' ')
    };
  }

  const api = Object.freeze({names, lengths, layout, make, grade});
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ParcelTest = api;
})(globalThis);
