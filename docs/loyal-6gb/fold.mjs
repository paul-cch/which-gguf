// TQ1_0 holds 256 signed ternary values and one half-precision scale per block.
// Only the signs change. The lookup never rounds or re-encodes a scale.
export const SOURCE = 'fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079';
const SIZE = 6163839520;
const CHUNK = 16 * 1024 * 1024;
const WIDTHS = [5120, 6144, 17408];
const hex = data => Array.from(new Uint8Array(data), b => b.toString(16).padStart(2, '0')).join('');

export async function digest(block) {
  return hex(await crypto.subtle.digest('SHA-256', block));
}

// ggml stores a base-3 code n as ceil(256*n/243). Complementing a digit
// swaps -1 and +1 and leaves zero alone. Bit zero denotes the first trit.
function permutations() {
  const values = new Uint8Array(32 * 256);
  for (let mask = 0; mask < 32; ++mask) {
    for (let byte = 0; byte < 256; ++byte) {
      let raw = byte, code = 0;
      for (let i = 0; i < 5; ++i) {
        const trit = (raw * 3) >>> 8;
        raw = (raw * 3) & 255;
        code = 3 * code + ((mask & (1 << i)) ? 2 - trit : trit);
      }
      values[mask * 256 + byte] = mask === 0 ? byte : Math.ceil(code * 256 / 243);
    }
  }
  return values;
}

const LUT = permutations();

export function rowMap(signs) {
  if (!signs.length || signs.length % 256 || signs.some(x => x !== 1 && x !== -1)) {
    throw Error('Invalid ternary sign map');
  }
  const offsets = new Uint16Array(signs.length / 256 * 54);
  for (let i = 0, k = 0; i < signs.length; i += 256, k += 54) {
    // Each block has five planes of 32 trits, five of 16, then four of four.
    for (const [first, stride, count, column] of [[0, 32, 5, 0], [32, 16, 5, 160], [48, 4, 4, 240]]) {
      for (let x = 0; x < stride; ++x) {
        let mask = 0;
        for (let plane = 0; plane < count; ++plane) {
          if (signs[i + column + x + plane * stride] < 0) mask |= 1 << plane;
        }
        offsets[k + first + x] = mask * 256;
      }
    }
    // Bytes 52 and 53 retain the identity permutation.
  }
  return offsets;
}

// Operate on a slice, even if a 16 MiB boundary cuts a row or a scale in half.
// All file offsets use Number arithmetic. The model crosses 4 GiB.
export function foldSlice(bytes, begin, end, map, position) {
  let i = begin;
  let j = position % map.length;
  while (i < end) {
    const stop = Math.min(end, i + map.length - j);
    while (i < stop) {
      bytes[i] = LUT[map[j++] + bytes[i]];
      i++;
    }
    j = 0;
  }
}

function maps(bytes, recipe) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Map();
  let start = recipe.signs;
  for (const width of WIDTHS) {
    const values = new Int32Array(width);
    for (let i = 0; i < width; ++i, start += 4) values[i] = view.getInt32(start, true);
    out.set(width, rowMap(values));
  }
  return out;
}

function rewrite(bytes, recipe) {
  const next = new Uint8Array(recipe.data + bytes.length - recipe.header);
  let src = 0, dst = 0;
  for (const [begin, end, replacement] of recipe.edits) {
    if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || begin < src ||
        end < begin || end > recipe.header || !/^(?:[0-9a-f]{2})*$/.test(replacement)) {
      throw Error('Bad header edit');
    }
    next.set(bytes.subarray(src, begin), dst);
    dst += begin - src;
    for (let i = 0; i < replacement.length; i += 2) {
      next[dst++] = Number.parseInt(replacement.slice(i, i + 2), 16);
    }
    src = end;
  }
  if (src !== recipe.header || dst !== recipe.data) throw Error('Bad tensor directory length');
  next.set(bytes.subarray(src), dst);
  return next;
}

export function checkRecipe(r, complete = true) {
  if (r?.sha256 !== SOURCE || r.size !== SIZE || r.chunk !== CHUNK ||
      r.header !== 11121184 || r.signs + 28672 * 4 !== 128130 ||
      !Number.isSafeInteger(r.data) || r.data <= 0 || r.data >= CHUNK || r.data % 32 ||
      r.widths.join() !== WIDTHS.join() || r.ranges.length !== 400) {
    throw Error('This converter needs the matching Loyal 6GB conversion data.');
  }
  let previous = r.header;
  for (const [a, b, width] of r.ranges) {
    if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b) || !WIDTHS.includes(width) ||
        a < previous || b > SIZE || b <= a || (b - a) % (width / 256 * 54)) {
      throw Error('Unexpected tensor layout');
    }
    previous = b;
  }
  if (complete) {
    if (r.blocks.length !== Math.ceil(SIZE / CHUNK) || !/^[0-9a-f]{64}$/.test(r.output) ||
        r.blocks.some(pair => pair.length !== 2 || !pair.every(s => /^[0-9a-f]{64}$/.test(s)))) {
      throw Error('Missing chunk checksums');
    }
  }
}

export function transform(bytes, start, recipe, state) {
  if (start === 0) state.tables = maps(bytes, recipe);
  const limit = start + bytes.length;
  for (const [a, b, width] of recipe.ranges) {
    if (a >= limit) break;
    if (b <= start) continue;
    const begin = Math.max(a, start);
    foldSlice(bytes, begin - start, Math.min(b, limit) - start, state.tables.get(width), begin - a);
  }
  return start === 0 ? rewrite(bytes, recipe) : bytes;
}

export async function convert(recipe, read, write, progress = () => {}) {
  checkRecipe(recipe);
  const state = {};
  let total = 0;
  for (let i = 0; i < recipe.blocks.length; ++i) {
    const start = i * CHUNK, end = Math.min(SIZE, start + CHUNK);
    const bytes = await read(start, end);
    const [before, after] = recipe.blocks[i];
    if (bytes.length !== end - start || (await digest(bytes)) !== before) {
      throw Error('Input differs from Loyal’s original file in chunk ' + (i + 1) + '. Choose the 6.16 GB source GGUF.');
    }
    const result = transform(bytes, start, recipe, state);
    if ((await digest(result)) !== after) throw Error('Output verification failed in chunk ' + (i + 1));
    await write(result);
    total += result.length;
    progress(end, SIZE);
  }
  if (total !== SIZE - recipe.header + recipe.data) throw Error('Output length mismatch');
  return total;
}
