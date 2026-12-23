import assert from 'node:assert/strict';
import test from 'node:test';
import { foldSlice, rowMap } from '../../docs/loyal-6gb/fold.mjs';

const encode = n => Math.ceil(n * 256 / 243);

test('all canonical 5-trit bytes with every sign mask', () => {
  for (let mask = 0; mask < 32; ++mask) {
    const signs = Array(256).fill(1);
    for (let i = 0; i < 5; ++i) if (mask & (1 << i)) signs[i * 32] = -1;
    const offsets = rowMap(signs);
    for (let code = 0; code < 243; ++code) {
      const expected = [...code.toString(3).padStart(5, '0')].map((c, i) =>
        signs[i * 32] === -1 ? 2 - Number(c) : Number(c)).join('');
      const byte = Uint8Array.of(encode(code));
      foldSlice(byte, 0, byte.length, offsets, 0);
      assert.equal(byte[0], encode(parseInt(expected, 3)));
    }
  }
});

test('rows, high bits and scales at every possible byte split', () => {
  const signs = Array.from({ length: 512 }, (_, i) => (i * 13 + 19) % 79 > 43 ? -1 : 1);
  const map = rowMap(signs);
  const block = Uint8Array.from({ length: 54 * 5 }, (_, i) => {
    const k = i % 54;
    if (k >= 52) return k === 52 ? 0x8a : 0x1e;
    return encode(k >= 48 ? 3 * (i % 81) : i % 243);
  });
  const expected = block.slice();
  foldSlice(expected, 0, expected.length, map, 0);
  assert.notDeepEqual(expected, block);
  for (let j = 0; j < block.length; j += 54) {
    assert.deepEqual(expected.slice(j + 52, j + 54), block.slice(j + 52, j + 54));
  }
  for (let i = 0; i <= block.length; ++i) {
    const a = block.slice(0, i), b = block.slice(i);
    foldSlice(a, 0, a.length, map, 0);
    foldSlice(b, 0, b.length, map, i);
    assert.deepEqual([...a,...b], [...expected]);
  }
  foldSlice(expected, 0, expected.length, map, 0);
  assert.deepEqual(expected, block);
  assert.throws(() => rowMap([1, 0, -1]));
  assert.throws(() => rowMap(new Int32Array(256)));
});
