import assert from 'node:assert/strict';
import test from 'node:test';
import { blocks, DRAFT_BYTES, DRAFT_URL, fetchTail, patchHeader, TAIL } from '../../../docs/loyal-6gb/mtp.mjs';

function streamOf(...chunks) {
  return new ReadableStream({
    start(c) {
      for (const chunk of chunks) c.enqueue(Uint8Array.from(chunk));
      c.close();
    }
  });
}

async function regroup(stream, n) {
  const values = [];
  for await (const chunk of blocks(stream, 4, n)) values.push([...chunk]);
  return values;
}

test('payload chunks are independent of network packet boundaries', async () => {
  const data = Array.from({length: 11}, (_, i) => i);
  for (let split = 0; split <= data.length; ++split) {
    const stream = streamOf(data.slice(0, split), [], data.slice(split));
    const received = await regroup(stream, 11);
    assert.deepEqual(received.map(v => v.length), [4, 4, 3]);
    assert.deepEqual(received.flat(), data);
    assert.equal(stream.locked, false);
  }
  await assert.rejects(regroup(streamOf(data), 12), /incomplete/);
  await assert.rejects(regroup(streamOf(data), 10), /size/);
  await assert.rejects(regroup(streamOf(data, [42]), 11), /size/);
});

test('reject a full body, wrong range or wrong file length before reading any weights', async t => {
  const range = 'bytes=' + (DRAFT_BYTES - TAIL) + '-' + (DRAFT_BYTES - 1);
  const expected = range.replace('=', ' ') + '/' + DRAFT_BYTES;
  let response;
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    assert.equal(url, DRAFT_URL);
    assert.deepEqual(opts.headers, {Range: range});
    assert.equal(opts.credentials, 'omit');
    assert.equal(opts.referrerPolicy, 'no-referrer');
    return response;
  });
  for (const [status, value] of [[200, expected], [206, ''], [206, expected + '0'], [206, 'bytes 0-5/6']]) {
    let cancelled = false;
    const body = new ReadableStream({cancel() { cancelled = true; }});
    response = new Response(body, {status, headers: {'Content-Range': value}});
    await assert.rejects(fetchTail(), /239 MB/);
    assert.equal(cancelled, true);
  }
  response = new Response(streamOf([1]), {status: 206, headers: {'Content-Range': expected}});
  assert.equal(await fetchTail(), response.body);
});

test('header edits keep the original tensor data and reject overlap', () => {
  const input = Uint8Array.from([0,1,2,3,4,5,6,7,8,9]);
  const plan = {data: 7};
  const layout = {data: 9, edits: [[1, 2, '0a0b'], [6, 7, 'fffe']]};
  assert.deepEqual([...patchHeader(input, plan, layout)], [0,10,11,2,3,4,5,255,254,7,8,9]);
  for (const edits of [[[3, 5, 'aa'], [4, 7, '0a']], [[0, 7, 'zz']], [[1, 8, '01']]]) {
    assert.throws(() => patchHeader(input, plan, {...layout, edits}), /header edit/);
  }
});
