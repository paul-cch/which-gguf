// Attach just the 15 NextN tensors. The embedding and output stay in Loyal's precision.
import { checkRecipe, convert, digest } from './fold.mjs';

export const DRAFT_URL = 'https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/resolve/04022f64f79dd60cc01a1916a0021683f6bf5a06/mtp-Qwen3.8-27B-Q4_0.gguf';
export const TARGET = 'e0bd18e63f0930f6714c7443fc4784244367e18b1cc11a4292220f566ae2d205';
export const FILE_SIZE = 6402709280;
export const TAIL = 238983168;
export const DRAFT_BYTES = 1680271936;

export function checkLayout(plan, layout) {
  checkRecipe(plan);
  if (layout.output !== TARGET || layout.size !== FILE_SIZE ||
      layout.base !== plan.output || layout.data !== 11007776 ||
      layout.end !== DRAFT_BYTES || layout.start !== DRAFT_BYTES - TAIL ||
      layout.edits.length !== 4 || layout.blocks.length !== Math.ceil(TAIL / plan.chunk) ||
      ![layout.first, ...layout.blocks].every(s => /^[0-9a-f]{64}$/.test(s))) {
    throw Error('This tool needs the matching Loyal MTP layout.');
  }
}

// A fixed-size header patch only. The 851 offsets in the original directory
// are relative to the data area, so none of them need to move.
export function patchHeader(bytes, plan, layout) {
  if (bytes.length < plan.data) throw Error('Incomplete Loyal header.');
  const result = new Uint8Array(bytes.length + layout.data - plan.data);
  let src = 0, dst = 0;
  for (const [a, b, text] of layout.edits) {
    if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b) ||
        a < src || b < a || b > plan.data || text.length > 4096 ||
        !/^(?:[0-9a-f]{2})+$/.test(text)) throw Error('Invalid header edit.');
    result.set(bytes.subarray(src, a), dst);
    dst += a - src;
    for (let i = 0; i < text.length; i += 2) {
      result[dst++] = Number.parseInt(text.slice(i, i + 2), 16);
    }
    src = b;
  }
  if (src !== plan.data || dst !== layout.data) throw Error('Unexpected prediction header length.');
  result.set(bytes.subarray(src), dst);
  return result;
}

// Require an exact range response. Some proxies ignore Range and send 1.68 GB.
export async function fetchTail() {
  const end = DRAFT_BYTES - 1, start = DRAFT_BYTES - TAIL;
  const response = await fetch(DRAFT_URL, {
    headers: { Range: 'bytes=' + start + '-' + end },
    credentials: 'omit', referrerPolicy: 'no-referrer'
  });
  const expected = 'bytes ' + start + '-' + end + '/' + DRAFT_BYTES;
  if (response.status !== 206 || response.headers.get('Content-Range') !== expected || !response.body) {
    await response.body?.cancel();
    throw Error('The server did not return the 239 MB prediction block. Try the offline option.');
  }
  return response.body;
}

// Browser and Node streams can split a tensor anywhere. Verify bounded blocks
// before sending them to the destination and refuse a partial or oversized tail.
export async function* blocks(stream, size, limit) {
  const reader = stream.getReader();
  let total = 0, used = 0, buf = new Uint8Array(Math.min(size, limit));
  let done = false;
  try {
    while (true) {
      const part = await reader.read();
      if (part.done) { done = true; break; }
      const data = part.value;
      if (!(data instanceof Uint8Array) || total + data.length > limit) {
        throw Error('Unexpected prediction block size.');
      }
      let pos = 0;
      while (pos < data.length) {
        const n = Math.min(buf.length - used, data.length - pos);
        buf.set(data.subarray(pos, pos + n), used);
        pos += n;
        used += n;
        total += n;
        if (used === buf.length) {
          yield buf;
          buf = new Uint8Array(Math.min(size, limit - total));
          used = 0;
        }
      }
    }
    if (total !== limit) throw Error('The prediction block is incomplete.');
  } finally {
    if (!done) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export async function merge(plan, layout, size, read, openTail, write, progress = () => {}) {
  checkLayout(plan, layout);
  let count = 0, written = 0;
  async function emit(bytes) {
    await write(bytes);
    written += bytes.length;
    progress(written, FILE_SIZE);
  }
  async function appendBase(bytes) {
    if (!count) {
      bytes = patchHeader(bytes, plan, layout);
      if (await digest(bytes) !== layout.first) throw Error('Combined header check failed.');
    }
    await emit(bytes);
    count++;
  }
  if (size === plan.size) {
    await convert(plan, read, appendBase);
  } else if (size === plan.size - plan.header + plan.data) {
    let pos = 0;
    for (const [, expected] of plan.blocks) {
      const end = Math.min(size, pos + plan.chunk + (pos ? 0 : plan.data - plan.header));
      const data = await read(pos, end);
      if (data.length !== end - pos || await digest(data) !== expected) {
        throw Error('The converted file differs from Loyal TQ1_0 in chunk ' + (count + 1) + '.');
      }
      await appendBase(data);
      pos = end;
    }
  } else throw Error('Choose the 6.16 GB Loyal original or the stock TQ1_0 conversion.');
  if (count !== plan.blocks.length || written !== FILE_SIZE - TAIL) throw Error('Incomplete base model.');
  let i = 0;
  for await (const data of blocks(await openTail(), plan.chunk, TAIL)) {
    if (await digest(data) !== layout.blocks[i++]) throw Error('Prediction block checksum failed in chunk ' + i + '.');
    await emit(data);
  }
  if (i !== layout.blocks.length || written !== FILE_SIZE) throw Error('Incomplete combined model.');
  return written;
}

// Checking a completed file only reads local slices. No draft fetch.
export async function verifyCombined(plan, layout, read, progress) {
  checkLayout(plan, layout);
  const expected = [layout.first, ...plan.blocks.slice(1).map(pair => pair[1]), ...layout.blocks];
  const baseEnd = FILE_SIZE - TAIL;
  let start = 0;
  for (const [i, hash] of expected.entries()) {
    const limit = i < plan.blocks.length ? baseEnd : FILE_SIZE;
    const end = Math.min(limit, start + plan.chunk + (i ? 0 : layout.data - plan.header));
    const data = await read(start, end);
    if (data.length !== end - start || await digest(data) !== hash) {
      throw Error('Chunk ' + (i + 1) + ' differs from the combined MTP file.');
    }
    start = end;
    progress(start, FILE_SIZE);
  }
  if (start !== FILE_SIZE) throw Error('Unexpected combined file length.');
}
