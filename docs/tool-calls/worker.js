/* One dedicated worker per file. No user-derived text is sent in any request. */
'use strict';
importScripts('./data.js', './check.js', './engine.js');

async function loadWasm() {
  const size = ToolCases.engine.size;
  const response = await fetch('./engine.wasm', {credentials: 'omit', referrerPolicy: 'no-referrer'});
  if (!response.ok || !response.body) throw new Error('Could not load the parser. Try the offline version.');
  const bytes = new Uint8Array(size);
  const reader = response.body.getReader();
  let at = 0;
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      if (at + value.length > size) throw new Error('Unexpected parser size.');
      bytes.set(value, at);
      at += value.length;
    }
  } finally { await reader.cancel(); }
  return bytes.subarray(0, at);
}

let engineInstance, match, running = false;
self.onmessage = async ({data}) => {
  if (running) return;
  running = true;
  try {
    if (data.op === 'open' && !match) {
      const bytes = data.bytes;
      const found = await ToolReplay.identify(ToolCases, bytes);
      const info = { sha: found.sha, field: found.field, length: found.length, read: bytes.length };
      if (!found.spec) {
        postMessage({type: 'unknown', ...info, knownLine: found.knownLine});
        return;
      }
      postMessage({type: 'identified', ...info});
      engineInstance = await ToolReplay.engine(LoadHistory, ToolCases, await loadWasm());
      const checks = await ToolReplay.audit(engineInstance, ToolCases, found);
      match = found;
      postMessage({type: 'verified', ...info, checks, applied: found.applied, alternative: found.alternative});
    } else if (data.op === 'custom' && match) {
      const result = ToolReplay.customCheck(engineInstance, ToolCases, match, data.value, data.nullable, data.thinking);
      postMessage({type: 'tested', ...result});
    }
  } catch (e) {
    const message = e instanceof Error && e.name === 'Error' ? e.message :
      'This browser could not run the parser. Try a current browser or the Node CLI.';
    postMessage({type: 'error', custom: data.op === 'custom', message});
  } finally { running = false; }
};
