'use strict';
// Yield between small reads to keep the page responsive, including file://
// in browsers that block local workers. Nothing loads after file selection.
async function hashGGUF(file, emit, cancelled, chunk) {
  try {
    const hasher = await self.hashwasm.createSHA256();
    let sent = 0;
    let pos = 0;
    let gguf = false;
    hasher.init();
    while (pos < file.size) {
      if (cancelled()) return;
      const stop = Math.min(file.size, pos + chunk);
      const bytes = new Uint8Array(await file.slice(pos, stop).arrayBuffer());
      if (bytes.length !== stop - pos) throw new Error('Short read');
      if (!pos) gguf = bytes[0] === 71 && bytes[1] === 71 && bytes[2] === 85 && bytes[3] === 70;
      hasher.update(bytes);
      pos = stop;
      const t = performance.now();
      if (t - sent >= 165 && pos < file.size) {
        emit({pos});
        sent = t;
      }
    }
    const sha = hasher.digest('hex');
    emit({pos, sha, gguf});
  } catch {
    // Browser errors can contain a private path. Show a generic read error.
    emit({error: true});
  }
}
