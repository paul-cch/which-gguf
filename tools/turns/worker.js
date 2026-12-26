// Only counts, positions and format leave this worker.
self.onmessage = ({ data: bytes }) => {
  try {
    if (!(bytes instanceof ArrayBuffer) || !bytes.byteLength || bytes.byteLength > byteLimit) throw new Error();
    const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    self.postMessage(scan(text));
  } catch {
    self.postMessage(null);
  }
};
