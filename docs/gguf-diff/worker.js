/* A single bounded read with the upstream gguf_init_from_file metadata API. */
'use strict';
if (!self.LoadLayout) importScripts('reader.js');
self.onmessage = async ({data}) => {
  let reason = 'This browser could not load the GGUF reader. The catalog still works.';
  try {
    const lines = [];
    const options = {print:line => {
      if (lines.length > 100032 || line.length>512) throw Error();
      lines.push(line);
    },printErr:() => {}};
    if (self.bundledWasm) options.wasmBinary = self.bundledWasm;
    const module = await LoadLayout(options);
    reason = 'Select one complete set of GGUF v2 or v3 files.';
    if (!Array.isArray(data) || !data.length || data.length > 32) throw Error();
    const paths = data.map((bytes,i) => {
      if (!(bytes instanceof ArrayBuffer) || bytes.byteLength < 24 || bytes.byteLength > (i ? 1 : 32)*1024**2) throw Error();
      const head = new DataView(bytes,0,24);
      if (head.getUint32(0,false)!==0x47475546 || ![2,3].includes(head.getUint32(4,true)) ||
          head.getBigUint64(8,true)>100000n || head.getBigUint64(16,true)>100000n) throw Error();
      const path='/part'+i+'.gguf';
      module.FS.writeFile(path,new Uint8Array(bytes));
      return path;
    });
    reason = 'The reader could not parse these headers. Check the files, model format and header size limits.';
    if (module.callMain(['--layout',...paths])!==0 || !lines.length) throw Error();
    postMessage({lines});
  } catch {
    // Do not surface arbitrary metadata or runtime diagnostics.
    postMessage({error:reason});
  }
};
