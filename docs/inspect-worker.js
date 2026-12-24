/* This worker runs one GGUF plan. File names never become filesystem paths. */
'use strict';
if (typeof LoadPlanner === 'undefined') importScripts('./planner.js');

self.onmessage = async ({data}) => {
  const {parts} = data;
  const MiB = 1024**2;
  const lines = [];
  let bytesRead = 0;
  let message = 'Could not load the WebAssembly planner. Try a current desktop browser or the offline inspector.';
  try {
    const options = {print:line => lines.push(line),printErr:() => {}};
    if (self.bundledWasm) options.wasmBinary = self.bundledWasm;
    const module = await LoadPlanner(options);
    const {FS} = module;
    message = 'Choose a complete GGUF model or every part of a single split model.';
    if (!Array.isArray(parts) || !parts.length || parts.length > 32) throw Error();
    FS.mkdir('/parts');
    const paths = parts.map(({bytes,size},i) => {
      if (!(bytes instanceof ArrayBuffer) || !Number.isSafeInteger(size) || size < 24 ||
          size >= 2**40 || bytes.byteLength<24 || bytes.byteLength>size ||
          bytes.byteLength > (i ? 1 : 32) * MiB) throw Error();
      const head = new DataView(bytes,0,24);
      if (head.getUint32(0,false) !== 0x47475546 || ![2,3].includes(head.getUint32(4,true))) {
        message = 'Expected a little-endian GGUF v2 or v3 file. Check that you selected model weights.';
        throw Error();
      }
      const padded = n => String(n).padStart(5,'0');
      const path = '/parts/model' + (parts.length > 1 ? '-' + padded(i+1) + '-of-' + padded(parts.length) : '') + '.gguf';
      const dev = FS.makedev(85,i);
      const prefix = new Uint8Array(bytes);
      let furthest = 0;
      // Seek to the real end for length checks. Reads are restricted to a prefix.
      FS.registerDevice(dev,{
        read(stream,buffer,start,length,position) {
          const end = Math.min(size, position + length);
          if (position >= end) return 0;
          if (end > prefix.length) {
            message = 'The header exceeds the read limit. Try all parts locally or use the native planner.';
            throw Error();
          }
          bytesRead += Math.max(0,end-furthest);
          furthest = Math.max(end,furthest);
          buffer.set(prefix.subarray(position,end),start);
          return end-position;
        },
        llseek(stream,delta,whence) {
          const pos = delta + (whence === 1 ? stream.position : whence === 2 ? size : 0);
          if (!Number.isSafeInteger(pos) || pos < 0 || pos > size) throw Error();
          return pos;
        }
      });
      FS.mkdev(path,0o444,dev);
      return path;
    });
    message = 'This llama.cpp build could not plan the file. Check the parts and format, or try the native planner for very large models.';
    const status = module.callMain(['--inspect-kv', ...paths]);
    const draft = lines[0]?.startsWith('nextn ') ? lines.shift() : undefined;
    if (status === 9 && draft?.startsWith('nextn draft ')) {
      message = 'This looks like a standalone MTP draft. Select the main text model to plan its memory.';
    }
    if (status !== 0 || lines.length < 2) throw Error();
    postMessage({lines,bytesRead,draft});
  } catch {
    // Native diagnostics may include model metadata. Keep it out of the page and logs.
    postMessage({error:message});
  }
};
