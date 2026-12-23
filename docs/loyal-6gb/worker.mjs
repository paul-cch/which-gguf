import { checkRecipe, convert, digest } from './fold.mjs';

self.onmessage = async ({ data: { file, destination, job } }) => {
  let stream;
  try {
    const response = await fetch('recipe.json');
    if (!response.ok) throw Error('Could not load the conversion checksums. Try reloading this page.');
    const plan = await response.json();
    checkRecipe(plan);
    if (!['convert', 'verify', 'mtp'].includes(job)) throw Error('Unknown file operation.');
    const verify = job === 'verify';
    const output = file.size === plan.size - plan.header + plan.data;
    const combined = job === 'mtp' || (verify && file.size === 6402709280);
    const size = combined && verify ? file.size : output ? plan.size - plan.header + plan.data : plan.size;
    if (file.size !== size || (job === 'convert' && output)) throw Error('Choose the original Loyal 6GB file.');
    let mtp, layout;
    if (combined) {
      mtp = await import('./mtp.mjs');
      const response = await fetch('mtp.json');
      if (!response.ok) throw Error('Could not load the MTP checksums. Try reloading this page.');
      layout = await response.json();
      mtp.checkLayout(plan, layout);
    }
    const read = async (start, end) => new Uint8Array(await file.slice(start, end).arrayBuffer());
    const progress = (done, total) => self.postMessage({ type: 'progress', done, total });
    if (verify && combined) {
      await mtp.verifyCombined(plan, layout, read, progress);
    } else if (verify) {
      let start = 0;
      for (let i = 0; i < plan.blocks.length; ++i) {
        const end = Math.min(size, start + plan.chunk + (output && !i ? plan.data - plan.header : 0));
        if (await digest(await read(start, end)) !== plan.blocks[i][output ? 1 : 0]) {
          throw Error('Chunk ' + (i + 1) + ' differs from the published ' + (output ? 'conversion.' : 'original.'));
        }
        progress(end, size);
        start = end;
      }
      if (start !== size) throw Error('File length mismatch.');
    } else {
      if (!destination || (await destination.getFile()).size !== 0) throw Error('Choose a new, empty file for the output.');
      stream = await destination.createWritable({ keepExistingData: false, mode: 'exclusive' });
      if ((await destination.getFile()).size !== 0) throw Error('The output changed. Choose a new folder.');
      if (combined) {
        await mtp.merge(plan, layout, size, read, () => {
          self.postMessage({ type: 'progress', download: true, done: layout.size - mtp.TAIL, total: layout.size });
          return mtp.fetchTail();
        }, block => stream.write(block), progress);
      } else {
        await convert(plan, read, block => stream.write(block), progress);
      }
      await stream.close();
      stream = undefined;
      const expected = combined ? layout.size : plan.size - plan.header + plan.data;
      if ((await destination.getFile()).size !== expected) {
        throw Error('The saved file has an unexpected length. Verify it before use.');
      }
    }
    self.postMessage({ type: 'done', converted: !verify, output: !verify || output, chunks: plan.blocks.length + (combined ? layout.blocks.length : 0) });
  } catch (error) {
    if (stream) await stream.abort().catch(() => {});
    const message = {
      AbortError: 'The browser interrupted the write. Try a regular window, check your free space or use the offline tool.',
      NotAllowedError: 'The browser denied file access. Check this page’s file permissions.',
      NotReadableError: 'The browser could not read this file. It may have changed. Select it again.',
      QuotaExceededError: 'There is not enough space to write a second file.',
      NoModificationAllowedError: 'The output file is already in use. Choose a different name.'
    }[error.name] ?? (error.name === 'Error' ? error.message : 'File operation failed. Confirm you have 7 GB free and try a new destination.');
    self.postMessage({ type: 'error', message });
  }
};
