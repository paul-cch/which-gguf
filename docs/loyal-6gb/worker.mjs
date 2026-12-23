import { checkRecipe, convert, digest } from './fold.mjs';

self.onmessage = async ({ data: { file, destination, job } }) => {
  let stream;
  try {
    const response = await fetch('recipe.json');
    if (!response.ok) throw Error('Could not load the conversion checksums. Try reloading this page.');
    const plan = await response.json();
    checkRecipe(plan);
    if (!['convert', 'verify'].includes(job)) throw Error('Unknown file operation.');
    const verify = job === 'verify';
    const output = file.size === plan.size - plan.header + plan.data;
    const size = output ? plan.size - plan.header + plan.data : plan.size;
    if (file.size !== size || (!verify && output)) throw Error('Choose the original Loyal 6GB file.');
    const read = async (start, end) => new Uint8Array(await file.slice(start, end).arrayBuffer());
    const progress = (done, total) => self.postMessage({ type: 'progress', done, total });
    if (verify) {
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
      await convert(plan, read, block => stream.write(block), progress);
      await stream.close();
      stream = undefined;
      if ((await destination.getFile()).size !== plan.size - plan.header + plan.data) {
        throw Error('The saved file has an unexpected length. Verify it before use.');
      }
    }
    self.postMessage({ type: 'done', converted: !verify, output: !verify || output, chunks: plan.blocks.length });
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
