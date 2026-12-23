#!/usr/bin/env node
// Run with Node.js 22 or later. No npm dependencies.
import { createHash } from 'node:crypto';
import { lstat, open, readFile, unlink } from 'node:fs/promises';
import { Readable } from 'node:stream';
import { checkLayout, DRAFT_BYTES, FILE_SIZE, fetchTail, merge, TAIL, TARGET } from './mtp.mjs';

async function main() {
  const [base, dest, draft, ...extra] = process.argv.slice(2);
  if (!draft || extra.length || ['--help', '-h'].includes(base)) {
    console.log('Usage: node add-mtp.mjs INPUT.gguf NEW.gguf DRAFT.gguf\n' +
      '   or: node add-mtp.mjs INPUT.gguf NEW.gguf --download\n' +
      'Choose the original Loyal 6GB file or the stock TQ1_0 conversion.\n' +
      'Use ggml-org’s Q4_0 draft locally or --download for just 239 MB from Hugging Face.');
    if (!['--help', '-h'].includes(base)) process.exitCode = 2;
    return;
  }
  const load = async name => JSON.parse(await readFile(new URL(name, import.meta.url), 'utf8'));
  const [plan, layout] = await Promise.all([load('recipe.json'), load('mtp.json')]);
  checkLayout(plan, layout);
  const input = await open(base, 'r');
  let file, head, complete = false, identity;
  try {
    const stat = await input.stat();
    if (!stat.isFile() || ![plan.size, plan.size - plan.header + plan.data].includes(stat.size)) {
      throw Error('Expected the original or converted 6.16 GB file.');
    }
    let openTail = fetchTail;
    if (draft !== '--download') {
      head = await open(draft, 'r');
      const info = await head.stat();
      if (!info.isFile() || ![TAIL, DRAFT_BYTES].includes(info.size)) {
        throw Error('Expected ggml-org’s Q4_0 draft or its exact 239 MB tail.');
      }
      openTail = () => Readable.toWeb(head.createReadStream({start: info.size - TAIL, autoClose: false}));
    }
    file = await open(dest, 'wx', 0o600);
    identity = await file.stat();
    let progress = 0;
    const hash = createHash('sha256');
    await merge(plan, layout, stat.size, async (start, end) => {
      const data = Buffer.allocUnsafe(end - start);
      let offset = 0;
      while (offset < data.length) {
        const r = await input.read(data, offset, data.length - offset, start + offset);
        if (!r.bytesRead) throw Error('Unexpected end of input.');
        offset += r.bytesRead;
      }
      return data;
    }, openTail, async bytes => {
      hash.update(bytes);
      await file.writeFile(bytes);
    }, (n, total) => {
      const pct = Math.floor(n / total * 10) * 10;
      if (pct > progress) { progress = pct; console.error(pct + '% checked'); }
      if (n === total - TAIL && !head) console.error('Downloading the 239 MB Qwen prediction block…');
    });
    if (hash.digest('hex') !== TARGET || (await file.stat()).size !== FILE_SIZE) {
      throw Error('Combined model verification failed.');
    }
    await file.sync();
    complete = true;
    console.log('Verified ' + FILE_SIZE + ' bytes. SHA-256 ' + TARGET);
  } finally {
    await input.close();
    if (head) await head.close();
    if (file) await file.close();
    if (identity && !complete) {
      const current = await lstat(dest).catch(() => undefined);
      if (current?.dev === identity.dev && current?.ino === identity.ino) await unlink(dest);
    }
  }
}

main().catch(e => {
  console.error(e.code === 'EEXIST' ? 'Destination exists. Choose a new file.' : e.message);
  process.exitCode = 1;
});
