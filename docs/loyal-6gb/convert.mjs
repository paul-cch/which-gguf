#!/usr/bin/env node
// A dependency-free, local converter. Node.js 22 or later.
import { createHash } from 'node:crypto';
import { open, readFile, unlink } from 'node:fs/promises';
import { checkRecipe, convert, SOURCE } from './fold.mjs';

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 1 && ['-h', '--help'].includes(args[0])) {
    console.log('Usage: node convert.mjs INPUT.gguf OUTPUT.gguf\nConverts LoyalAI/loyal-6gb locally. Use a new destination.\nExpected SHA-256 ' + SOURCE);
    return;
  }
  if (args.length !== 2) throw Error('Provide the original GGUF and a new output file. See --help.');
  const plan = JSON.parse(await readFile(new URL('./recipe.json', import.meta.url), 'utf8'));
  checkRecipe(plan);
  const input = await open(args[0], 'r');
  let file, written = false;
  try {
    const stat = await input.stat();
    if (!stat.isFile() || stat.size !== plan.size) {
      throw Error('Expected the original ' + plan.size.toLocaleString('en-US') + '-byte Loyal 6GB GGUF.');
    }
    file = await open(args[1], 'wx', 0o600);
    const src = createHash('sha256'), dst = createHash('sha256');
    let percentage = 0;
    const count = await convert(plan, async (start, end) => {
      const buf = Buffer.allocUnsafe(end - start);
      let offset = 0;
      while (offset < buf.length) {
        const { bytesRead } = await input.read(buf, offset, buf.length - offset, start + offset);
        if (!bytesRead) throw Error('Unexpected end of input.');
        offset += bytesRead;
      }
      src.update(buf);
      return buf;
    }, async chunk => {
      dst.update(chunk);
      await file.writeFile(chunk);
    }, (n, total) => {
      const pct = Math.floor(n / total * 10) * 10;
      if (pct > percentage) {
        percentage = pct;
        console.error(pct + '% checked');
      }
    });
    if (src.digest('hex') !== SOURCE || dst.digest('hex') !== plan.output ||
        (await file.stat()).size !== count) throw Error('File verification failed.');
    await file.sync();
    written = true;
    console.log('Converted ' + count.toLocaleString('en-US') + ' bytes. SHA-256 ' + plan.output);
  } finally {
    await input.close();
    if (file) {
      if (!written) {
        const current = await file.stat();
        const { lstat } = await import('node:fs/promises');
        const entry = await lstat(args[1]).catch(() => undefined);
        if (entry?.dev === current.dev && entry?.ino === current.ino) {
          await file.close();
          await unlink(args[1]);
        } else {
          await file.close();
        }
      } else {
        await file.close();
      }
    }
  }
}

main().catch(error => {
  const messages = { EEXIST: 'Output already exists. Choose a new name.', ENOSPC: 'Not enough space for the new file.' };
  console.error(messages[error.code] || error.message);
  process.exitCode = 1;
});
