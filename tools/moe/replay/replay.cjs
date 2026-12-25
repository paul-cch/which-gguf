#!/usr/bin/env node
'use strict';
// Replay a recorded expert sequence. No model or networking required.
const fs = require('node:fs');
const {parseArgs} = require('node:util');
const R = require('../../../docs/moe/replay/core.js');
const {expandSample} = require('../../../docs/moe/replay/worker.js');
const {samples,wasm} = require('../../../docs/moe/replay/samples.js');

const help = [
  'node replay.cjs --example granite --mib 256,384',
  'node replay.cjs --file routes.mct --mib 2048,4096 --format json',
  '',
  'Choose one input. A private file needs at least one size.',
  '--example  '+samples.map(s=>s.id).join(', '),
  '--file     Regular file, little-endian b13638 MCT1, up to 16 MiB',
  '--inkling  Use the Inkling 2 Mini UD-IQ4_XS layout for a private file',
  '--mib      Up to 64 distinct whole MiB sizes, comma-separated',
  '--share    Fraction of misses for the CPU, from 0 to 1',
  '--preload  0 for an empty cache or 1 to load experts at startup',
  '--cutoff   Largest batch eligible for CPU share, 0 to 32 (default 31)',
  '--format   csv (default) or json',
  '',
  'Examples start at their saved settings. Private traces start empty with share 0.',
  'Look at skipped first. Bypassed lookups are excluded from hits and uploads.',
  'The total row includes both buckets. Startup traffic is separate.'
].join('\n');

function check(ok, reason) {
  if (!ok) throw Object.assign(new Error(),{publicMessage:reason});
}

function readBounded(file) {
  // Read only the requested number of bytes, even if a writer appends more.
  const fd=fs.openSync(file,fs.constants.O_RDONLY|fs.constants.O_NONBLOCK);
  try {
    const st=fs.fstatSync(fd);
    check(st.isFile()&&st.size>0&&st.size<=R.limit,'Choose a regular trace file from 1 byte to 16 MiB.');
    const data=Buffer.alloc(st.size);
    let at=0;
    while (at<data.length) {
      const n=fs.readSync(fd,data,at,data.length-at,at);
      check(n>0,'Trace changed while reading. Close the writer first.');
      at+=n;
    }
    const now=fs.fstatSync(fd);
    check(st.size===now.size&&st.mtimeMs===now.mtimeMs,'Trace changed while reading. Close the writer first.');
    return data;
  } finally { fs.closeSync(fd); }
}

async function main(args) {
  let opts;
  try {
    const str={type:'string'}, flag={type:'boolean'};
    opts=parseArgs({args,options:{help:flag,example:str,file:str,mib:str,inkling:flag,
      share:str,preload:str,cutoff:str,format:str}}).values;
  } catch {
    return check(false,'Check the arguments with --help.');
  }
  if (opts.help) return process.stdout.write(help+'\n');
  check(Boolean(opts.example)!==Boolean(opts.file),'Select one --example or --file. See --help.');
  const sample=samples.find(s=>s.id===opts.example);
  check(!opts.example||sample,'Unknown example. See --help.');
  check(!opts.inkling||opts.file,'Bundled examples select their own layer map.');
  const sizes=(opts.mib??(sample?[sample.compare,sample.mib].join(','):'')).split(',');
  check(sizes.length<=64&&sizes.every(n=>/^[1-9]\d{0,6}$/.test(n)&&Number(n)<=1048576)&&
    new Set(sizes).size===sizes.length,'Choose 1 to 64 distinct sizes in whole MiB, from 1 to 1048576.');
  const format=opts.format??'csv';
  check(['csv','json'].includes(format),'Use --format csv or --format json.');
  const fraction=opts.share??String((sample?.share||0)/100);
  check(/^(?:0(?:\.\d+)?|1(?:\.0+)?)$/.test(fraction),'Use a fraction from 0 to 1 for --share.');
  const preload=opts.preload??(sample?.warm?'1':'0');
  check(/^[01]$/.test(preload),'Choose 0 or 1 for --preload.');
  const cutoff=opts.cutoff??'31';
  check(/^(?:[0-9]|[12]\d|3[0-2])$/.test(cutoff),'Use a whole --cutoff from 0 to 32.');
  const config={share:Number(fraction),warm:preload==='1',cpuMax:Number(cutoff)};
  const data=sample?expandSample(sample):readBounded(opts.file);
  const trace=R.parse(data,{inkling:sample?sample.inkling:!!opts.inkling});
  const engine=await R.engine(Buffer.from(wasm,'base64'));
  const rows=sizes.map(n=>R.replay(engine,trace,Number(n),config));
  if (rows.some(x=>x.total.skipped)) {
    process.stderr.write('Partial coverage. Bypassed lookups count under skipped and contribute no upload estimate.\n');
  }
  process.stdout.write(format==='csv'?R.csv(rows):JSON.stringify({schema:1,limits:R.limits(trace,config.share),rows})+'\n');
}

main(process.argv.slice(2)).catch(error=>{
  process.stderr.write((error.publicMessage||'Could not read the file or start the replay. Use Node.js 20 or newer.')+'\n');
  process.exitCode=1;
});
