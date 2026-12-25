#!/usr/bin/env node
/* Offline CLI for a single GGUF or Jinja template. Requires Node 20 or above. */
'use strict';
const fs = require('node:fs/promises');
const path = require('node:path');
const {parseArgs} = require('node:util');
const {pathToFileURL} = require('node:url');

async function resources() {
  const root = path.join(__dirname, '../../docs/tool-calls');
  return {
    api: require(path.join(root, 'check.js')),
    data: require(path.join(root, 'data.js')),
    loader: require(path.join(root, 'engine.js')),
    bytes: () => fs.readFile(path.join(root, 'engine.wasm'))
  };
}

const usage = `Check a saved tool call with llama.cpp b13638.
  node check-tools.cjs model.gguf [--save override.jinja] [--json]
  node check-tools.cjs chat_template.jinja --value null --nullable
  node check-tools.cjs --example

--save FILE.jinja    Write a separate template after both checks pass. Never overwrites.
--value JSON         Also check a JSON value under an inferred schema.
--nullable           Let the field also accept null. For null, allow string or null.
--thinking           Enable thinking for the extra value. The 22 fixtures run both ways.
--json               Print the report as JSON. No raw file paths are included.
--example            Use the bundled Qwen3.5-4B template. Export needs a local file.
--help               Print this help.

No network, weights, model generation or tool execution. An unknown template exits
with status 2. A malformed input or requested export that cannot be made exits 1.`;

async function prefix(api, filename) {
  const stat = await fs.stat(filename);
  if (!stat.isFile() || stat.size < 4) throw Error('Choose a regular GGUF or .jinja file.');
  const handle = await fs.open(filename, 'r');
  try {
    const head = Buffer.alloc(4);
    if ((await handle.read(head, 0, 4, 0)).bytesRead !== 4) throw Error('Truncated input.');
    const gguf = api.magic(head);
    if (!gguf && stat.size > api.maxJinja) throw Error('Expected GGUF or a Jinja file up to 96 KiB.');
    const length = Math.min(stat.size, gguf ? api.maxPrefix : api.maxJinja);
    const bytes = Buffer.alloc(length);
    bytes.set(head);
    for (let at = 4; at < length;) {
      const {bytesRead} = await handle.read(bytes, at, length - at, at);
      if (!bytesRead) throw Error('File changed while reading.');
      at += bytesRead;
    }
    const now = await handle.stat();
    if (stat.size !== now.size || stat.mtimeMs !== now.mtimeMs || stat.ino !== now.ino)
      throw Error('File changed while reading.');
    return bytes;
  } finally { await handle.close(); }
}

function print(report, asJson) {
  if (asJson) return console.log(JSON.stringify(report, null, 2));
  console.log(`${report.field}  ${report.sha256}`);
  if (!report.recognized) {
    console.log(report.knownLine ? 'A similar expression is present. The complete template is untested.' :
      'No match in the tested templates.');
    console.log('Nothing was run or written.');
    return;
  }
  console.log(`${report.checks.length * 44} native results reproduced in Wasm, thinking off and on.`);
  for (const [label, group] of [['Current', report.current], ['Override', report.override]]) {
    if (!group) continue;
    console.log(`${label}   ${group.same}/${group.total} calls preserved in each mode`);
    for (const [key, status] of Object.entries(group.exceptions)) console.log(`  ${key}   ${status}`);
  }
  if (report.applied) console.log('The tested override is already in place.');
  if (report.override) console.log(`Override SHA-256  ${report.override.sha256}`);
  console.log('A field that accepts both strings and null can still lose the literal string "null".');
  if (report.extra) console.log('Extra value\n' + JSON.stringify(report.extra, null, 2));
  if (report.saved) console.log('Wrote a new .jinja file. Add --jinja --chat-template-file followed by its path.');
  else if (report.override && !report.example) console.log('To create a separate template, repeat with --save override.jinja');
}

async function main() {
  const {values: opts, positionals: files} = parseArgs({
    options: {
      help:{type:'boolean',short:'h'}, example:{type:'boolean'}, save:{type:'string'},
      value:{type:'string'}, nullable:{type:'boolean'}, thinking:{type:'boolean'}, json:{type:'boolean'}
    },
    allowPositionals:true
  });
  if (opts.help) return console.log(usage);
  if (files.length !== (opts.example ? 0 : 1)) throw Error(usage);
  if ((opts.nullable || opts.thinking) && opts.value === undefined)
    throw Error('--nullable and --thinking apply to --value.');
  if (opts.save !== undefined && (opts.example || !/\.jinja$/i.test(opts.save)))
    throw Error('Use a local source and a new filename ending in .jinja.');
  if (Number(process.versions.node.split('.')[0]) < 20) throw Error('Use Node 20 or newer.');

  // The Emscripten loader targets web workers. Supply bytes so it never fetches a file.
  globalThis.self = {location:{href:pathToFileURL(__filename).href}};
  const {data, api, loader, bytes} = await resources();
  const input = opts.example ? Buffer.from(data.example, 'utf8') : await prefix(api, files[0]);
  const match = await api.identify(data, input);
  const report = {sha256:match.sha, field:match.field, readBytes:input.length,
    recognized:Boolean(match.spec), example:Boolean(opts.example)};
  if (!match.spec) {
    process.exitCode = 2;
    return print({...report, knownLine:match.knownLine}, opts.json);
  }
  if (opts.save && !match.alternative) throw Error('This template has no pending override. No file written.');
  const mod = await api.engine(loader, data, await bytes());
  report.checks = await api.audit(mod, data, match);
  report.applied = match.applied;
  function describe(profile, sha256) {
    const rows = Object.entries(data.results[profile.table]);
    return {...api.summary(data, profile), sha256,
      exceptions:Object.fromEntries(rows.filter(([, r]) => r.outcome !== 'same').map(([k, r]) => [k, r.outcome]))};
  }
  report.current = describe(match.applied ? match.spec.after : match.spec.before, match.sha);
  if (match.alternative) report.override = describe(match.spec.after, match.spec.override);
  if (opts.value !== undefined) {
    const {body, rows} = api.customCheck(mod, data, match, opts.value, Boolean(opts.nullable), opts.thinking);
    report.extra = {arguments:body.messages[1].tool_calls[0].function.arguments,
      schema:body.tools[0].function.parameters.properties.value, rows};
  }
  if (opts.save) {
    await fs.writeFile(opts.save, match.alternative, {encoding:'utf8', flag:'wx', mode:0o600});
    report.saved = true;
  }
  print(report, opts.json);
}

main().catch(error => {
  process.exitCode = 1;
  console.error(error.code === 'EEXIST' ? 'Destination exists. Choose a new .jinja filename.' : error.message);
});
