// Read one local file or standard input. No file names or input in the report.
import { createReadStream } from "node:fs";
import { byteLimit, example, report, scan } from "./scan.mjs";

async function load(path) {
  const stream = path === "-" ? process.stdin : createReadStream(path);
  const chunks = [];
  let size = 0;
  for await (const chunk of stream) {
    size += chunk.length;
    if (size > byteLimit) throw new Error();
    chunks.push(chunk);
  }
  return new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(chunks));
}

const args = process.argv.slice(2);
if (args.length === 1 && args[0] === "--help") {
  console.log("node check-turns.mjs [--limit N] SESSION.jsonl | HISTORY.json | - | --example");
} else {
  try {
    let limit = 3;
    if (args[0] === "--limit" && args.length === 3) {
      args.shift();
      limit = args.shift();
    }
    if (args.length !== 1) throw new Error();
    const text = args[0] === "--example" ? example() : await load(args[0]);
    console.log(JSON.stringify(report(scan(text), limit), null, 2));
  } catch {
    console.error("Cannot read this history. Use Pi v3 JSONL or Chat Completions JSON, up to 32 MiB. Choose a limit from 1 to 99.");
    process.exitCode = 2;
  }
}
