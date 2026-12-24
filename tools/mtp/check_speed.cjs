// The example must agree with the Python report down to each individual prompt.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const root = path.resolve(__dirname, "../..");
const {analyze} = require(path.join(root, "docs/mtp-speed/timings.js"));
function compare(a, b) {
  if (typeof b === "number") return assert.ok(Math.abs(a - b) < 1e-10, a + " vs " + b);
  if (!b || typeof b !== "object") return assert.equal(a, b);
  assert.deepEqual(Object.keys(a).sort(), Object.keys(b).sort());
  for (const k of Object.keys(b)) compare(a[k], b[k]);
}
const data = path.join(root, "data/loyal-mtp-");
const csv = fs.readFileSync(data + "timings.csv", "utf8");
const ref = JSON.parse(fs.readFileSync(data + "results.json"));
const model = analyze(csv);
compare(model.stats, ref.modes);
assert.deepEqual(model.modes, ref.settings.modes);
assert.equal(model.quick, false);
const [hdr, ...rows] = csv.trim().split("\n");
compare(analyze("\uFEFF" + [hdr, ...rows.slice().reverse()].join("\r\n") + "\r\n").stats, ref.modes);
const wrong = (row, field, value) => {
  const x = rows.slice(), cells = x[row].split(",");
  cells[hdr.split(",").indexOf(field)] = value;
  x[row] = cells.join(",");
  return [hdr, ...x].join("\n");
};
const bad = [
  "", csv + csv, csv.slice(0, -50), [hdr, ...rows.slice(1)].join("\n"), csv.replace("accepted", "accept"),
  wrong(2, "accepted", "99999"), wrong(5, "prompt", 9), wrong(0, "generated", 1),
  wrong(0, "mode", "constructor"), wrong(1, "tokens_sha256", "<script>"),
  wrong(3, "prompt_sha256", "0".repeat(64)), wrong(4, "cache_n", "1"),
  wrong(5, "decode_ms", "0"), wrong(6, "request_ms", "NaN"),
  wrong(6, "prompt_ms", "1e10"), wrong(3, "kind", "html"), " ".repeat(65537)
];
for (const item of bad) assert.throws(() => analyze(item));
for (const folder of process.argv.slice(2)) {
  const local = analyze(fs.readFileSync(path.join(folder, "timings.csv"), "utf8"));
  const expected = JSON.parse(fs.readFileSync(path.join(folder, "results.json")));
  assert.equal(local.quick, expected.settings.quick);
  compare(local.stats, expected.modes);
  console.log("Additional report checked", local.rows.length, "requests");
}
console.log("100 requests, 50 prompt summaries and", bad.length, "malformed inputs checked");
