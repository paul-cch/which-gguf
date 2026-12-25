"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const fit = require("../docs/neutrino-cpu/cpu.js");
const tables = require("../docs/neutrino-cpu/rows.js");
const start = fit.defaults;

test("the speed chart recovers all four pairs, prompt times and 248 decode measurements", () => {
  const dir = path.join(__dirname,"../data/neutrino-2/packed/timing");
  const get = name => JSON.parse(fs.readFileSync(path.join(dir,name),"utf8"));
  const summary = get("summary.json");
  const close = (a,b) => assert.ok(Math.abs(a-b) < 1e-10);
  const data = tables.timing;
  const phase = (p,r=0,n=1) => fit.timing(data,p,r,n);
  for (const p of ["prefill","decode"]) {
    const result = phase(p), expected = summary.median_seconds[p+"_elapsed"];
    close(result.reference,expected.reference);
    close(result.patch,expected.avx2);
    close(result.factor,expected.ratio);
  }
  for (const [index,pair] of data.entries()) {
    const run = index+1;
    for (const [engine,key] of [["avx2","patch"],["reference","reference"]]) {
      const num = String(2*run+(pair.first===engine ? 1 : 2)).padStart(2,"0");
      const steps = get(num+"-"+engine+"-time.json").cases.at(-1).predictions;
      close(phase("prefill",run)[key],steps[0].elapsed);
      close(phase("decode",run)[key],summary.samples[engine][index].elapsed.decode);
      for (let j=1; j<=31; j++) close(phase("step",run,j)[key],steps[j].elapsed);
    }
  }
  assert.throws(() => phase("step",1,0));
  assert.throws(() => phase("decode",5));
  assert.throws(() => fit.timing(data.slice(1),"prefill",0,1));
});

test("matched defaults reproduce both 8K plans and reserve a MiB for rounding", () => {
  const { rows, limit } = fit.compare(tables, start);
  assert.equal(limit, 6144);
  assert.deepEqual(rows.map(r => [r.self, r.remaining, r.best]),
    [[5639, 504, 16384], [18430, -12287, 0]]);
  assert.equal(fit.compare(tables, { ...start, ram: String(5639 / 1024) }).rows[0].remaining, -1);
  assert.equal(fit.compare(tables, { ...start, ram: String(5640 / 1024) }).rows[0].remaining, 0);
  assert.equal(fit.budget("6.0009"), 6144);
  assert.equal(fit.budget(".125"), 128);
});

test("export recovers both original CLI tables including mixed-key orders", () => {
  const [header, ...lines] = fit.csv(tables).trim().split("\r\n");
  assert.equal(lines.length, 126);
  for (const [id, info] of Object.entries(fit.versions)) {
    const file = path.join(__dirname, "../data/neutrino-2", id === "packed" ? "packed" : "", "cpu-fit.csv");
    const rows = [header, ...lines.filter(line => line.startsWith(info.file + ","))];
    assert.equal(rows.length, 64);
    assert.deepEqual(rows.map(line => line.slice(line.indexOf(",") + 1)), fs.readFileSync(file, "utf8").trim().split(/\r?\n/));
  }
});

test("links, CPU flags and largest affordable context agree for every plan", () => {
  for (const id of Object.keys(fit.versions)) {
    const rows = tables[id];
    assert.equal(rows.length, 63);
    for (const row of rows) {
      const s = { file: id, ctx: String(row.tokens), key: row.key, val: row.value, ram: String((row.self + 1) / 1024) };
      assert.deepEqual(fit.parse(new URL(fit.share(s)).hash), s);
      const cmd = fit.command(s);
      assert.match(cmd, /What is 17 \+ 25\?/);
      if (id === "packed") assert.ok(cmd.startsWith("./neutrino --verify &&\n"));
      if (id === "packed" && s.key === "f16" && s.val === "f16") {
        assert.ok(cmd.includes("THREADS=2 CTX=" + s.ctx + " ./neutrino "));
      } else {
        assert.ok(cmd.includes("-m ./" + fit.versions[id].file));
        assert.ok(cmd.includes("-ctk " + s.key + " -ctv " + s.val));
        assert.ok(cmd.includes("-c " + s.ctx + " -b 512 -ub 128 -fa on"));
        assert.ok(cmd.includes("--chat-template-kwargs '{\"add_generation_prompt\":false}'"));
        assert.ok(cmd.includes("--simple-io --single-turn"));
        assert.ok(cmd.includes(id === "packed" ? "./bin/llama-cli" : "llama-cli --offline"));
      }
      const result = fit.compare(tables, s).rows.find(r => r.id === id);
      assert.equal(result.remaining, 0);
      assert.equal(result.best, row.tokens);
    }
  }
});

test("incomplete or unexpected settings never reach a shell command", () => {
  for (const bad of ["#ctx=8192%3Bexit", "#ram=19&ctx=2048&ctx=4096", "#file=toString",
    "#key=q3_K", "#file=packed&val=f16%0Aid", "#__proto__=x", "#ram=16&command=test", "#ram=1e2"]) {
    assert.deepEqual(fit.parse(bad), start);
  }
  for (const item of [{ key: "f16\nexit" }, { ctx: "2048; id" }, { file: "__proto__" }, { val: "" }]) {
    assert.throws(() => fit.command({ ...start, ...item }), RangeError);
  }
  for (const invalid of ["", " ", "0", "0.001", "-1", "4097", "NaN", "1e2", "0xff", "6 GB", undefined]) {
    const s = { ...start, ram: invalid };
    assert.equal(fit.compare(tables, s).rows[0].remaining, null);
    assert.throws(() => fit.share(s), RangeError);
  }
});

test("recommendations distinguish impossible, smaller, and stock plans", () => {
  const read = opts => fit.compare(tables, { ...start, ...opts }).message;
  assert.match(read({ ram: "4" }), /Even 2K.*5,444/);
  assert.match(read({ ctx: "131072" }), /Try 16K/);
  assert.match(read({ ctx: "131072", key: "q4_0", val: "q4_0" }), /Try 64K/);
  assert.match(read({ ram: "19", ctx: "32768" }), /Both fit/);
  assert.match(read({ ram: "20", ctx: "131072" }), /reduce the context to 64K/);
  assert.match(read({ ram: "24", ctx: "131072" }), /128K for Trellis and 128K for Q5_0/);
});
