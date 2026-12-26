"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
require("../docs/glimmer-8gb/plans.js");
const G = require("../docs/glimmer-8gb/core.js");
const sample = G.defaults;
const rows = G.example(sample);

test("the 12 source tables reproduce all eight memory columns for each placement", () => {
  const csv = fs.readFileSync(require.resolve("../data/glimmer-8gb/plans.csv"), "utf8");
  const lines = csv.trimEnd().split("\n").slice(1);
  assert.equal(lines.length, 1320);
  let i = 0;
  for (const ctx of G.contexts) for (const kv of G.caches) {
    const list = G.example({ctx,kv});
    assert.deepEqual(list.map(r=>r.id),G.ids);
    for (const x of list) {
      assert.equal(lines[i++],[ctx,kv,x.id,x.gw,x.gc,x.gs,x.gpu,x.hw,x.hc,x.hs,x.host].join(","));
      const s = {...sample,ctx,kv,pick:x.id};
      const share = G.fromHash(G.hash(s));
      assert.deepEqual(G.select(list,share).current,x);
    }
  }
});

test("check both pools, keep one MiB for rounding and distinguish the next layer", () => {
  const b = G.budgets(sample);
  assert.deepEqual(b,{gpu:3584,host:6144});
  const selections = [[4,"layers:27",3502,4604],[6,"layers:44",5607,2500],[8,"layers:all",6695,1312]];
  for (const [vram,id,gpu,host] of selections) {
    const x = G.select(rows,{...sample,vram}).current;
    assert.deepEqual([x.id,x.gpu,x.host],[id,gpu,host]);
    assert.ok(!G.fits(x,{gpu,host:host+1}));
    assert.ok(!G.fits(x,{gpu:gpu+1,host}));
    assert.ok(G.fits(x,{gpu:gpu+1,host:host+1}));
  }
  assert.equal(G.choose(rows,b,"ffn").first.id,"ffn:33");
  assert.equal(G.select(rows,{...sample,pick:"layers:28"}).current.gpu,3623);
  assert.equal(G.select(rows,{...sample,ram:4}).best,null);
  assert.equal(G.choose(rows,b,"card").count,0);
  assert.equal(G.select(rows,{...sample,pick:"card:4"}).current.gpu,4375);
});

test("the generated server commands select one device and one placement rule", () => {
  for (const id of G.ids) {
    const cmd = G.launch({...sample,dev:"CUDA0"},id);
    assert.ok(cmd.startsWith("llama-server --offline -m ./"+G.data.name+" -dev CUDA0 "));
    assert.ok(cmd.includes("--fit off -c 8192 -b 256 -ub 256 -t 2 -tb 2 -fa on -ctk q4_0 -ctv q4_0 --no-repack --parallel 1 --jinja"));
    assert.equal(cmd.split(" -ot ").length-1,Number(id.startsWith("card:")));
    assert.equal(cmd.includes("--n-cpu-ffn"),id.startsWith("ffn:"));
    assert.doesNotMatch(cmd,/-swa|-hf|--mmproj/);
  }
  assert.throws(()=>G.launch(sample,"layers:27;whoami"));
  assert.throws(()=>G.fromHash("#dev=CUDA0%0A"));
  assert.throws(()=>G.fromHash("#gpuFree=4096"));
  assert.throws(()=>G.probe({...sample,dev:"Vulkan0 & test"}));
});

test("local imports cannot supply executable options or be mixed with reference plans", () => {
  const {schema,sha256,build,device} = G.data;
  const report = {schema,sha256,build,device,context:8192,cache:"q4_0",
    rows:[G.data.sets[0].rows[26]]};
  const only = G.local(report);
  assert.equal(G.select(only.rows,sample).best.id,"layers:26");
  assert.throws(()=>G.select(only.rows,{...sample,pick:"layers:27"}));
  for (const change of [{device:"CUDA0 -m file"},{sha256:"another"},{options:["-ot","bad"]},
    {rows:[...report.rows,...report.rows]},{rows:[["layers:1",0,0,9,10,0,0,0,1]]},
    {rows:[["bad",...report.rows[0].slice(1)]]},{rows:[]},{context:42},{build:"unknown"}]) {
    assert.throws(()=>G.local({...report,...change}));
  }
});
