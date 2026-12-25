"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const tool = require("../docs/qwen4-ple/ple.js");
const data = require("../docs/qwen4-ple/plans.js");

test("Every displayed allocation agrees with the matching CSV row", () => {
  const csv = fs.readFileSync(path.join(__dirname,"../data/qwen4-ple/plans.csv"),"utf8");
  assert.equal(csv, data.csv);
  const records = csv.trim().split("\n").slice(1);
  assert.equal(records.length,308);
  let declined=0;
  const keys=new Set();
  for (const record of records) {
    const [device,build,n,kv,lazy,moe,host,table,bytes,total,status,...values] = record.split(",");
    const mode=moe==="1" ? "moe" : host==="1" ? "host" : lazy;
    const state = {...tool.defaults,device,ctx:+n,kv,mode,table,budget:"14",weights:true};
    const url = tool.link(state);
    assert.deepEqual(tool.parse(new URL(url).hash),state);
    assert.ok(!keys.has(url));
    keys.add(url);
    const plan=tool.select(data,state);
    assert.equal(data.builds[device],Number(build));
    assert.equal(data.files.tables[table].bytes,Number(bytes));
    if(status==="ok") {
      const row=plan.rows.find(v=>v.table===table);
      assert.equal(row.disk,Number(total));
      assert.deepEqual(row.sizes,values.filter(Boolean).map(Number));
      const columns=values.slice(0,device==="MTL0"?6:3);
      assert.equal(row.compare,columns.reduce((s,n)=>s+Number(n),0));
      assert.equal(row.host+row.gpu,values.reduce((s,n)=>s+Number(n),0));
    } else {
      declined++;
      assert.equal(status,"SET_ROWS unsupported");
      assert.deepEqual(plan,{status:"refused",rows:[]});
    }
  }
  assert.equal(declined,8);
});

test("Pinned paths and device flags stay paired in all generated commands", () => {
  for (const [device,ctx,kv,mode] of data.plans) {
    for (const table of data.tables) {
      const state={...tool.defaults,device,ctx,kv,mode,table};
      const {files,fit,check}=tool.commands(data,state);
      for (const f of [data.files.first,data.files.tables[table]]) {
        assert.ok(files.includes("hf download "+f.repo+" "+f.path+" "));
        assert.ok(files.includes("--revision "+f.revision+" "));
      }
      assert.equal(files.split(" &&\n").length,5);
      assert.ok(files.includes('TABLE=./qwen4/'+data.files.tables[table].path+" &&\n"+fit));
      assert.ok(fit.includes('-m "$FIRST" --ple "$TABLE" --offline'));
      assert.ok(fit.includes(device==="cpu" ? "--device none -ngl 0" : "--device "+device+" -ngl all"));
      const extra={auto:"",moe:" --cpu-moe",host:" --no-kv-offload",on:" --lazy on",off:" --lazy off"}[mode];
      assert.equal(check,"python3 ple-fit.pyz --device "+device+" --context "+ctx+" --kv "+kv+extra);
      assert.ok(fit.endsWith("-c "+ctx+" -ctk "+kv+" -ctv "+kv+extra.replace("--lazy ","--lazy-mode ")));
    }
  }
});

test("Missing cases have no interpolated estimate or silently changed settings", () => {
  const s={...tool.defaults,ctx:8192,mode:"host"};
  assert.deepEqual(tool.select(data,s),{status:"unmeasured",rows:[]});
  assert.ok(tool.commands(data,s).check.endsWith("--no-kv-offload"));
  assert.equal(tool.commands(data,{...s,device:"cpu"}),null);
  const refused={...s,ctx:262144,mode:"auto",device:"Vulkan0"};
  assert.equal(tool.select(data,refused).status,"refused");
  assert.equal(tool.select(data,{...refused,mode:"host"}).status,"ok");
});

test("Only approved values reach clipboard commands", () => {
  const changed=tool.parse("#device=BAD&ctx=1&kv=q4_0%3Brm&mode=t&budget=Infinity&table=../a&weights=true");
  assert.deepEqual(changed,tool.defaults);
  assert.throws(()=>tool.commands(data,{...changed,table:"constructor"}));
  assert.throws(()=>tool.commands(data,{...changed,device:"cpu\nother"}));
  assert.throws(()=>tool.commands(data,{...changed,ctx:"16384"}));
  assert.equal(tool.isBudget(""),true);
  assert.equal(tool.isBudget("15.25"),true);
  for (const invalid of ["-1","0","4096.1","NaN","100.001.2","0xff","1e7"]) {
    assert.equal(tool.isBudget(invalid),false);
  }
});

test("A Metal budget covers both allocations and a Vulkan budget covers host only", () => {
  const s={...tool.defaults,budget:"14"};
  const m=tool.select(data,s);
  assert.deepEqual(m.rows.map(r=>r.compare),[22257,16764,15543,14017]);
  assert.match(tool.description(m.rows,s,false),/Within budget · Q1_0\./);
  assert.match(tool.description(m.rows,s,false),/Metal weights stay at 10,578 MiB/);
  const vk={...s,device:"Vulkan0"};
  const v=tool.select(data,vk);
  assert.ok(v.rows.every(r=>r.gpu===10553));
  assert.deepEqual(v.rows.map(r=>r.compare),[11715,6222,5001,3475]);
  assert.match(tool.description(v.rows,vk,false),/All four estimates are within budget/);
});
