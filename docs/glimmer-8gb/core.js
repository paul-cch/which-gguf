/* Independent of the DOM so the offline page and tests use the same rules. */
(function (root) {
  "use strict";
  const data = root.GlimmerPlans;
  const contexts = [8192, 16384, 32768, 65536];
  const caches = ["q4_0", "q8_0", "f16"];
  const count = Array.from({length: 53}, (_, n) => n);
  const ids = [...count.map(n => "layers:" + n), "layers:all",
    ...count.map(n => "ffn:" + n), "card:8", "card:6", "card:4"];
  const devices = /^(?:CUDA|Vulkan|ROCm|HIP|SYCL|OpenCL|CANN|MUSA)\d{0,3}$/;
  const defaults = {vram: 4, ram: 8, gpuFree: 512, ramFree: 2048,
    ctx: 8192, kv: "q4_0", pick: "auto", dev: "Vulkan0"};
  const natural = (v, max) => Number.isInteger(v) && v >= 0 && v <= max;
  const gib = v => natural(v * 1024, 1024 * 1024) && v > 0;
  const deviceOK = name => typeof name === "string" && devices.test(name) &&
    name.length === name.trim().length;
  function settings(s) {
    if (!gib(s.vram) || !gib(s.ram)) throw Error("Enter 1 MiB to 1,024 GiB for each pool, in whole MiB.");
    if (!natural(s.gpuFree, s.vram * 1024 - 1) || !natural(s.ramFree, s.ram * 1024 - 1))
      throw Error("Keep each reserve below its total. Enter whole MiB, or zero.");
    if (!contexts.includes(s.ctx) || !caches.includes(s.kv) ||
        (s.pick !== "auto" && !ids.includes(s.pick)) || !deviceOK(s.dev))
      throw Error("Check the context, cache, placement and device name.");
    return s;
  }
  function fromHash(hash) {
    if (!hash.includes("=")) return {...defaults};
    if (hash.length > 420) throw Error("The shared link is too long.");
    const q = new URLSearchParams(hash.replace(/^#/, ""));
    const s = {...defaults};
    for (const [k,v] of q) {
      if (!Object.hasOwn(defaults,k) || q.getAll(k).length !== 1)
        throw Error("Unrecognized settings in the link.");
      if (typeof defaults[k] === "number") {
        if (!/^\d+(?:\.\d+)?$/.test(v)) throw Error("Expected a number in the link.");
        s[k] = Number(v);
      } else s[k] = v;
    }
    return settings(s);
  }
  function hash(s) {
    settings(s);
    const q = new URLSearchParams();
    for (const k of Object.keys(defaults)) q.set(k, String(s[k]));
    return "#" + q.toString().replace("%3A", ":");
  }
  function row(values) {
    if (!Array.isArray(values) || values.length !== 9 || !ids.includes(values[0]) ||
        !values.slice(1).every(v => natural(v, 1024 * 1024)))
      throw Error("Invalid placement or memory value.");
    const [id, gw, gc, gs, gpu, hw, hc, hs, host] = values;
    if (!natural(gpu - gw - gc - gs, 2) || !natural(host - hw - hc - hs, 2) ||
        gpu * host === 0 || !gc && !hc || gw + hw < 7600 || gw + hw > 8300 ||
        id === "layers:0" && gw > 0)
      throw Error("The memory totals do not match this file and plan.");
    const [kind, n] = id.split(":");
    return {id, kind, n, gw, gc, gs, gpu, hw, hc, hs, host};
  }
  function rows(list) {
    if (!Array.isArray(list) || !list.length || list.length > ids.length)
      throw Error("Expected one to 110 placements.");
    const items = list.map(row);
    if (new Set(items.map(x => x.id)).size !== items.length)
      throw Error("The file contains duplicate placements.");
    return items.sort((a,b) => ids.indexOf(a.id) - ids.indexOf(b.id));
  }
  const sets = new Map(data.sets.map(q => [q.context + q.cache, rows(q.rows)]));
  function example(s) {
    return sets.get(s.ctx + s.kv);
  }
  function local(obj) {
    if (obj?.schema !== data.schema || obj.sha256 !== data.sha256 ||
        !deviceOK(obj.device) || !contexts.includes(obj.context) ||
        !caches.includes(obj.cache) || typeof obj.build !== "string" ||
        !/^b\d{1,8}-[a-f0-9]{7,40}$/.test(obj.build) || obj.build.trim() !== obj.build ||
        Object.keys(obj).sort().join() !== "build,cache,context,device,rows,schema,sha256")
      throw Error("Choose an unedited glimmer-fit JSON report for this GGUF.");
    return {dev: obj.device, ctx: obj.context, kv: obj.cache, build: obj.build, rows: rows(obj.rows)};
  }
  function budgets(s) {
    settings(s);
    return {gpu: 1024 * s.vram - s.gpuFree, host: 1024 * s.ram - s.ramFree};
  }
  // llama-fit-params truncates to whole MiB. A printed equality may already be over.
  const fits = (x,b) => x.gpu < b.gpu && x.host < b.host;
  const rank = (a,b) => b.gw - a.gw || a.host - b.host || a.gpu - b.gpu;
  const group = (list,kind) => list.filter(x => kind === "either" ? x.kind !== "card" : x.kind === kind);
  function choose(list,b,kind) {
    const pool = group(list,kind);
    const ok = pool.filter(x => fits(x,b)).sort(rank);
    return {first: ok[0] || null, count: ok.length, total: pool.length};
  }
  function nearest(list,b) {
    const excess = x => Math.max((x.gpu + 1) / b.gpu, (x.host + 1) / b.host);
    return [...list].sort((a,c) => excess(a)-excess(c) || rank(a,c))[0];
  }
  function select(list,s) {
    const b = budgets(s);
    const best = choose(list,b,"either").first || choose(list,b,"card").first;
    const picked = list.find(x => x.id === s.pick);
    if (!picked && s.pick !== "auto") throw Error("That placement is missing from this report.");
    return {b, best, current: picked || best || nearest(list,b)};
  }
  function label(x) {
    if (x.kind === "layers") return "-ngl " + x.n;
    if (x.kind === "ffn") return "--n-cpu-ffn " + x.n;
    return x.n + " GB rule";
  }
  function placement(id) {
    if (!ids.includes(id)) throw Error("Unknown placement.");
    const [kind, n] = id.split(":");
    if (kind === "ffn") return ["-ngl","all","--n-cpu-ffn",n];
    if (kind === "card") return ["-ngl","all","-ot",data.rules[id]];
    return ["-ngl",n];
  }
  function flags(s,id) {
    settings(s);
    return [...placement(id),"--fit","off","-c",String(s.ctx),"-b","256","-ub","256",
      "-t","2","-tb","2","-fa","on","-ctk",s.kv,"-ctv",s.kv,"--no-repack"];
  }
  const quote = t => /^[a-zA-Z0-9_./:+-]+$/.test(t) ? t : "'" + t.replaceAll("'","'\\''") + "'";
  function launch(s,id) {
    return ["llama-server","--offline","-m","./"+data.name,"-dev",s.dev,
      ...flags(s,id),"--parallel","1","--jinja"].map(quote).join(" ");
  }
  function probe(s) {
    settings(s);
    return "python3 -I glimmer-fit.pyz --device " + s.dev +
      " -c " + s.ctx / 1024 + "K --kv " + s.kv + " --json > glimmer.json";
  }
  function table(list,s,build) {
    settings(s);
    if (!/^b\d{1,8}-[a-f0-9]{7,40}$/.test(build)) throw Error("Unknown build.");
    const b = budgets(s);
    const out = [["build","device","context","cache","placement","gpu_model_mib","gpu_context_mib",
      "gpu_compute_mib","gpu_self_mib","host_model_mib","host_context_mib","host_compute_mib",
      "host_self_mib","gpu_budget_mib","host_budget_mib","within_both"]];
    for (const x of list) out.push([build,s.dev,s.ctx,s.kv,x.id,x.gw,x.gc,x.gs,x.gpu,x.hw,x.hc,
      x.hs,x.host,b.gpu,b.host,fits(x,b)]);
    return out.map(line => line.join(",")).join("\n") + "\n";
  }
  const api = {data, contexts, caches, ids, defaults, settings, fromHash, hash, deviceOK,
    row, rows, example, local, budgets, fits, group, choose, nearest, select, label,
    placement, flags, launch, probe, table};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Glimmer = api;
})(globalThis);
