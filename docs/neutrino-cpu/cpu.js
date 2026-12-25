/* Neutrino-2 by Fermion Research. All calculations run locally. */
"use strict";

const CpuFit = (() => {
  const versions = {
    packed: { name: "Trellis", size: "5.23 GB", repo: "Neutrino-2-Trellis", file: "Neutrino-2-Trellis.gguf" },
    stock: { name: "Q5_0", size: "18.65 GB", repo: "Neutrino-2-GGUF", file: "Neutrino-2-Q5_0.gguf" }
  };
  const ctxs = [2048, 4096, 8192, 16384, 32768, 65536, 131072];
  const types = ["f16", "q8_0", "q4_0"];
  const defaults = { ram: "6", ctx: "8192", key: "f16", val: "f16", file: "packed" };
  const names = Object.keys(defaults);
  const fields = ["tokens", "key", "value", "model", "context", "compute", "self"];
  const num = n => n.toLocaleString("en-US");
  const short = n => (n / 1024) + "K";
  const valid = s => ctxs.some(n => String(n) === s.ctx) && types.includes(s.key) &&
    types.includes(s.val) && Object.hasOwn(versions, s.file);
  function budget(ram) {
    if (typeof ram !== "string" || ram.length > 24 || !/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(ram)) return null;
    const value = Number(ram);
    return value >= 0.01 && value <= 4096 ? Math.floor(value * 1024) : null;
  }
  function parse(hash) {
    const s = { ...defaults };
    if (typeof hash !== "string" || hash.length > 160) return s;
    const params = new URLSearchParams(hash.replace(/^#/, ""));
    for (const [k, v] of params) {
      if (!names.includes(k) || params.getAll(k).length !== 1) return { ...defaults };
      s[k] = v;
    }
    return valid(s) && budget(s.ram) !== null ? s : { ...defaults };
  }
  function share(s) {
    if (!valid(s) || budget(s.ram) === null) throw new RangeError("Invalid settings.");
    const params = new URLSearchParams(names.map(k => [k, s[k]]));
    return "https://paul-cch.github.io/which-gguf/neutrino-cpu/#" + params;
  }
  function compare(tables, s) {
    if (!valid(s)) throw new RangeError("Unknown format or context.");
    const limit = budget(s.ram);
    const rows = Object.entries(versions).map(([id, info]) => {
      const match = tables[id].filter(r => r.key === s.key && r.value === s.val);
      const row = match.find(r => r.tokens === Number(s.ctx));
      const remaining = limit === null ? null : limit - row.self - 1;
      const best = limit === null ? null : Math.max(0, ...match.filter(r => r.self < limit).map(r => r.tokens));
      return { id, ...info, ...row, remaining, best };
    });
    const [a, b] = rows;
    let message;
    if (limit === null) message = "Enter available RAM between 0.01 and 4,096 GiB.";
    else if (!a.best) message = "Even 2K with this cache exceeds your budget. Trellis needs at least " +
      num(Math.min(...tables.packed.filter(r => r.key === s.key && r.value === s.val).map(r => r.self)) + 1) +
      " MiB including the rounding allowance.";
    else if (a.remaining < 0) message = "Try " + short(a.best) + " with Trellis. That’s the largest listed context within budget for this cache.";
    else if (b.remaining < 0) message = "Trellis stays within budget up to " + short(a.best) + " with this cache. " +
      (b.best ? "For stock llama.cpp, reduce the context to " + short(b.best) + "." :
        "Q5_0 exceeds your budget even at 2K.");
    else message = "Both fit your budget. The largest listed contexts within budget are " +
      short(a.best) + " for Trellis and " + short(b.best) + " for Q5_0.";
    return { limit, rows, message, warning: limit === null || a.remaining < 0 };
  }
  function command(s) {
    if (!valid(s)) throw new RangeError("Unknown format or context.");
    const packed = s.file === "packed";
    const prompt = "'What is 17 + 25? Reply with just the number.'";
    const verify = packed ? "./neutrino --verify &&\n" : "";
    if (packed && s.key === "f16" && s.val === "f16") {
      return verify + "THREADS=2 CTX=" + s.ctx + " ./neutrino " + prompt;
    }
    const cli = packed ? "./bin/llama-cli" : "llama-cli";
    return verify + [
      cli + " --offline -m ./" + versions[s.file].file,
      "-ngl 0 --device none --fit off --no-warmup --no-repack --load-mode mmap",
      "-np 1 -c " + s.ctx + " -b 512 -ub 128 -fa on -t 2 -tb 2",
      "-ctk " + s.key + " -ctv " + s.val + " --reasoning off",
      "--chat-template-kwargs '{\"add_generation_prompt\":false}'",
      "--simple-io --single-turn --temp 0 --seed 42 -n 128 -p " + prompt
    ].join(" \\\n  ");
  }
  function csv(tables) {
    const lines = ["file,tokens,key,value,model_MiB,context_MiB,compute_MiB,self_MiB"];
    for (const [id, info] of Object.entries(versions)) {
      for (const row of tables[id]) lines.push([info.file, ...fields.map(k => row[k])].join(","));
    }
    return lines.join("\r\n") + "\r\n";
  }
  function timing(pairs, phase, run, step) {
    if (!Array.isArray(pairs) || pairs.length !== 4 || !["prefill","decode","step"].includes(phase) ||
        !Number.isInteger(run) || run < 0 || run > 4 || !Number.isInteger(step) || step < 1 || step > 31)
      throw Error("Unexpected timing settings");
    const time = side => {
      const values = pairs.map(pair => {
        const row = pair[side];
        if (row.length !== 32 || row.some(t => !Number.isFinite(t) || t <= 0))
          throw Error("Incomplete timing records");
        if (phase === "prefill") return row[0];
        if (phase === "step") return row[step];
        return row.slice(1).reduce((a,b) => a+b,0);
      });
      if (run) return values[run-1];
      values.sort((a,b) => a-b);
      return (values[1]+values[2])/2;
    };
    const reference = time("reference"), patch = time("avx2");
    return {reference,patch,factor:reference/patch,saved:reference-patch};
  }
  return { versions, defaults, parse, share, budget, compare, command, csv, num, timing };
})();

if (typeof module !== "undefined") module.exports = CpuFit;

if (typeof document !== "undefined" && typeof CpuRows !== "undefined") {
  const el = id => document.getElementById(id);
  const { defaults, versions, num } = CpuFit;
  function timeView() {
    const phase = el("phase").value, run = Number(el("trial").value), step = Number(el("step").value);
    el("which-step").hidden = phase !== "step";
    el("position").textContent = step;
    const times = CpuFit.timing(CpuRows.timing,phase,run,step);
    const digits = phase === "step" ? 3 : 2;
    const top = Math.max(times.reference,times.patch);
    for (const [id,t] of [["ref",times.reference],["patch",times.patch]]) {
      el(id+"-time").textContent = t.toFixed(digits)+" s";
      el(id+"-bar").style.width = (100*t/top)+"%";
    }
    el("factor").textContent = times.factor.toFixed(2)+"×";
    el("saved-time").textContent = Math.abs(times.saved).toFixed(digits)+" s "+(times.saved < 0 ? "longer" : "saved");
    const task = phase === "decode" ? "decode 31 tokens" :
      phase === "prefill" ? "process the prompt and get the first prediction" : "get prediction "+(step+1);
    el("measurement").textContent = "Elapsed time to "+task+". "+
      (run ? "The "+(CpuRows.timing[run-1].first === "avx2" ? "patched" : "reference")+" build ran first." :
        "Each bar shows the median for that build. The ratio uses both medians.");
    el("timing").hidden = false;
  }
  if (el("timing") && CpuRows.timing) {
    for (const id of ["phase","trial","step"]) el(id).addEventListener("input",timeView);
    timeView();
  }
  let s;
  function make(tag, label, cls) {
    const node = document.createElement(tag);
    if (label) node.textContent = label;
    if (cls) node.className = cls;
    return node;
  }
  function bar(row, scale, limit) {
    const section = make("div", "", "cpu-row");
    const title = make("div", "", "readout");
    const name = make("strong", row.name);
    name.append(make("small", " · " + row.size + " file"));
    title.append(name, make("b", (row.self / 1024).toFixed(2) + " GiB"));
    const track = make("div", "", "hist");
    track.setAttribute("aria-hidden", "true");
    for (const n of [row.model, row.context, row.compute]) {
      const part = make("span");
      part.style.width = (100 * n / scale) + "%";
      track.append(part);
    }
    if (limit !== null) {
      const mark = make("i");
      mark.style.left = (100 * limit / scale) + "%";
      track.append(mark);
    }
    const result = make("div", "", "result");
    const text = num(row.model) + " weights · " + num(row.context) + " cache · " +
      num(row.compute) + " compute · " + num(row.self) + " MiB total";
    const status = make("span", "", "statusCpu");
    const n = row.remaining;
    status.dataset.state = n === null ? "invalid" : n < 0 ? "over" : "fits";
    status.textContent = n === null ? "Check budget" :
      num(Math.abs(n)) + (n < 0 ? " MiB over" : " MiB left");
    result.append(make("span", text, "numbersCpu"), status);
    section.append(title, track, result);
    return section;
  }
  function draw() {
    const { rows, limit, message, warning } = CpuFit.compare(CpuRows, s);
    el("ram").setAttribute("aria-invalid", String(limit === null));
    el("share").disabled = limit === null;
    const scale = Math.max(limit || 0, ...rows.map(r => r.self)) * 1.035;
    el("bars").replaceChildren(...rows.map(r => bar(r, scale, limit)));
    el("finding").textContent = message;
    el("finding").dataset.warning = String(warning);
    for (const name of Object.keys(versions)) {
      el("pick-" + name).setAttribute("aria-pressed", String(name === s.file));
    }
    const model = rows.find(row => row.id === s.file);
    const preface = limit === null ? "Check available RAM first. " :
      model.remaining < 0 ? "This plan exceeds your budget. " : "";
    const setup = s.file === "packed" ?
      "Put the Trellis GGUF in the extracted Linux package and run this there." :
      "Use stock llama.cpp b13638 with llama-cli on your PATH. Run in the Q5_0 file’s folder.";
    el("instruction").textContent = preface + setup +
      " I tested answers at 2K with F16. Other settings are estimates.";
    el("command").textContent = CpuFit.command(s);
    el("download").href = "https://huggingface.co/paulccg/" + model.repo;
    el("download").textContent = "Get " + model.name + " · " + model.size;
    el("copied").textContent = "";
    el("saved").textContent = "";
  }
  function fill(settings) {
    s = { ...settings };
    for (const id of ["ram", "ctx", "key", "val"]) el(id).value = s[id];
    draw();
  }
  async function copy(text, target) {
    const note = el(target);
    try {
      await navigator.clipboard.writeText(text);
      note.textContent = "Copied";
    } catch {
      const box = make("textarea");
      box.value = text;
      box.readOnly = true;
      box.setAttribute("aria-label", "Select and copy");
      note.replaceChildren("Select and copy ", box);
      box.focus();
      box.select();
    }
  }
  for (const id of ["ram", "ctx", "key", "val"]) {
    el(id).addEventListener(id === "ram" ? "input" : "change", e => {
      s[id] = e.target.value;
      draw();
    });
  }
  for (const name of Object.keys(versions)) {
    el("pick-" + name).addEventListener("click", () => { s.file = name; draw(); });
  }
  el("reset").addEventListener("click", () => fill(defaults));
  el("copy").addEventListener("click", () => copy(CpuFit.command(s), "copied"));
  el("share").addEventListener("click", () => copy(CpuFit.share(s), "saved"));
  el("csv").addEventListener("click", () => {
    const file = new Blob([CpuFit.csv(CpuRows)], { type: "text/csv;charset=utf-8" });
    const a = make("a");
    a.href = URL.createObjectURL(file);
    a.download = "neutrino-2-cpu.csv";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    el("saved").textContent = "CSV ready";
  });
  window.addEventListener("hashchange", () => {
    if (location.hash.includes("=")) fill(CpuFit.parse(location.hash));
  });
  fill(CpuFit.parse(location.hash));
  el("calculator").hidden = false;
}
