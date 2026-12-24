(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const {analyze, limit, median} = globalThis.MtpTimings;
  const {csv, prompts} = globalThis.MtpExample;
  const example = analyze(csv);
  const lead = el("lead").textContent;
  let run = example;
  let mode = "embedded-2";
  let revision = 0;
  const add = (parent, tag, text, style) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (style) node.className = style;
    parent.append(node);
    return node;
  };
  const n = value => value.toLocaleString("en-US");
  const gib = kib => (kib / 1048576).toFixed(2) + " GiB";
  const rate = value => value.toFixed(2) + " tok/s";
  const ratioText = value => value === null ? "—" : value.toFixed(4) + "×";
  const name = key => {
    const [kind, count] = key.split("-");
    return (kind === "separate" ? "Separate · " : "") + count + (count === "1" ? " token" : " tokens");
  };
  const change = (ratio, wall) => wall ? 100 * (1 - 1 / ratio) : 100 * (ratio - 1);
  const percent = value => {
    if (Math.abs(value) < 0.05) return "0.0%";
    if (Math.abs(value) > 999.9) return (value > 0 ? ">+999%" : "<−999%");
    return (value > 0 ? "+" : "−") + Math.abs(value).toFixed(1) + "%";
  };
  const metric = (key, value, note) => {
    const group = add(el("metrics"), "div");
    add(group, "span", key);
    add(group, "strong", value);
    if (note) add(group, "small", note);
  };

  function show() {
    const wall = el("measure").value === "request";
    const filtered = el("matched").checked;
    const active = run.stats[mode];
    const points = active.per_prompt.filter(p => !filtered || p.identical === p.runs);
    const key = wall ? "wall_ratio" : "decode_ratio";
    const ratios = points.map(p => p[key]);
    const primary = median(ratios);
    const faster = ratios.filter(v => v > 1).length;
    const entries = el("chart");
    entries.replaceChildren();
    // Keep the ruler fixed while the reader changes draft limits or filters.
    const all = Object.values(run.stats).flatMap(s => s.per_prompt);
    const scale = Math.max(10, ...all.map(p => Math.abs(change(p[key], wall))));
    const maximum = Math.ceil(scale / 10) * 10;
    for (const [i, p] of points.entries()) {
      const v = change(ratios[i], wall);
      const li = add(entries, "li", undefined, v < 0 ? "mark down" : "mark");
      const label = add(li, "span", prompts[p.prompt][0], "name");
      if (p.identical < p.runs) add(label, "em", " *");
      const track = add(li, "span", undefined, "track");
      track.setAttribute("aria-hidden", "true");
      add(track, "i").style.width = (50 * Math.abs(v) / maximum) + "%";
      add(li, "span", percent(v), "change");
    }
    if (!points.length) add(entries, "li", "No prompt matched on every repetition. Clear the filter to see all prompts.", "small");
    el("key").textContent = wall ? "Positive = time saved" : "Positive = faster decoding";
    el("key").textContent += " · Scale ±" + maximum.toLocaleString("en-US", {notation:"compact"}) + "%";
    if (points.some(p => p.identical < p.runs)) el("key").textContent += " · * Output differed";
    el("metric").textContent = wall ? "Median speed ratio" : "Median decode ratio";
    el("ratio").textContent = ratioText(primary);
    el("wins").textContent = points.length ? "Faster on " + faster + " of " + points.length + " prompts" : "No matching pairs";
    el("metrics").replaceChildren();
    metric("Accepted proposals", active.acceptance === null ? "None proposed" :
      (100 * active.acceptance).toFixed(1) + "%", n(active.accepted) + " of " + n(active.proposed));
    metric("Pooled decode rate", rate(active.decode_tps));
    metric("Same output tokens", active.identical + " of " + active.runs);
    metric("Peak server RAM", gib(active.peak_kib));
    el("scope").textContent = (run.quick ? "One run per prompt." : "Two runs per prompt.") +
      " Bars compare each prompt with drafting off. A ratio above 1 means faster. " +
      (filtered ? "The chart and median include only prompts that matched every time. " : "") +
      "Acceptance, pooled rate, token matches and peak RAM use all " + active.runs + " requests in this setting.";
    el("breakdown").replaceChildren();
    for (const p of points) {
      const info = add(el("breakdown"), "article");
      const [title, prompt] = prompts[p.prompt];
      add(info, "h3", title);
      add(info, "p", prompt);
      const description = id => {
        const part = run.rows.filter(r => r.prompt === p.prompt && r.mode === id);
        const speed = run.stats[id].per_prompt.find(r => r.prompt === p.prompt).decode_tps;
        const seconds = part.reduce((total, r) => total + r.request_ms, 0) / (1000 * p.runs);
        return rate(speed) + " · " + seconds.toFixed(2) + " s/request";
      };
      add(info, "small", "Off · " + description("off"));
      add(info, "small", "On · " + description(mode));
      add(info, "p", p.identical + " of " + p.runs + " token sequences matched.", "fine");
    }
    for (const button of el("modes").children) {
      button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
      const rows = run.stats[button.dataset.mode].per_prompt.filter(p => !filtered || p.identical === p.runs);
      button.lastElementChild.textContent = ratioText(median(rows.map(p => p[key]))) + " speed";
    }
  }

  function load(data) {
    run = data;
    const local = run !== example;
    const spec = run.modes.some(m => m.startsWith("embedded")) ? "Built-in" : "Separate";
    mode = run.modes.includes("embedded-2") ? "embedded-2" : "separate-2";
    el("measure").value = "decode";
    el("matched").checked = false;
    el("run-name").textContent = (local ? "Your CSV · " + (run.modes.length === 5 ? "Both drafts" : spec + " draft") :
      "Loyal 6GB · Linux CPU · 4 threads") + " · " + run.rows.length + " requests";
    el("lead").textContent = local ?
      "Compare your requests with drafting off. This tab reads the timings locally and labels prompts by the benchmark’s standard order." : lead;
    el("example").hidden = !local;
    el("raw").hidden = local;
    el("warning").hidden = !run.quick;
    el("warning").textContent = run.quick ? "Quick check only. Two prompts ran once per setting in a fixed order. Run without --quick for a balanced comparison." : "";
    el("modes").replaceChildren();
    for (const key of run.modes.slice(1)) {
      const button = add(el("modes"), "button", undefined, "choice");
      button.type = "button";
      button.dataset.mode = key;
      add(button, "span", name(key));
      add(button, "small");
      button.addEventListener("click", () => { mode = key; show(); });
    }
    const base = data.stats.off;
    el("baseline").replaceChildren();
    add(el("baseline"), "strong", "Drafting off");
    el("baseline").append(rate(base.decode_tps) + " · " + gib(base.peak_kib));
    el("study").hidden = false;
    show();
  }

  async function importFile(file) {
    if (!file) return;
    const now = ++revision;
    const status = el("status");
    status.className = "";
    try {
      if (file.size > limit) throw new Error("Choose a timings.csv under 64 KiB.");
      const text = await file.text();
      if (revision !== now) return;
      const data = analyze(text);
      load(data);
      status.className = "good";
      status.textContent = "Local CSV loaded. The file stays in this tab. The notes below describe the Loyal example.";
    } catch (e) {
      if (revision !== now) return;
      status.textContent = (e.name === "Error" ? e.message : "The browser could not read this file.") + " The displayed results have not changed.";
    }
    status.scrollIntoView({block: "nearest"});
  }
  for (const name of ["open", "again"]) {
    el(name).disabled = false;
    el(name).addEventListener("click", () => el("file").click());
  }
  el("file").addEventListener("change", () => {
    const file = el("file").files[0];
    el("file").value = "";
    importFile(file);
  });
  el("measure").addEventListener("change", show);
  el("matched").addEventListener("change", show);
  el("example").addEventListener("click", () => {
    revision++;
    el("status").textContent = "";
    load(example);
    el("open").focus({preventScroll:true});
  });
  load(example);
})();
