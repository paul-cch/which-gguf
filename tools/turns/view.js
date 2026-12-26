// Built into docs/tool-calls/loops/app.js by bundle.py.
const get = id => document.getElementById(id);
const fmt = n => n.toLocaleString("en-US");
const limit = () => Number(get("limit").value);
const phrase = (n, one, many = one + "s") => fmt(n) + " " + (n === 1 ? one : many);
const el = (name, value, cls) => {
  const x = document.createElement(name);
  if (value != null) x.textContent = value;
  if (cls) x.className = cls;
  return x;
};

let local = false;
let current;
let worker;

function bar(count, max, allowed) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "track");
  svg.setAttribute("viewBox", "0 0 1000 26");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  for (const [mode, width] of [["base", max], ["over", count], ["kept", Math.min(count, allowed)]]) {
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("class", mode);
    rect.setAttribute("width", String(1000 * width / max));
    rect.setAttribute("height", "26");
    svg.append(rect);
  }
  return svg;
}

function rowOf(run, longest, unit) {
  const item = el("div");
  item.setAttribute("role", "listitem");
  const from = el("div"), to = el("div");
  const label = run.pauseAt === null ? "Within limit" : "Pause at " + unit + " " + fmt(run.pauseAt);
  const match = run.comparableNotes
    ? fmt(run.identicalNotes) + "/" + fmt(run.comparableNotes) + " reasoning pairs match"
    : "No reasoning pairs to compare";
  from.append(el("strong", phrase(run.count, "turn") + (run.width > 1 ? " × " + phrase(run.width, "call") : "")),
              el("small", (unit === "line" ? "Lines " : "Messages ") + fmt(run.start) + "–" + fmt(run.end)));
  to.append(el("strong", label, run.pauseAt !== null ? "warn" : ""), el("small", match));
  item.append(from, bar(run.count, longest, limit()), to);
  return item;
}

function updateRule() {
  get("command").textContent = "pi -e ./stop-repeats.js --tool-repeat-limit " + limit();
  get("rule").textContent = "Pi will allow " + phrase(limit(), "matching turn") +
    " in a row and pause before turn " + (limit() + 1) + " if it matches again.";
}

function show() {
  updateRule();
  if (!current) return;
  const data = report(current, limit());
  const pi = data.format === "pi";
  get("source").textContent = local ? (pi ? "Your Pi session" : "Your chat history") : "Synthetic example";
  get("provenance").textContent = local
    ? (pi ? "Last saved branch. Positions are line numbers in the original file." :
      "Positions count all messages, starting at 1. Tool results count toward the positions.")
    : "Two invented lookups repeated 164 and 15 times. The result changes on every turn.";
  get("reset").hidden = !local;
  get("longest").textContent = fmt(data.longest);
  get("over").textContent = fmt(data.pauses);
  get("turns").textContent = fmt(data.toolTurns);
  get("calls").textContent = fmt(data.calls);
  const runs = data.runs.slice().sort((x, y) => y.count - x.count || x.start - y.start);
  const top = runs.slice(0, 25);
  get("runs").replaceChildren(...top.map(run => rowOf(run, data.longest, pi ? "line" : "message")));
  get("empty").hidden = runs.length !== 0;
  document.querySelector(".legend").hidden = !runs.length;
  get("coverage").textContent = (top.length < runs.length ? "Longest 25 of " + fmt(runs.length) + " runs shown. " : "") +
    "Counts include proposed calls. Save every repeated run with positions only.";
  get("analysis").hidden = false;
}

function sourceReset() {
  if (worker) worker.terminate();
  worker = null;
  get("file").value = "";
  get("error").hidden = true;
  get("notice").textContent = "";
  get("analysis").hidden = true;
  get("runs").replaceChildren();
  local = false;
  current = null;
}

function demo() {
  sourceReset();
  current = scan(example());
  show();
}

function fail(detail) {
  sourceReset();
  get("error").textContent = detail + " The synthetic example is shown below.";
  get("error").hidden = false;
  current = scan(example());
  show();
}

function choose(files) {
  if (!files.length) return;
  const file = files[0], count = files.length;
  sourceReset();
  if (count !== 1 || !file.size || file.size > byteLimit) return fail("Choose one non-empty file up to 32 MiB.");
  get("notice").textContent = "Checking the history on this device…";
  const issue = () => fail("Couldn’t read this file. Use a complete Pi v3 JSONL session or Chat Completions JSON with valid function arguments.");
  try {
    const url = URL.createObjectURL(new Blob([workerScript], { type: "text/javascript" }));
    let reader;
    try {
      reader = new Worker(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    worker = reader;
    reader.onmessage = event => {
      if (reader !== worker) return;
      if (!event.data) return issue();
      reader.terminate();
      worker = null;
      current = event.data;
      local = true;
      get("notice").textContent = "File checked locally. " + phrase(current.toolTurns, "turn") + " with tool calls.";
      show();
    };
    reader.onerror = event => {
      event.preventDefault();
      if (reader === worker) issue();
    };
    // Passing a File object directly can fail in a file:// worker in WebKit.
    file.arrayBuffer().then(bytes => {
      if (reader === worker) reader.postMessage(bytes, [bytes]);
    }).catch(() => { if (reader === worker) issue(); });
  } catch {
    issue();
  }
}

function download() {
  if (!current) return;
  const a = el("a");
  const data = JSON.stringify(report(current, limit()), null, 2) + "\n";
  const url = URL.createObjectURL(new Blob([data], { type: "application/json" }));
  a.href = url;
  a.download = "tool-counts.json";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

get("browse").disabled = false;
get("browse").onclick = () => get("file").click();
get("file").onchange = e => choose(e.target.files);
get("reset").onclick = () => { demo(); get("browse").focus(); };
get("limit").onchange = show;
get("save").onclick = download;
for (const name of ["dragover", "drop"]) {
  window.addEventListener(name, e => e.preventDefault());
}
const zone = get("drop");
zone.ondragover = () => zone.classList.add("drag");
zone.ondragleave = () => zone.classList.remove("drag");
zone.ondrop = event => {
  zone.classList.remove("drag");
  choose(event.dataTransfer.files);
};
get("copy").onclick = async () => {
  const command = get("command");
  try {
    await navigator.clipboard.writeText(command.textContent);
    get("copy").textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(command);
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    get("copy").textContent = "Selected";
  }
  setTimeout(() => { get("copy").textContent = "Copy"; }, 2000);
};
demo();
