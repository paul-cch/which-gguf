const options = [
  ["Default", "auto", "default"],
  ["--reasoning off", "off", "default"],
  ["--no-reasoning-preserve", "no-preserve", "default"],
  ["enable_thinking: false", "auto", "off"],
  ["enable_thinking: true", "auto", "on"]
];
const questions = ["template", "boundary", "history"];
for (const source of evidence) get("template").add(new Option(source.name, source.key));

function renderTemplates() {
  const [key, boundary, history] = questions.map(id => get(id).value);
  const pick = evidence.find(source => source.key === key);
  const sent = { full: 3, omit_last: 2, omit_all: 0 }[history];
  const comparison = options.map(([name, setting, thinking]) => {
    const [, , , marks] = pick.runs[setting].find(([b, h, t]) => b === boundary && h === history && t === thinking);
    const tr = el("tr"), th = el("th");
    th.scope = "row";
    th.append(name === "Default" ? name : el("code", name));
    tr.append(th);
    marks.forEach((value, i) => {
      const td = el("td");
      if (i >= sent) td.append(el("span", "Unsent", "omitted"));
      else if (value) td.append(el("span", "Kept"));
      else td.append(el("span", "Absent", "absent"));
      tr.append(td);
    });
    return { tr, count: marks.reduce((a, b) => a + b, 0) };
  });
  get("matrix").replaceChildren(...comparison.map(v => v.tr));
  const output = {
    weights: "Embedded template in the full " + pick.carrier + " file.",
    header: "Embedded template in the " + pick.carrier + " header. We left the weight area empty.",
    override: "Template override on " + pick.carrier + ". We tested the template without loading " + pick.name + " weights."
  };
  get("method").textContent = output[pick.method];
  const [start, off, drop] = comparison.map(x => x.count);
  const counts = sent === 0 ? "The client left out all three reasoning labels. None appeared in the prompt." :
    start === off && off === drop ? "The default and both server flags kept " + start + " of " + sent + " labels." :
    "The default kept " + start + " of " + sent + " labels. Turning reasoning off kept " + off +
    ". Turning preservation off kept " + drop + ".";
  get("finding").textContent = counts + " Both tool arguments and both results appeared in every setting.";
  const query = new URLSearchParams(questions.map(id => [id, get(id).value]));
  get("direct").href = "https://paul-cch.github.io/which-gguf/tool-calls/loops/#" + query;
  get("original").href = pick.link;
  get("compare").hidden = false;
}

function readHash() {
  const query = new URLSearchParams(location.hash.slice(1));
  for (const id of questions) {
    const select = get(id);
    const value = query.get(id);
    if (Array.from(select.options).some(opt => opt.value === value)) select.value = value;
  }
  renderTemplates();
  if (query.has("template")) get("templates").scrollIntoView();
}
for (const id of questions) get(id).onchange = renderTemplates;
window.addEventListener("hashchange", readHash);
readHash();
