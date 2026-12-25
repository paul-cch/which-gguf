"use strict";

function compareVision(file, reference) {
  function check(condition) {
    if (!condition) throw new Error("Choose a complete --suite --json report from this version of neutrino-image.pyz.");
  }
  check(file && file.verified === true && file.schema === "neutrino-image-v1");
  for (const key of ["model_sha256", "projector_sha256", "bundle_manifest_sha256", "cases_sha256"]) {
    check(file[key] === reference[key]);
  }
  check(Number.isInteger(file.threads) && file.threads >= 1 && file.threads <= 128);
  check(file.image_count === 16 && Array.isArray(file.results) && file.results.length === 20);
  let correct = 0, changed = 0;
  file.results.forEach((row, i) => {
    const saved = reference.results[i];
    check(row && row.case === saved.case && row.input_tokens === saved.input_tokens);
    check(typeof row.answer === "string" && row.answer.length <= 1024);
    check(row.cached_tokens === 0 && ["stop", "length"].includes(row.finish));
    check(Number.isInteger(row.output_tokens) && row.output_tokens > 0 && row.output_tokens <= 12);
    if (i < 16) {
      const match = row.answer.trim().toLowerCase() === saved.expected;
      check(row.expected === saved.expected && row.match === match);
      correct += Number(match);
      changed += Number(row.answer !== saved.answer);
    } else {
      check(row.match === undefined && row.expected === undefined);
    }
  });
  check(correct === file.correct);
  return {correct, changed, rows: file.results};
}

if (typeof module !== "undefined" && module.exports) module.exports = {compareVision};

if (typeof document !== "undefined") {
  const ref = globalThis.N2Examples;
  const $ = id => document.getElementById(id);
  const page = "https://paul-cch.github.io/which-gguf/neutrino-cpu/vision/";
  const groupButtons = Array.from(document.querySelectorAll("button[data-group]"));
  const names = groupButtons.map(button => button.dataset.group);
  let group = "digits", local = null, sequence = 0, timer, previous;
  const node = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (text !== null) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };

  function showReply(row, prefix) {
    const area = node("div", null, "answer " + (row.match ? "hit" : "miss"));
    const line = node("div", null);
    line.append(node("b", row.answer || "(empty)"), node("span", row.match ? "✓ Match" : "Miss", "indicator"));
    let label = (prefix ? prefix + " · " : "") + row.input_tokens + " in / " + row.output_tokens + " out";
    if (row.finish === "length") label += " · limit";
    area.append(line, node("small", label));
    if (!row.match) area.append(node("small", "Expected " + row.expected));
    return area;
  }

  function display() {
    const g = names.indexOf(group), start = g * 4;
    groupButtons.forEach((button, i) => button.setAttribute("aria-pressed", String(g === i)));
    $("prompt").textContent = ref.prompts[group];
    $("pictures").replaceChildren();
    for (let i = start; i < start + 4; i++) {
      const row = ref.results[i];
      const picture = document.createElement("img");
      picture.src = ref.inline[i];
      picture.alt = ref.alt[i];
      picture.width = picture.height = 192;
      const item = node("figure", null);
      const thumb = node("div", null, "thumb");
      thumb.append(picture, node("span", "#" + row.case, "number"));
      const caption = node("figcaption", null);
      caption.append(showReply(row, local ? "Ours" : ""));
      if (local) caption.append(showReply(local.rows[i], "Yours"));
      item.append(thumb, caption);
      $("pictures").append(item);
    }
    const without = ref.results[16 + g];
    const control = row => (row.answer || "(empty)") + (row.finish === "length" ? " [12-token limit]" : "");
    $("blank").textContent = (local ? "Ours · " : "") + control(without);
    $("blankCount").textContent = without.input_tokens + " input tokens";
    $("yourBlank").hidden = !local;
    $("yourBlank").textContent = local ? "Yours · " + control(local.rows[16 + g]) : "";
    const items = ref.results.slice(start, start + 4);
    const count = items.filter(row => row.match).length;
    const which = {color:"color",shape:"shape",digits:"digit",bars:"bar chart"}[group];
    $("summary").textContent = count + " of 4 " + which + " replies matched after trimming whitespace and ignoring case. " +
      "Use --example " + (start + 1) + " to try the first picture. Counts show input and output tokens including special tokens.";
    $("score").replaceChildren(node("b", ref.correct + "/16"), node("span", "image answers matched"));
  }

  function followLink() {
    const key = location.hash.slice(1);
    if (names.includes(key)) {
      group = key;
      display();
      $("gallery").scrollIntoView({block:"start"});
    }
  }
  function feedback(message) {
    clearTimeout(timer);
    $("notice").textContent = message;
    $("notice").hidden = false;
    timer = setTimeout(() => { $("notice").hidden = true; }, 2500);
  }
  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      feedback(text.startsWith("https:") ? "Link copied" : "Command copied");
    } catch {
      previous = document.activeElement;
      $("copyText").value = text;
      $("manual").hidden = false;
      $("copyText").focus();
      $("copyText").select();
    }
  }

  function clearReport() {
    sequence++;
    local = null;
    $("file").value = "";
    $("feedback").textContent = "";
    $("show").hidden = $("clear").hidden = true;
    display();
  }
  $("file").addEventListener("change", async () => {
    const file = $("file").files[0];
    if (!file) return;
    clearReport();
    const id = sequence;
    if (file.size > 65536) {
      $("feedback").textContent = "Choose a JSON report up to 64 KiB.";
      return;
    }
    try {
      const data = await file.text();
      if (id !== sequence) return;
      local = compareVision(JSON.parse(data), ref);
      $("feedback").textContent = "Your run matched " + local.correct + " of 16. " + local.changed +
        (local.changed === 1 ? " image reply differs" : " image replies differ") + " from ours, counting case and spacing.";
      $("show").hidden = $("clear").hidden = false;
      display();
    } catch {
      if (id === sequence) $("feedback").textContent = "Choose the complete --suite --json report from this version of neutrino-image.pyz.";
    }
  });
  $("clear").addEventListener("click", () => {
    clearReport();
    $("feedback").textContent = "Local results removed.";
    $("file").focus();
  });
  for (const button of groupButtons) {
    const key = button.dataset.group;
    const offset = names.indexOf(key) * 4;
    const matches = ref.results.slice(offset, offset + 4).filter(row => row.match).length;
    button.append(node("span", matches + "/4"));
    button.addEventListener("click", () => {
      group = key;
      display();
      try { history.replaceState(null, "", "#" + group); } catch { /* Offline viewers may restrict navigation. */ }
    });
  }
  $("share").addEventListener("click", () => copy(page + "#" + group));
  for (const button of document.querySelectorAll("[data-copy]")) {
    const code = $(button.dataset.copy);
    button.hidden = false;
    button.setAttribute("aria-label", "Copy · " + code.getAttribute("aria-label"));
    button.addEventListener("click", () => copy(code.textContent));
  }
  $("done").addEventListener("click", () => {
    $("manual").hidden = true;
    $("copyText").value = "";
    if (previous) previous.focus();
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && !$("manual").hidden) $("done").click();
  });
  window.addEventListener("hashchange", followLink);
  compareVision(ref, ref);
  display();
  $("gallery").hidden = $("local").hidden = false;
  followLink();
}
