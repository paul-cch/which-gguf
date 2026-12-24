/* Recompute the gguf-mtp-bench v1 metrics from the individual timed requests. */
(function (root) {
  "use strict";
  const limit = 65536;
  const header = "accepted,cache_n,decode_ms,draft,generated,kind,mode,peak_kib,position,prompt,prompt_ms,prompt_n,prompt_sha256,request_ms,round,slot,stop,tokens_sha256";
  const keys = header.split(",");
  const kinds = ["list", "code", "prose", "data", "rewrite"];
  const embedded = ["off", "embedded-1", "embedded-2", "embedded-4"];
  const separate = ["off", "separate-1", "separate-2", "separate-4"];
  const loyal = [...embedded, "separate-2"];
  const textFields = ["kind", "mode", "stop"];
  const fail = (message) => { throw new Error(message); };
  const require = (ok, message) => { if (!ok) fail(message); };

  function parse(lines) {
    require(typeof lines === "string" && lines.length <= limit, "Choose a timings.csv under 64 KiB.");
    const body = lines.replace(/^\uFEFF/, "").replace(/\r\n/g, "\n").replace(/\n$/, "").split("\n");
    require(body.shift() === header, "Choose timings.csv from gguf-mtp-bench. The column names or their order differ.");
    require([8, 10, 64, 100].includes(body.length), "The run is incomplete or has extra requests. Expected 8, 10, 64 or 100 rows.");
    return body.map((line, i) => {
      const bad = "Check row " + (i + 2) + " for invalid measurements or extra columns.";
      const cells = line.split(",");
      require(cells.length === keys.length, bad);
      const row = {};
      keys.forEach((key, j) => {
        const value = cells[j];
        if (key.endsWith("_sha256")) {
          require(/^[0-9a-f]{64}$/.test(value), bad);
          row[key] = value;
        } else if (textFields.includes(key)) {
          row[key] = value;
        } else if (key.endsWith("_ms")) {
          require(/^\d{1,10}(?:\.\d{1,15})?$/.test(value) && Number(value) > 0, bad);
          row[key] = Number(value);
        } else {
          require(/^\d{1,12}$/.test(value), bad);
          row[key] = Number(value);
        }
      });
      require(row.accepted <= row.draft && row.cache_n === 0 && row.generated > 1 &&
        row.generated <= 64 && row.peak_kib > 0 && row.prompt_n > 0 &&
        ["eos", "limit", "word"].includes(row.stop) && (row.mode !== "off" || row.draft === 0), bad);
      return row;
    });
  }

  function verify(rows) {
    const quick = rows.length <= 10;
    const modes = [10, 100].includes(rows.length) ? loyal :
      rows.some(r => r.mode === "separate-1") ? separate : embedded;
    const n = modes.length;
    const rounds = quick ? 1 : 2 * n;
    const prompts = new Map();
    const sorted = rows.slice().sort((a, b) => a.round - b.round || a.slot - b.slot || a.position - b.position);
    for (let r = 0; r < rounds; r++) {
      const order = [0, 1, -1, 2, -2].slice(0, n).map(delta => modes[(r + n + delta) % n]);
      if (r >= n) order.reverse();
      for (let j = 0; j < n * 2; j++) {
        const row = sorted[r * n * 2 + j];
        const slot = Math.floor(j / 2);
        const pos = j % 2;
        const id = quick ? pos : r % n + (r < n ? pos : 1 - pos) * n;
        require(row.round === r + 1 && row.slot === slot + 1 && row.position === pos + 1 &&
          row.prompt === id && row.mode === order[slot] && row.kind === kinds[id % 5],
          "This CSV has a missing, repeated or unexpected trial. Use one complete benchmark run.");
        const signature = row.prompt_sha256 + "/" + row.prompt_n;
        require(!prompts.has(id) || prompts.get(id) === signature,
          "The rendered prompts changed between settings. Compare a single run.");
        prompts.set(id, signature);
      }
    }
    return {quick, modes, rounds, prompts: [...prompts.keys()].sort((a, b) => a - b)};
  }

  function sum(rows, key) { return rows.reduce((v, r) => v + r[key], 0); }
  function median(items) {
    if (!items.length) return null;
    const x = items.slice().sort((a, b) => a - b);
    const mid = Math.floor(x.length / 2);
    return x.length % 2 ? x[mid] : (x[mid - 1] + x[mid]) / 2;
  }
  function rate(rows) {
    return 1000 * (sum(rows, "generated") - rows.length) / sum(rows, "decode_ms");
  }

  function analyze(csv) {
    const rows = parse(csv);
    const design = verify(rows);
    const baseline = rows.filter(r => r.mode === "off");
    const stats = {};
    for (const mode of design.modes) {
      const sample = rows.filter(r => r.mode === mode);
      const detail = design.prompts.map(prompt => {
        const part = sample.filter(r => r.prompt === prompt);
        const base = part.map(r => baseline.find(b => b.round === r.round && b.prompt === prompt));
        const identical = part.filter((r, i) => r.tokens_sha256 === base[i].tokens_sha256).length;
        return {
          prompt, kind: part[0].kind, runs: part.length, identical,
          decode_tps: rate(part), decode_ratio: rate(part) / rate(base),
          wall_ratio: sum(base, "request_ms") / sum(part, "request_ms")
        };
      });
      const accepted = sum(sample, "accepted");
      const proposed = sum(sample, "draft");
      const matches = detail.filter(p => p.identical === p.runs);
      stats[mode] = {
        runs: sample.length, generated: sum(sample, "generated"), proposed, accepted,
        acceptance: proposed ? accepted / proposed : null,
        peak_kib: Math.max(...sample.map(r => r.peak_kib)),
        decode_tps: rate(sample),
        median_decode_ratio: median(detail.map(d => d.decode_ratio)),
        median_wall_ratio: median(detail.map(d => d.wall_ratio)),
        matched_median_decode_ratio: median(matches.map(d => d.decode_ratio)),
        identical: sum(detail, "identical"), matched_prompts: matches.length,
        faster_prompts: detail.filter(d => d.decode_ratio > 1).length,
        per_prompt: detail
      };
    }
    return {...design, stats, rows};
  }
  const api = {analyze, limit, median};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.MtpTimings = api;
})(globalThis);
