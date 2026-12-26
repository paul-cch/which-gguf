// Which GGUF? · MIT · https://github.com/paul-cch/which-gguf
// Load this file for one Pi session with pi -e ./stop-repeats.js.
// No imports, storage or network. Compare the model's full ordered proposal.
// This is a brake for repetition, not a permission or safety boundary.

function check(ok) {
  if (!ok) throw new Error("Cannot compare this tool history.");
}

function ordered(value, depth = 0) {
  check(depth <= 64);
  if (value === null || typeof value === "boolean" || typeof value === "string") return value;
  if (typeof value === "number") {
    check(Number.isFinite(value) && (!Number.isInteger(value) || Number.isSafeInteger(value)));
    return value;
  }
  if (Array.isArray(value)) return value.map(item => ordered(item, depth + 1));
  check(value && typeof value === "object");
  const out = Object.create(null);
  for (const key of Object.keys(value).sort()) out[key] = ordered(value[key], depth + 1);
  return out;
}

// Keys only live in memory. Never print them or attach them to a report.
export function batchKey(calls) {
  check(Array.isArray(calls) && calls.length > 0);
  return JSON.stringify(calls.map(call => {
    check(call && typeof call.name === "string" && call.name.length > 0);
    const args = call.arguments;
    check(args && typeof args === "object" && !Array.isArray(args));
    return [call.name, ordered(args)];
  }));
}

export function asPiTurn(entry) {
  if (entry.type === "branch_summary") return null;
  if (entry.type !== "message") return;
  const message = entry.message;
  if (message.role === "toolResult") return;
  if (message.role !== "assistant") return null;
  check(Array.isArray(message.content));
  return message.content.filter(part => part.type === "toolCall");
}

export function repeatLimit(value = "3") {
  check(/^(?:[1-9]|[1-9][0-9])$/.test(String(value)));
  return Number(value);
}

// getBranch includes the current assistant message before Pi runs tool_call.
// Ignore tool outputs and compaction entries. A user message starts over.
export function shouldPause(branch, id, limit = 3) {
  const max = repeatLimit(limit);
  let candidate;
  let previous = 0;
  for (let i = branch.length - 1; i >= 0; i--) {
    const calls = asPiTurn(branch[i]);
    if (calls === undefined) continue;
    if (!calls?.length) break;
    if (candidate === undefined) {
      check(typeof id === "string" && calls.some(call => call.id === id));
      candidate = batchKey(calls);
    } else {
      if (candidate !== batchKey(calls)) return false;
      if (++previous >= max) return true;
    }
  }
  check(candidate !== undefined);
  return false;
}

export default function stopRepeats(pi) {
  pi.registerFlag("tool-repeat-limit", {
    type: "string", default: "3",
    description: "Allow 1–99 identical consecutive tool batches before pausing (default 3)."
  });
  pi.on("tool_call", (event, ctx) => {
    // Nested calls have no assistant entry of their own.
    if (event.parentToolCallId != null) return;
    let reason;
    let announce = true;
    try {
      const limit = repeatLimit(pi.getFlag("tool-repeat-limit"));
      const branch = ctx.sessionManager.getBranch();
      if (!shouldPause(branch, event.toolCallId, limit)) return;
      const proposal = branch.findLast(e => e.type === "message" && e.message.role === "assistant");
      announce = asPiTurn(proposal)[0].id === event.toolCallId;
      reason = `Paused before batch ${limit + 1}. The previous ${limit} had the same tools and arguments. Review the results before continuing.`;
    } catch {
      reason = "Paused. Cannot compare tool history. Check Pi compatibility and --tool-repeat-limit (1–99).";
    }
    if (announce && ctx.hasUI) ctx.ui.notify(reason, "warning");
    if (announce && ctx.mode === "print") console.error(reason);
    return { block: true, reason, terminate: true };
  });
}
