// Counts only. A recorded proposal does not prove a tool ran.
import { asPiTurn, batchKey, repeatLimit } from "./stop-repeats.js";

export const byteLimit = 32 * 1024 * 1024;
const invalid = "Use one complete Pi v3 session or Chat Completions history with valid JSON tool arguments.";

function assert(condition) {
  if (!condition) throw new Error(invalid);
}

// JSON.parse checks the grammar but discards earlier duplicate fields. Walk
// its valid input once to reject duplicate (even escaped) keys and deep data.
function parse(text) {
  const result = JSON.parse(text);
  const stack = [];
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '"') {
      const start = i;
      while (text[++i] !== '"') {
        if (text[i] === "\\") i++;
      }
      let next = i + 1;
      while (next < text.length && /\s/.test(text[next])) next++;
      if (text[next] === ":") {
        const keys = stack.at(-1);
        const key = JSON.parse(text.slice(start, i + 1));
        assert(!keys.has(key));
        keys.add(key);
      }
    } else if (c === "{" || c === "[") {
      assert(stack.length < 96);
      stack.push(c === "{" ? new Set() : null);
    } else if (c === "}" || c === "]") {
      stack.pop();
    }
  }
  return result;
}

function* chatTurns(history) {
  const messages = Array.isArray(history) ? history : history.messages;
  assert(Array.isArray(messages) && messages.length);
  for (const [i, m] of messages.entries()) {
    assert(m && ["user", "system", "developer", "tool", "assistant"].includes(m.role));
    if (m.role === "tool") continue;
    if (m.role !== "assistant") {
      yield null;
      continue;
    }
    assert(m.function_call == null && (m.tool_calls == null || Array.isArray(m.tool_calls)));
    const calls = (m.tool_calls || []).map(call => {
      assert(call.type === "function" && call.function);
      const args = call.function.arguments;
      return { name: call.function.name, arguments: typeof args === "string" ? parse(args) : args };
    });
    const note = m.reasoning_content;
    yield { calls, index: i + 1, note: typeof note === "string" ? note : "" };
  }
}

// For an in-memory Chat Completions client, pass the saved messages without
// the proposed assistant turn. Check before dispatching any calls. Catch
// invalid input at the caller and pause for review instead of executing it.
export function pauseNext(messages, proposal, limit = 3) {
  try {
    assert(Array.isArray(messages) && proposal.role === "assistant");
    const allowed = repeatLimit(limit);
    const [current] = chatTurns([proposal]);
    if (!current.calls.length) return false;
    const candidate = batchKey(current.calls);
    let count = 0;
    for (let i = messages.length - 1; i >= 0; i--) {
      const [turn] = chatTurns([messages[i]]);
      if (turn === undefined) continue;
      if (!turn?.calls.length || batchKey(turn.calls) !== candidate) return false;
      if (++count === allowed) return true;
    }
    return false;
  } catch {
    throw new Error(invalid);
  }
}

function* piTurns(text) {
  // Resolve raw proposals on the branch ending at the last saved entry.
  // Never join adjacent lines across forks. Never apply context rewrites.
  const entries = new Map();
  let end = null;
  let header = false;
  let line = 0;
  for (const row of text.split("\n")) {
    line++;
    if (!row.trim()) continue;
    const entry = parse(row);
    if (!header) {
      assert(entry.type === "session" && entry.version === 3);
      header = true;
      continue;
    }
    const { id, parentId, type } = entry;
    assert(typeof type === "string" && type !== "session" && typeof id === "string" && id);
    assert(!entries.has(id) && (parentId === null || entries.has(parentId)));
    entries.set(id, { entry, line });
    end = id;
  }
  assert(header && end !== null);
  const branch = [];
  while (end !== null) {
    const item = entries.get(end);
    branch.push(item);
    end = item.entry.parentId;
  }
  for (const { entry, line: index } of branch.reverse()) {
    const calls = asPiTurn(entry);
    if (calls === undefined) continue;
    if (calls === null) {
      yield null;
      continue;
    }
    const notes = entry.message.content.filter(p => p.type === "thinking" && typeof p.thinking === "string" && p.thinking);
    yield { calls, index, note: notes.length ? JSON.stringify(notes.map(p => p.thinking)) : "" };
  }
}

function groups(turns, format) {
  const stats = { format, assistantTurns: 0, toolTurns: 0, calls: 0, longest: 0, runs: [] };
  let key = "";
  let previous = "";
  let run;
  for (const turn of turns) {
    if (turn) stats.assistantTurns++;
    if (!turn?.calls.length) {
      key = previous = "";
      continue;
    }
    const current = batchKey(turn.calls);
    stats.toolTurns++;
    stats.calls += turn.calls.length;
    if (key !== current) {
      run = { start: turn.index, end: turn.index, count: 1, width: turn.calls.length,
              comparableNotes: 0, identicalNotes: 0, positions: [turn.index] };
    } else {
      run.count++;
      if (run.count === 2) stats.runs.push(run);
      run.end = turn.index;
      run.positions.push(turn.index);
      if (turn.note && previous) {
        run.comparableNotes++;
        if (turn.note === previous) run.identicalNotes++;
      }
    }
    stats.longest = Math.max(stats.longest, run.count);
    key = current;
    previous = turn.note;
  }
  assert(stats.assistantTurns);
  return stats;
}

export function scan(text) {
  try {
    assert(typeof text === "string" && text.length <= byteLimit);
    const raw = text.trim();
    const first = raw.split("\n", 1)[0].trim();
    if (first.length < raw.length && first.startsWith("{") && first.endsWith("}") && parse(first)?.type === "session") {
      return groups(piTurns(text), "pi");
    }
    return groups(chatTurns(parse(raw)), "chat");
  } catch {
    // SyntaxErrors can include fragments of the private input.
    throw new Error(invalid);
  }
}

export function report(data, limit = 3) {
  const allowed = repeatLimit(limit);
  const runs = data.runs.map(({ positions, ...run }) => ({ ...run, pauseAt: positions[allowed] ?? null }));
  return { ...data, limit: allowed, pauses: runs.filter(r => r.pauseAt !== null).length, runs };
}

export function example() {
  const messages = [];
  for (const [name, count] of [["first", 164], ["second", 15]]) {
    messages.push({ role: "user", content: "Try a test label." });
    for (let i = 0; i < count; i++) {
      const id = name + i;
      const fn = { name: "lookup", arguments: JSON.stringify({ label: name }) };
      messages.push({
        role: "assistant", content: null, reasoning_content: "Fixed marker " + name,
        tool_calls: [{ type: "function", id, function: fn }]
      });
      messages.push({ role: "tool", tool_call_id: id, content: "Changing result " + i });
    }
  }
  return JSON.stringify({ messages });
}
