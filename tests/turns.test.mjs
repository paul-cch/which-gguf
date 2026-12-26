import assert from "node:assert/strict";
import { test } from "node:test";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import guard, { batchKey, shouldPause } from "../tools/turns/stop-repeats.js";
import { example, pauseNext, report, scan } from "../tools/turns/scan.mjs";

const tool = { role: "tool", content: "private result", tool_call_id: "one" };
const user = { role: "user", content: "private message" };
const call = (args, name = "privateTool") => ({
  type: "function", id: "one", function: { name, arguments: args }
});
const turn = (...calls) => ({ role: "assistant", content: null, tool_calls: calls, reasoning_content: "private note" });
const a = turn(call('{"z":[1,true],"a":null}'));
const b = turn({ ...call({ a: null, z: [1, true] }), id: "other" });
const c = turn(call('{"a":null,"z":[1,1]}'));
const summary = messages => report(scan(JSON.stringify({ messages })));

test("Only equal consecutive batches count, regardless of key order, call IDs and output", () => {
  const x = summary([user, a, tool, b, { ...tool, content: "changed" }, a, tool, b, c, a]);
  assert.equal(x.longest, 4);
  assert.deepEqual(x.runs, [{ start: 2, end: 8, count: 4, width: 1, comparableNotes: 3, identicalNotes: 3, pauseAt: 8 }]);
  assert.doesNotMatch(JSON.stringify(x), /private|other|true/);
  assert.equal(pauseNext([user, a, tool, b, tool, a, tool], b), true);
  assert.equal(pauseNext([a, a, a, user], b), false);
  assert.equal(pauseNext([a, a, a], c), false);
  assert.equal(pauseNext([a, a, a], { role: "assistant", content: "done" }), false);
  assert.equal(pauseNext([a, b], a, 2), true);
  assert.equal(pauseNext([a, b], a, 3), false);
});

test("Typed arguments, call order, exact strings and deliberate restarts", () => {
  const key = value => batchKey([{ name: "x", arguments: { p: value } }]);
  const values = [null, false, 0, "0", true, 1, "1", "x", "x ", "X", [1, 2], [2, 1], { x: 1 }, [["x", 1]]];
  assert.equal(new Set(values.map(key)).size, values.length);
  const x = call({ value: 1 }), y = call({ value: 2 });
  const pair = turn(x, y);
  assert.equal(pauseNext([pair, pair, pair], turn(y, x)), false);
  assert.equal(pauseNext([pair, pair, pair], pair), true);
  assert.equal(pauseNext([pair, pair, pair], turn(x)), false);
  assert.equal(summary([a, a, user, a, a, turn(), a, b]).longest, 2);
  assert.equal(summary([turn(), user, turn()]).longest, 0);
  assert.equal(summary([turn(call('{"__proto__":1}')), turn(call("{}"))]).longest, 1);
  assert.equal(summary([turn(call('{"\\\\":1,"\\"":2}')), turn(call({ '"': 2, "\\": 1 }))]).longest, 2);
});

test("Thinking markers are measured separately and unavailable pairs stay unavailable", () => {
  const m = [a, { ...a, reasoning_content: "changed" }, { ...a, reasoning_content: "" }, a, a];
  const result = report(scan(JSON.stringify(m)), 1);
  assert.deepEqual(result.runs[0], { start: 1, end: 5, count: 5, width: 1, comparableNotes: 2, identicalNotes: 1, pauseAt: 2 });
  assert.equal(summary([a, c, a, c, a]).runs.length, 0);
});

test("Refuse bad or ambiguous JSON without quoting it", () => {
  for (const bad of [null, 3, [], "false", "secret", '{"x":1,"\\u0078":2}', '{"a":NaN}', '{"x":1e500}', '{"x":9007199254740993}']) {
    assert.throws(() => summary([a, turn(call(bad))]), e => !e.message.includes("secret"));
    assert.throws(() => pauseNext([], turn(call(bad))), e => !e.message.includes("secret"));
  }
  for (const text of ['{"a":[', '{"messages":[],"me\\u0073sages":[{"role":"assistant"}]}', '[]',
    '[{"role":"assistant","function_call":{}}]', JSON.stringify([user, tool]), "x".repeat(32 * 1024 * 1024 + 1)]) {
    assert.throws(() => scan(text), /Use one complete/);
  }
  for (const value of [0, -1, 2.4, 100, "1e2", "false"]) assert.throws(() => report(scan(example()), value));
});

const header = { type: "session", version: 3 };
const msg = (id, parentId, message) => ({ type: "message", id, parentId, message });
const piCall = (id, parentId, path = "private") => msg(id, parentId, {
  role: "assistant", content: [
    { type: "thinking", thinking: "private thought" },
    { type: "toolCall", id: "call" + id, name: "read", arguments: { path } }
  ]
});
const piText = rows => [header, ...rows].map(x => JSON.stringify(x)).join("\n");
const branch = [
  msg("a", null, user), piCall("b", "a"), msg("c", "b", { role: "toolResult" }),
  piCall("d", "c"), { type: "compaction", id: "e", parentId: "d", summary: "summary" },
  piCall("f", "e"), piCall("g", "f")
];

test("Pi uses the last recorded branch and retains calls across compaction", () => {
  assert.equal(shouldPause(branch, "callg"), true);
  assert.equal(shouldPause(branch.slice(0, -1), "callf"), false);
  assert.throws(() => shouldPause(branch, "wrong-id"));
  const extra = piCall("z", "a", "other");
  const rows = [...branch.slice(0, 3), extra, ...branch.slice(3)];
  const data = scan("\n" + piText(rows));
  assert.deepEqual(report(data).runs, [{ start: 4, end: 10, count: 4, width: 1, comparableNotes: 3, identicalNotes: 3, pauseAt: 10 }]);
  assert.equal(scan(piText([...branch, extra])).longest, 1);
  assert.equal(scan(piText([...branch, { type: "branch_summary", id: "h", parentId: "g" }, piCall("i", "h")])).longest, 4);
  assert.throws(() => scan(piText([extra])));
  assert.throws(() => scan(piText([...branch, branch[0]])));
  assert.throws(() => scan(piText(branch).replace('"version":3', '"version":1')));
});

test("The Pi hook blocks all siblings and skips nested dispatch", () => {
  let hook;
  guard({ registerFlag() {}, on(event, fn) { assert.equal(event, "tool_call"); hook = fn; }, getFlag: () => "3" });
  const pairs = structuredClone(branch);
  for (const e of pairs) if (e.message?.role === "assistant") {
    e.message.content.push({ type: "toolCall", id: "other" + e.id, name: "test", arguments: {} });
  }
  const warnings = [];
  const ctx = { sessionManager: { getBranch: () => pairs }, hasUI: true, ui: { notify: text => warnings.push(text) } };
  for (const id of ["callg", "otherg"]) {
    const block = hook({ toolCallId: id }, ctx);
    assert.ok(block.block && block.terminate);
    assert.match(block.reason, /Paused before batch 4/);
    assert.doesNotMatch(block.reason, /private|read/);
  }
  assert.equal(warnings.length, 1);
  assert.equal(hook({ toolCallId: "nested", parentToolCallId: "outer" }, ctx), undefined);
  assert.equal(hook({ toolCallId: "wrong" }, ctx).block, true);
});

test("Synthetic report and command line contain positions and counts only", () => {
  const cli = fileURLToPath(new URL("../tools/turns/check-turns.mjs", import.meta.url));
  const result = spawnSync(process.execPath, [cli, "--example"], { encoding: "utf8" });
  assert.equal(result.status, 0);
  const out = JSON.parse(result.stdout);
  assert.deepEqual(out.runs.map(r => [r.count, r.pauseAt]), [[164, 8], [15, 337]]);
  assert.equal(out.pauses, 2);
  assert.doesNotMatch(result.stdout, /lookup|first|second|Fixed|marker|Changing/);
  const fail = spawnSync(process.execPath, [cli, "-"], { input: "sensitive-private-value", encoding: "utf8" });
  assert.equal(fail.status, 2);
  assert.doesNotMatch(fail.stdout + fail.stderr, /sensitive|private-value/);
});
