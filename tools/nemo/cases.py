"""Small synthetic histories for Mistral 5 Nano. They never call a service."""

from __future__ import annotations

import json
from copy import deepcopy

EFFORT = ("default", "low", "high", "max")
WEATHER = {
    "type": "function",
    "function": {
        "name": "weather",
        "description": "Get the temperature at a location.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City or town"},
                "units": {"type": "string", "enum": ["C", "F"]},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}
STOCK = {
    "type": "function",
    "function": {
        "name": "stock",
        "description": "Find stock by item code.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "warehouses": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["code"],
        },
    },
}
TIME = {
    "type": "function",
    "function": {
        "name": "now_local",
        "description": "Get the local time.",
        "parameters": {"type": "object", "properties": {}},
    },
}


def user(text):
    return {"role": "user", "content": text}


def system(text):
    return {"role": "system", "content": text}


def answer(text, note=None):
    msg = {"role": "assistant", "content": text}
    if note is not None:
        msg["reasoning_content"] = note
    return msg


def call(name, args, key="AbC123xyz"):
    return {
        "id": key,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        },
    }


def result(text, key="AbC123xyz"):
    return {"role": "tool", "tool_call_id": key, "content": text}


def invoke(*calls, note=None, preface=None):
    msg = answer(preface, note)
    msg["tool_calls"] = list(calls)
    return msg


def histories():
    turns = []

    def add(group, name, messages, tools=None):
        body = {"messages": messages}
        if tools:
            body["tools"] = tools
        turns.append((group, name, body))

    for name, prompt in [
        ("short", "How many centimetres are in a metre?"),
        ("line-breaks", "Give two headings.\n\nOne per line.\n"),
        ("spaced", "  Keep the tabs.\tA\tB  "),
        ("numbers", "Group 001234567890 and 12.50 into pairs."),
        ("french", "À quelle heure le musée ouvre-t-il à Noël ?"),
        ("japanese", "東京と札幌の気温差を説明して。"),
        ("arabic", "اكتب أسماء الأيام الثلاثة الأولى."),
        ("decomposed", "Compare café, cafe\u0301 and 🫖."),
    ]:
        add("text", name, [user(prompt)])
    brief = system("Give the answer in one sentence.")
    ask = user("Which city is the capital of Italy?")
    final = user("And Spain?")
    add("history", "system", [brief, ask])
    add(
        "history",
        "multiline-system",
        [system("Answer in French.\nKeep quoted text unchanged."), ask],
    )
    add("history", "two-turns", [ask, answer("Rome."), final])
    add("history", "system-and-history", [brief, ask, answer("Rome."), final])
    add("history", "previous-note", [ask, answer("Rome.", "NOTE-71"), final])
    add("history", "note-and-system", [brief, ask, answer("Rome.", "NOTE-74"), final])
    add(
        "history",
        "code",
        [
            user("Assign three to n in Python."),
            answer("```python\nn = 3\n```"),
            user("Double it."),
        ],
    )
    add(
        "history",
        "longer",
        [
            brief,
            ask,
            answer("Rome."),
            final,
            answer("Madrid."),
            user("Give both in a table."),
        ],
    )

    query = user("What's the temperature in Lisbon in Celsius?")
    order = user("How many XE-719 are left in warehouses 1 and 5?")
    iso = user("What time is it?")
    add("tools", "one-tool", [query], [WEATHER])
    add("tools", "with-system", [brief, query], [WEATHER])
    add("tools", "ordered-tools", [query], [WEATHER, STOCK])
    add("tools", "reversed-tools", [query], [STOCK, WEATHER])
    add("tools", "array-schema", [order], [STOCK])
    add("tools", "parameterless", [iso], [TIME])
    add("tools", "offer-after-chat", [ask, answer("Rome."), query], [TIME, WEATHER])
    add("tools", "unrelated-offer", [brief, ask], [TIME, WEATHER, STOCK])

    w = call("weather", {"city": "Lisbon", "units": "C"})
    s = call("stock", {"code": "XE-719", "warehouses": [1, 5]})
    now = call("now_local", {})
    temp = result('{"value":18,"unit":"C"}')
    add("results", "number", [query, invoke(w), result("18")], [WEATHER])
    add("results", "plain", [query, invoke(w), result("18 degrees C")], [WEATHER])
    add("results", "object", [query, invoke(w), temp], [WEATHER])
    add(
        "results",
        "system-and-object",
        [brief, query, invoke(w), temp],
        [WEATHER, STOCK],
    )
    add("results", "array", [order, invoke(s), result("[13,0]")], [STOCK])
    add("results", "empty-args", [iso, invoke(now), result("13:59")], [TIME])
    add(
        "results",
        "note-before-call",
        [query, invoke(w, note="NOTE-83"), temp],
        [WEATHER],
    )
    add(
        "results",
        "unicode",
        [
            user("Temperature in São Paulo?"),
            invoke(call("weather", {"city": "São Paulo"})),
            result("28 °C"),
        ],
        [WEATHER],
    )

    m = call("weather", {"city": "Madrid"}, "52Nopal9e")
    mtemp = result('{"value":25,"unit":"C"}', "52Nopal9e")
    both = user("Compare temperatures in Lisbon and Madrid.")
    add("chain", "parallel", [both, invoke(w, m), temp, mtemp], [WEATHER])
    add("chain", "sequential", [both, invoke(w), temp, invoke(m), mtemp], [WEATHER])
    add(
        "chain",
        "after-tool",
        [query, invoke(w), temp, answer("18°C."), user("In Fahrenheit?")],
        [WEATHER],
    )
    add(
        "chain",
        "after-note",
        [query, invoke(w, note="NOTE-101"), temp, answer("18°C.", "NOTE-102"), final],
        [WEATHER],
    )
    add(
        "chain",
        "two-tools",
        [
            user("Give Lisbon weather and local time."),
            invoke(w, call("now_local", {}, "z987abc12")),
            temp,
            result("13:59", "z987abc12"),
        ],
        [TIME, WEATHER],
    )
    add(
        "chain",
        "no-longer-offered",
        [query, invoke(w), temp, answer("18°C."), user("Summarise it.")],
    )
    add(
        "chain",
        "escaped",
        [
            order,
            invoke(s),
            result('{"message":"Use \\"A-1\\"."}'),
            answer("Use A-1."),
            user("Repeat the code."),
        ],
        [STOCK],
    )
    add(
        "chain",
        "second-question",
        [
            brief,
            query,
            invoke(w),
            temp,
            answer("18°C."),
            order,
            invoke(call("stock", {"code": "XE-719"}, "Q0xy85Ua3")),
            result("6", "Q0xy85Ua3"),
        ],
        [STOCK, WEATHER],
    )
    return turns


def cases():
    for group, name, source in histories():
        for effort in EFFORT:
            body = deepcopy(source)
            if effort != "default":
                body["reasoning_effort"] = effort
            yield {"category": group, "history": name, "effort": effort, "body": body}


if __name__ == "__main__":
    for case in cases():
        print(json.dumps(case, ensure_ascii=False))
