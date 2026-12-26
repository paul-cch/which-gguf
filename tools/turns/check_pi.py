"""Exercise the real Pi CLI with a scripted loopback provider and disposable files."""

import argparse
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def run(pi, extension, batches, *, limit=None, turns, blocked, save=None, mode="json"):
    """Ask for specific read calls. The provider sends a stop if Pi continues."""
    nonce = secrets.token_hex(16)
    requests = []
    errors = []

    class Script(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + nonce:
                self.send_error(403)
                return
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 1 << 20:
                self.send_error(413)
                return
            body = json.loads(self.rfile.read(size))
            if body.get("model") != "fixture" or not body.get("stream"):
                errors.append("Unexpected request")
                self.send_error(400)
                return

            index = len(requests)
            requests.append(sum(m["role"] == "tool" for m in body["messages"]))
            delta = {"role": "assistant"}
            if index < len(batches):
                for name in set(batches[index]):
                    (work / name).write_text(f"Test result {index + 1} for {name}.\n")
                delta["tool_calls"] = [
                    {
                        "index": j, "id": f"call_{index}_{j}", "type": "function",
                        "function": {"name": "read", "arguments": json.dumps({"path": name})},
                    }
                    for j, name in enumerate(batches[index])
                ]
                finish = "tool_calls"
            else:
                delta["content"] = "End of fixture."
                finish = "stop"

            def chunk(value, reason):
                return "data: " + json.dumps({
                    "id": f"completion-{index}", "object": "chat.completion.chunk",
                    "model": "fixture", "created": 1,
                    "choices": [{"index": 0, "delta": value, "finish_reason": reason}],
                }) + "\n\n"

            reply = (chunk(delta, None) + chunk({}, finish) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    with tempfile.TemporaryDirectory() as home, HTTPServer(("127.0.0.1", 0), Script) as server:
        server.timeout = 2
        work = Path(home) / "demo"
        config = Path(home) / "agent"
        sessions = Path(home) / "sessions"
        for folder in (config, work, sessions):
            folder.mkdir(mode=0o700)
        (config / "models.json").write_text(json.dumps({"providers": {"script": {
            "baseUrl": f"http://127.0.0.1:{server.server_port}/v1", "apiKey": nonce,
            "api": "openai-completions", "models": [{"id": "fixture", "contextWindow": 65536}],
        }}}))
        command = [
            pi, "--offline", "--agent-dir", config, "--session-dir", sessions, "--mode", "json",
            "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates",
            "--no-themes", "--no-context-files", "--tools", "read", "--model", "script/fixture",
        ]
        if mode == "print":
            i = command.index("--session-dir")
            command[i:i+4] = ["--no-session", "--print"]
        if extension:
            command.extend(["-e", extension])
        if limit is not None:
            command.extend(["--tool-repeat-limit", str(limit)])
        command.append("Run the synthetic read test.")
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = subprocess.run(
                command, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False,
                env={"PATH": os.environ["PATH"], "HOME": home, "PI_OFFLINE": "1",
                     "PI_CODING_AGENT_DIR": str(config), "NO_COLOR": "1", "TERM": "dumb"},
            )
        finally:
            server.shutdown()
            worker.join()
        check(result.returncode == 0 and not errors, "Pi or fixture error")
        if mode == "print":
            check(requests == [0, 1, 2, 3], "Missing results or the run continued")
            check(result.stderr.count(b"Paused before batch 4") == 1, "Missing pause notification")
            return {"requests": len(requests), "notified": True}
        events = [json.loads(row) for row in result.stdout.splitlines()]
        results = [e for e in events if e["type"] == "tool_execution_end"]
        check(all(e["toolName"] == "read" for e in results), "Unexpected tool")
        completed = [e["result"]["content"][0]["text"] for e in results if not e["isError"]]
        paused = [e["result"]["content"][0]["text"] for e in results if e["isError"]]
        expected = [f"Test result {i + 1} for {n}." for i, batch in enumerate(batches[:turns]) for n in batch]
        check(sorted(x.strip() for x in completed) == sorted(expected), "Wrong successful reads")
        check(len(paused) == blocked and all("Paused before batch" in text for text in paused), "Wrong blocks")
        check(len(requests) == turns + 1, "The model was asked to continue after the block")
        check(requests == [sum(map(len, batches[:i])) for i in range(turns + 1)], "Missing results")
        files = list(sessions.rglob("*.jsonl"))
        check(len(files) == 1, "Missing Pi session")
        if save is not None:
            data = files[0].read_bytes()
            check(nonce.encode() not in data, "Unexpected key in synthetic session")
            with save.open("xb") as out:
                out.write(data)
        return {"requests": len(requests), "successful_reads": len(completed), "blocked": len(paused)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pi", default="pi")
    parser.add_argument("--extension", type=Path, default=Path(__file__).with_name("stop-repeats.js"))
    parser.add_argument("--save", type=Path, help="New folder for temporary synthetic sessions with local paths")
    args = parser.parse_args()
    pi = shutil.which(args.pi)
    check(pi is not None and args.extension.is_file(), "Need the Pi CLI and stop-repeats.js")
    if args.save:
        args.save.mkdir(mode=0o700)
    a, b = ["alpha.txt"], ["beta.txt"]
    for name, calls, limit, turns, blocked in [
        ("control", [a] * 6, None, 6, 0),
        ("default", [a] * 6, None, 3, 1),
        ("pair", [a + b] * 6, None, 3, 2),
        ("change", [a] * 3 + [b] * 5, None, 6, 1),
        ("alternate", [a, b] * 3, None, 6, 0),
        ("limit", [a] * 6, 1, 1, 1),
    ]:
        result = run(pi, None if name == "control" else args.extension.resolve(), calls,
                     limit=limit, turns=turns, blocked=blocked,
                     save=args.save / f"{name}.jsonl" if args.save else None)
        print(json.dumps({"test": name, **result}), flush=True)
    result = run(pi, args.extension.resolve(), [a] * 6, turns=3, blocked=1, mode="print")
    print(json.dumps({"test": "in-memory-print", **result}), flush=True)


if __name__ == "__main__":
    main()
