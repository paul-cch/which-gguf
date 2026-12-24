"""Start a text-only Puli API on 127.0.0.1. No browser UI or external listener."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

from app import MAX_BYTES, App
from engines import identify, load
from waitress import create_server

TERMS = "https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/LICENSE-NAL.txt"


TERMS_15 = "https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/a3a0fa4d2e87904e685058327d790f532a07efcf/LICENSE-NAL.txt"


def arguments(argv=None):
    cli = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Read the model terms before use. Puli 1.0 {TERMS} Puli 1.5 {TERMS_15}",
    )
    source = cli.add_mutually_exclusive_group()
    source.add_argument(
        "--gguf", type=Path, help="Checked mixed Q4_K_M file for llama-server."
    )
    source.add_argument(
        "--model-dir", type=Path, help="Folder of original or mapped Puli weights."
    )
    cli.add_argument(
        "--llama-server", help="Path or command for llama-server. Only with --gguf."
    )
    cli.add_argument(
        "--release",
        choices=("1.0", "1.5"),
        help="Detect from local files, or choose a download or cache. Default download is 1.0.",
    )
    layout = cli.add_mutually_exclusive_group()
    layout.add_argument(
        "--compact",
        action="store_true",
        help="Map the original files read-only, with less working memory.",
    )
    layout.add_argument(
        "--mapped",
        action="store_true",
        help="Use the prepared AVX2 layout instead of the original.",
    )
    cli.add_argument(
        "--download",
        action="store_true",
        help="Fetch the selected AVX2 or original checkpoint.",
    )
    cli.add_argument(
        "--port",
        default=8123,
        type=int,
        help="Local port, default 8123. Zero selects a free port.",
    )
    cli.add_argument(
        "--threads",
        type=int,
        default=min(4, len(os.sched_getaffinity(0))),
        help="CPU threads, default up to four.",
    )
    args = cli.parse_args(argv)
    if not 1 <= args.threads <= 128 or not (
        args.port == 0 or 1024 <= args.port <= 65535
    ):
        cli.error("Use 1 to 128 CPU threads and a port from 1024 to 65535, or 0.")
    if args.mapped and args.release == "1.5":
        cli.error("--mapped only supports Puli 1.0.")
    if args.gguf and (args.mapped or args.compact or args.download):
        cli.error(
            "For --gguf, supply the existing file without --mapped, --compact or --download."
        )
    if args.llama_server and not args.gguf:
        cli.error("Use --llama-server with --gguf.")
    args.llama_server = args.llama_server or "llama-server"
    return args


def serve(engine, key, port):
    server = create_server(
        App(engine, key),
        host="127.0.0.1",
        port=port,
        threads=4,
        connection_limit=32,
        channel_request_lookahead=1,
        max_request_body_size=MAX_BYTES,
        max_request_header_size=16384,
        expose_tracebacks=False,
        clear_untrusted_proxy_headers=True,
        log_socket_errors=False,
    )
    try:
        if server.effective_host != "127.0.0.1":
            raise RuntimeError("Expected a loopback listener.")
        print(
            f"Ready at http://127.0.0.1:{server.effective_port}/v1 · model {engine.model_id}",
            file=sys.stderr,
            flush=True,
        )
        server.run()
    finally:
        server.close()


def shutdown(signum, frame):
    raise KeyboardInterrupt


def main():
    if sys.version_info < (3, 11) or sys.platform != "linux":
        print("Use Python 3.11 or later on Linux.", file=sys.stderr)
        return 2
    args = arguments()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, shutdown)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    key = os.environ.pop("PULI_API_KEY", None)
    if key is not None and not (
        16 <= len(key) <= 256
        and key.isascii()
        and all(33 <= ord(c) <= 126 for c in key)
    ):
        print(
            "PULI_API_KEY needs 16 to 256 printable ASCII characters without spaces.",
            file=sys.stderr,
        )
        return 2
    try:
        args.release, credit = identify(args)
    except ImportError:
        print(
            "Install the Puli CPU 0.3.0 wheel for the original or AVX2 files.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as error:
        print(f"Could not identify the model. {error}", file=sys.stderr)
        return 1
    print(credit, file=sys.stderr, flush=True)
    print(
        "Model terms apply. No integration with Anthropic products. "
        + (TERMS_15 if args.release == "1.5" else TERMS),
        file=sys.stderr,
        flush=True,
    )
    print(
        "Bearer key required."
        if key
        else "No bearer key. Local processes on this machine can use the API.",
        file=sys.stderr,
        flush=True,
    )
    try:
        start = time.monotonic()
        print(
            "Checking the checkpoint and loading the model…",
            file=sys.stderr,
            flush=True,
        )
        with load(args) as engine:
            if credit != engine.credit:
                raise RuntimeError("Unexpected model credit")
            # Verify that this runtime renders and tokenizes an assistant turn.
            ids = engine.prepare([{"role": "user", "content": "Hello"}])
            if not 1 < len(ids) < engine.context:
                raise RuntimeError("Could not prepare a text prompt")
            print(
                f"Loaded {engine.layout} in {time.monotonic() - start:.1f} s.",
                file=sys.stderr,
                flush=True,
            )
            serve(engine, key.encode() if key else None, args.port)
    except KeyboardInterrupt:
        return 0
    except ImportError:
        print(
            "Install the Puli CPU wheel for the AVX2 layouts. For llama.cpp supply --gguf.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, RuntimeError) as err:
        print(f"Could not start Puli. {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
