"""One streamed text reply from the local Puli server via the OpenAI Python client."""

import argparse
import os
import sys

from openai import DefaultHttpxClient, OpenAI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8123)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Use a port between 1024 and 65535.")
    prompt = input("Ask Puli a question: ").strip()
    if not prompt:
        parser.error("Enter a question.")
    with OpenAI(
        base_url=f"http://127.0.0.1:{args.port}/v1",
        api_key=os.environ.get("PULI_API_KEY", "local-only"),
        http_client=DefaultHttpxClient(trust_env=False, follow_redirects=False),
        max_retries=0,
        timeout=1800,
    ) as client:
        models = client.models.list().data
        if len(models) != 1 or models[0].id not in (
            "loyal-puli-30b",
            "loyal-puli-1.5-30b",
        ):
            raise RuntimeError("Expected one local Puli model.")
        model = models[0].id
        label = "Loyal Puli 1.5" if model == "loyal-puli-1.5-30b" else "Loyal Puli 30B"
        response = client.chat.completions.with_raw_response.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_completion_tokens=128,
            stream=True,
        )
        with response.parse() as stream:
            credit = response.headers.get("x-model-credit", "")
            if f"{label} by Loyal (https://loyal.ai)" not in credit:
                raise RuntimeError("The server did not return the model credit.")
            print(credit, file=sys.stderr, flush=True)
            reason = None
            for event in stream:
                if event.choices:
                    choice = event.choices[0]
                    if choice.delta.content:
                        print(choice.delta.content, end="", flush=True)
                    reason = choice.finish_reason
            print()
            if reason == "length":
                print("Reached the 128-token output limit.", file=sys.stderr)
            elif reason != "stop":
                raise RuntimeError("The stream ended without a stop event.")


if __name__ == "__main__":
    main()
