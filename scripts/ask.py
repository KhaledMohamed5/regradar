"""Ask the running service a question from the terminal.

    python scripts/ask.py "When must an ALKS issue a transition demand?"
"""
import argparse
import json
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--k", type=int, default=None)
    args = parser.parse_args()

    payload = {"question": args.question}
    if args.k:
        payload["k"] = args.k
    req = urllib.request.Request(
        f"{args.url.rstrip('/')}/ask",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode())

    print("Q:", body["question"])
    print("A:", body["answer"])
    print("backend:", body["backend"], f"({body['latency_ms']} ms)")
    print("sources:")
    for citation in body["citations"]:
        print(f"  - {citation['doc']} p.{citation['page']}  score={citation['score']}")


if __name__ == "__main__":
    main()
