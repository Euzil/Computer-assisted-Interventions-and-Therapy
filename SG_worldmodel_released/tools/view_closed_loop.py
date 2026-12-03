"""View a closed-loop run (legacy or hybrid mode) with its CT observations."""

import argparse
import threading

import _bootstrap  # noqa: F401

from sonograph.visualization.closed_loop import create_app


def warm_up(app):
    """Render the first saved observation once, so the CT volume is loaded before use."""
    client = app.test_client()
    run = client.get("/api/run").get_json() or {}
    episodes = run.get("episodes") or []
    if episodes:
        first = episodes[0]
        client.get(f"/api/observed/{first['case']}/{first['start_id']}/0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", required=True, help="Run directory containing run_manifest.json"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5196)
    parser.add_argument("--no-warmup", action="store_true", help="Skip preloading the first CT")
    args = parser.parse_args()
    app = create_app(args.results)
    if not args.no_warmup:
        threading.Thread(target=warm_up, args=(app,), daemon=True).start()
    print(f"Closed-loop experiment viewer: http://{args.host}:{args.port}", flush=True)
    print("Deep links: #case=<case>&start=<start_id>&state=<executed state>", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
