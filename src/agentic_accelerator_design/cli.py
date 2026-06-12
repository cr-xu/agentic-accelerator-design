"""Command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .config import load_env_file
from .workflow import run_v1_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aad")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the v1 fixed-FODO demo")
    run_parser.add_argument("request", type=Path)
    run_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where run artifacts will be written",
    )

    serve_parser = subparsers.add_parser("serve", help="Start the web dashboard")
    serve_parser.add_argument("--host", default="localhost")
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Directory where run artifacts are stored",
    )

    args = parser.parse_args(argv)

    if args.command == "run":
        try:
            load_env_file(Path(".env"))
            result = asyncio.run(run_v1_demo(args.request, args.output))
        except Exception as exc:
            print(f"aad run failed: {exc}", file=sys.stderr)
            return 1
        print(f"run status: {result.status}")
        print(f"result: {result.artifacts.get('result', args.output / 'result.json')}")
        return 0

    if args.command == "serve":
        load_env_file(Path(".env"))
        from .server import run_server

        run_server(host=args.host, port=args.port, runs_dir=args.runs_dir)
        return 0

    parser.error(f"unsupported command {args.command!r}")
    return 2
