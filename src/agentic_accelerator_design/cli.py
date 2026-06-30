"""Command-line interface."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_env_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aad")
    subparsers = parser.add_subparsers(dest="command", required=True)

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

    if args.command == "serve":
        load_env_file(Path(".env"))
        from .server import run_server

        run_server(host=args.host, port=args.port, runs_dir=args.runs_dir)
        return 0

    parser.error(f"unsupported command {args.command!r}")
    return 2
