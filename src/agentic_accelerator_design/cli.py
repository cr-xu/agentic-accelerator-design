"""Command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .config import load_env_file
from .models import ParsedRequirements
from .workflow import run_interactive_design, run_v1_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aad")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- aad run <request.yaml> --output <dir> ----
    run_parser = subparsers.add_parser(
        "run", help="Run the v1 fixed-FODO demo from YAML"
    )
    run_parser.add_argument("request", type=Path)
    run_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where run artifacts will be written",
    )

    # ---- aad serve [--port 8080] [--runs-dir runs/] ----
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the local web dashboard at http://localhost:PORT",
    )
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Directory containing run artifacts to load",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Host to bind to (use 0.0.0.0 for network access)",
    )

    # ---- aad design --output <dir> [--prompt "..."] ----
    design_parser = subparsers.add_parser(
        "design",
        help="Interactive LLM-driven lattice design pipeline",
    )
    design_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where run artifacts will be written",
    )
    design_parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Design prompt (reads from stdin if omitted)",
    )

    args = parser.parse_args(argv)
    load_env_file(Path(".env"))

    if args.command == "serve":
        from .server import run_server

        run_server(
            host=args.host,
            port=args.port,
            runs_dir=args.runs_dir,
        )
        return 0

    if args.command == "run":
        try:
            result = asyncio.run(run_v1_demo(args.request, args.output))
        except Exception as exc:
            print(f"aad run failed: {exc}", file=sys.stderr)
            return 1
        print(f"run status: {result.status}")
        print(f"result: {result.artifacts.get('result', args.output / 'result.json')}")
        return 0

    if args.command == "design":
        prompt = args.prompt or _read_prompt_from_stdin()
        if not prompt.strip():
            print("aad design: prompt is empty.", file=sys.stderr)
            return 1
        try:
            result = asyncio.run(
                run_interactive_design(
                    output_dir=args.output,
                    user_prompt=prompt,
                    confirm_fn=_interactive_confirm,
                )
            )
        except Exception as exc:
            print(f"aad design failed: {exc}", file=sys.stderr)
            return 1
        print(f"design status: {result.status}")
        print(f"report:        {result.artifacts.get('report_markdown', '')}")
        print(f"result:        {result.artifacts.get('result', '')}")
        return 0

    parser.error(f"unsupported command {args.command!r}")
    return 2


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


def _read_prompt_from_stdin() -> str:
    print("Enter your lattice design request (finish with Ctrl-D on a blank line):")
    lines = []
    try:
        while True:
            line = input()
            lines.append(line)
    except EOFError:
        pass
    return "\n".join(lines)


def _interactive_confirm(requirements: ParsedRequirements) -> bool:
    """Display parsed requirements and ask the user to confirm."""

    print("\n" + "=" * 60)
    print("PARSED REQUIREMENTS")
    print("=" * 60)
    print(f"  Task            : {requirements.task_description}")
    print(f"  Template        : {requirements.lattice_template}")
    print(f"  Beam energy     : {requirements.beam_energy_eV:.3g} eV")
    print(f"  β_x (initial)   : {requirements.beam_beta_x_m} m")
    print(f"  β_y (initial)   : {requirements.beam_beta_y_m} m")
    print(f"  ε_x             : {requirements.beam_emittance_x_m_rad:.3g} m·rad")
    print(f"  ε_y             : {requirements.beam_emittance_y_m_rad:.3g} m·rad")
    print(f"  Drift length    : {requirements.drift_length_m} m")
    print(f"  Quad length     : {requirements.quadrupole_length_m} m")
    print(f"  Final drift     : {requirements.final_drift_length_m} m")
    print(f"  Target β_x      : {requirements.target_beta_x_m} m")
    print(f"  Target β_y      : {requirements.target_beta_y_m} m")
    print(
        f"  qf_k1 bounds    : [{requirements.qf_k1_lower}, {requirements.qf_k1_upper}]"
        f"  initial={requirements.qf_k1_initial}"
    )
    print(
        f"  qd_k1 bounds    : [{requirements.qd_k1_lower}, {requirements.qd_k1_upper}]"
        f"  initial={requirements.qd_k1_initial}"
    )
    print(
        f"  Evaluations     : {requirements.random_evaluations} random + "
        f"{requirements.bayes_evaluations} Bayesian"
    )
    if requirements.notes:
        print(f"  Notes           : {requirements.notes}")
    print("=" * 60)

    while True:
        answer = input("Do these requirements look correct? [yes/no]: ").strip().lower()
        if answer in ("yes", "y"):
            return True
        if answer in ("no", "n"):
            return False
        print("Please enter 'yes' or 'no'.")
