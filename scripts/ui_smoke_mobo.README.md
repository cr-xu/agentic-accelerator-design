# `ui_smoke_mobo.sh`

A headless-Chrome smoke test for the multi-objective dashboard UI added in
commits `11d6e64`, `6139419`, and `ccc1e00`.

It does **not** start the server and **does not** touch the production
`runs/` directory — it just consumes a running dashboard and a set of
pre-seeded past-run fixtures.

## What it checks

For each fixture run it loads `http://<base>/?autoload=<run_id>` in
headless Chrome, snapshots the post-JS DOM with `--dump-dom`, takes a PNG
with `--screenshot`, and `grep`s the DOM for the surfaces that should
render for that shape of run:

| Fixture run        | Asserts                                                                                                                                                                |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mobo-1obj-smoke`  | `obj-table` present; **no** `pareto-dot`, `pc-line`, or `Multi-objective ·` badge (single-objective fallback).                                                         |
| `mobo-2obj-smoke`  | `Multi-objective · 2 objectives` badge, `obj-table`, `pareto-dot`, `pareto-dot-recommended`, `ideal` marker, `pareto-table`, `pareto-row-recommended`. No parallel-coords text. |
| `mobo-4obj-smoke`  | `Multi-objective · 4 objectives` badge, `obj-table`, `parallel coordinates` plot title, `pc-line`, `pc-line-recommended`, `pareto-table`, `pareto-row-recommended`. No `pareto-dot`.       |
| `mobo-failed-smoke` | Page chrome (`step-prompt`) rendered; no `Could not load run` toast; no older-version-artifact bailout.                                                              |

Every run also gets two universal checks:

* The page rendered the app header (`Agentic Accelerator Design`).
* The screenshot PNG is **> 50 KB** (a blank or chrome-error page lands well under that).

A `PASS [<label>]` or `FAIL [<label>]` line is printed per check, plus a
final summary with the total count. Exit code is `0` if every check passes,
`1` otherwise.

## Prerequisites

* `bash`
* `curl` (used for the reachability probe before we burn cycles on Chrome)
* A Chromium-family browser on `PATH`: `chrome`, `google-chrome`,
  `google-chrome-stable`, `chromium`, or `chromium-browser` — the script
  picks the first one it finds.

`shellcheck` is **not** required.

## Seeding the fixtures

The script expects four past runs to be discoverable by the server's
`/api/run/<id>` endpoint:

* `mobo-1obj-smoke` — a completed single-objective run (objective_names
  has length 1, no `pareto_front`).
* `mobo-2obj-smoke` — a completed two-objective MOBO run with a
  `pareto_front` of length ≥ 2 on `result.json` / `best_solution.json`.
* `mobo-4obj-smoke` — a completed four-objective MOBO run with a
  `pareto_front` of length ≥ 2.
* `mobo-failed-smoke` — a run whose artifacts are partial / no
  `best_solution.json` (simulating a mid-pipeline failure).

How you stage these is up to the parent harness. The two options that
have shown up in this repo's tests:

* **Real pipeline runs.** Drive the orchestrator end-to-end with prompts
  that produce 1/2/4-objective problems and a deliberately-broken prompt
  for the failure case, then `mv` (or symlink) the resulting run
  directories into `runs/` under the four IDs above.
* **Hand-built fixtures.** Drop a `runs/<run_id>/` directory per fixture
  containing the minimum artifacts hydrate needs: `prompt`, `requirements`,
  `lattice`, `best_solution.json`, and (for the MO cases) `result.json`
  carrying `objective_names`, `pareto_front`, and `recommended_point_index`.
  The failure fixture only needs `prompt` + `requirements` + a non-200
  marker, since the assertion just checks that hydrate doesn't bail.

Whichever route you take, after seeding `GET /api/runs` should list all
four IDs and `GET /api/run/<id>` should return 200 for each.

## Starting the server

```bash
# from the repo root, with the project's venv active
uv run python -m agentic_accelerator_design serve --port 8765
```

(Or whatever invocation the project's serve entrypoint exposes — the
script doesn't care, it just needs *something* serving the static
dashboard + `/api/runs` + `/api/run/<id>` on the URL you pass it.)

## Running the script

```bash
# defaults: http://127.0.0.1:8765 and /tmp/ui-smoke
scripts/ui_smoke_mobo.sh

# custom base URL + output dir
scripts/ui_smoke_mobo.sh http://localhost:9000 /tmp/my-smoke

# typical CI use: fail the job on any check regression
scripts/ui_smoke_mobo.sh http://127.0.0.1:8765 ./.artifacts/ui-smoke || exit 1
```

After a run, `${output_dir}/dom/dom-<run_id>.html` holds the dumped DOM
and `${output_dir}/shots/ui-<run_id>.png` holds the screenshot for each
fixture, which is enough to diagnose any `FAIL` line by eye.

## Notes / caveats

* The script passes `--virtual-time-budget=8000` to Chrome so the
  autoload-driven `fetch('/api/run/<id>')` + render has time to land
  before `--dump-dom` snapshots the DOM. Without it, `--dump-dom` returns
  the initial server HTML before any JS-rendered content lands and every
  MO assertion would fail.
* `--no-sandbox` is set because the script is intended to run in CI
  containers and on developer boxes where the Chrome user namespace may
  not be configured. Drop it if you're running on a hardened host where
  the sandbox is available.
* The screenshot threshold (50 KB) is a coarse "did the page actually
  draw anything" gate, not a visual-diff check. Pair this script with
  `/verify` or a visual-regression tool if you need pixel-level coverage.
