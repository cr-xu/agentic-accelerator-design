#!/usr/bin/env bash
# UI smoke test for the multi-objective dashboard.
#
# Drives a running dashboard via `chrome --headless` against a set of seeded
# past runs and grep-checks the rendered DOM for the multi-objective surfaces
# added by commits 11d6e64 / 6139419 / ccc1e00:
#
#   * The "Multi-objective · N objectives" badge (.badge-mo).
#   * The per-objective initial -> recommended table (.obj-table) with
#     directional delta cells (.obj-delta-better / .obj-delta-worse).
#   * The Pareto-front plot: 2D scatter (.pareto-dot + .pareto-dot-recommended)
#     for two objectives, parallel coordinates (.pc-line +
#     .pc-line-recommended) for three or more.
#   * The collapsible Pareto-front detail table (.pareto-table with
#     .pareto-row-recommended highlighting).
#   * The 1-objective fallback: an obj-table is rendered, but NO Pareto plot.
#   * Failed runs still render *something* and do not crash the page.
#
# Each run is loaded via ?autoload=<run_id> (the QA shortcut added in
# ccc1e00) so we don't have to click-drive the Past Runs panel.
#
# This script DOES NOT start the server or seed fixtures — that's the parent
# harness's job. We just consume a running server.
#
# Usage:
#   scripts/ui_smoke_mobo.sh [base_url] [output_dir]
#     base_url   default http://127.0.0.1:8765
#     output_dir default /tmp/ui-smoke
#
# Exit 0 if every check passes, 1 otherwise. One PASS/FAIL line per check is
# printed to stdout.

set -u
# Note: no `-e`. We want every check to run so the user sees the full picture.

BASE_URL="${1:-http://127.0.0.1:8765}"
OUT_DIR="${2:-/tmp/ui-smoke}"
SHOTS_DIR="${OUT_DIR}/shots"
DOM_DIR="${OUT_DIR}/dom"

mkdir -p "${SHOTS_DIR}" "${DOM_DIR}"

# Resolve a Chromium-family binary. The task prescribes `chrome`, but on Linux
# distros the binary is usually `google-chrome` or `chromium`.
CHROME=""
for candidate in chrome google-chrome google-chrome-stable chromium chromium-browser; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    CHROME="${candidate}"
    break
  fi
done
if [ -z "${CHROME}" ]; then
  echo "FAIL [setup] no chrome/chromium binary found on PATH" >&2
  exit 1
fi

# Common Chrome flags. --headless=new is the modern headless mode.
# --virtual-time-budget=8000 lets the autoload-driven fetch + render run to
# completion before --dump-dom snapshots the DOM; without it, --dump-dom
# returns the initial HTML before the JS-rendered run content lands.
# --hide-scrollbars + --window-size keep screenshots deterministic across
# hosts.
CHROME_FLAGS=(
  --headless=new
  --disable-gpu
  --no-sandbox
  --hide-scrollbars
  --window-size=1280,1600
  --virtual-time-budget=8000
)

EXPECTED_RUNS=(
  "mobo-1obj-smoke"
  "mobo-2obj-smoke"
  "mobo-4obj-smoke"
  "mobo-failed-smoke"
)

FAILS=0
TOTAL=0

# pass <label>
pass() {
  TOTAL=$((TOTAL + 1))
  printf 'PASS [%s]\n' "$1"
}

# fail <label> [extra]
fail() {
  TOTAL=$((TOTAL + 1))
  FAILS=$((FAILS + 1))
  if [ "$#" -gt 1 ]; then
    printf 'FAIL [%s] %s\n' "$1" "$2"
  else
    printf 'FAIL [%s]\n' "$1"
  fi
}

# expect_grep <label> <pattern> <file>
#   PASS if grep -F (literal) finds pattern in file.
expect_grep() {
  local label="$1" pattern="$2" file="$3"
  if [ ! -s "${file}" ]; then
    fail "${label}" "DOM file missing or empty: ${file}"
    return
  fi
  if grep -qF -- "${pattern}" "${file}"; then
    pass "${label}"
  else
    fail "${label}" "did not find: ${pattern}"
  fi
}

# expect_no_grep <label> <pattern> <file>
expect_no_grep() {
  local label="$1" pattern="$2" file="$3"
  if [ ! -s "${file}" ]; then
    fail "${label}" "DOM file missing or empty: ${file}"
    return
  fi
  if grep -qF -- "${pattern}" "${file}"; then
    fail "${label}" "unexpectedly found: ${pattern}"
  else
    pass "${label}"
  fi
}

# expect_png_nontrivial <label> <png>
#   PASS if file exists and is > 50 KB.
expect_png_nontrivial() {
  local label="$1" png="$2"
  if [ ! -f "${png}" ]; then
    fail "${label}" "screenshot not written: ${png}"
    return
  fi
  local size
  size=$(stat -c '%s' "${png}" 2>/dev/null || stat -f '%z' "${png}" 2>/dev/null || echo 0)
  # Coerce any non-numeric stat output to 0 so the -gt test below can't blow up.
  case "${size}" in (*[!0-9]*|'') size=0 ;; esac
  if [ "${size}" -gt 51200 ]; then
    pass "${label}"
  else
    fail "${label}" "screenshot only ${size} bytes (< 50 KB) at ${png}"
  fi
}

# Quick reachability probe so we fail loudly instead of producing useless
# empty DOM dumps for every run.
if ! curl -fsS -o /dev/null --max-time 5 "${BASE_URL}/"; then
  echo "FAIL [setup] dashboard not reachable at ${BASE_URL}/ — start the server before running this script" >&2
  exit 1
fi

dump_dom() {
  local run_id="$1" out="$2"
  # --dump-dom prints to stdout; redirect to file. Suppress stderr noise from
  # headless Chrome (font/GL warnings) — we only care about the DOM payload.
  "${CHROME}" "${CHROME_FLAGS[@]}" --dump-dom \
    "${BASE_URL}/?autoload=${run_id}" \
    > "${out}" 2>/dev/null
}

shoot() {
  local run_id="$1" out="$2"
  "${CHROME}" "${CHROME_FLAGS[@]}" --screenshot="${out}" \
    "${BASE_URL}/?autoload=${run_id}" \
    >/dev/null 2>&1
}

echo "== UI smoke: multi-objective dashboard =="
echo "base_url=${BASE_URL}"
echo "output_dir=${OUT_DIR}"
echo "chrome=${CHROME}"
echo

for run_id in "${EXPECTED_RUNS[@]}"; do
  echo "--- ${run_id} ---"
  dom_file="${DOM_DIR}/dom-${run_id}.html"
  png_file="${SHOTS_DIR}/ui-${run_id}.png"

  dump_dom "${run_id}" "${dom_file}"
  shoot "${run_id}" "${png_file}"

  # Sanity: every run should at least hydrate the prompt section, regardless
  # of MO/SO/failure. If this trips, autoload itself is broken.
  expect_grep "${run_id}: page rendered (header present)" \
    "Agentic Accelerator Design" "${dom_file}"

  case "${run_id}" in
    mobo-1obj-smoke)
      # Single-objective fallback: the per-objective table is still rendered
      # (renderBestSolution always emits one if objective_names is set), but
      # there must be no Pareto plot. The badge is suppressed because the
      # isMO check requires >= 2 objectives.
      expect_grep "${run_id}: obj-table rendered" \
        "obj-table" "${dom_file}"
      expect_no_grep "${run_id}: no Pareto scatter dots" \
        "pareto-dot" "${dom_file}"
      expect_no_grep "${run_id}: no parallel-coords lines" \
        "pc-line" "${dom_file}"
      expect_no_grep "${run_id}: no MO badge for single objective" \
        "Multi-objective ·" "${dom_file}"
      ;;

    mobo-2obj-smoke)
      expect_grep "${run_id}: MO badge (2 objectives)" \
        "Multi-objective · 2 objectives" "${dom_file}"
      expect_grep "${run_id}: obj-table rendered" \
        "obj-table" "${dom_file}"
      expect_grep "${run_id}: Pareto scatter dots present" \
        "pareto-dot" "${dom_file}"
      expect_grep "${run_id}: recommended scatter point highlighted" \
        "pareto-dot-recommended" "${dom_file}"
      expect_grep "${run_id}: ideal-zero marker drawn" \
        "ideal" "${dom_file}"
      expect_grep "${run_id}: Pareto detail table present" \
        "pareto-table" "${dom_file}"
      expect_grep "${run_id}: recommended row highlighted in table" \
        "pareto-row-recommended" "${dom_file}"
      # 2-objective path must NOT switch to the parallel-coordinates renderer.
      expect_no_grep "${run_id}: scatter, not parallel coords" \
        "parallel coordinates" "${dom_file}"
      ;;

    mobo-4obj-smoke)
      expect_grep "${run_id}: MO badge (4 objectives)" \
        "Multi-objective · 4 objectives" "${dom_file}"
      expect_grep "${run_id}: obj-table rendered" \
        "obj-table" "${dom_file}"
      expect_grep "${run_id}: parallel-coords plot title" \
        "parallel coordinates" "${dom_file}"
      expect_grep "${run_id}: parallel-coords polylines present" \
        "pc-line" "${dom_file}"
      expect_grep "${run_id}: recommended polyline highlighted" \
        "pc-line-recommended" "${dom_file}"
      expect_grep "${run_id}: Pareto detail table present" \
        "pareto-table" "${dom_file}"
      expect_grep "${run_id}: recommended row highlighted in table" \
        "pareto-row-recommended" "${dom_file}"
      # 3+ objective path must NOT use the 2D scatter renderer.
      expect_no_grep "${run_id}: parallel coords, not scatter" \
        "pareto-dot" "${dom_file}"
      ;;

    mobo-failed-smoke)
      # The failure case: best_solution.json is absent (or the artifacts are
      # truncated). The page must still render the chrome (header + pipeline
      # bar) without throwing a JS exception that would blank the DOM. We
      # don't assert obj-table / pareto-* either way — they may or may not
      # appear depending on how far the failed run got — but we *do* assert
      # the page didn't fall through to the "Could not load run" toast,
      # which is the failure mode hydrate hits when /api/run/<id> 404s.
      expect_grep "${run_id}: pipeline chrome rendered" \
        "step-prompt" "${dom_file}"
      # The error banner only carries content when shown; an empty
      # error-msg span means hydrate did not bail out.
      if grep -qF 'id="error-msg">Could not load run' "${dom_file}"; then
        fail "${run_id}: hydrate did not bail with 'Could not load run'"
      else
        pass "${run_id}: hydrate did not bail with 'Could not load run'"
      fi
      # Older-version guard from hydrateFromRun: same idea — should not be
      # what greets us for a fixture that just happens to lack MO artifacts.
      expect_no_grep "${run_id}: not flagged as older-version run" \
        "older version and cannot be re-displayed" "${dom_file}"
      ;;
  esac

  expect_png_nontrivial "${run_id}: screenshot > 50 KB" "${png_file}"
  echo
done

echo "== summary =="
echo "checks: ${TOTAL}, failures: ${FAILS}"

if [ "${FAILS}" -gt 0 ]; then
  exit 1
fi
exit 0
