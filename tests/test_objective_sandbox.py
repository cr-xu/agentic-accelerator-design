"""H1: sandbox for LLM-written ObjectiveProgram source.

Two enforcement layers cover different attack surfaces:
  * AST validation — catches non-allowlisted imports, forbidden builtins
    (`exec`, `__import__`, ...), and dunder attribute access at compile
    time. Fast, deterministic, no runtime cost per iteration.
  * Restricted runtime namespace — replaces `__builtins__` with a
    curated dict. Dynamic tricks the AST walker missed (name-shadowing,
    reflection) hit `NameError` / `AttributeError` at runtime.

Not tested (deferred to follow-up commits): wall-clock timeout, memory
ceiling. Both require subprocess isolation — see the module docstring's
"NOT enforced" section.
"""

from __future__ import annotations

import pytest

from agentic_accelerator_design.objective_sandbox import (
    SandboxViolationError,
    compile_sandboxed,
    validate_objective_source,
)

# ---------------------------------------------------------------------------
# Import allowlist
# ---------------------------------------------------------------------------


def test_rejects_import_of_non_allowlisted_module():
    """`import os` is the poster-child attack. The AST walker must
    catch it before exec runs."""
    violations = validate_objective_source(
        "import os\n" "def objective(sim_output):\n" "    return {'loss': 0.0}\n"
    )
    assert any("import 'os'" in v for v in violations)
    assert any("not allowed" in v for v in violations)


def test_rejects_from_import_of_non_allowlisted_module():
    violations = validate_objective_source(
        "from subprocess import run\n"
        "def objective(sim_output):\n"
        "    run(['echo', 'pwned'])\n"
        "    return {'loss': 0.0}\n"
    )
    assert any("subprocess" in v for v in violations)


def test_allows_import_of_math():
    """The one allowlisted module — canonical case, used in the R_16
    example the LLM system prompt teaches."""
    violations = validate_objective_source(
        "import math\n"
        "def objective(sim_output):\n"
        "    return {'loss': math.log(1.0)}\n"
    )
    assert violations == []


def test_allows_from_math_import():
    violations = validate_objective_source(
        "from math import log, pi\n"
        "def objective(sim_output):\n"
        "    return {'loss': log(pi)}\n"
    )
    assert violations == []


def test_rejects_dotted_import_when_top_level_not_allowlisted():
    """`import os.path` — the top-level module (`os`) is what gets
    checked; a dotted import from a non-allowlisted package still
    rejects."""
    violations = validate_objective_source(
        "import os.path\n" "def objective(sim_output):\n" "    return {'loss': 0.0}\n"
    )
    assert any("os.path" in v for v in violations)


# ---------------------------------------------------------------------------
# Forbidden name references (AST layer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "forbidden",
    [
        "exec",
        "eval",
        "compile",
        "__import__",
        "__builtins__",
        "globals",
        "locals",
        "vars",
        "dir",
        "setattr",
        "delattr",
        "breakpoint",
    ],
)
def test_rejects_reference_to_forbidden_builtin(forbidden):
    """Every one of these has zero legitimate use inside an
    ObjectiveProgram and each is a known sandbox-escape vector."""
    src = (
        "def objective(sim_output):\n"
        f"    return {{'loss': 0.0 if {forbidden} else 1.0}}\n"
    )
    violations = validate_objective_source(src)
    assert any(
        forbidden in v for v in violations
    ), f"AST walker missed forbidden name {forbidden!r}: violations={violations!r}"


def test_allows_exit_as_local_variable_name():
    """`exit` is a builtin BUT the LLM system prompt uses it as a local
    variable name in the canonical R_16 example ('exit = sim_output.
    per_element_full[-1]'). The runtime layer excludes `exit` from
    the safe-builtins dict, so an actual `exit()` CALL would NameError;
    but a variable named `exit` used purely as a local reference is
    legal."""
    src = (
        "def objective(sim_output):\n"
        "    exit = sim_output.result.outgoing\n"
        "    return {'loss': float(exit.beta_x_m)}\n"
    )
    assert validate_objective_source(src) == []


# ---------------------------------------------------------------------------
# Dunder attribute access — sandbox-escape chain
# ---------------------------------------------------------------------------


def test_rejects_dunder_attribute_access():
    """The classic `x.__class__.__mro__[1].__subclasses__()` chain
    escapes any sandbox that lets dunders through. Rejecting at the
    AST layer is the tight defense."""
    violations = validate_objective_source(
        "def objective(sim_output):\n"
        "    cls = sim_output.__class__\n"
        "    return {'loss': 0.0}\n"
    )
    assert any("__class__" in v for v in violations)


def test_rejects_getattr_with_dunder_string_arg():
    """The string-literal escape hatch: `getattr(x, '__class__')`
    routes around the AST-level `.foo` check. The Call visitor catches
    it."""
    violations = validate_objective_source(
        "def objective(sim_output):\n"
        "    cls = getattr(sim_output, '__class__')\n"
        "    return {'loss': 0.0}\n"
    )
    assert any("__class__" in v for v in violations)
    assert any("getattr" in v for v in violations)


def test_rejects_hasattr_with_dunder_string_arg():
    violations = validate_objective_source(
        "def objective(sim_output):\n"
        "    if hasattr(sim_output, '__reduce__'):\n"
        "        return None\n"
        "    return {'loss': 0.0}\n"
    )
    assert any("__reduce__" in v for v in violations)


def test_allows_getattr_with_non_dunder_string():
    """The canonical ξ pattern from the system prompt:
    `getattr(sim_output, 'chromaticity', None)` — regular attribute
    access via getattr's third-arg default. Must be allowed."""
    src = (
        "def objective(sim_output):\n"
        "    chrom = getattr(sim_output, 'chromaticity', None)\n"
        "    if chrom is None or not chrom.well_defined:\n"
        "        return None\n"
        "    return {'chrom_x_match': float(chrom.xi_x) ** 2}\n"
    )
    assert validate_objective_source(src) == []


# ---------------------------------------------------------------------------
# Runtime layer — restricted __builtins__ + restricted __import__
# ---------------------------------------------------------------------------


def test_compile_sandboxed_omits_open_from_builtins():
    """The AST layer no longer rejects the name `open` (some LLM
    physics might use it as a metaphor), but the runtime layer must
    still NameError on any actual `open(...)` call — the pipeline's
    working directory could otherwise be exfiltrated."""
    src = (
        "def objective(sim_output):\n"
        "    try:\n"
        "        h = open('/etc/passwd')\n"
        "    except NameError:\n"
        "        return {'loss': 0.0}\n"
        "    return {'loss': 1.0}\n"
    )
    fn = compile_sandboxed(src, "test-open")
    # The NameError inside the function is caught by its own try/except
    # and returns 0.0 — proving `open` was NOT in the runtime namespace.
    assert fn(None) == {"loss": 0.0}


def test_compile_sandboxed_dynamic_import_via_restricted_hook_rejects_os():
    """The AST layer rejects `import os` statements at compile time,
    but the restricted __import__ is the runtime backstop for any
    indirection the AST walker might have missed (e.g. an LLM that
    stashed __import__ elsewhere before the AST walker ran)."""
    # We can't easily construct code that reaches __import__ without
    # tripping the AST walker's forbidden-name check first. Instead,
    # exercise the runtime helper directly.
    from agentic_accelerator_design.objective_sandbox import _restricted_import

    with pytest.raises(ImportError, match="'os'"):
        _restricted_import("os")
    with pytest.raises(ImportError, match="'subprocess'"):
        _restricted_import("subprocess")
    # The allowlisted module is importable via the same hook.
    math_mod = _restricted_import("math")
    assert math_mod.log(1.0) == 0.0


def test_compile_sandboxed_raises_sandbox_violation_error_with_all_violations():
    """A single validation pass surfaces every violation at once, so
    a downstream re-transform loop can give the LLM one consolidated
    fix list. Message names every offending line."""
    src = (
        "import os\n"
        "def objective(sim_output):\n"
        "    cls = sim_output.__class__\n"
        "    return {'loss': eval('1.0')}\n"
    )
    with pytest.raises(SandboxViolationError) as exc_info:
        compile_sandboxed(src, "many-violations")
    msg = str(exc_info.value)
    assert "import 'os'" in msg
    assert "__class__" in msg
    assert "eval" in msg
    # Every violation carries its own line prefix — useful for a
    # downstream retry prompt that wants to point the LLM at exact
    # locations.
    assert msg.count("line ") >= 3


def test_syntax_error_propagates_raw_not_wrapped():
    """Preserves the pre-H1 :func:`compile_objective_program` contract:
    unparseable source raises :class:`SyntaxError` (not
    :class:`SandboxViolationError`). Callers that specifically catch
    SyntaxError to distinguish "malformed" from "policy violation"
    keep working."""
    with pytest.raises(SyntaxError):
        compile_sandboxed("def objective(:\n    pass\n", "syntax-err")


def test_compile_sandboxed_raises_valueerror_when_no_objective_defined():
    """Source parses cleanly + passes AST validation but doesn't define
    a top-level `objective` callable. Not a sandbox violation — a
    contract violation the LLM should fix on its next attempt."""
    src = "def not_objective(x):\n    return {'loss': 0.0}\n"
    with pytest.raises(ValueError, match="callable named `objective`"):
        compile_sandboxed(src, "wrong-name")


# ---------------------------------------------------------------------------
# End-to-end: sandboxed program runs and produces residuals
# ---------------------------------------------------------------------------


def test_sandboxed_program_runs_and_returns_residuals():
    """The happy path: a program that passes both layers compiles and
    when called with a sim_output produces the expected dict."""

    class _StubSimOutput:
        class _Result:
            class _Outgoing:
                beta_x_m = 3.0

            outgoing = _Outgoing()

        result = _Result()

    src = (
        "import math\n"
        "def objective(sim_output):\n"
        "    beta = sim_output.result.outgoing.beta_x_m\n"
        "    return {'loss': math.log(beta)}\n"
    )
    fn = compile_sandboxed(src, "happy")
    out = fn(_StubSimOutput())
    import math as _math

    assert out["loss"] == pytest.approx(_math.log(3.0))


def test_sandboxed_program_can_use_all_safe_builtins():
    """Regression: the safe-builtins allowlist covers what a physics
    objective would plausibly use. Tests a representative subset —
    numeric helpers, iteration, type constructors, exception types."""
    src = (
        "def objective(sim_output):\n"
        "    values = [1.0, 2.0, 3.0]\n"
        "    try:\n"
        "        return {'loss': float(sum(map(abs, values))) / len(values)}\n"
        "    except (TypeError, ValueError):\n"
        "        return None\n"
    )
    fn = compile_sandboxed(src, "safe-builtins")
    assert fn(None) == pytest.approx({"loss": 2.0})
