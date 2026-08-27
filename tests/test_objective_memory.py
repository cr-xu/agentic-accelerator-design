"""Filesystem-backed ObjectiveProgram library — save on success, embed
the top-K entries in the transform prompt on the next run."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_accelerator_design.objective_memory import (
    MemoryEntry,
    format_memory_for_prompt,
    load_memory,
    memory_dir,
    save_program,
)


def test_memory_dir_defaults_to_project_local(monkeypatch):
    monkeypatch.delenv("AAD_OBJECTIVE_MEMORY_DIR", raising=False)
    monkeypatch.chdir(Path.cwd())
    assert memory_dir().name == ".aad-objectives"


def test_memory_dir_env_var_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("AAD_OBJECTIVE_MEMORY_DIR", str(tmp_path / "shared"))
    assert memory_dir() == tmp_path / "shared"


def test_save_program_writes_source_to_slugged_filename(tmp_path):
    path = save_program(
        "Momentum Resolution",
        "def objective(sim_output):\n    return {}\n",
        target_dir=tmp_path,
    )
    assert path.parent == tmp_path
    assert path.name.startswith("momentum-resolution-")
    assert path.name.endswith(".py")
    assert path.read_text() == "def objective(sim_output):\n    return {}\n"


def test_save_program_is_idempotent(tmp_path):
    src = "def objective(sim_output):\n    return {'x': 1.0}\n"
    p1 = save_program("dup", src, target_dir=tmp_path)
    p2 = save_program("dup", src, target_dir=tmp_path)
    assert p1 == p2
    assert len(list(tmp_path.glob("*.py"))) == 1


def test_save_program_disambiguates_different_source_same_name(tmp_path):
    save_program(
        "dup", "def objective(sim_output):\n    return {'a': 1}\n", target_dir=tmp_path
    )
    save_program(
        "dup", "def objective(sim_output):\n    return {'b': 2}\n", target_dir=tmp_path
    )
    assert len(list(tmp_path.glob("dup-*.py"))) == 2


def test_load_memory_returns_empty_when_directory_missing(tmp_path):
    assert load_memory(tmp_path / "nope") == []


def test_load_memory_skips_files_without_objective_function(tmp_path):
    (tmp_path / "good.py").write_text(
        "def objective(sim_output):\n    return {'x': 1.0}\n"
    )
    (tmp_path / "bad.py").write_text("# not an objective\nprint('hi')\n")
    entries = load_memory(tmp_path)
    assert len(entries) == 1
    assert entries[0].name == "good"


def test_format_memory_for_prompt_returns_empty_string_on_empty_library():
    assert format_memory_for_prompt([]) == ""


def test_format_memory_for_prompt_embeds_source_with_headers():
    entries = [
        MemoryEntry(
            path=Path("dummy1.py"),
            name="one",
            source="def objective(sim_output):\n    return {'a': 1}\n",
        ),
        MemoryEntry(
            path=Path("dummy2.py"),
            name="two",
            source="def objective(sim_output):\n    return {'b': 2}\n",
        ),
    ]
    prompt = format_memory_for_prompt(entries)
    assert "Reusable objective functions" in prompt
    assert "# --- one" in prompt
    assert "# --- two" in prompt
    assert "return {'a': 1}" in prompt
    assert "return {'b': 2}" in prompt


def test_format_memory_for_prompt_respects_budget():
    """When accumulated size exceeds the budget, stop adding more entries —
    keeps the transform prompt bounded regardless of library growth."""
    fat = "x" * 500
    entries = [
        MemoryEntry(
            path=Path(f"e{i}.py"),
            name=f"e{i}",
            source=f"def objective(sim_output):\n    return {{'{fat}': 1}}\n",
        )
        for i in range(10)
    ]
    prompt = format_memory_for_prompt(entries, budget=1200)
    assert len(prompt) <= 1200 + 500  # allow small overshoot for header
    # First entry lands; later ones get cut.
    assert "# --- e0" in prompt
    assert "# --- e9" not in prompt


def test_llm_transform_reads_and_writes_memory(monkeypatch, tmp_path):
    """End-to-end: a successful LLM transform saves its source to the
    memory dir, and the NEXT transform call embeds it in the user prompt."""
    from agentic_accelerator_design.config import LLMRuntimeConfig
    from agentic_accelerator_design.models import (
        BeamDescription,
        BeamInput,
        ParsedRequirements,
        TwissPlane,
    )
    from agentic_accelerator_design.objectives_transform import (
        transform_objectives_to_program,
    )

    monkeypatch.setenv("AAD_OBJECTIVE_MEMORY_DIR", str(tmp_path))

    def _reqs() -> ParsedRequirements:
        return ParsedRequirements(
            goal="test",
            incoming=BeamDescription(
                beam=BeamInput(
                    particle="electron",
                    energy_eV=1.0e9,
                    twiss_x=TwissPlane(beta_m=1.0),
                    twiss_y=TwissPlane(beta_m=1.0),
                    emittance_x_normalized_m_rad=1.0e-6,
                    emittance_y_normalized_m_rad=1.0e-6,
                )
            ),
            objectives=["match beta_x = 3.0 m"],
        )

    config = LLMRuntimeConfig(
        model="fake", api_key="k", api_base="http://localhost:9999"
    )
    llm_source = (
        '"""Match β_x to 3 m."""\n'
        "def objective(sim_output):\n"
        "    return {'beta_x_match': ((sim_output.result.outgoing.beta_x_m - 3.0) / 3.0) ** 2}\n"
    )

    prompts_seen: list[str] = []

    def _fake_client(**kwargs):
        prompts_seen.append(kwargs["messages"][1]["content"])
        return {"choices": [{"message": {"content": llm_source}}]}

    # First call: memory empty → user prompt has no reuse block.
    p1 = transform_objectives_to_program(
        _reqs(), config, completion_client=_fake_client
    )
    assert p1.name == "llm_generated"
    assert list(tmp_path.glob("*.py"))  # program was saved
    assert "Reusable objective functions" not in prompts_seen[0]

    # Second call: memory populated → user prompt embeds the saved program.
    p2 = transform_objectives_to_program(
        _reqs(), config, completion_client=_fake_client
    )
    assert p2.name == "llm_generated"
    assert "Reusable objective functions" in prompts_seen[1]
    assert "beta_x_match" in prompts_seen[1]
