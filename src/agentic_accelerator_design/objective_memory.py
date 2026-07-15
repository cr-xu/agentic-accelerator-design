"""Filesystem-backed library of previously written ObjectiveProgram source files.

The transform prompt embeds the top-K memory entries as reuse examples so
the LLM can copy an existing objective verbatim (or adapt one) instead of
writing fresh Python every run. After a successful LLM transform, the new
program's source is saved next to the others.

Deliberately unstructured:
- Directory of ``<slug>-<sourcehash>.py`` files, nothing else.
- No JSON schema, no CLI, no REST endpoints — curation is ``mv`` / ``rm`` /
  a text editor.
- Duplicate-safe: filename includes an 8-char hash of the source, so
  writing the same program twice is a no-op (the second write goes to the
  same path).
- Per-project by default (``./.aad-objectives/``) so proprietary source
  doesn't leak across unrelated repos; ``$AAD_OBJECTIVE_MEMORY_DIR``
  overrides for centralized libraries.

Called from :func:`transform_objectives_to_program`; nothing else needs
to know about this module.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# When the top-K files together exceed this many chars, we stop adding
# more so the transform prompt doesn't balloon a small LLM into a
# multi-thousand-token embarrassment.
_MEMORY_PROMPT_CHAR_BUDGET = 4000

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def memory_dir() -> Path:
    """Resolve the memory directory. ``$AAD_OBJECTIVE_MEMORY_DIR`` wins;
    otherwise ``./.aad-objectives`` in the current working directory.
    Callers should not assume this path exists — :func:`save_program`
    creates it on demand, and :func:`load_memory` returns [] on missing."""
    override = os.environ.get("AAD_OBJECTIVE_MEMORY_DIR")
    if override:
        return Path(override).expanduser()
    return Path.cwd() / ".aad-objectives"


@dataclass(frozen=True)
class MemoryEntry:
    """One file in the memory library — path + parsed metadata."""

    path: Path
    name: str
    source: str


def _slug(name: str) -> str:
    """Turn an arbitrary program name into a safe filename fragment."""
    lower = name.lower().strip()
    slugged = _SLUG_RE.sub("-", lower).strip("-")
    return slugged or "program"


def _source_hash(source: str) -> str:
    """8-char hex digest of the source — short enough to eyeball, long
    enough to make same-name / different-source collisions astronomically
    unlikely for a per-project memory."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:8]


def save_program(name: str, source: str, target_dir: Path | None = None) -> Path:
    """Write source to ``<slug>-<hash>.py`` in the memory dir. Same
    (name, source) pair produces the same filename, so re-saving is a
    no-op — the returned path lets callers annotate the run with which
    library entry they used or created."""
    directory = target_dir or memory_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_slug(name)}-{_source_hash(source)}.py"
    if not path.exists():
        path.write_text(source, encoding="utf-8")
    return path


def load_memory(source_dir: Path | None = None) -> list[MemoryEntry]:
    """Enumerate the memory library. Silently skips files that don't
    parse as Python or don't define a top-level ``objective`` function —
    the library is a scratchpad users can edit by hand, and one broken
    file shouldn't poison every subsequent transform."""
    directory = source_dir or memory_dir()
    if not directory.is_dir():
        return []
    entries: list[MemoryEntry] = []
    for path in sorted(directory.glob("*.py")):
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("skipping unreadable memory file %s: %s", path, exc)
            continue
        if "def objective(" not in source:
            continue
        entries.append(
            MemoryEntry(path=path, name=path.stem, source=source)
        )
    return entries


def format_memory_for_prompt(
    entries: list[MemoryEntry], budget: int = _MEMORY_PROMPT_CHAR_BUDGET
) -> str:
    """Turn a memory list into a prompt-embeddable block. Cuts off once
    the accumulated size exceeds ``budget`` so the transform prompt stays
    bounded regardless of how many files accumulate. Returns empty string
    when the library is empty (caller can conditionally include the
    section header)."""
    if not entries:
        return ""
    parts: list[str] = [
        "Reusable objective functions written on previous runs — copy verbatim "
        "if one matches this run's intent, or adapt one instead of writing "
        "from scratch:"
    ]
    used = 0
    for entry in entries:
        header = f"# --- {entry.name}\n"
        chunk = header + entry.source
        if used and used + len(chunk) > budget:
            break
        parts.append(chunk)
        used += len(chunk)
    return "\n\n".join(parts)
