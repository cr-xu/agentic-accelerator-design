"""Adapt Cheetah's parsed Elegant definitions to the framework's LatticeDesign."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ..models import (
    Dipole,
    Drift,
    Element,
    HorizontalCorrector,
    LatticeDesign,
    Marker,
    Monitor,
    Octupole,
    Quadrupole,
    Sextupole,
    Solenoid,
    TransverseDeflectingCavity,
    VerticalCorrector,
)


class LteParseError(ValueError):
    """Raised when the .lte input is structurally invalid or ambiguous."""


@dataclass
class ParsedLte:
    """Result of parsing a .lte file — the lattice plus any advisory warnings."""

    lattice: LatticeDesign
    warnings: list[str] = field(default_factory=list)


def _definitions(text: str):
    from cheetah.converters.utils.fortran_namelist import parse_lines

    # Cheetah expects lower-case logical lines. Keep the display names because
    # optimizer knobs use the original element spelling as their identifiers.
    lines = []
    names = {}
    used = None
    for line in _strip_comments_and_join_continuations(text):
        for statement in line.replace("'", '"').split(";"):
            statement = statement.strip()
            if re.match(r"^USE\b", statement, re.IGNORECASE):
                used = _parse_use_directive(statement)
                continue
            match = re.match(r'^("[^"]+"|[\w.-]+)\s*:', statement)
            if match:
                name = match[1].strip('"')
                names[name.lower()] = name
            lines.append(statement.lower())
    try:
        context = parse_lines(lines)
    except (ValueError, SyntaxError, ArithmeticError, KeyError, IndexError) as exc:
        raise LteParseError(
            f"Cheetah could not parse the Elegant lattice: {exc}"
        ) from exc
    beamlines = [
        name for key, name in names.items() if isinstance(context.get(key), list)
    ]
    return context, names, beamlines, used


def lattice_lines(text: str) -> tuple[list[str], str | None]:
    """List selectable lines and the unambiguous default, if any."""
    _, _, lines, used = _definitions(text)
    return lines, used or (lines[0] if len(lines) == 1 else None)


def parse_lte(text: str, line_name: str | None = None) -> ParsedLte:
    """Expand the selected line, otherwise honor USE or the final definition."""
    context, names, lines, used = _definitions(text)
    if not lines:
        raise LteParseError("no beamline (LINE=...) found in .lte input")
    selected = line_name or used or lines[-1]
    top = selected.lower()
    if not isinstance(context.get(top), list):
        raise LteParseError(
            f"unknown beamline {selected!r}. Available: {', '.join(lines)}"
        )
    warnings = []
    elements: list[Element] = []
    for key, is_reversed in _flatten_beamline(top, context, frozenset()):
        entry = context.get(key)
        if not isinstance(entry, dict) or "element_type" not in entry:
            raise LteParseError(
                f"unresolved element {key!r} referenced in beamline {top!r}"
            )
        original_name = names[key]
        elegant_type = entry["element_type"].upper()
        params = {field.upper(): value for field, value in entry.items()}
        factory = _ELEMENT_FACTORIES.get(elegant_type)
        if factory is None:
            warnings.append(
                f"unsupported element type {elegant_type!r} for {original_name!r}; "
                f"substituted DRIF of length "
                f"{_get_float(params, 'L', 0.0):.6g} m."
            )
            elements.append(
                Drift(name=original_name, length_m=_get_float(params, "L", 0.0))
            )
            continue

        el, warn = factory(original_name, params)
        elements.append(el)
        if warn:
            warnings.append(warn)
        # Asymmetric dipoles under reversal would need E1/E2 swap to be
        # correct; we don't reverse today so flag it for the user.
        if is_reversed and _is_asymmetric_dipole(el):
            warnings.append(
                f"element {original_name!r} appears reversed in beamline "
                f"{top!r}; edge angles E1/E2 were not swapped."
            )

    return ParsedLte(
        lattice=LatticeDesign(
            name=top.upper(),
            description=f"parsed from .lte (top beamline: {top.upper()})",
            elements=elements,
        ),
        warnings=warnings,
    )


# ---------- element factories ----------


def _make_drift(name: str, params: dict[str, str]):
    return Drift(name=name, length_m=_get_float(params, "L", 0.0)), None


def _make_quad(name: str, params: dict[str, str]):
    return (
        Quadrupole(
            name=name,
            length_m=_get_float(params, "L", 0.0),
            k1_1_per_m2=_get_float(params, "K1", 0.0),
        ),
        None,
    )


def _make_sext(name: str, params: dict[str, str]):
    return (
        Sextupole(
            name=name,
            length_m=_get_float(params, "L", 0.0),
            k2_1_per_m3=_get_float(params, "K2", 0.0),
        ),
        None,
    )


def _make_oct(name: str, params: dict[str, str]):
    return (
        Octupole(
            name=name,
            length_m=_get_float(params, "L", 0.0),
            k3_1_per_m4=_get_float(params, "K3", 0.0),
        ),
        None,
    )


def _make_dipole(name: str, params: dict[str, str]):
    # Elegant HGAP is the half-gap; our gap_m is the full gap → ×2.
    return (
        Dipole(
            name=name,
            length_m=_get_float(params, "L", 0.0),
            bend_angle_rad=_get_float(params, "ANGLE", 0.0),
            edge_angle_in_rad=_get_float(params, "E1", 0.0),
            edge_angle_out_rad=_get_float(params, "E2", 0.0),
            gap_m=_get_float(params, "HGAP", 0.0) * 2.0,
            fringe_field_integral=_get_float(params, "FINT", 0.0),
        ),
        None,
    )


def _make_monitor(name: str, params: dict[str, str]):
    return Monitor(name=name, length_m=_get_float(params, "L", 0.0)), None


def _make_marker(name: str, params: dict[str, str]):
    return Marker(name=name, length_m=0.0), None


def _make_solenoid(name: str, params: dict[str, str]):
    # Elegant uses KS/2 in its transfer matrix; a nonzero KS overrides B.
    ks = _get_float(params, "KS", 0.0)
    strength = (
        {"k_1_per_m": ks / 2} if ks else {"field_T": _get_float(params, "B", 0.0)}
    )
    return Solenoid(name=name, length_m=_get_float(params, "L", 0.0), **strength), None


def _make_rfdf(name: str, params: dict):
    # Elegant cos(phi + omega*t) = Cheetah sin(pi/2 - phi - omega*t).
    cavity = TransverseDeflectingCavity(
        name=name,
        length_m=_get_float(params, "L", 0.0),
        voltage_V=_get_float(params, "VOLTAGE", 0.0),
        frequency_Hz=_get_float(params, "FREQUENCY", 2856e6),
        phase_rad=math.radians(90.0 - _get_float(params, "PHASE", 0.0)),
        tilt_rad=_get_float(params, "TILT", 0.0),
    )
    extra = sorted(
        params.keys()
        - {"ELEMENT_TYPE", "L", "VOLTAGE", "FREQUENCY", "PHASE", "TILT", "N_KICKS"}
    )
    warnings = []
    if extra:
        warnings.append(f"{name}: unmodeled RFDF properties: {', '.join(extra)}.")
    if _get_float(params, "N_KICKS", 0) != 1:
        warnings.append(f"{name}: using a single centered RF deflection kick.")
    return cavity, " ".join(warnings) or None


def _make_kicker(cls, name, params):
    return (
        cls(
            name=name,
            length_m=_get_float(params, "L", 0.0),
            angle_rad=_get_float(params, "KICK", 0.0),
        ),
        None,
    )


_ELEMENT_FACTORIES = {
    "RFDF": _make_rfdf,
    "QUADRUPOLE": _make_quad,
    "SOLE": _make_solenoid,
    "HKICK": lambda n, p: _make_kicker(HorizontalCorrector, n, p),
    "VKICK": lambda n, p: _make_kicker(VerticalCorrector, n, p),
    "DRIF": _make_drift,
    "DRIFT": _make_drift,
    "EDRIFT": _make_drift,
    "QUAD": _make_quad,
    "KQUAD": _make_quad,
    "SEXT": _make_sext,
    "KSEXT": _make_sext,
    "OCT": _make_oct,
    "OCTU": _make_oct,
    "KOCT": _make_oct,
    "SBEN": _make_dipole,
    "SBEND": _make_dipole,
    "CSBEND": _make_dipole,
    "CCBEND": _make_dipole,
    "RBEN": _make_dipole,
    "RBEND": _make_dipole,
    "MONI": _make_monitor,
    "MONITOR": _make_monitor,
    "HMONITOR": _make_monitor,
    "VMONITOR": _make_monitor,
    "MARK": _make_marker,
    "MARKER": _make_marker,
}


# ---------- helpers ----------


def _strip_comments_and_join_continuations(text: str) -> list[str]:
    """Remove `! ... EOL` comments and join lines with `&` continuation or
    unclosed parentheses into single logical lines."""
    joined: list[str] = []
    buf = ""
    paren_depth = 0
    for raw_line in text.splitlines():
        no_comment = re.sub(r"!.*$", "", raw_line).rstrip()
        if no_comment.endswith("&"):
            buf += no_comment[:-1] + " "
            continue
        buf += no_comment
        paren_depth += no_comment.count("(") - no_comment.count(")")
        if paren_depth > 0:
            buf += " "
            continue
        if buf.strip():
            joined.append(buf.strip())
        buf = ""
        paren_depth = 0
    if buf.strip():
        joined.append(buf.strip())
    return joined


def _flatten_beamline(name: str, context: dict, seen: frozenset[str]):
    """Expand Cheetah's named references in traversal order, preserving reversal."""
    if name in seen:
        raise LteParseError(f"circular reference to beamline {name!r}")
    flat = []
    for ref in context[name]:
        key = ref.removeprefix("-").strip('"')
        reversed_ref = ref.startswith("-")
        if isinstance(context.get(key), list):
            members = _flatten_beamline(key, context, seen | {name})
            if reversed_ref:
                members = [(n, not rev) for n, rev in reversed(members)]
            flat.extend(members)
        else:
            flat.append((key, reversed_ref))
    return flat


def _parse_use_directive(line: str) -> str:
    """Accept `USE, xxxx`, `USE = xxxx`, `USE xxxx`, and any of those with
    the beamline name quoted (`USE,"NAME"`). Elegant lets the name be
    quoted; the parser used to reject that with `malformed USE directive`.
    Quotes are stripped before return so the caller's uppercase lookup
    against beamline_defs matches.
    """
    # Match: USE [,|=| ] optional-quote NAME optional-quote
    m = re.match(
        r'^USE\s*(?:[,=]\s*|\s+)("([^"]+)"|\'([^\']+)\'|(\w+))\s*$',
        line,
        re.IGNORECASE,
    )
    if m:
        return m.group(2) or m.group(3) or m.group(4)
    raise LteParseError(f"malformed USE directive: {line!r}")


def _get_float(params: dict[str, str], key: str, default: float) -> float:
    """Coerce params[key] to float, else return default (expressions skip silently)."""
    raw = params.get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _is_asymmetric_dipole(el: Element) -> bool:
    return el.kind == "dipole" and float(el.edge_angle_in_rad) != float(
        el.edge_angle_out_rad
    )
