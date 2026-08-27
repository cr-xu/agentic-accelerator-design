"""Parser for Elegant `.lte` lattice files.

Reads the common subset of the Elegant lattice grammar (element and
beamline definitions, USE directive, subline nesting, `-` reversal,
`!` comments, `&`- or paren-continued lines) into our LatticeDesign
model. Unsupported syntax surfaces as entries on the returned
warnings list rather than silent wrong physics; genuinely broken
input raises LteParseError.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..models import (
    Dipole,
    Drift,
    Element,
    LatticeDesign,
    Marker,
    Monitor,
    Octupole,
    Quadrupole,
    Sextupole,
)


class LteParseError(ValueError):
    """Raised when the .lte input is structurally invalid or ambiguous."""


@dataclass
class ParsedLte:
    """Result of parsing a .lte file — the lattice plus any advisory warnings."""

    lattice: LatticeDesign
    warnings: list[str] = field(default_factory=list)


def parse_lte(text: str) -> ParsedLte:
    """Parse Elegant .lte text into a ParsedLte."""
    warnings: list[str] = []
    lines = _strip_comments_and_join_continuations(text)

    # name (upper) -> (elegant_type_upper, params_dict, original_case_name)
    element_defs: dict[str, tuple[str, dict[str, str], str]] = {}
    # name (upper) -> list of (referenced_name_upper, reversed_flag)
    beamline_defs: dict[str, list[tuple[str, bool]]] = {}
    beamline_order: list[str] = []
    used_beamline: str | None = None

    for line in lines:
        line = line.rstrip(";").strip()
        if not line:
            continue

        # USE directive comes before beamline check so `USE, LATTICE` isn't
        # mistaken for an element named USE.
        if re.match(r"^USE\b", line, re.IGNORECASE):
            used_beamline = _parse_use_directive(line)
            continue

        # Definition-name pattern: either a bare identifier (\w+) or a
        # quoted string ("NAME" / 'NAME'). Real Elegant decks quote names
        # that contain namespace separators like `:` (e.g. "LTS:Q1"),
        # which the bare-identifier regex used to skip as unrecognized,
        # producing "unresolved element" errors downstream.
        _DEF_NAME = r'(?:"([^"]+)"|\'([^\']+)\'|(\w+))'

        line_match = re.match(
            rf"^{_DEF_NAME}\s*:\s*LINE\s*=\s*\((.*)\)\s*$",
            line,
            re.IGNORECASE,
        )
        if line_match:
            original_name = (
                line_match.group(1) or line_match.group(2) or line_match.group(3)
            )
            name_upper = original_name.upper()
            beamline_defs[name_upper] = _parse_line_body(line_match.group(4))
            beamline_order.append(name_upper)
            continue

        elem_match = re.match(rf"^{_DEF_NAME}\s*:\s*(\w+)\s*(?:,(.*))?$", line)
        if elem_match:
            original_name = (
                elem_match.group(1) or elem_match.group(2) or elem_match.group(3)
            )
            elegant_type = elem_match.group(4).upper()
            params_text = elem_match.group(5) or ""
            params = _parse_kv_pairs(params_text)
            element_defs[original_name.upper()] = (
                elegant_type,
                params,
                original_name,
            )
            continue

        warnings.append(f"skipped unrecognized line: {line!r}")

    if used_beamline is not None:
        if used_beamline.upper() not in beamline_defs:
            raise LteParseError(f"USE names unknown beamline: {used_beamline!r}")
        top = used_beamline.upper()
    elif beamline_order:
        top = beamline_order[-1]
    else:
        raise LteParseError("no beamline (LINE=...) found in .lte input")

    flat = _flatten_beamline(top, beamline_defs, seen=frozenset())

    elements: list[Element] = []
    for name_upper, is_reversed in flat:
        if name_upper not in element_defs:
            raise LteParseError(
                f"unresolved element {name_upper!r} referenced in beamline {top!r}"
            )
        elegant_type, params, original_name = element_defs[name_upper]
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
            name=top,
            description=f"parsed from .lte (top beamline: {top})",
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


_ELEMENT_FACTORIES = {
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


def _parse_kv_pairs(text: str) -> dict[str, str]:
    """Turn `k1=v1, k2=v2` into {"K1": "v1", "K2": "v2"} (keys uppercased)."""
    out: dict[str, str] = {}
    for chunk in _split_top_level(text, ","):
        chunk = chunk.strip()
        if "=" not in chunk:
            continue
        k, v = chunk.split("=", 1)
        out[k.strip().upper()] = v.strip().strip('"')
    return out


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split on `sep` only at parenthesis depth 0 — protects nested (a, b)."""
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf))
    return out


def _parse_line_body(body: str) -> list[tuple[str, bool]]:
    """Parse a `LINE=(a, -b, "subline")` body into [(name_upper, reversed), ...].
    Element and subline names may be quoted; quotes are stripped before
    the caller's uppercase lookup so `"QF"` and `QF` collide correctly."""
    tokens: list[tuple[str, bool]] = []
    for raw in _split_top_level(body, ","):
        tok = raw.strip()
        if not tok:
            continue
        is_reversed = tok.startswith("-")
        if is_reversed:
            tok = tok[1:].strip()
        # Strip surrounding quotes (single or double) so quoted refs
        # match the unquoted definitions in element_defs / beamline_defs.
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
            tok = tok[1:-1]
        tokens.append((tok.upper(), is_reversed))
    return tokens


def _flatten_beamline(
    name: str,
    beamline_defs: dict[str, list[tuple[str, bool]]],
    seen: frozenset[str],
) -> list[tuple[str, bool]]:
    """Recursively expand subline references into a flat element sequence."""
    if name in seen:
        raise LteParseError(f"circular reference to beamline {name!r}")
    seen = seen | {name}
    out: list[tuple[str, bool]] = []
    for tok_name, tok_reversed in beamline_defs.get(name, []):
        if tok_name in beamline_defs:
            sub = _flatten_beamline(tok_name, beamline_defs, seen)
            if tok_reversed:
                # Reversing a subline reverses element order and flips each
                # element's own reversal flag — physics reversal is on the
                # element, not the container.
                sub = list(reversed([(n, not r) for n, r in sub]))
            out.extend(sub)
        else:
            out.append((tok_name, tok_reversed))
    return out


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
