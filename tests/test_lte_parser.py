"""Tests for the Elegant .lte parser."""

import pytest

from agentic_accelerator_design.ingest import (
    LteParseError,
    parse_lte,
)


def test_parse_minimal_drift_quad_drift_lattice():
    text = """
    D1: DRIF, L=1.0
    Q1: QUAD, L=0.2, K1=1.5
    LATTICE: LINE=(D1, Q1, D1)
    """
    parsed = parse_lte(text)
    assert parsed.warnings == []
    lat = parsed.lattice
    assert lat.name == "LATTICE"
    assert [e.kind for e in lat.elements] == ["drift", "quadrupole", "drift"]
    assert lat.elements[0].length_m == 1.0
    assert lat.elements[1].length_m == 0.2
    assert lat.elements[1].k1_1_per_m2 == 1.5


def test_parser_uppercases_element_type_but_preserves_original_name_case():
    text = """
    myQuad: kquad, L=0.5, K1=1.0
    LINE1: LINE=(myQuad)
    """
    parsed = parse_lte(text)
    assert parsed.lattice.elements[0].name == "myQuad"
    assert parsed.lattice.elements[0].kind == "quadrupole"


def test_parser_strips_comments_and_ignores_bang_prefix():
    text = """
    ! header comment
    D1: DRIF, L=2.0  ! inline comment about the drift
    LINE1: LINE=(D1)
    ! trailing comment
    """
    parsed = parse_lte(text)
    assert parsed.warnings == []
    assert parsed.lattice.elements[0].length_m == 2.0


def test_parser_dipole_maps_hgap_to_full_gap():
    text = """
    B1: CSBEND, L=1.0, ANGLE=0.1, E1=0.05, E2=-0.05, HGAP=0.02, FINT=0.5
    LINE1: LINE=(B1)
    """
    parsed = parse_lte(text)
    dipole = parsed.lattice.elements[0]
    assert dipole.kind == "dipole"
    assert dipole.bend_angle_rad == 0.1
    assert dipole.edge_angle_in_rad == 0.05
    assert dipole.edge_angle_out_rad == -0.05
    # HGAP=0.02 (half) → gap_m=0.04 (full)
    assert dipole.gap_m == pytest.approx(0.04)
    assert dipole.fringe_field_integral == 0.5


def test_parser_expands_sublines_recursively():
    text = """
    D: DRIF, L=1.0
    Q: QUAD, L=0.2, K1=1.0
    CELL: LINE=(D, Q, D)
    RING: LINE=(CELL, CELL, CELL)
    """
    parsed = parse_lte(text)
    assert len(parsed.lattice.elements) == 9
    assert [e.kind for e in parsed.lattice.elements] == [
        "drift",
        "quadrupole",
        "drift",
    ] * 3


def test_parser_handles_multi_line_line_definition_via_unclosed_paren():
    text = """
    D: DRIF, L=1.0
    Q: QUAD, L=0.2, K1=1.0
    LONG: LINE=(D,
                Q,
                D,
                Q,
                D)
    """
    parsed = parse_lte(text)
    assert len(parsed.lattice.elements) == 5


def test_parser_handles_multi_line_via_ampersand_continuation():
    text = """
    D: DRIF, L=1.0
    Q: QUAD, L=0.2, K1=1.0
    LONG: LINE=(D, Q, &
                D, Q, &
                D)
    """
    parsed = parse_lte(text)
    assert len(parsed.lattice.elements) == 5


def test_parser_respects_use_directive():
    text = """
    D: DRIF, L=1.0
    LINE1: LINE=(D, D)
    LINE2: LINE=(D, D, D)
    USE, LINE1
    """
    parsed = parse_lte(text)
    assert parsed.lattice.name == "LINE1"
    assert len(parsed.lattice.elements) == 2


def test_parser_falls_back_to_last_defined_beamline_without_use():
    text = """
    D: DRIF, L=1.0
    FIRST: LINE=(D, D)
    LAST: LINE=(D, D, D)
    """
    parsed = parse_lte(text)
    assert parsed.lattice.name == "LAST"
    assert len(parsed.lattice.elements) == 3


def test_parser_unknown_element_type_falls_back_to_drift_with_warning():
    text = """
    U1: WEIRDMAGNET, L=0.5, MAGIC=42
    LINE1: LINE=(U1)
    """
    parsed = parse_lte(text)
    assert parsed.lattice.elements[0].kind == "drift"
    assert parsed.lattice.elements[0].length_m == 0.5
    assert any("WEIRDMAGNET" in w for w in parsed.warnings)


def test_parser_raises_on_unresolved_element_reference():
    text = """
    D: DRIF, L=1.0
    LINE1: LINE=(D, GHOST)
    """
    with pytest.raises(LteParseError, match="unresolved"):
        parse_lte(text)


def test_parser_raises_on_no_beamline_defined():
    text = """
    D: DRIF, L=1.0
    Q: QUAD, L=0.2, K1=1.0
    """
    with pytest.raises(LteParseError, match="no beamline"):
        parse_lte(text)


def test_parser_raises_on_circular_beamline_reference():
    text = """
    D: DRIF, L=1.0
    A: LINE=(D, B)
    B: LINE=(D, A)
    """
    with pytest.raises(LteParseError, match="circular"):
        parse_lte(text)


def test_parser_reversal_flag_only_warns_for_asymmetric_dipole():
    text = """
    D: DRIF, L=1.0
    BSYM: CSBEND, L=1.0, ANGLE=0.1, E1=0.05, E2=0.05
    BASYM: CSBEND, L=1.0, ANGLE=0.1, E1=0.05, E2=-0.05
    LINE1: LINE=(-BSYM, -BASYM, D)
    """
    parsed = parse_lte(text)
    # Only BASYM should trigger the asymmetric-dipole reversal warning.
    reversal_warnings = [w for w in parsed.warnings if "reversed" in w]
    assert len(reversal_warnings) == 1
    assert "BASYM" in reversal_warnings[0]


def test_parser_semicolon_line_terminator_is_stripped():
    text = """
    D: DRIF, L=1.0;
    LINE1: LINE=(D, D);
    """
    parsed = parse_lte(text)
    assert len(parsed.lattice.elements) == 2


def test_parser_use_directive_accepts_variant_syntaxes():
    for use_line in ("USE, LINE1", "USE = LINE1", "USE LINE1"):
        text = f"""
        D: DRIF, L=1.0
        LINE1: LINE=(D, D)
        {use_line}
        """
        assert parse_lte(text).lattice.name == "LINE1"


def test_parser_use_directive_accepts_quoted_beamline_name():
    """Regression: real Elegant decks often quote the USE argument (e.g.
    `USE,"GUNTOYAGBEND"`). The pre-fix parser only matched `\\w+` and
    rejected quoted names with 'malformed USE directive', which killed
    every real-world lattice file dropped into the UI."""
    for use_line in (
        'USE,"GUNTOYAGBEND"',
        'USE, "GUNTOYAGBEND"',
        'USE = "GUNTOYAGBEND"',
        'USE "GUNTOYAGBEND"',
        "USE, 'GUNTOYAGBEND'",
    ):
        text = f"""
        D: DRIF, L=1.0
        GUNTOYAGBEND: LINE=(D, D)
        {use_line}
        """
        assert parse_lte(text).lattice.name == "GUNTOYAGBEND"


def test_parser_accepts_quoted_element_definition_names():
    """Regression: real Elegant decks (e.g. Argonne ANL LTS) quote element
    names that contain namespace separators like ':' — `"LTS:Q1": QUAD,...`.
    The pre-fix def regex was `^(\\w+):(\\w+)` and silently skipped these
    as 'unrecognized', which then broke every LINE reference to them
    with 'unresolved element'. Both quoted and unquoted defs must work."""
    text = """
    "LTS:Q1": KQUAD, L=0.08, K1=100.0
    "ExitQ1": DRIF, L=0.21
    Q1Q2:    DRIF, L=0.017
    MAIN: LINE=("ExitQ1", "LTS:Q1", Q1Q2)
    USE, "MAIN"
    """
    parsed = parse_lte(text)
    assert parsed.lattice.name == "MAIN"
    assert [e.kind for e in parsed.lattice.elements] == ["drift", "quadrupole", "drift"]
    # Names round-trip in uppercase per the parser's canonicalization.
    assert [e.name for e in parsed.lattice.elements] == ["ExitQ1", "LTS:Q1", "Q1Q2"]


def test_parser_accepts_quoted_beamline_definition_names():
    text = """
    D: DRIF, L=1.0
    "MY:LINE": LINE=(D, D, D)
    USE, "MY:LINE"
    """
    parsed = parse_lte(text)
    assert parsed.lattice.name == "MY:LINE"
    assert len(parsed.lattice.elements) == 3


def test_parser_line_body_accepts_quoted_element_references():
    """LINE=("QF", "D", "QD") — quoted refs should resolve to the same
    element_defs entries as the unquoted definitions."""
    text = """
    QF: KQUAD, L=0.2, K1=1.0
    QD: KQUAD, L=0.2, K1=-1.0
    D:  DRIF,  L=1.0
    RING: LINE=("QF", "D", "QD", "D")
    USE, RING
    """
    parsed = parse_lte(text)
    assert [e.kind for e in parsed.lattice.elements] == [
        "quadrupole",
        "drift",
        "quadrupole",
        "drift",
    ]


def test_parser_use_of_unknown_beamline_raises():
    text = """
    D: DRIF, L=1.0
    LINE1: LINE=(D, D)
    USE, NONEXISTENT
    """
    with pytest.raises(LteParseError, match="NONEXISTENT"):
        parse_lte(text)


def test_selected_nested_line_preserves_hardware_and_overrides_use():
    text = """
    "S:1": SOLE, L=0.2, B=0.25
    H: HKICK, KICK=0.002
    V: VKICK, KICK=-0.001
    "Quad:1": QUADRUPOLE, L=0.1, K1=2
    Source: LINE=("S:1", H, V)
    ThroughQuad: LINE=(Source, "Quad:1")
    USE, Source
    """
    parsed = parse_lte(text, "throughQuad")
    assert not parsed.warnings
    s, h, v, q = parsed.lattice.elements
    assert (s.kind, s.field_T) == ("solenoid", 0.25)
    assert (h.kind, h.angle_rad) == ("hcor", 0.002)
    assert (v.kind, v.angle_rad) == ("vcor", -0.001)
    assert (q.kind, q.name, q.k1_1_per_m2) == ("quadrupole", "Quad:1", 2)
    with pytest.raises(LteParseError, match="Available: Source, ThroughQuad"):
        parse_lte(text, "missing")


def test_cheetah_resolves_elegant_assignments_and_element_inheritance():
    parsed = parse_lte("""
        base_length = 0.1
        Base: QUADRUPOLE, L=base_length, K1=3
        MyQuad: Base, K1=2
        Arm: LINE=(MyQuad)
    """)
    (quad,) = parsed.lattice.elements
    assert (quad.name, quad.kind, quad.length_m, quad.k1_1_per_m2) == (
        "MyQuad",
        "quadrupole",
        0.1,
        2,
    )


def test_solenoid_uses_elegant_normalized_strength_when_nonzero():
    parsed = parse_lte("S: SOLE, L=0.2, KS=-4, B=0.1\nLINE1: LINE=(S)")
    assert parsed.lattice.elements[0].k_1_per_m == -2


def test_rfdf_parser_converts_crest_to_quarter_cycle_and_preserves_tilt():
    import math

    parsed = parse_lte(
        "D: RFDF,L=0.1,VOLTAGE=2000,FREQUENCY=1.3e9,PHASE=0,TILT=0.4,N_KICKS=1\nA: LINE=(D)"
    )
    (element,) = parsed.lattice.elements
    assert parsed.warnings == []
    assert element.kind == "transverse_deflecting_cavity"
    assert element.phase_rad == pytest.approx(math.pi / 2)
    assert element.tilt_rad == pytest.approx(0.4)
    assert element.voltage_V == 2000
