"""Supported lattice template registry for the agentic accelerator design pipeline."""

from __future__ import annotations

from typing import Any

TEMPLATE_REGISTRY: dict[str, dict[str, Any]] = {
    "fixed_fodo": {
        "description": (
            "Fixed FODO cell: alternating focusing (QF) and defocusing (QD) "
            "quadrupoles separated by drift spaces. Two optimisation variables: "
            "qf_k1 (focusing strength, m⁻²) and qd_k1 (defocusing strength, m⁻²). "
            "Layout: D1 – QF – D2 – QD – D3."
        ),
        "element_sequence": [
            {"type": "Drift", "name": "D1", "param": "drift_length_m"},
            {
                "type": "Quadrupole",
                "name": "QF",
                "param": "quadrupole_length_m",
                "variable": "qf_k1",
            },
            {"type": "Drift", "name": "D2", "param": "drift_length_m"},
            {
                "type": "Quadrupole",
                "name": "QD",
                "param": "quadrupole_length_m",
                "variable": "qd_k1",
            },
            {"type": "Drift", "name": "D3", "param": "final_drift_length_m"},
        ],
        "variables": ["qf_k1", "qd_k1"],
        "variable_polarities": {
            "qf_k1": "positive",
            "qd_k1": "negative",
        },
        "observables": ["beta_x_m", "beta_y_m"],
        "objectives": ["beta_loss"],
        "geometry_bounds": {
            "min_drift_length_m": 0.05,
            "max_drift_length_m": 20.0,
            "min_quad_length_m": 0.02,
            "max_quad_length_m": 3.0,
        },
        "strength_bounds": {
            "min_k1_magnitude": 0.0,
            "max_k1_magnitude": 30.0,
        },
        "beam_bounds": {
            "min_energy_eV": 1e4,
            "max_energy_eV": 1e13,
            "min_beta_m": 0.01,
            "max_beta_m": 1000.0,
            "min_emittance_m_rad": 1e-12,
            "max_emittance_m_rad": 1e-2,
        },
    },
}


def get_template(name: str) -> dict[str, Any]:
    """Return template metadata or raise ValueError for unsupported templates."""

    if name not in TEMPLATE_REGISTRY:
        raise ValueError(
            f"Template {name!r} is not supported. "
            f"Supported templates: {sorted(TEMPLATE_REGISTRY)}"
        )
    return TEMPLATE_REGISTRY[name]


def supported_templates() -> list[str]:
    """Return sorted list of supported template names."""

    return sorted(TEMPLATE_REGISTRY)


def template_description_for_llm() -> str:
    """Return a human-readable description of the template registry for LLM prompts."""

    lines = ["Supported lattice templates:"]
    for name, meta in TEMPLATE_REGISTRY.items():
        lines.append(f"\n  {name}:")
        lines.append(f"    {meta['description']}")
        bounds = meta["geometry_bounds"]
        lines.append(
            f"    Geometry bounds: drift {bounds['min_drift_length_m']}–"
            f"{bounds['max_drift_length_m']} m, "
            f"quad {bounds['min_quad_length_m']}–{bounds['max_quad_length_m']} m."
        )
        sb = meta["strength_bounds"]
        lines.append(f"    Strength bounds: |k1| ≤ {sb['max_k1_magnitude']} m⁻².")
    return "\n".join(lines)
