"""Physics helpers plus the backend-dispatching simulate_design entry point."""

from __future__ import annotations

import math

from .models import (
    BeamInput,
    LatticeDesign,
    SimulationResult,
)

REST_MASS_eV = {
    "proton": 938.272088e6,
    "electron": 0.51099895e6,
    "positron": 0.51099895e6,
}

CHARGE_NUMBER = {
    "proton": 1,
    "electron": -1,
    "positron": 1,
}

_C_GeV_per_T_m = 0.299792458

DEFAULT_NUM_PARTICLES = 2000


class MissingDependencyError(RuntimeError):
    pass


def total_energy_eV(particle: str, kinetic_eV: float) -> float:
    rest = REST_MASS_eV.get(particle)
    if rest is None:
        raise ValueError(f"Unknown particle species: {particle!r}")
    return kinetic_eV + rest


def momentum_eV_over_c(total_energy_eV: float, particle: str) -> float:
    rest = REST_MASS_eV.get(particle)
    if rest is None:
        raise ValueError(f"Unknown particle species: {particle!r}")
    p2 = total_energy_eV * total_energy_eV - rest * rest
    if p2 <= 0:
        raise ValueError(
            f"Total energy {total_energy_eV} eV is at or below rest mass for {particle}"
        )
    return math.sqrt(p2)


def magnetic_rigidity_T_m(total_energy_eV: float, particle: str) -> float:
    q = CHARGE_NUMBER.get(particle)
    if q is None:
        raise ValueError(f"Unknown particle species: {particle!r}")
    p_GeV = momentum_eV_over_c(total_energy_eV, particle) / 1.0e9
    return p_GeV / (_C_GeV_per_T_m * abs(q))


def gradient_to_k1(
    gradient_T_per_m: float, total_energy_eV: float, particle: str
) -> float:
    return gradient_T_per_m / magnetic_rigidity_T_m(total_energy_eV, particle)


def field_to_bend_angle(
    field_T: float, length_m: float, total_energy_eV: float, particle: str
) -> float:
    return field_T * length_m / magnetic_rigidity_T_m(total_energy_eV, particle)


def sextupole_gradient_to_k2(
    gradient2_T_per_m2: float, total_energy_eV: float, particle: str
) -> float:
    return gradient2_T_per_m2 / magnetic_rigidity_T_m(total_energy_eV, particle)


def octupole_gradient_to_k3(
    gradient3_T_per_m3: float, total_energy_eV: float, particle: str
) -> float:
    return gradient3_T_per_m3 / magnetic_rigidity_T_m(total_energy_eV, particle)


def solenoid_field_to_k(field_T: float, total_energy_eV: float, particle: str) -> float:
    return field_T / (2.0 * magnetic_rigidity_T_m(total_energy_eV, particle))


def corrector_field_integral_to_angle(
    field_integral_T_m: float, total_energy_eV: float, particle: str
) -> float:
    return field_integral_T_m / magnetic_rigidity_T_m(total_energy_eV, particle)


def augment_lattice_units(beam: BeamInput, lattice: LatticeDesign) -> LatticeDesign:
    """Fill in whichever of (normalized, physical) magnet strength is missing on each element."""
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    rho = magnetic_rigidity_T_m(total_e, beam.particle)
    new_elements = []
    for el in lattice.elements:
        if el.kind == "quadrupole":
            if el.k1_1_per_m2 is not None and el.gradient_T_per_m is None:
                el = el.model_copy(update={"gradient_T_per_m": el.k1_1_per_m2 * rho})
            elif el.gradient_T_per_m is not None and el.k1_1_per_m2 is None:
                el = el.model_copy(
                    update={
                        "k1_1_per_m2": gradient_to_k1(
                            el.gradient_T_per_m, total_e, beam.particle
                        )
                    }
                )
        elif el.kind == "sextupole":
            if el.k2_1_per_m3 is not None and el.gradient2_T_per_m2 is None:
                el = el.model_copy(update={"gradient2_T_per_m2": el.k2_1_per_m3 * rho})
            elif el.gradient2_T_per_m2 is not None and el.k2_1_per_m3 is None:
                el = el.model_copy(
                    update={
                        "k2_1_per_m3": sextupole_gradient_to_k2(
                            el.gradient2_T_per_m2, total_e, beam.particle
                        )
                    }
                )
        elif el.kind == "dipole":
            length = el.length_m
            if el.bend_angle_rad is not None and el.field_T is None and length > 0:
                el = el.model_copy(update={"field_T": el.bend_angle_rad * rho / length})
            elif el.field_T is not None and el.bend_angle_rad is None:
                el = el.model_copy(
                    update={
                        "bend_angle_rad": field_to_bend_angle(
                            el.field_T, length, total_e, beam.particle
                        )
                    }
                )
        elif el.kind == "octupole":
            if el.k3_1_per_m4 is not None and el.gradient3_T_per_m3 is None:
                el = el.model_copy(update={"gradient3_T_per_m3": el.k3_1_per_m4 * rho})
            elif el.gradient3_T_per_m3 is not None and el.k3_1_per_m4 is None:
                el = el.model_copy(
                    update={
                        "k3_1_per_m4": octupole_gradient_to_k3(
                            el.gradient3_T_per_m3, total_e, beam.particle
                        )
                    }
                )
        elif el.kind == "solenoid":
            if el.k_1_per_m is not None and el.field_T is None:
                el = el.model_copy(update={"field_T": el.k_1_per_m * 2.0 * rho})
            elif el.field_T is not None and el.k_1_per_m is None:
                el = el.model_copy(
                    update={
                        "k_1_per_m": solenoid_field_to_k(
                            el.field_T, total_e, beam.particle
                        )
                    }
                )
        elif el.kind in {"hcor", "vcor"}:
            if el.angle_rad is not None and el.field_integral_T_m is None:
                el = el.model_copy(update={"field_integral_T_m": el.angle_rad * rho})
            elif el.field_integral_T_m is not None and el.angle_rad is None:
                el = el.model_copy(
                    update={
                        "angle_rad": corrector_field_integral_to_angle(
                            el.field_integral_T_m, total_e, beam.particle
                        )
                    }
                )
        new_elements.append(el)
    return lattice.model_copy(update={"elements": new_elements})


def simulate_design(
    beam: BeamInput,
    lattice: LatticeDesign,
    *,
    seed: int = 0,
    num_particles: int = DEFAULT_NUM_PARTICLES,
    backend: str = "cheetah",
    matched: bool = False,
    executor: object = None,
) -> SimulationResult:
    """Track BeamInput through LatticeDesign using the named simulation backend.

    ``matched=True`` requests ring / periodic-solution mode. Only the
    Elegant backend supports it today — Cheetah has no closed-orbit
    finder and will raise ``NotImplementedError``. See
    ``plan/BackendChoice.md`` for the transport-vs-ring policy.

    ``executor`` selects WHERE the simulation runs — an
    :class:`~agentic_accelerator_design.execution.ExecutionBackend`
    (default: ``LocalExecutionBackend``, in-process). See
    ``plan/ExecutionBackend.md`` for the two-axis (simulator × executor)
    taxonomy. ``object`` in the type hint rather than the concrete
    Protocol to keep this module import-cheap; the executor layer imports
    lazily inside ``simulate_design_full``.

    Returns the flat SimulationResult so today's downstream consumers
    (reporter, verification, artifact writer) keep working unchanged.
    Callers that need the backend-native view (segments, SDDS handles)
    use simulate_design_full instead.
    """
    return simulate_design_full(
        beam,
        lattice,
        seed=seed,
        num_particles=num_particles,
        backend=backend,
        matched=matched,
        executor=executor,
    ).result


def simulate_design_full(
    beam: BeamInput,
    lattice: LatticeDesign,
    *,
    seed: int = 0,
    num_particles: int = DEFAULT_NUM_PARTICLES,
    backend: str = "cheetah",
    matched: bool = False,
    executor: object = None,
):
    """Track BeamInput through LatticeDesign and return the backend-native
    SimulationOutput subclass.

    ``matched=True`` requests ring / periodic-solution mode. Only the
    Elegant backend supports it (see ``plan/BackendChoice.md``); the
    Cheetah backend raises ``NotImplementedError`` for matched=True
    because it has no closed-orbit / matched-Twiss solver.

    ``executor`` selects the ExecutionBackend (default: LocalExecutionBackend
    from the ``execution`` package). See ``plan/ExecutionBackend.md``.
    ``None`` resolves at call time to the ``local`` registered backend so
    the default path is one dict lookup + one method call — same cost as
    the pre-executor pipeline.

    Objective functions and any code that wants to reach backend-specific
    handles (Cheetah segment, Elegant SDDS files) call this instead of
    simulate_design and isinstance-narrow the result.
    """
    if executor is None:
        # Lazy import so simulation.py stays cheap to import — the
        # execution package pulls in the SimulationBackend registry.
        from .execution import get_execution_backend

        executor = get_execution_backend("local")

    return executor.submit(
        backend, beam, lattice, seed=seed, num_particles=num_particles, matched=matched
    )
