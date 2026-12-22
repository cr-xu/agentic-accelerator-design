"""Registry-mechanics tests. Backend-specific behavior lives elsewhere."""

import pytest

from agentic_accelerator_design.models import SimulationResult
from agentic_accelerator_design.simulation_backends import (
    SimulationBackend,
    get_backend,
    list_backends,
    register_backend,
    unregister_backend,
)


class _StubBackend:
    """Minimal SimulationBackend impl exercised only by these tests."""

    name = "stub-for-tests"

    def is_available(self) -> tuple[bool, str]:
        return True, ""

    def supported_kinds(self) -> set[str]:
        return {"drift"}

    def simulate(self, beam, lattice, *, seed, num_particles) -> SimulationResult:
        raise NotImplementedError


@pytest.fixture(autouse=True)
def _cleanup_stub():
    yield
    unregister_backend("stub-for-tests")


def test_get_backend_raises_on_unknown_name():
    with pytest.raises(ValueError, match="Unknown simulation backend"):
        get_backend("this-backend-does-not-exist")


def test_register_then_get_roundtrip():
    stub = _StubBackend()
    register_backend(stub)
    assert get_backend("stub-for-tests") is stub


def test_list_backends_includes_registered_and_sorted():
    register_backend(_StubBackend())
    names = list_backends()
    assert "stub-for-tests" in names
    assert names == sorted(names)


def test_unregister_is_idempotent():
    unregister_backend("never-existed")
    register_backend(_StubBackend())
    unregister_backend("stub-for-tests")
    with pytest.raises(ValueError):
        get_backend("stub-for-tests")


def test_reregister_overrides_earlier():
    first = _StubBackend()
    second = _StubBackend()
    register_backend(first)
    register_backend(second)
    assert get_backend("stub-for-tests") is second


def test_stub_satisfies_protocol_at_runtime():
    assert isinstance(_StubBackend(), SimulationBackend)
