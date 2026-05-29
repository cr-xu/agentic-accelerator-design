from agentic_accelerator_design.config import load_request_yaml
from agentic_accelerator_design.models import DesignRequest, RunSpec
from agentic_accelerator_design.optimization import build_optimization_spec
from agentic_accelerator_design.simulation import build_simulation_spec


def test_xopt_config_contains_two_variables_and_loss_objective():
    request = DesignRequest.model_validate(
        load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    )

    spec = build_optimization_spec(request)

    assert spec.generator["name"] == "expected_improvement"
    assert spec.vocs["variables"] == {"qf_k1": [0.0, 8.0], "qd_k1": [-8.0, 0.0]}
    assert spec.vocs["objectives"] == {"beta_loss": "MINIMIZE"}


def test_run_spec_bundles_local_execution_inputs():
    request = DesignRequest.model_validate(
        load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    )

    run_spec = RunSpec(
        request=request,
        simulation=build_simulation_spec(request),
        optimization=build_optimization_spec(request),
    )

    assert run_spec.backend == "academy_local"
