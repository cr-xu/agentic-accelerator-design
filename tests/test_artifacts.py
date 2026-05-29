from agentic_accelerator_design.artifacts import write_run_artifacts
from agentic_accelerator_design.config import load_request_yaml
from agentic_accelerator_design.models import DesignRequest, ResultRecord
from agentic_accelerator_design.optimization import build_optimization_spec
from agentic_accelerator_design.simulation import build_simulation_spec


def test_write_run_artifacts_creates_expected_files(tmp_path):
    raw = load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    request = DesignRequest.model_validate(raw)
    simulation = build_simulation_spec(request)
    optimization = build_optimization_spec(request)
    result = ResultRecord(
        status="success",
        history=[
            {
                "source": "initial",
                "qf_k1": 2.0,
                "qd_k1": -2.0,
                "beta_x_m": 3.0,
                "beta_y_m": 3.0,
                "beta_loss": 0.0,
            }
        ],
    )

    final = write_run_artifacts(
        tmp_path,
        raw,
        request,
        simulation,
        optimization,
        result,
        "# Report\n",
    )

    for path in final.artifacts.values():
        assert __import__("pathlib").Path(path).exists()
