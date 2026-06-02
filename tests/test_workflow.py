import asyncio
from pathlib import Path

from agentic_accelerator_design import workflow
from agentic_accelerator_design.models import DesignRequest, ResultRecord
from agentic_accelerator_design.optimization import build_optimization_spec
from agentic_accelerator_design.simulation import build_simulation_spec


def test_run_v1_demo_writes_artifacts_with_mocked_agents(monkeypatch, tmp_path):
    async def fake_run_with_academy(raw_request, output_dir):
        request = DesignRequest.model_validate(raw_request)
        simulation = build_simulation_spec(request)
        optimization = build_optimization_spec(request)
        result = ResultRecord(
            status="success",
            initial_loss=1.0,
            best_loss=0.25,
            best_parameters={"qf_k1": 2.0, "qd_k1": -2.0},
            final_beta={"beta_x_m": 3.0, "beta_y_m": 3.0},
            history=[
                {
                    "source": "initial",
                    "qf_k1": 2.0,
                    "qd_k1": -2.0,
                    "beta_x_m": 3.0,
                    "beta_y_m": 3.0,
                    "beta_loss": 0.25,
                }
            ],
        )
        return (
            request.model_dump(mode="json"),
            simulation.model_dump(mode="json"),
            optimization.model_dump(mode="json"),
            result.model_dump(mode="json"),
            "# Report\n",
        )

    monkeypatch.setattr(workflow, "_run_with_academy", fake_run_with_academy)

    result = asyncio.run(
        workflow.run_v1_demo(Path("samples/fodo_twiss_beta.yaml"), tmp_path)
    )

    assert result.status == "success"
    assert Path(result.artifacts["result"]).exists()
    assert (
        Path(result.artifacts["report_markdown"])
        .read_text(encoding="utf-8")
        .startswith("# Report")
    )
