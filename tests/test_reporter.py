from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import ResultRecord
from agentic_accelerator_design.reporter import LiteLLMReporter


def test_litellm_reporter_uses_injected_client():
    def fake_completion(**kwargs):
        assert kwargs["model"] == "provider/model"
        assert kwargs["api_key"] == "secret"
        assert kwargs["api_base"] == "https://llm.example.test/v1"
        return {"choices": [{"message": {"content": "# Report\n\nDone."}}]}

    result = ResultRecord(
        status="success",
        initial_loss=1.0,
        best_loss=0.5,
        best_parameters={"qf_k1": 1.0, "qd_k1": -1.0},
        final_beta={"beta_x_m": 3.0, "beta_y_m": 3.0},
    )
    config = LLMRuntimeConfig(
        model="provider/model",
        provider=None,
        api_key="secret",
        api_base="https://llm.example.test/v1",
    )

    report = LiteLLMReporter(fake_completion).generate(result, config)

    assert report.startswith("# Report")
