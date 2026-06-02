"""Local web server for the Agentic Accelerator Design dashboard.

Starts with:  aad serve --port 8080 --runs-dir runs/

Architecture
------------
* ThreadingHTTPServer (stdlib) handles concurrent SSE + API requests.
* A single global PipelineState holds the active run's event queue and
  threading primitives.
* GET /api/events is a Server-Sent Events (SSE) stream that the browser
  subscribes to for real-time updates.
* POST /api/start-design launches the pipeline in a background thread.
* POST /api/confirm unblocks the requirement-confirmation gate.
* POST /api/simulate / /api/profile run Cheetah for interactive queries.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any
from urllib.parse import urlparse

STATIC_DIR = Path(__file__).parent / "static"


# ---------------------------------------------------------------------------
# Global pipeline state (single active run)
# ---------------------------------------------------------------------------


class PipelineState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.event_queue: queue.Queue[dict | None] = queue.Queue()
        self._confirm_event = threading.Event()
        self._confirm_value: bool = False
        self.active: bool = False
        self.runs_dir: Path = Path("runs")

    def reset(self) -> None:
        with self._lock:
            # Drain old queue
            while not self.event_queue.empty():
                try:
                    self.event_queue.get_nowait()
                except queue.Empty:
                    break
            self._confirm_event.clear()
            self._confirm_value = False
            self.active = True

    def emit(self, event_type: str, data: Any = None) -> None:
        self.event_queue.put({"type": event_type, "data": data})

    def confirm(self, ok: bool) -> None:
        self._confirm_value = ok
        self._confirm_event.set()

    def wait_for_confirm(self, timeout: float = 300.0) -> bool:
        self._confirm_event.wait(timeout=timeout)
        return self._confirm_value

    def finish(self) -> None:
        with self._lock:
            self.active = False
        self.event_queue.put(None)  # sentinel to close SSE stream


_state = PipelineState()


# ---------------------------------------------------------------------------
# Pipeline runner (runs in a background thread)
# ---------------------------------------------------------------------------


def _run_pipeline(prompt: str, output_dir: Path) -> None:
    """Execute the full interactive design pipeline with SSE event emission."""

    _state.emit("AGENT_START", {"agent": "RequirementParser"})

    try:
        # We run the async Academy workflow in a new event loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_pipeline_async(prompt, output_dir))
        finally:
            loop.close()
    except Exception as exc:
        _state.emit("PIPELINE_ERROR", {"message": str(exc)})
    finally:
        _state.finish()


async def _pipeline_async(prompt: str, output_dir: Path) -> None:
    """Async inner pipeline — mirrors run_interactive_design but emits SSE events."""

    from .agents import (
        DesignPlannerAgent,
        LLMReporterAgent,
        OptimizationConfigLLMAgent,
        OptimizationRunnerAgent,
        RequirementParserAgent,
        SimulationBuilderAgent,
    )
    from .artifacts import write_design_pipeline_artifacts
    from .models import (
        DesignRequest,
        LatticeDesignTemplate,
        OptimizationSpec,
        ParsedRequirements,
        ResultRecord,
        RunSpec,
        SimulationSpec,
        design_request_from_pipeline,
    )
    from .optimization import XoptRunner
    from .simulation import FodoSimulation
    from .validators import PipelineValidationError, ValidationPipeline

    pipeline = ValidationPipeline()

    try:
        from academy.exchange.local import LocalExchangeFactory
        from academy.handle import exchange_context
        from academy.manager import Manager
    except ImportError as exc:
        raise RuntimeError(
            "Academy workflow requires `academy-py`; run `uv sync`."
        ) from exc

    manager = await Manager.from_exchange_factory(LocalExchangeFactory())
    exchange_token = exchange_context.set(manager.exchange_client)
    try:
        # Launch agents
        parser = await manager.launch(RequirementParserAgent, name="req-parser")
        planner = await manager.launch(DesignPlannerAgent, name="design-planner")
        sim_builder = await manager.launch(SimulationBuilderAgent, name="sim-builder")
        opt_config = await manager.launch(
            OptimizationConfigLLMAgent, name="opt-config-llm"
        )
        reporter = await manager.launch(LLMReporterAgent, name="llm-reporter")

        # Step 1 — Parse requirements
        requirements_data = await parser.action("parse", prompt)
        requirements = pipeline.validate_requirements(requirements_data)
        _state.emit("AGENT_DONE", {"agent": "RequirementParser"})
        _state.emit("REQUIREMENTS", {"data": requirements_data})

        # Step 2 — Wait for user confirmation
        _state.emit("AGENT_START", {"agent": "UserConfirmation"})
        confirmed = _state.wait_for_confirm(timeout=300.0)
        if not confirmed:
            _state.emit("PIPELINE_ERROR", {"message": "User rejected requirements."})
            return
        _state.emit("AGENT_DONE", {"agent": "UserConfirmation"})

        # Step 3 — Design planner
        _state.emit("AGENT_START", {"agent": "DesignPlanner"})
        design_data = await planner.action("plan", requirements_data)
        design = pipeline.validate_design(design_data, requirements)
        _state.emit("AGENT_DONE", {"agent": "DesignPlanner"})
        _state.emit("DESIGN_READY", {"data": design_data})

        # Step 4 — Simulation builder
        _state.emit("AGENT_START", {"agent": "SimulationBuilder"})
        simulation_data = await sim_builder.action(
            "build", requirements_data, design_data
        )
        simulation = SimulationSpec.model_validate(simulation_data)
        _state.emit("AGENT_DONE", {"agent": "SimulationBuilder"})
        _state.emit("SIM_READY", {"data": simulation_data})

        # Build DesignRequest
        design_request = design_request_from_pipeline(requirements, design)
        pipeline.validate_design_request(design_request)

        # Step 5 — Optimization config
        _state.emit("AGENT_START", {"agent": "OptimizationConfig"})
        opt_data = await opt_config.action("build", requirements_data, design_data)
        optimization = OptimizationSpec.model_validate(opt_data)
        pipeline.validate_optimization(optimization, design_request)
        _state.emit("AGENT_DONE", {"agent": "OptimizationConfig"})
        _state.emit("OPT_CONFIG_READY", {"data": opt_data})

        # Execution validator
        run_spec = RunSpec(
            backend="academy_local",
            request=design_request,
            simulation=simulation,
            optimization=optimization,
        )
        pipeline.validate_execution(run_spec, output_dir)

        # Step 6 — Run Bayesian optimization with streaming
        _state.emit("AGENT_START", {"agent": "Optimizer"})
        best_loss_so_far = float("inf")
        eval_n = [0]

        def on_eval(record: dict) -> None:
            eval_n[0] += 1
            nonlocal best_loss_so_far
            loss = float(record.get("beta_loss", record.get("beta_loss", 1e9)))
            is_best = loss < best_loss_so_far
            if is_best:
                best_loss_so_far = loss
            _state.emit(
                "EVAL",
                {
                    "n": eval_n[0],
                    "qf_k1": record.get("qf_k1"),
                    "qd_k1": record.get("qd_k1"),
                    "beta_x": record.get("beta_x_m"),
                    "beta_y": record.get("beta_y_m"),
                    "loss": loss,
                    "phase": record.get("phase", "initial"),
                    "is_best": is_best,
                },
            )

        fodo_sim = FodoSimulation(design_request)
        result = XoptRunner().run(
            design_request, fodo_sim, optimization, on_evaluation=on_eval
        )
        pipeline.validate_result(result, design_request)
        _state.emit("AGENT_DONE", {"agent": "Optimizer"})

        # Step 7 — Report
        _state.emit("AGENT_START", {"agent": "Reporter"})
        report = await reporter.action("report", result.model_dump(mode="json"))
        _state.emit("AGENT_DONE", {"agent": "Reporter"})

        # Write artifacts
        final = write_design_pipeline_artifacts(
            output_dir=output_dir,
            requirements=requirements,
            design=design,
            simulation_spec=simulation,
            optimization_spec=optimization,
            design_request=design_request,
            result=result,
            report_markdown=report,
        )

        _state.emit(
            "PIPELINE_DONE",
            {
                "result": final.model_dump(mode="json"),
                "report_md": report,
                "run_id": output_dir.name,
            },
        )

    finally:
        try:
            await manager.close()
        finally:
            exchange_context.reset(exchange_token)


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


def _make_handler(runs_dir: Path):
    class AcceleratorHandler(BaseHTTPRequestHandler):
        _runs_dir = runs_dir

        # ------------------------------------------------------------------
        # Routing
        # ------------------------------------------------------------------

        def do_OPTIONS(self):
            self.send_response(200)
            self._cors()
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._serve_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            elif path == "/api/events":
                self._sse_stream()
            elif path == "/api/runs":
                self._json(self._list_runs())
            elif path.startswith("/api/run/"):
                run_id = path[len("/api/run/") :]
                self._json(self._get_run(run_id))
            else:
                self._not_found()

        def do_POST(self):
            path = urlparse(self.path).path
            body = self._read_body()
            if path == "/api/start-design":
                self._json(self._start_design(body))
            elif path == "/api/confirm":
                self._json(self._confirm(body))
            elif path == "/api/simulate":
                self._json(self._simulate(body))
            elif path == "/api/profile":
                self._json(self._compute_profile(body))
            else:
                self._not_found()

        # ------------------------------------------------------------------
        # SSE stream
        # ------------------------------------------------------------------

        def _sse_stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self._cors()
            self.end_headers()

            try:
                while True:
                    try:
                        event = _state.event_queue.get(timeout=15)
                    except queue.Empty:
                        # Keep-alive heartbeat
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                        continue

                    if event is None:
                        # Pipeline finished — send done sentinel
                        self.wfile.write(b"event: STREAM_END\ndata: {}\n\n")
                        self.wfile.flush()
                        break

                    payload = json.dumps(event.get("data") or {}, default=str)
                    event_type = event["type"].encode()
                    self.wfile.write(
                        b"event: " + event_type + b"\n"
                        b"data: " + payload.encode() + b"\n\n"
                    )
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        # ------------------------------------------------------------------
        # API handlers
        # ------------------------------------------------------------------

        def _start_design(self, body: dict) -> dict:
            prompt = body.get("prompt", "").strip()
            if not prompt:
                return {"error": "prompt is required"}
            if _state.active:
                return {"error": "A pipeline is already running"}

            run_id = f"run-{int(time.time())}"
            output_dir = self._runs_dir / run_id

            _state.reset()
            thread = threading.Thread(
                target=_run_pipeline,
                args=(prompt, output_dir),
                daemon=True,
            )
            thread.start()
            return {"run_id": run_id, "output_dir": str(output_dir)}

        def _confirm(self, body: dict) -> dict:
            ok = bool(body.get("ok", True))
            _state.confirm(ok)
            return {"acknowledged": True, "ok": ok}

        def _simulate(self, body: dict) -> dict:
            try:
                return _cheetah_evaluate(body)
            except Exception as exc:
                return {"error": str(exc)}

        def _compute_profile(self, body: dict) -> dict:
            try:
                return _cheetah_profile(body)
            except Exception as exc:
                return {"error": str(exc)}

        def _list_runs(self) -> list:
            if not self._runs_dir.exists():
                return []
            runs = []
            for d in sorted(self._runs_dir.iterdir(), reverse=True):
                if d.is_dir() and (d / "result.json").exists():
                    result_raw = json.loads((d / "result.json").read_text())
                    runs.append(
                        {
                            "id": d.name,
                            "status": result_raw.get("status", "?"),
                            "best_loss": result_raw.get("best_loss"),
                        }
                    )
            return runs

        def _get_run(self, run_id: str) -> dict:
            run_path = self._runs_dir / run_id
            if not run_path.exists():
                return {"error": f"Run {run_id!r} not found"}
            data: dict[str, Any] = {}
            for stem in [
                "result",
                "requirements",
                "design_template",
                "validated_config",
            ]:
                fp = run_path / f"{stem}.json"
                if fp.exists():
                    data[stem] = json.loads(fp.read_text())
            report = run_path / "report.md"
            if report.exists():
                data["report_md"] = report.read_text()
            return data

        # ------------------------------------------------------------------
        # HTTP helpers
        # ------------------------------------------------------------------

        def _serve_file(self, path: Path, content_type: str) -> None:
            if not path.exists():
                self._not_found()
                return
            content = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self._cors()
            self.end_headers()
            self.wfile.write(content)

        def _json(self, data: Any) -> None:
            body = json.dumps(data, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _not_found(self) -> None:
            self.send_response(404)
            self._cors()
            self.end_headers()

        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _read_body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length))

        def log_message(self, fmt, *args):  # suppress default logging
            pass

    return AcceleratorHandler


# ---------------------------------------------------------------------------
# Cheetah helpers (used by /api/simulate and /api/profile)
# ---------------------------------------------------------------------------


def _config_from_body(body: dict) -> dict:
    cfg = body.get("config", {})
    return {
        "drift_length_m": float(cfg.get("drift_length_m", 1.0)),
        "quadrupole_length_m": float(cfg.get("quadrupole_length_m", 0.2)),
        "final_drift_length_m": float(cfg.get("final_drift_length_m", 0.5)),
        "beam_beta_x_m": float(cfg.get("beam_beta_x_m", 2.0)),
        "beam_beta_y_m": float(cfg.get("beam_beta_y_m", 2.0)),
        "beam_emittance_x_m_rad": float(cfg.get("beam_emittance_x_m_rad", 1e-6)),
        "beam_emittance_y_m_rad": float(cfg.get("beam_emittance_y_m_rad", 1e-6)),
        "beam_energy_eV": float(cfg.get("beam_energy_eV", 1e8)),
        "target_beta_x_m": float(cfg.get("target_beta_x_m", 3.0)),
        "target_beta_y_m": float(cfg.get("target_beta_y_m", 3.0)),
    }


def _make_design_request(qf_k1: float, qd_k1: float, cfg: dict):
    from .models import (
        BeamTwiss,
        DesignRequest,
        DesignVariable,
        FodoTemplate,
        OptimizerConfig,
        TargetBeta,
    )

    # Widen bounds to always include the requested value
    qf_lo = min(0.0, qf_k1 - 0.01)
    qf_hi = max(15.0, qf_k1 + 0.01)
    qd_lo = min(-15.0, qd_k1 - 0.01)
    qd_hi = max(0.0, qd_k1 + 0.01)

    return DesignRequest(
        template=FodoTemplate(
            name="fixed_fodo",
            drift_length_m=cfg["drift_length_m"],
            quadrupole_length_m=cfg["quadrupole_length_m"],
            final_drift_length_m=cfg["final_drift_length_m"],
        ),
        beam=BeamTwiss(
            beta_x_m=cfg["beam_beta_x_m"],
            alpha_x=0.0,
            beta_y_m=cfg["beam_beta_y_m"],
            alpha_y=0.0,
            emittance_x_m_rad=cfg["beam_emittance_x_m_rad"],
            emittance_y_m_rad=cfg["beam_emittance_y_m_rad"],
            energy_eV=cfg["beam_energy_eV"],
        ),
        variables={
            "qf_k1": DesignVariable(lower=qf_lo, upper=qf_hi, initial=qf_k1),
            "qd_k1": DesignVariable(lower=qd_lo, upper=qd_hi, initial=qd_k1),
        },
        target=TargetBeta(
            beta_x_m=cfg["target_beta_x_m"],
            beta_y_m=cfg["target_beta_y_m"],
        ),
        optimizer=OptimizerConfig(),
    )


def _cheetah_evaluate(body: dict) -> dict:
    from .simulation import FodoSimulation

    qf_k1 = float(body["qf_k1"])
    qd_k1 = float(body["qd_k1"])
    cfg = _config_from_body(body)
    request = _make_design_request(qf_k1, qd_k1, cfg)
    sim = FodoSimulation(request)
    result = sim.evaluate({"qf_k1": qf_k1, "qd_k1": qd_k1})
    return {
        "beta_x_m": result.beta_x_m,
        "beta_y_m": result.beta_y_m,
        "beta_loss": result.beta_loss,
    }


def _cheetah_profile(body: dict) -> dict:
    """Return β_x, β_y at each element boundary (6 points)."""
    import torch

    try:
        import cheetah
    except ImportError as exc:
        raise RuntimeError("cheetah-accelerator not installed") from exc

    qf_k1 = float(body["qf_k1"])
    qd_k1 = float(body["qd_k1"])
    cfg = _config_from_body(body)

    d1 = cfg["drift_length_m"]
    ql = cfg["quadrupole_length_m"]
    d3 = cfg["final_drift_length_m"]

    def tf(t: Any) -> float:
        for method in ("detach", "cpu"):
            if hasattr(t, method):
                t = getattr(t, method)()
        return float(t.item() if hasattr(t, "item") else t)

    beam = cheetah.ParameterBeam.from_twiss(
        beta_x=torch.tensor(cfg["beam_beta_x_m"]),
        alpha_x=torch.tensor(0.0),
        emittance_x=torch.tensor(cfg["beam_emittance_x_m_rad"]),
        beta_y=torch.tensor(cfg["beam_beta_y_m"]),
        alpha_y=torch.tensor(0.0),
        emittance_y=torch.tensor(cfg["beam_emittance_y_m_rad"]),
        energy=torch.tensor(cfg["beam_energy_eV"]),
    )

    profile = [
        {
            "s": 0.0,
            "beta_x": tf(beam.beta_x),
            "beta_y": tf(beam.beta_y),
            "element": "Start",
        }
    ]
    s = 0.0

    def track(elem, length, name):
        nonlocal beam, s
        beam = elem.track(beam)
        s += length
        profile.append(
            {
                "s": round(s, 5),
                "beta_x": tf(beam.beta_x),
                "beta_y": tf(beam.beta_y),
                "element": name,
            }
        )

    qf = cheetah.Quadrupole(length=torch.tensor(ql), name="QF")
    qf.k1 = torch.tensor(qf_k1)
    qd = cheetah.Quadrupole(length=torch.tensor(ql), name="QD")
    qd.k1 = torch.tensor(qd_k1)

    track(cheetah.Drift(length=torch.tensor(d1)), d1, "D1")
    track(qf, ql, "QF")
    track(cheetah.Drift(length=torch.tensor(d1)), d1, "D2")
    track(qd, ql, "QD")
    track(cheetah.Drift(length=torch.tensor(d3)), d3, "D3")

    return {"profile": profile}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


class _ThreadingServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def run_server(
    host: str = "localhost",
    port: int = 8080,
    runs_dir: Path = Path("runs"),
) -> None:
    """Start the local web server and open the dashboard."""

    global _state
    _state.runs_dir = runs_dir.resolve()

    handler = _make_handler(runs_dir.resolve())
    server = _ThreadingServer((host, port), handler)

    url = f"http://{host}:{port}"
    print(f"Agentic Accelerator Design UI  →  {url}")
    print(f"Serving run artifacts from:       {runs_dir.resolve()}")
    print("Press Ctrl-C to stop.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()
