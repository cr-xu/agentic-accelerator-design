"""Run artifact writing helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from .models import (
    DesignRequest,
    LatticeDesignTemplate,
    OptimizationSpec,
    ParsedRequirements,
    ResultRecord,
    SimulationSpec,
)


def prepare_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(_jsonable(value), file, indent=2, sort_keys=True)
        file.write("\n")


def write_yaml(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(_jsonable(value), file, sort_keys=False)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in history for key in row})
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def write_run_artifacts(
    output_dir: Path,
    raw_request: dict[str, Any],
    design_request: BaseModel,
    simulation_spec: SimulationSpec,
    optimization_spec: OptimizationSpec,
    result: ResultRecord,
    report_markdown: str,
) -> ResultRecord:
    prepare_output_dir(output_dir)
    artifact_paths = {
        "request_copy": output_dir / "request.yaml",
        "validated_config": output_dir / "validated_config.json",
        "lattice_metadata": output_dir / "lattice_metadata.json",
        "xopt_config": output_dir / "xopt_config.yaml",
        "vocs": output_dir / "vocs.yaml",
        "history": output_dir / "history.csv",
        "report_markdown": output_dir / "report.md",
        "result": output_dir / "result.json",
    }

    write_yaml(artifact_paths["request_copy"], raw_request)
    write_json(artifact_paths["validated_config"], design_request)
    write_json(artifact_paths["lattice_metadata"], simulation_spec.lattice_metadata)
    write_yaml(artifact_paths["xopt_config"], optimization_spec)
    write_yaml(artifact_paths["vocs"], optimization_spec.vocs)
    write_history_csv(artifact_paths["history"], result.history)
    write_text(artifact_paths["report_markdown"], report_markdown)

    result.artifacts = {
        name: str(path) for name, path in artifact_paths.items() if name != "result"
    }
    write_json(artifact_paths["result"], result)
    result.artifacts["result"] = str(artifact_paths["result"])
    write_json(artifact_paths["result"], result)
    return result


def write_design_pipeline_artifacts(
    output_dir: Path,
    requirements: ParsedRequirements,
    design: LatticeDesignTemplate,
    simulation_spec: SimulationSpec,
    optimization_spec: OptimizationSpec,
    design_request: DesignRequest,
    result: ResultRecord,
    report_markdown: str,
) -> ResultRecord:
    """Write all artifacts for the interactive design pipeline run."""

    prepare_output_dir(output_dir)
    artifact_paths = {
        "requirements": output_dir / "requirements.json",
        "design_template": output_dir / "design_template.json",
        "validated_config": output_dir / "validated_config.json",
        "lattice_metadata": output_dir / "lattice_metadata.json",
        "xopt_config": output_dir / "xopt_config.yaml",
        "vocs": output_dir / "vocs.yaml",
        "history": output_dir / "history.csv",
        "report_markdown": output_dir / "report.md",
        "result": output_dir / "result.json",
    }

    write_json(artifact_paths["requirements"], requirements)
    write_json(artifact_paths["design_template"], design)
    write_json(artifact_paths["validated_config"], design_request)
    write_json(artifact_paths["lattice_metadata"], simulation_spec.lattice_metadata)
    write_yaml(artifact_paths["xopt_config"], optimization_spec)
    write_yaml(artifact_paths["vocs"], optimization_spec.vocs)
    write_history_csv(artifact_paths["history"], result.history)
    write_text(artifact_paths["report_markdown"], report_markdown)

    result.artifacts = {
        name: str(path) for name, path in artifact_paths.items() if name != "result"
    }
    write_json(artifact_paths["result"], result)
    result.artifacts["result"] = str(artifact_paths["result"])
    write_json(artifact_paths["result"], result)
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
