"""Workflow and config for ANI-weighted PSA descriptor calculation."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core.execution import default_run_directory
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.reporting import report_stage, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.workflow import Workflow
from pydantic import Field, model_validator

from cadd_descriptors.inputs import load_smiles_file, records_from_smiles_list

from ..surface.psa import SURFACE_METHOD
from .pipeline import ConformerSettings, pipeline_boltzmann_3d_psa

logger = logging.getLogger(__name__)


class AniPsaConfig(BaseConfig):
    """Validated configuration for ANI-weighted PSA workflows."""

    # Convenience constructors improve IDE type hints for common paths.
    @classmethod
    def from_smiles(cls, smiles: str, **kwargs: Any) -> "AniPsaConfig":
        """Create a config from a single SMILES while keeping other defaults."""
        return cls(smiles=smiles, **kwargs)

    @classmethod
    def from_smiles_list(cls, smiles_list: list[str], **kwargs: Any) -> "AniPsaConfig":
        """Create a config from an inline list of SMILES."""
        return cls(smiles_list=smiles_list, **kwargs)

    @classmethod
    def from_smiles_file(cls, smiles_file: Path, **kwargs: Any) -> "AniPsaConfig":
        """Create a config from a SMILES file (headerless or with a column)."""
        return cls(smiles_file=smiles_file, **kwargs)

    smiles: str | None = Field(None, description="Single SMILES string to evaluate.")
    smiles_list: list[str] | None = Field(
        default=None,
        description="Inline list of SMILES strings to evaluate as a batch.",
    )
    smiles_file: Path | None = Field(
        default=None,
        description="Path to a file containing SMILES (one per line, or delimited with a column).",
    )
    smiles_column: str = Field(
        default="smiles",
        description="Column name to read from a delimited SMILES file (CSV/TSV).",
    )
    num_confs: int = Field(500, ge=1, description="Number of conformers to generate.")
    rmsd_cluster_thresh: float = Field(
        0.5, gt=0, description="RMSD threshold (Angstrom) for Butina clustering."
    )
    max_mmff_iters: int = Field(
        200, ge=1, description="MMFF optimization steps per conformer."
    )
    top_n: int = Field(50, ge=1, description="Top-N ANI conformers to keep.")
    temperature: float = Field(298.15, gt=0, description="Temperature in Kelvin.")
    model_name: str = Field(
        "ANI2x",
        description="TorchANI model name to use (e.g., ANI2x).",
    )
    device: str | None = Field(
        default="cpu",
        description="Torch device string (cpu, cuda, cuda:0). Auto-selects if None.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> "AniPsaConfig":
        """Ensure exactly one SMILES input source is provided."""
        provided = [
            bool(self.smiles),
            bool(self.smiles_list),
            bool(self.smiles_file),
        ]
        if sum(provided) != 1:
            raise ValueError("Provide exactly one of: smiles, smiles_list, smiles_file.")
        return self

    def to_conformer_settings(self) -> ConformerSettings:
        """Convert validated config into ConformerSettings."""
        return ConformerSettings(
            num_confs=self.num_confs,
            rmsd_cluster_thresh=self.rmsd_cluster_thresh,
            max_mmff_iters=self.max_mmff_iters,
            top_n=self.top_n,
            temperature=self.temperature,
        )

    def resolved_inputs(self) -> list[dict[str, str | None]]:
        """Materialize the configured SMILES inputs into a list of records."""
        if self.smiles:
            return [{"smiles": self.smiles, "name": None}]
        if self.smiles_list:
            return records_from_smiles_list(self.smiles_list)
        if self.smiles_file:
            return load_smiles_file(self.smiles_file, self.smiles_column)
        raise ValueError("No SMILES inputs resolved.")

    def input_source(self) -> str:
        """Human-readable description of where SMILES were loaded from."""
        if self.smiles:
            return "inline_smiles"
        if self.smiles_list:
            return "inline_smiles_list"
        if self.smiles_file:
            return f"file:{self.smiles_file}"
        return "unknown"

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Show one active molecule source and keep batch alternatives visible."""
        example = super().example_dict()
        example.update(
            {
                "smiles": "CCO",
                "smiles_list": None,
                "smiles_file": None,
                "smiles_column": "smiles",
            }
        )
        return example


class AniPsaWorkflow(Workflow):
    """Workflow that runs the ANI-weighted 3D PSA pipeline."""

    tool_name = "ani-psa"
    section = "descriptors"

    def __init__(self, config: AniPsaConfig, **_compat):
        self.config = config
        self._resolved_inputs: list[dict[str, str | None]] | None = None

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        return default_run_directory(Path("runs"), job_id)

    def _input_records(self) -> list[dict[str, str | None]]:
        """Resolve and cache SMILES inputs to avoid double file reads."""
        if self._resolved_inputs is None:
            self._resolved_inputs = self.config.resolved_inputs()
        return self._resolved_inputs

    def prepare_job(self) -> Job:
        """Build a job object with metadata and persisted config."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "input_source": self.config.input_source(),
                "surface_method": SURFACE_METHOD,
                "model_name": self.config.model_name,
                "section": self.section,
            },
        )

        self._write_config(run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def _write_config(self, run_dir: Path) -> None:
        config_path = run_dir / "config.json"
        config_path.write_text(
            json.dumps(self.config.model_dump(), indent=2, default=str),
            encoding="utf-8",
        )


    def _result_summary(self, result: dict[str, Any]) -> dict[str, Any]:
        """Convert raw pipeline output into JSON-serializable summary."""
        return {
            "boltzmann_avg_psa": float(result["boltzmann_avg_psa"]),
            "top_conf_ids": [int(cid) for cid in result["top_conf_ids"]],
            "top_ani_energies_hartree": [float(val) for val in result["top_ani_energies_hartree"]],
            "top_psa": [float(val) for val in result["top_psa"]],
            "num_clusters": len(result["clusters"]),
            "num_representatives": len(result["rep_conf_ids"]),
        }

    def _write_results_csv(self, path: Path, entries: list[dict[str, Any]]) -> None:
        """Persist per-molecule summaries to CSV for downstream use."""
        fieldnames = [
            "source_record",
            "smiles",
            "name",
            "boltzmann_avg_psa",
            "num_clusters",
            "num_representatives",
            "top_conf_ids",
            "top_ani_energies_hartree",
            "top_psa",
            "surface_method",
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for entry in entries:
                writer.writerow(
                    {
                        "source_record": entry["source_record"],
                        "smiles": entry["smiles"],
                        "name": entry.get("name") or "",
                        "boltzmann_avg_psa": entry["boltzmann_avg_psa"],
                        "num_clusters": entry["num_clusters"],
                        "num_representatives": entry["num_representatives"],
                        "top_conf_ids": ";".join(str(cid) for cid in entry["top_conf_ids"]),
                        "top_ani_energies_hartree": ";".join(
                            str(val) for val in entry["top_ani_energies_hartree"]
                        ),
                        "top_psa": ";".join(str(val) for val in entry["top_psa"]),
                        "surface_method": SURFACE_METHOD,
                    }
                )

    @reported_workflow("cadd_descriptors.ani_psa")
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute the descriptor workflow synchronously."""
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        report_stage("Conformer generation and ANI scoring")
        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(
            job.id,
            JobStatus.RUNNING,
            started_at=started_at,
            registry_path=self.config.registry_path,
        )

        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        results_json_path = results_dir / "ani_summary.json"
        results_csv_path = results_dir / "results.csv"
        smiles_inputs = self._input_records()
        job.metadata.update(
            {
                "num_inputs": len(smiles_inputs),
                "smiles_preview": [record["smiles"] for record in smiles_inputs[:3]],
            }
        )
        job.save_metadata(run_dir / "metadata.json")
        molecule_results: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        result_obj: Result | None = None
        error: Exception | None = None

        try:
            import torch

            settings = self.config.to_conformer_settings()
            device = torch.device(self.config.device) if self.config.device else None

            for idx, record in enumerate(smiles_inputs, 1):
                idx = int(record.get("source_record") or idx)
                smiles = record["smiles"]
                try:
                    pipeline_result = pipeline_boltzmann_3d_psa(
                        smiles,
                        settings=settings,
                        device=device,
                        model_name=self.config.model_name,
                    )
                    summary = self._result_summary(pipeline_result)
                    molecule_results.append({"source_record": idx, "smiles": smiles, "name": record.get("name"), **summary})
                except Exception as exc:  # pragma: no cover - per-molecule guard
                    logger.exception("Descriptor workflow failed for %s: %s", smiles, exc)
                    failures.append({"source_record": str(idx), "smiles": smiles, "error": str(exc)})

            status = JobStatus.COMPLETED if not failures else JobStatus.FAILED
            metrics: dict[str, float | int | str] = {
                "molecules_succeeded": len(molecule_results),
                "molecules_failed": len(failures),
            }
            if molecule_results:
                avg_psa = sum(entry["boltzmann_avg_psa"] for entry in molecule_results) / len(molecule_results)
                metrics["mean_boltzmann_avg_psa"] = float(avg_psa)

            results_payload = {
                "molecules": molecule_results, "failures": failures,
                "surface_method": SURFACE_METHOD,
                "temperature_kelvin": self.config.temperature,
            }
            payload = json.dumps(results_payload, indent=2)
            results_json_path.write_text(payload, encoding="utf-8")
            (results_dir / "results.json").write_text(payload, encoding="utf-8")
            if molecule_results:
                self._write_results_csv(results_csv_path, molecule_results)

            paths = {"results_json": results_json_path}
            if results_csv_path.exists():
                paths["results_csv"] = results_csv_path

            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=status,
                metrics=metrics,
                paths=paths,
                extra=results_payload,
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            error = exc
            logger.exception("Descriptor workflow failed: %s", exc)
            status = JobStatus.FAILED
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=status,
                metrics={},
                paths={},
                extra={"error": str(exc)},
            )

        job.metadata.update(
            {
                "num_inputs": len(smiles_inputs),
                "molecules_succeeded": len(molecule_results),
                "molecules_failed": len(failures),
            }
        )

        finished_at = datetime.now().astimezone()
        job.finished_at = finished_at
        job.status = status
        job.save_metadata(run_dir / "metadata.json")
        update_status(
            job.id,
            status,
            finished_at=finished_at,
            registry_path=self.config.registry_path,
        )

        if result_obj is not None:
            result_obj.save(results_dir / "result_record.json")

        if error:
            raise error

        return result_obj
