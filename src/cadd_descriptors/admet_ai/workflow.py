"""ADMET-AI prediction workflow."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.compression import logical_suffix, smart_open
from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.filesystem import copy_verified, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job
from caddforge.core.lifecycle import execute_job
from caddforge.core.progress import StageProgress
from caddforge.core.reporting import reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.workflow import Workflow
from pydantic import Field, model_validator
from rdkit import Chem

from .predictor import IDENTITY, MANIFEST, PROPERTIES, AdmetPredictor

LOGGER_NAME = __name__


class AdmetAIConfig(BaseConfig):
    smiles: str | None = None
    smiles_list: list[str] | None = None
    smiles_file: Path | None = None
    structure_file: Path | None = None
    smiles_column: str = "smiles"
    id_column: str | None = None
    include_physchem: bool = True
    batch_size: int = Field(64, ge=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    ignore_failed_inputs: bool = True
    predictions_filename: str = "predictions.csv"
    summary_filename: str = "summary.json"

    @model_validator(mode="after")
    def validate_settings(self):
        sources = (self.smiles, self.smiles_list, self.smiles_file, self.structure_file)
        if sum(x is not None for x in sources) != 1 or not any(sources):
            raise ValueError(
                "Select exactly one nonempty SMILES, list, SMILES file or SDF"
            )
        for name, suffix in [
            (self.predictions_filename, ".csv"),
            (self.summary_filename, ".json"),
        ]:
            if (
                Path(name).name != name
                or Path(name).suffix != suffix
                or name in {"result_record.json", "results.json", "progress.json"}
            ):
                raise ValueError(f"Expected a local {suffix} result filename")
        return self

    @classmethod
    def example_dict(cls):
        return {**super().example_dict(), "smiles": "CCO"}

    def input_records(self, path=None) -> Iterator[dict[str, Any]]:
        def record(i, text, identifier="", error=""):
            return dict(
                source_record=i,
                smiles=(text or "").strip(),
                id=identifier or str(i),
                error=error,
            )

        source = path or self.structure_file or self.smiles_file
        if not source:
            for i, text in enumerate(self.smiles_list or [self.smiles], 1):
                yield record(i, text)
            return
        suffix = logical_suffix(source)
        if self.structure_file:
            if suffix not in {".sdf", ".sd"}:
                raise ValueError("Expected SDF input")
            with smart_open(source, "rb") as stream:
                for i, mol in enumerate(Chem.ForwardSDMolSupplier(stream), 1):
                    if mol is None:
                        yield record(i, "", error="Invalid SDF record")
                    else:
                        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
                        yield record(i, Chem.MolToSmiles(mol), name)
            return
        with smart_open(source, newline="") as stream:
            if suffix in {".csv", ".tsv"}:
                reader = csv.DictReader(
                    stream, delimiter="," if suffix == ".csv" else "\t", strict=True
                )
                fields = reader.fieldnames or []
                if fields:
                    fields[0] = fields[0].lstrip("\ufeff")
                if len(set(fields)) != len(fields) or self.smiles_column not in fields:
                    raise ValueError(
                        "Expected unique headers including the SMILES column"
                    )
                if self.id_column and self.id_column not in fields:
                    raise ValueError("Missing identifier column")
                for i, row in enumerate(reader, 1):
                    if None in row or None in row.values():
                        raise ValueError(f"Malformed table row {i}")
                    yield record(
                        i,
                        row[self.smiles_column],
                        row.get(self.id_column or "id", row.get("name")),
                    )
            elif suffix in {".smi", ".smiles", ".txt"}:
                for i, line in enumerate(stream, 1):
                    if line.strip() and not line.lstrip().startswith("#"):
                        yield record(i, *line.strip().split(maxsplit=1))
            else:
                raise ValueError("Expected CSV, TSV, SMI, SMILES or TXT input")


class AdmetAIWorkflow(Workflow):
    tool_name = "admet-ai"
    section = "descriptors"

    def __init__(self, config: AdmetAIConfig, **kwargs):
        self.config = config

    def prepare_job(self):
        job_id = uuid4().hex
        run_dir = (
            self.config.run_directory or default_run_directory(Path("runs"), job_id)
        ).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section, "admet_version": MANIFEST["version"]},
        )
        job.save_metadata(run_dir / "metadata.json")
        persist_config(self.config, run_dir)
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Use the same persistence lifecycle in Python and under a backend."""
        if context is not None and context.managed_execution:
            return self._run_science(job, context)
        runtime = context or context_from_job(job)
        return execute_job(
            job, self._run_science, runtime, registry_path=self.config.registry_path
        )

    @reported_workflow(LOGGER_NAME)
    def _run_science(self, job: Job, context: RuntimeContext) -> Result:
        if "shard_index" in job.metadata:
            raise ValueError(
                "ADMET-AI scatter requires an explicit submission mode, such as individual"
            )
        root = (
            context.scratch_subdir(f"admet-ai-{job.id}")
            if context.allocated_runtime
            else context.run_dir
        )
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        source = self.config.smiles_file or self.config.structure_file
        try:
            staged = None
            if context.allocated_runtime and source is not None:
                staged = root / "inputs" / source.name
                copy_verified(source, staged)
            metrics, extra, paths = self._predict(
                results_dir, logging.getLogger(LOGGER_NAME), staged
            )
            extra["artifact_sha256"] = {
                key: file_sha256(path) for key, path in paths.items()
            }
            if context.allocated_runtime:
                report = publish_closed_tree(results_dir, context.results_dir)
                if not report.complete:
                    raise OSError("ADMET-AI result publication remains incomplete")
                paths = {
                    key: context.results_dir / path.name for key, path in paths.items()
                }
                context.request_scratch_cleanup()
        except BaseException:
            if context.allocated_runtime:
                context.retain_scratch(
                    "ADMET-AI execution or publication was interrupted"
                )
            raise
        status = (
            JobStatus.COMPLETED
            if metrics["molecules_succeeded"]
            and (not metrics["molecules_failed"] or self.config.ignore_failed_inputs)
            else JobStatus.FAILED
        )
        return Result(job.id, self.tool_name, status, metrics, paths, extra)

    def _predict(self, directory, logger, staged):
        cfg = self.config
        model = AdmetPredictor(cfg.device, cfg.batch_size, cfg.include_physchem)
        paths = {
            "predictions_csv": directory / cfg.predictions_filename,
            "summary_json": directory / cfg.summary_filename,
        }
        progress = StageProgress(
            "Predicting ADMET",
            total=None,
            logger=logger,
            interval_seconds=cfg.progress_update_interval_seconds,
            unit="molecules",
        )
        total = succeeded = 0
        with paths["predictions_csv"].open("w", encoding="utf8", newline="") as output:
            writer = csv.DictWriter(output, [*IDENTITY, *model.columns])
            writer.writeheader()
            for row in model.iter_predictions(cfg.input_records(staged)):
                writer.writerow(row)
                total += 1
                succeeded += row["status"] == "ok"
                progress.update(total)
        if not total:
            raise ValueError("No input molecules")
        metrics = dict(
            molecules_total=total,
            molecules_succeeded=succeeded,
            molecules_failed=total - succeeded,
            device=model.device,
            admet_version=MANIFEST["version"],
        )
        extra = dict(
            model=MANIFEST,
            columns=model.columns,
            settings=cfg.model_dump(
                mode="json",
                include={
                    "batch_size",
                    "device",
                    "include_physchem",
                    "ignore_failed_inputs",
                    "smiles_column",
                    "id_column",
                },
            ),
            versions={
                key: version(key) for key in ("chemprop", "torch", "rdkit", "lightning")
            },
        )
        paths["summary_json"].write_text(
            json.dumps(
                dict(
                    **extra,
                    metrics=metrics,
                    properties=[PROPERTIES[k] for k in model.columns],
                ),
                indent=2,
            ),
            encoding="utf8",
        )
        return metrics, extra, paths
