"""Workflow and config for Dimorphite-DL protonation-state enumeration."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

from pydantic import Field, model_validator

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.compression import logical_suffix, smart_open
from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.filesystem import copy_verified, file_sha256
from caddforge.core.job_registry import record_job
from caddforge.core.lifecycle import execute_job
from caddforge.core.reporting import reported_workflow
from caddforge.core.progress import StageProgress
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.workflow import Workflow
from rdkit import Chem

from .protonation import (
    MoleculeProtonation,
    ProtonationSettings,
    engine_version,
    enumerate_protonation_states,
)

LOGGER_NAME = "cadd_descriptors.dimorphite"

#: Columns of ``protonation_states.csv``. Failed inputs keep one row with empty
#: variant fields so no input silently disappears from the audit trail.
TABLE_COLUMNS = (
    "input_index",
    "input_source",
    "input_id",
    "input_name",
    "input_smiles",
    "variant_index",
    "variant_id",
    "protonated_smiles",
    "protonation_states",
    "formal_charge",
    "num_variants",
    "has_ionizable_site",
    "engine_fallback",
    "status",
    "error",
)

#: Upper bound on failure records echoed into ``summary.json`` and the result
#: record. The full list always remains in the CSV table.
FAILURE_PREVIEW_LIMIT = 50


class DimorphiteConfig(BaseConfig):
    """Validated configuration for Dimorphite-DL protonation enumeration."""

    @classmethod
    def from_smiles(cls, smiles: str, **kwargs: Any) -> "DimorphiteConfig":
        """Create a config from a single SMILES while keeping other defaults."""
        return cls(smiles=smiles, **kwargs)

    @classmethod
    def from_smiles_list(cls, smiles_list: list[str], **kwargs: Any) -> "DimorphiteConfig":
        """Create a config from an inline list of SMILES."""
        return cls(smiles_list=smiles_list, **kwargs)

    @classmethod
    def from_smiles_file(cls, smiles_file: Path, **kwargs: Any) -> "DimorphiteConfig":
        """Create a config from a SMILES file (headerless or with a column)."""
        return cls(smiles_file=smiles_file, **kwargs)

    @classmethod
    def from_structure_file(cls, structure_file: Path, **kwargs: Any) -> "DimorphiteConfig":
        """Create a config from an SDF file, using each record's SMILES."""
        return cls(structure_file=structure_file, **kwargs)

    @classmethod
    def at_ph(cls, ph: float, **kwargs: Any) -> "DimorphiteConfig":
        """Create a config pinned to a single pH value.

        Narrows the window to ``ph`` with ``precision`` 0.0, which asks for the
        state each site predominantly occupies at that pH instead of every
        microstate within one pKa standard deviation of a window.

        Args:
            ph: The pH to evaluate, for example ``7.4``.
            **kwargs: Remaining config fields, including an input source.

        Returns:
            DimorphiteConfig: Validated single-pH configuration.
        """
        return cls(ph_min=ph, ph_max=ph, precision=0.0, **kwargs)

    smiles: str | None = Field(default=None, description="Single SMILES string to protonate.")
    smiles_list: list[str] | None = Field(
        default=None,
        description="Inline list of SMILES strings to protonate as a batch.",
    )
    smiles_file: Path | None = Field(
        default=None,
        description="Path to a file containing SMILES (one per line, or delimited with a column).",
    )
    structure_file: Path | None = Field(
        default=None,
        description="Path to an SDF file; each record contributes its SMILES.",
    )
    records_manifest: Path | None = None
    smiles_column: str = Field(
        default="smiles",
        description="Column name to read from a delimited SMILES file (CSV/TSV).",
    )
    ph_min: float = Field(
        title="Minimum pH",
        default=6.4,
        ge=-5.0,
        le=20.0,
        description="Lower bound of the enumerated pH window.",
    )
    ph_max: float = Field(
        title="Maximum pH",
        default=8.4,
        ge=-5.0,
        le=20.0,
        description="Upper bound of the enumerated pH window.",
    )
    precision: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description=(
            "Number of pKa standard deviations added around the pH window. "
            "Use 0.0 together with ph_min == ph_max for a single predicted state."
        ),
    )
    max_variants: int = Field(
        default=128,
        ge=1,
        le=10_000,
        description="Maximum number of protonation states kept per input molecule.",
    )
    validate_output: bool = Field(
        default=True,
        description="Discard generated states that RDKit cannot re-parse.",
    )
    canonicalize_output: bool = Field(
        default=True,
        description="Re-canonicalize states with RDKit and drop resulting duplicates.",
    )
    ignore_failed_inputs: bool = Field(
        default=False,
        description=(
            "Complete the job when some inputs fail. Failures are always recorded; "
            "the default fails the job so a partially protonated library is not "
            "mistaken for a complete one."
        ),
    )
    smiles_filename: str = Field(
        default="protonated.smi",
        description="Filename of the tab-delimited protonated SMILES output under results/.",
    )
    table_filename: str = Field(
        default="protonation_states.csv",
        description="Filename of the per-state provenance table under results/.",
    )
    summary_filename: str = Field(
        default="summary.json",
        description="Filename of the run summary under results/.",
    )
    progress_interval_seconds: float = Field(
        default=30.0,
        gt=0,
        description="Minimum wall-clock interval between progress and heartbeat log records.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> "DimorphiteConfig":
        """Ensure exactly one input source and a well-ordered pH window."""
        provided = [
            bool(self.smiles),
            bool(self.smiles_list),
            bool(self.smiles_file),
            bool(self.structure_file),
            bool(self.records_manifest),
        ]
        if sum(provided) != 1:
            raise ValueError(
                "Provide exactly one of: smiles, smiles_list, smiles_file, structure_file."
            )
        filenames = (self.smiles_filename, self.table_filename, self.summary_filename)
        if len(set(filenames)) != len(filenames) or any(
            not name or Path(name).name != name or name in {
                "..", "results.json", "result_record.json", "progress.json",
            } for name in filenames
        ):
            raise ValueError("Dimorphite outputs require distinct filenames inside results/")
        if self.ph_min > self.ph_max:
            raise ValueError("ph_min must be less than or equal to ph_max.")
        return self

    def to_protonation_settings(self) -> ProtonationSettings:
        """Convert the validated config into engine settings."""
        return ProtonationSettings(
            ph_min=self.ph_min,
            ph_max=self.ph_max,
            precision=self.precision,
            max_variants=self.max_variants,
            validate_output=self.validate_output,
            canonicalize=self.canonicalize_output,
        )

    def input_records(
        self, path: Path | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream original record identities, including failures."""
        source = self.input_source()
        if self.records_manifest:
            with smart_open(path or self.records_manifest) as stream:
                for line in stream:
                    yield json.loads(line)
            return
        if self.structure_file:
            with smart_open(path or self.structure_file, "rb") as stream:
                supplier = Chem.ForwardSDMolSupplier(stream, removeHs=False)
                for index, mol in enumerate(supplier, start=1):
                    yield _record(source, index, Chem.MolToSmiles(mol) if mol else "",
                                  mol.GetProp("_Name") if mol and mol.HasProp("_Name") else "",
                                  "" if mol else "Invalid SDF record")
            return
        if self.smiles_file:
            selected = path or self.smiles_file
            suffix = logical_suffix(selected)
            with smart_open(selected, newline="") as stream:
                if suffix in {".csv", ".tsv"}:
                    reader = csv.DictReader(stream, delimiter="," if suffix == ".csv" else "\t")
                    if self.smiles_column not in (reader.fieldnames or []):
                        raise ValueError(f"Missing SMILES column {self.smiles_column!r} in {selected}")
                    for index, row in enumerate(reader, start=1):
                        yield _record(source, index, row.get(self.smiles_column) or "",
                                      row.get("name") or "")
                else:
                    for index, line in enumerate(stream, start=1):
                        value = line.strip()
                        if value and not value.startswith("#"):
                            fields = value.split(maxsplit=1)
                            yield _record(source, index, fields[0], fields[1] if len(fields) > 1 else "")
            return
        for index, value in enumerate([self.smiles] if self.smiles else self.smiles_list or [], start=1):
            yield _record(source, index, value, "")

    def input_source(self) -> str:
        """Human-readable description of where inputs were loaded from."""
        if self.smiles:
            return "inline_smiles"
        if self.smiles_list:
            return "inline_smiles_list"
        if self.smiles_file:
            return f"file:{self.smiles_file}"
        if self.structure_file:
            return f"file:{self.structure_file}"
        if self.records_manifest:
            return "retained_records"
        return "unknown"

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Provide usable placeholders for the mutually exclusive input sources."""
        example = super().example_dict()
        example.update(
            {
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "smiles_list": None,
                "smiles_file": None,
                "structure_file": None,
                "smiles_column": "smiles",
            }
        )
        return example


class DimorphiteWorkflow(Workflow):
    """Enumerate small-molecule ionization states with Dimorphite-DL.

    The workflow streams its outputs, so a large library does not have to fit in
    memory, and reports measured stage progress through the shared core helpers so
    both the GUI and ``caddforge logs <job-id> --follow`` show live activity.
    """

    tool_name = "dimorphite"
    section = "descriptors"

    def __init__(self, config: DimorphiteConfig, **_compat: Any) -> None:
        """Initialize the workflow.

        Args:
            config: Validated tool configuration.
            **_compat: Ignored, for forward compatibility with the executor.
        """
        self.config = config

    def _default_run_directory(self, job_id: str) -> Path:
        return self.config.run_directory or default_run_directory(Path("runs"), job_id)

    def prepare_job(self) -> Job:
        """Allocate the run directory, persist metadata/config, and register the job."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "section": self.section,
                "input_source": self.config.input_source(),
                "ph_min": self.config.ph_min,
                "ph_max": self.config.ph_max,
                "precision": self.config.precision,
                "dimorphite_dl_version": engine_version(),
            },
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
        return execute_job(job, self._run_science, runtime, registry_path=self.config.registry_path)

    @reported_workflow(LOGGER_NAME)
    def _run_science(self, job: Job, context: RuntimeContext) -> Result:
        if "shard_index" in job.metadata:
            raise ValueError("Dimorphite scatter requires an explicit submission mode, such as individual")
        root = context.scratch_subdir(f"dimorphite-{job.id}") if context.allocated_runtime else context.run_dir
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        source = self.config.records_manifest or self.config.smiles_file or self.config.structure_file
        try:
            staged = None
            if context.allocated_runtime and source is not None:
                staged = root / "inputs" / source.name
                copy_verified(source, staged)
            metrics, extra, paths = self._protonate(results_dir, logging.getLogger(LOGGER_NAME), staged)
            extra["artifact_sha256"] = {key: file_sha256(path) for key, path in paths.items()}
            if context.allocated_runtime:
                report = publish_closed_tree(results_dir, context.results_dir)
                if not report.complete:
                    raise OSError("Dimorphite result publication remains incomplete")
                paths = {key: context.results_dir / path.name for key, path in paths.items()}
                context.request_scratch_cleanup()
        except BaseException:
            if context.allocated_runtime:
                context.retain_scratch("Dimorphite execution or publication was interrupted")
            raise
        status = (
            JobStatus.COMPLETED
            if metrics["molecules_succeeded"]
            and (not metrics["molecules_failed"] or self.config.ignore_failed_inputs)
            else JobStatus.FAILED
        )
        return Result(job.id, self.tool_name, status, metrics, paths, extra)

    def _protonate(
        self, results_dir: Path, run_logger: logging.Logger, staged_input: Path | None = None
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
        """Enumerate every input molecule, streaming the outputs to disk.

        Args:
            results_dir: Directory for the published artifacts.
            run_logger: Logger captured into the job's stdout log.

        Returns:
            tuple: Metrics, result extras, and output paths.
        """
        config = self.config
        settings = config.to_protonation_settings()
        version = engine_version()
        records = config.input_records(staged_input)
        smiles_path = results_dir / config.smiles_filename
        table_path = results_dir / config.table_filename
        summary_path = results_dir / config.summary_filename

        run_logger.info(
            "Enumerating protonation states with Dimorphite-DL %s for an input stream: "
            "pH %.2f-%.2f, precision %.2f, max_variants %d",
            version,
            settings.ph_min,
            settings.ph_max,
            settings.precision,
            settings.max_variants,
        )
        if settings.precision > 0 or settings.ph_min != settings.ph_max:
            run_logger.info(
                "The requested window enumerates every microstate it covers; expect "
                "several predicted states per ionizable molecule."
            )

        counters = {
            "molecules_total": 0,
            "molecules_succeeded": 0,
            "molecules_failed": 0,
            "molecules_without_ionizable_site": 0,
            "molecules_with_engine_fallback": 0,
            "variants_total": 0,
            "variants_rejected": 0,
            "duplicates_removed": 0,
        }
        failures: list[dict[str, str]] = []
        input_source = config.input_source()

        progress = StageProgress(
            "Protonating molecules",
            total=None,
            logger=run_logger,
            interval_seconds=config.progress_interval_seconds,
            unit="molecules",
        )

        with smiles_path.open("w", encoding="utf-8", newline="") as smiles_handle, table_path.open(
            "w", encoding="utf-8", newline=""
        ) as table_handle:
            writer = csv.DictWriter(table_handle, fieldnames=list(TABLE_COLUMNS))
            writer.writeheader()
            for completed, record in enumerate(records, start=1):
                index = record["index"]
                smiles = record["smiles"]
                name = record["name"]
                source = record["source"]
                input_id = record["id"]
                counters["molecules_total"] += 1
                outcome = (
                    MoleculeProtonation(smiles, (), error=record["error"])
                    if record["error"] else enumerate_protonation_states(smiles, settings)
                )
                self._update_counters(counters, outcome)
                if not outcome.succeeded:
                    if len(failures) < FAILURE_PREVIEW_LIMIT:
                        failures.append({"input_id": input_id, "smiles": smiles, "error": str(outcome.error)})
                    writer.writerow(
                        self._failure_row(index, source, input_id, name, smiles, outcome)
                    )
                else:
                    for variant_index, variant in enumerate(outcome.variants, start=1):
                        variant_id = f"{input_id}_p{variant_index}"
                        smiles_handle.write(f"{variant.smiles}\t{variant_id}\n")
                        writer.writerow(
                            {
                                "input_index": index,
                                "input_source": source,
                                "input_id": input_id,
                                "input_name": name or "",
                                "input_smiles": smiles,
                                "variant_index": variant_index,
                                "variant_id": variant_id,
                                "protonated_smiles": variant.smiles,
                                "protonation_states": ";".join(variant.states),
                                "formal_charge": (
                                    "" if variant.formal_charge is None else variant.formal_charge
                                ),
                                "num_variants": len(outcome.variants),
                                "has_ionizable_site": str(outcome.has_ionizable_site).lower(),
                                "engine_fallback": str(outcome.engine_fallback).lower(),
                                "status": "ok",
                                "error": "",
                            }
                        )
                progress.update(completed)

        if counters["molecules_with_engine_fallback"]:
            run_logger.warning(
                "%d molecule(s) were returned unchanged by the Dimorphite-DL fallback; "
                "their ionization state is not predicted.",
                counters["molecules_with_engine_fallback"],
            )

        metrics: dict[str, Any] = dict(counters)
        metrics.update(
            {
                "mean_variants_per_molecule": (
                    counters["variants_total"] / counters["molecules_succeeded"]
                    if counters["molecules_succeeded"]
                    else 0.0
                ),
                "ph_min": settings.ph_min,
                "ph_max": settings.ph_max,
                "precision": settings.precision,
                "dimorphite_dl_version": version,
            }
        )
        summary = {
            "dimorphite_dl_version": version,
            "settings": {
                "ph_min": settings.ph_min,
                "ph_max": settings.ph_max,
                "precision": settings.precision,
                "max_variants": settings.max_variants,
                "validate_output": settings.validate_output,
                "canonicalize_output": settings.canonicalize,
            },
            "input_source": input_source,
            "counters": counters,
            "failures_preview": failures[:FAILURE_PREVIEW_LIMIT],
            "failures_total": counters["molecules_failed"],
            "prediction_scope": (
                "Predicted ionization states from Dimorphite-DL substructure pKa "
                "statistics. Not a measurement and not a pKa calculation."
            ),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        run_logger.info(
            "Wrote %d protonation state(s) for %d of %d input molecule(s)",
            counters["variants_total"],
            counters["molecules_succeeded"],
            counters["molecules_total"],
        )

        extra = {
            "settings": summary["settings"],
            "dimorphite_dl_version": version,
            "failures_preview": failures[:FAILURE_PREVIEW_LIMIT],
            "failures_total": counters["molecules_failed"],
        }
        paths = {
            "protonated_smi": smiles_path,
            "protonation_csv": table_path,
            "summary_json": summary_path,
        }
        return metrics, extra, paths

    @staticmethod
    def _update_counters(counters: dict[str, Any], outcome: MoleculeProtonation) -> None:
        """Accumulate run counters from one molecule's outcome."""
        counters["variants_rejected"] += outcome.variants_rejected
        counters["duplicates_removed"] += outcome.duplicates_removed
        if outcome.engine_fallback:
            counters["molecules_with_engine_fallback"] += 1
        if not outcome.succeeded:
            counters["molecules_failed"] += 1
            return
        counters["molecules_succeeded"] += 1
        counters["variants_total"] += len(outcome.variants)
        if not outcome.has_ionizable_site:
            counters["molecules_without_ionizable_site"] += 1

    @staticmethod
    def _failure_row(
        index: int,
        input_source: str,
        input_id: str,
        name: str | None,
        smiles: str,
        outcome: MoleculeProtonation,
    ) -> dict[str, Any]:
        """Build the audit row kept for an input that produced no state."""
        return {
            "input_index": index,
            "input_source": input_source,
            "input_id": input_id,
            "input_name": name or "",
            "input_smiles": smiles,
            "variant_index": "",
            "variant_id": "",
            "protonated_smiles": "",
            "protonation_states": "",
            "formal_charge": "",
            "num_variants": 0,
            "has_ionizable_site": str(outcome.has_ionizable_site).lower(),
            "engine_fallback": str(outcome.engine_fallback).lower(),
            "status": "failed",
            "error": str(outcome.error),
        }



def _record(source: str, index: int, smiles: str, name: str, error: str = "") -> dict[str, Any]:
    """Use the original record position to disambiguate equal names or structures."""
    return {
        "source": source, "index": index, "name": name.strip(), "smiles": smiles.strip(),
        "id": f"mol_{index}", "error": error or ("" if smiles.strip() else "Missing SMILES"),
    }
