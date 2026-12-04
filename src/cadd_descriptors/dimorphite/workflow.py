"""Workflow and config for Dimorphite-DL protonation-state enumeration."""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any, TextIO
from uuid import uuid4

from pydantic import Field, model_validator

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_logs import worker_logging
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.progress import StageProgress
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

from cadd_descriptors.inputs import (
    load_smiles_file,
    load_structure_file,
    records_from_smiles_list,
)

from .protonation import (
    MoleculeProtonation,
    ProtonationSettings,
    engine_version,
    enumerate_protonation_states,
)

logger = logging.getLogger(__name__)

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
    smiles_column: str = Field(
        default="smiles",
        description="Column name to read from a delimited SMILES file (CSV/TSV).",
    )
    ph_min: float = Field(
        default=6.4,
        ge=-5.0,
        le=20.0,
        description="Lower bound of the enumerated pH window.",
    )
    ph_max: float = Field(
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
        ]
        if sum(provided) != 1:
            raise ValueError(
                "Provide exactly one of: smiles, smiles_list, smiles_file, structure_file."
            )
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

    def resolved_inputs(self) -> list[dict[str, Any]]:
        """Materialize the configured input source into SMILES records."""
        if self.smiles:
            return [{"smiles": self.smiles, "name": None}]
        if self.smiles_list:
            return list(records_from_smiles_list(self.smiles_list))
        if self.smiles_file:
            return list(load_smiles_file(self.smiles_file, self.smiles_column))
        if self.structure_file:
            return [
                {"smiles": record["smiles"], "name": record.get("name")}
                for record in load_structure_file(self.structure_file)
            ]
        raise ValueError("No SMILES inputs resolved.")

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
        return "unknown"

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Provide usable placeholders for the mutually exclusive input sources."""
        example = super().example_dict()
        example.update(
            {
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "smiles_list": ["CC(=O)O", "NCCCN"],
                "smiles_file": "library.smi",
                "structure_file": "library.sdf",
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
        self._resolved_inputs: list[dict[str, Any]] | None = None

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        date_folder = datetime.now().astimezone().date().isoformat()
        return Path("runs") / date_folder / job_id

    def _write_config(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.config.model_dump(), indent=2, default=str), encoding="utf-8"
        )

    def _input_records(self) -> list[dict[str, Any]]:
        """Resolve and cache input records to avoid reading the input twice."""
        if self._resolved_inputs is None:
            self._resolved_inputs = self.config.resolved_inputs()
        return self._resolved_inputs

    def prepare_job(self) -> Job:
        """Allocate the run directory, persist metadata/config, and register the job."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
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
        self._write_config(run_dir / "config.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job, context: Any | None = None) -> Result:
        """Enumerate protonation states for every input molecule.

        Args:
            job: Prepared job.
            context: Runtime context supplied by the executor; unused because the
                workflow writes directly into the persistent run directory.

        Returns:
            Result: Standardized result with metrics and output paths.
        """
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(
            job.id,
            JobStatus.RUNNING,
            started_at=started_at,
            registry_path=self.config.registry_path,
        )

        # Backends redirect stdout into the job's stdout.log, so the shared worker
        # logging helper writes there without a second file handler competing for
        # the same file. Running the workflow directly logs to the console.
        stream: TextIO = sys.stdout
        with worker_logging(
            LOGGER_NAME, stream, heartbeat_seconds=self.config.progress_interval_seconds
        ):
            run_logger = logging.getLogger(LOGGER_NAME)
            try:
                metrics, extra, paths = self._protonate(results_dir, run_logger)
                failed = int(metrics["molecules_failed"])
                succeeded = int(metrics["molecules_succeeded"])
                if succeeded == 0:
                    status = JobStatus.FAILED
                    run_logger.error("No input molecule could be protonated")
                elif failed and not self.config.ignore_failed_inputs:
                    status = JobStatus.FAILED
                    run_logger.error(
                        "%d input molecule(s) failed; see %s. Set ignore_failed_inputs "
                        "to accept partial libraries.",
                        failed,
                        paths["protonation_csv"].name,
                    )
                else:
                    status = JobStatus.COMPLETED
            except Exception as exc:
                run_logger.exception("Protonation-state enumeration failed")
                status = JobStatus.FAILED
                metrics = {"error": str(exc)}
                extra = {"error": f"{type(exc).__name__}: {exc}"}
                paths = {}

        result = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics,
            paths=dict(paths),
            extra=extra,
        )
        result.save(results_dir / "result_record.json")

        finished_at = datetime.now().astimezone()
        job.finished_at = finished_at
        job.status = status
        job.metadata.update(
            {key: metrics[key] for key in ("molecules_succeeded", "molecules_failed") if key in metrics}
        )
        job.save_metadata(run_dir / "metadata.json")
        update_status(
            job.id,
            status,
            finished_at=finished_at,
            registry_path=self.config.registry_path,
        )
        return result

    def _protonate(
        self, results_dir: Path, run_logger: logging.Logger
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
        records = self._input_records()
        smiles_path = results_dir / config.smiles_filename
        table_path = results_dir / config.table_filename
        summary_path = results_dir / config.summary_filename

        run_logger.info(
            "Enumerating protonation states with Dimorphite-DL %s for %d molecule(s): "
            "pH %.2f-%.2f, precision %.2f, max_variants %d",
            version,
            len(records),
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
            "molecules_total": len(records),
            "molecules_succeeded": 0,
            "molecules_failed": 0,
            "molecules_without_ionizable_site": 0,
            "molecules_with_engine_fallback": 0,
            "variants_total": 0,
            "variants_rejected": 0,
            "duplicates_removed": 0,
        }
        failures: list[dict[str, str]] = []
        used_ids: dict[str, int] = {}
        input_source = config.input_source()

        progress = StageProgress(
            "Protonating molecules",
            total=max(len(records), 1),
            logger=run_logger,
            interval_seconds=config.progress_interval_seconds,
            unit="molecules",
        )

        with smiles_path.open("w", encoding="utf-8", newline="") as smiles_handle, table_path.open(
            "w", encoding="utf-8", newline=""
        ) as table_handle:
            writer = csv.DictWriter(table_handle, fieldnames=list(TABLE_COLUMNS))
            writer.writeheader()
            for index, record in enumerate(records, start=1):
                smiles = str(record["smiles"])
                name = record.get("name") or None
                input_id = self._unique_input_id(name, smiles, used_ids)
                outcome = enumerate_protonation_states(smiles, settings)
                self._update_counters(counters, outcome)
                if not outcome.succeeded:
                    failures.append(
                        {"input_id": input_id, "smiles": smiles, "error": str(outcome.error)}
                    )
                    writer.writerow(
                        self._failure_row(index, input_source, input_id, name, smiles, outcome)
                    )
                else:
                    for variant_index, variant in enumerate(outcome.variants, start=1):
                        variant_id = f"{input_id}_p{variant_index}"
                        smiles_handle.write(f"{variant.smiles}\t{variant_id}\n")
                        writer.writerow(
                            {
                                "input_index": index,
                                "input_source": input_source,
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
                progress.update(index)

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
            "failures_total": len(failures),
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
            "failures_total": len(failures),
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
        if not outcome.succeeded:
            counters["molecules_failed"] += 1
            return
        counters["molecules_succeeded"] += 1
        counters["variants_total"] += len(outcome.variants)
        if not outcome.has_ionizable_site:
            counters["molecules_without_ionizable_site"] += 1
        if outcome.engine_fallback:
            counters["molecules_with_engine_fallback"] += 1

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

    @staticmethod
    def _unique_input_id(name: str | None, smiles: str, used: dict[str, int]) -> str:
        """Return a stable, unique identifier for one input molecule.

        Downstream stages join on these identifiers, so neither a repeated nor a
        missing input name may collapse two molecules into one record. A named
        input keeps its name; an unnamed one is identified by a digest of its
        SMILES rather than by its position, so the identifier survives a library
        being scattered across shard jobs where positions restart.

        Args:
            name: Input name, when the source provided one.
            smiles: Input SMILES, used when no name is available.
            used: Occurrence counts of the identifiers already assigned, updated
                in place.

        Returns:
            str: Identifier that is unique within this job.
        """
        base = (name or "").strip()
        if not base:
            digest = hashlib.sha1(smiles.encode("utf-8")).hexdigest()[:8]
            base = f"mol_{digest}"
        occurrence = used.get(base, 0) + 1
        used[base] = occurrence
        return base if occurrence == 1 else f"{base}__{occurrence}"
