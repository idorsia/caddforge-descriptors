"""Partition records and collect verified Dimorphite results."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from shutil import copyfileobj

from caddforge.config.distribution import DistributionConfig
from caddforge.core.execution import load_result_for_job
from caddforge.core.filesystem import file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.partitioning import split_path
from caddforge.core.result import Result

from .workflow import FAILURE_PREVIEW_LIMIT, TABLE_COLUMNS, DimorphiteConfig


def prepare(config: DimorphiteConfig, directory: Path, options: DistributionConfig) -> Iterator[DimorphiteConfig]:
    """Assign original record identities before splitting the retained manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "records.jsonl"
    with manifest.open("w", encoding="utf-8") as stream:
        for record in config.input_records():
            stream.write(json.dumps(record) + "\n")
    for path in split_path(manifest, directory, chunks=options.chunks,
                           chunk_size=options.chunk_size, strategy="lines"):
        yield config.model_copy(update={
            "smiles_file": None, "structure_file": None, "records_manifest": path,
        })


def verify(job: Job, config: DimorphiteConfig, result: Result) -> None:
    """Require owned, checksum-verified scientific artifacts."""
    root = Path(job.run_directory).resolve()
    for key in ("protonated_smi", "protonation_csv", "summary_json"):
        path = Path(result.paths[key]).resolve()
        if not path.is_relative_to(root) or file_sha256(path) != result.extra.get("artifact_sha256", {}).get(key):
            raise ValueError(f"Dimorphite artifact {key} failed verification for {job.id}")


def collect(job: Job, config: DimorphiteConfig, children: list[Job]) -> Result:
    """Merge ordered record audits and preserve the whole-library failure policy."""
    output = Path(job.run_directory) / "results"
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "protonated_smi": output / config.smiles_filename,
        "protonation_csv": output / config.table_filename,
        "summary_json": output / config.summary_filename,
    }
    counters = dict.fromkeys((
        "molecules_total", "molecules_succeeded", "molecules_failed",
        "molecules_without_ionizable_site", "molecules_with_engine_fallback",
        "variants_total", "variants_rejected", "duplicates_removed",
    ), 0)
    missing = []
    failures = []
    settings = config.to_protonation_settings()
    with paths["protonation_csv"].open("w", encoding="utf-8", newline="") as table, \
            paths["protonated_smi"].open("w", encoding="utf-8") as smiles:
        writer = csv.DictWriter(table, TABLE_COLUMNS)
        writer.writeheader()
        last_index = 0
        for child in children:
            result = load_result_for_job(child)
            if result is None or "protonation_csv" not in result.paths:
                missing.append(child.id)
                continue
            verify(child, config, result)
            for key in counters:
                counters[key] += int(result.metrics[key])
            failures.extend(result.extra["failures_preview"][:FAILURE_PREVIEW_LIMIT - len(failures)])
            with Path(result.paths["protonation_csv"]).open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    index = int(row["input_index"])
                    if index < last_index:
                        raise ValueError("Dimorphite chunk record order changed")
                    last_index = index
                    writer.writerow(row)
            with Path(result.paths["protonated_smi"]).open(encoding="utf-8") as source:
                copyfileobj(source, smiles)
    from .protonation import engine_version

    extra = {
        "settings": vars(settings), "dimorphite_dl_version": engine_version(),
        "failures_preview": failures, "failures_total": counters["molecules_failed"],
        "unavailable_chunks": missing,
    }
    paths["summary_json"].write_text(json.dumps({
        **extra, "input_source": config.input_source(), "counters": counters,
    }, indent=2), encoding="utf-8")
    extra["artifact_sha256"] = {key: file_sha256(path) for key, path in paths.items()}
    succeeded = counters["molecules_succeeded"]
    metrics = {
        **counters, "chunks_unavailable": len(missing),
        "mean_variants_per_molecule": counters["variants_total"] / succeeded if succeeded else 0.0,
        "ph_min": settings.ph_min, "ph_max": settings.ph_max, "precision": settings.precision,
        "dimorphite_dl_version": extra["dimorphite_dl_version"],
    }
    status = JobStatus.COMPLETED if (
        succeeded and not missing and (config.ignore_failed_inputs or not counters["molecules_failed"])
    ) else JobStatus.FAILED
    return Result(job.id, "dimorphite", status, metrics, paths, extra)
