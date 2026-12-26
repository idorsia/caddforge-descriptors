"""PhESa's scientific partition and collection policies (no scheduler code)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterator

from caddforge.core import Result, JobStatus
from caddforge.core.job import Job
from caddforge.config.distribution import DistributionConfig
from caddforge.core.execution import load_result_for_job
from caddforge.core.filesystem import copy_verified, file_sha256
from caddforge.core.compression import is_gzip_path
from caddforge.core.runtime_inputs import materialize_gzip_input
from .workflow import PhesaConfig, PhesaWorkflow, _candidate_id_store


def prepare(config: PhesaConfig, directory: Path, options: DistributionConfig) -> Iterator[PhesaConfig]:
    """Retain exact candidates and bind bounded identity-preserving chunks."""
    directory.mkdir(parents=True, exist_ok=True)
    retained = config.model_dump()
    labels = {}
    from cadd_descriptors.tool import PhesaTool
    for port in PhesaTool.input_ports:
        field = port.config_field
        value = getattr(config, field)
        if value is None:
            continue
        sources = value if isinstance(value, list) else [value]
        targets = []
        for index, source in enumerate(sources):
            target = directory / "sources" / field / str(index) / Path(source).name
            copy_verified(Path(source), target)
            if is_gzip_path(source):
                target = materialize_gzip_input(target, directory / "decoded")
            targets.append(target)
            labels[str(target)] = str(source)
        retained[field] = targets if isinstance(value, list) else targets[0]
    retained_config = type(config).model_validate(retained)
    workflow = PhesaWorkflow(retained_config)
    # Count only when an explicit number of chunks was requested.
    size = options.chunk_size
    if size is None:
        count = sum(1 for _ in workflow._iter_candidate_records(disk_ids=True))
        size = max(1, math.ceil(count / options.chunks))
    stream = None
    manifest = None
    count = 0
    try:
        for index, record in enumerate(workflow._iter_candidate_records(directory / "molecules")):
            if index % size == 0:
                if stream is not None:
                    stream.close()
                    yield bind(retained_config, manifest)
                manifest = directory / f"chunk_{index // size:05d}.jsonl"
                stream = manifest.open("w")
            record["source"] = labels.get(str(record["source"]), record["source"])
            if record.get("sdf_file"):
                record["sdf_sha256"] = file_sha256(Path(record["sdf_file"]))
            stream.write(json.dumps(record, default=str) + "\n")
            count += 1
        if stream is not None:
            stream.close()
            yield bind(retained_config, manifest)
        if not count:
            raise ValueError("No valid PhESa candidates")
    finally:
        if stream is not None:
            stream.close()


def bind(config: PhesaConfig, manifest: Path) -> PhesaConfig:
    data = config.model_dump()
    data.update(candidate_smiles=None, candidate_smiles_file=None, candidate_sdf_files=None,
                candidate_records_manifest=manifest,
                distribution=config.distribution.model_copy(update={"enabled": False}))
    return type(config).model_validate(data)


def verify(job: Job, config: PhesaConfig, result: Result) -> None:
    """Verify committed tables and exact alignment pairs before worker-side reuse."""
    root = Path(job.run_directory).resolve()
    checksums = result.extra.get("artifact_sha256")
    if not checksums:
        raise ValueError("PhESa result has no verified artifact inventory")
    for key, expected in checksums.items():
        path = Path(result.paths[key]).resolve()
        if not path.is_relative_to(root) or file_sha256(path) != expected:
            raise ValueError("Committed PhESa artifact content changed")
    with Path(result.paths["alignment_manifest_csv"]).open(newline="") as stream:
        for row in csv.DictReader(stream):
            for field, checksum in (("candidate_file", "candidate_sha256"), ("reference_file", "reference_sha256")):
                if row.get(field):
                    path = Path(row[field]).resolve()
                    if not path.is_relative_to(root) or file_sha256(path) != row.get(checksum):
                        raise ValueError("Committed PhESa alignment content changed")


def collect(parent: Job, config: PhesaConfig, children: list[Job]) -> Result:
    """Collect committed attempts, preserving exact per-candidate alignment pairs."""
    root = Path(parent.run_directory)
    output = root / "results"
    output.mkdir(parents=True, exist_ok=True)
    scores = output / config.scores_csv_name
    aligned = output / config.aligned_dir_name
    aligned.mkdir(parents=True, exist_ok=True)
    manifest = aligned / "manifest.csv"
    pairs = output / "alignments.csv"
    payload = output / "phesa_results.json"
    successes = failed = 0
    total = 0.0
    best = None
    representative = None
    missing = []
    score_columns = ["candidate_id", "source_type", "source", "source_record_index", "source_record_name",
                     "total_similarity", "pharmacophore_similarity", "shape_similarity", "volume_contribution",
                     "aligned_reference_sdf", "aligned_candidate_sdf"]
    merged_index = 0
    pair_columns = [*score_columns, "source_id", "reference_id", "merged_record_index", "alignment_id", "candidate_file", "reference_file", "candidate_record_index",
                    "reference_record_index", "coordinate_frame", "outcome", "error", "candidate_sha256", "reference_sha256"]
    with _candidate_id_store(True) as score_ids, _candidate_id_store(True) as pair_ids, scores.open("w", newline="") as score_file, pairs.open("w", newline="") as pair_file:
        score_writer = csv.DictWriter(score_file, score_columns)
        pair_writer = csv.DictWriter(pair_file, pair_columns)
        score_writer.writeheader()
        pair_writer.writeheader()
        for child in children:
            result = load_result_for_job(child)
            if result is None or not result.paths.get("scores_csv"):
                missing.append(child.id)
                continue
            verify(child, config, result)
            if result.status != JobStatus.COMPLETED and not result.extra.get("failures"):
                missing.append(child.id)
            failed += len(result.extra.get("failures", []))
            with Path(result.paths["scores_csv"]).open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["candidate_id"] in score_ids:
                        raise ValueError("Duplicate candidate identity in collected scores")
                    score_ids.add(row["candidate_id"])
                    score_writer.writerow(row)
                    value = float(row["total_similarity"])
                    total += value
                    best = value if best is None else max(best, value)
                    successes += 1
            with Path(result.paths["alignment_manifest_csv"]).open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["alignment_id"] in pair_ids:
                        raise ValueError("Duplicate alignment identity in collected results")
                    pair_ids.add(row["alignment_id"])
                    for key in ("candidate_file", "reference_file"):
                        if row.get(key):
                            path = Path(row[key]).resolve()
                            if not path.is_relative_to(Path(child.run_directory).resolve()) or not path.is_file():
                                raise ValueError("Unverified alignment resource in child result")
                            checksum = row.get("candidate_sha256" if key == "candidate_file" else "reference_sha256")
                            if not checksum or file_sha256(path) != checksum:
                                raise ValueError("Alignment resource content changed after publication")
                    if representative is None and row.get("reference_file"):
                        representative = Path(row["reference_file"])
                    if config.write_merged_aligned_candidates_sdf and row.get("candidate_file"):
                        merged_index += 1
                        row["merged_record_index"] = merged_index
                    else:
                        row["merged_record_index"] = None
                    pair_writer.writerow(row)
    copy_verified(scores, manifest)
    reference = aligned / "reference.sdf"
    if representative:
        copy_verified(representative, reference)
    # Scientific JSON stays on disk; canonical Result carries only bounded metadata.
    with payload.open("w") as stream:
        stream.write('{"reference":' + json.dumps({
            "source_type": "smiles" if config.reference_smiles else "sdf" if config.reference_sdf else "phesa",
            "source": config.reference_smiles or str(config.reference_sdf or config.reference_phesa_file),
            "aligned_reference_sdf": str(Path(parent.metadata.get("publication_root", root)) / reference.relative_to(root)) if representative else None}) + ',"candidates":[')
        first = True
        for child in children:
            result = load_result_for_job(child)
            for row in (result.extra.get("candidates", []) if result else []):
                stream.write(("" if first else ",") + json.dumps(row))
                first = False
        stream.write('],"failures":[')
        first = True
        for child in children:
            result = load_result_for_job(child)
            rows = result.extra.get("failures", []) if result else []
            if child.id in missing:
                rows = [*rows, {"job_id": child.id, "error": "Missing committed chunk outputs"}]
            for row in rows:
                stream.write(("" if first else ",") + json.dumps(row))
                first = False
        stream.write("]}")
    paths = dict(scores_csv=scores, aligned_manifest_csv=manifest, alignment_manifest_csv=pairs, results_json=payload)
    if representative:
        paths["aligned_reference_sdf"] = reference
    if config.write_merged_aligned_candidates_sdf:
        merged = aligned / config.merged_aligned_candidates_sdf_name
        with merged.open("w") as destination:
            with pairs.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row.get("candidate_file"):
                        with Path(row["candidate_file"]).open() as source:
                            for block in iter(lambda: source.read(1024 * 1024), ""):
                                destination.write(block)
        paths["merged_aligned_candidates_sdf"] = merged
    metrics = {"candidates_succeeded": successes, "candidates_failed": failed}
    if missing:
        metrics["chunks_unavailable"] = len(missing)
    if successes:
        metrics.update(best_total_similarity=best, mean_total_similarity=total / successes)
    return Result(parent.id, "phesa", JobStatus.COMPLETED if successes and not failed and not missing else JobStatus.FAILED,
                  metrics, paths, {"artifact_sha256": {key: file_sha256(path) for key, path in paths.items()},
                  "unavailable_outputs": {"aligned_candidates_dir": "Distributed candidates are indexed by aligned_manifest_csv"}})
