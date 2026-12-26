"""Workflow and config for PheSA shape/pharmacophore similarity."""

from __future__ import annotations

import csv
import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, model_validator
from rdkit import Chem

from .stereo import absolute_molblock, assigned_stereo, verify_stereo

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow
from caddforge.core.execution import default_run_directory
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.lifecycle import execute_job
from caddforge.core.reporting import reported_workflow, current_reporter, reporting_settings
from caddforge.core.filesystem import copy_verified, file_sha256
from caddforge.core.artifact_sync import publish_closed_tree
from cadd_descriptors.inputs import load_smiles_file, iter_smiles_file

logger = logging.getLogger(__name__)

SCORE_COLUMNS = ["candidate_id", "source_type", "source", "source_record_index", "source_record_name",
                     "total_similarity", "pharmacophore_similarity", "shape_similarity", "volume_contribution",
                     "aligned_reference_sdf", "aligned_candidate_sdf"]
PAIR_COLUMNS = [*SCORE_COLUMNS, "source_id", "reference_id", "merged_record_index", "alignment_id", "candidate_file", "reference_file", "candidate_record_index",
                    "reference_record_index", "coordinate_frame", "outcome", "error", "candidate_sha256", "reference_sha256"]



@contextmanager
def _candidate_id_store(on_disk: bool):
    """Bound identity memory for file-backed partition preparation."""
    if not on_disk:
        yield set()
        return
    connection = sqlite3.connect("")
    connection.execute("PRAGMA cache_size=-2048")
    connection.execute("CREATE TABLE ids (value TEXT PRIMARY KEY)")
    connection.execute("CREATE TABLE counters (stem TEXT PRIMARY KEY, next_value INTEGER)")
    class Seen:
        def __contains__(self, value):
            return connection.execute("SELECT 1 FROM ids WHERE value=?", (value,)).fetchone() is not None
        def add(self, value):
            connection.execute("INSERT INTO ids VALUES (?)", (value,))
        def next_suffix(self, stem):
            row = connection.execute("SELECT next_value FROM counters WHERE stem=?", (stem,)).fetchone()
            return row[0] if row else 1
        def remember_suffix(self, stem, value):
            connection.execute("INSERT OR REPLACE INTO counters VALUES (?, ?)", (stem, value))
    try:
        yield Seen()
    finally:
        connection.close()


class PhesaConfig(BaseConfig):
    """Validated configuration for PheSA similarity runs."""

    reference_smiles: str | None = Field(
        default=None,
        description="Reference molecule as a SMILES string.",
    )
    reference_sdf: Path | None = Field(
        default=None,
        description="Reference molecule as an SDF file.",
    )
    reference_phesa_file: Path | None = Field(
        default=None,
        description="Text file containing one encoded PheSA reference descriptor.",
    )
    candidate_smiles: list[str] | None = Field(
        default=None,
        description="Candidate molecules as SMILES strings.",
    )
    candidate_smiles_file: Path | None = Field(default=None, description="Candidate SMILES file (.smi, .smiles, .txt, CSV or TSV).")
    candidate_smiles_column: str = Field(default="smiles", min_length=1, description="SMILES column in a headered CSV/TSV candidate file.")
    candidate_sdf_files: list[Path] | None = Field(
        default=None,
        description="Candidate molecule SDF files. Each molecule record is treated as one candidate.",
    )
    candidate_records_manifest: Path | None = Field(default=None, description="Retained candidate records with exact identities and source mappings.")
    max_confs: int = Field(
        default=200,
        ge=1,
        description="Maximum number of conformers generated for PheSA descriptors.",
    )
    pp_weight: float = Field(
        default=0.5,
        ge=0,
        description="Pharmacophore point weight used by PheSA.",
    )
    scores_csv_name: str = Field(
        default="scores.csv",
        description="Filename for the tabular similarity scores.",
    )
    aligned_dir_name: str = Field(
        default="aligned",
        description="Directory name for aligned reference and candidate SDF files.",
    )
    write_merged_aligned_candidates_sdf: bool = Field(
        default=False,
        description="Whether to write one merged SDF containing all successfully aligned candidates.",
    )
    merged_aligned_candidates_sdf_name: str = Field(
        default="aligned_candidates.sdf",
        min_length=1,
        description="Filename for the merged aligned candidate SDF under the aligned output directory.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> "PhesaConfig":
        """Ensure one reference source and one non-empty candidate source are configured."""
        reference_sources = [bool(self.reference_smiles), bool(self.reference_sdf), bool(self.reference_phesa_file)]
        if sum(reference_sources) != 1:
            raise ValueError("Provide exactly one of: reference_smiles, reference_sdf, reference_phesa_file.")

        candidate_sources = [bool(self.candidate_smiles), bool(self.candidate_sdf_files), bool(self.candidate_smiles_file), bool(self.candidate_records_manifest)]
        if sum(candidate_sources) != 1:
            raise ValueError("Provide exactly one of: candidate_smiles, candidate_sdf_files, candidate_smiles_file.")
        if self.candidate_smiles is not None and len(self.candidate_smiles) == 0:
            raise ValueError("candidate_smiles must contain at least one molecule.")
        if self.candidate_sdf_files is not None and len(self.candidate_sdf_files) == 0:
            raise ValueError("candidate_sdf_files must contain at least one file.")
        return self

    def reference_source(self) -> str:
        """Return a short reference source label for metadata."""
        if self.reference_smiles:
            return "inline_smiles"
        if self.reference_sdf:
            return f"file:{self.reference_sdf}"
        if self.reference_phesa_file:
            return f"file:{self.reference_phesa_file}"
        return "unknown"

    def candidate_source(self) -> str:
        """Return a short candidate source label for metadata."""
        if self.candidate_smiles:
            return "inline_smiles"
        if self.candidate_smiles_file:
            return f"file:{self.candidate_smiles_file}"
        if self.candidate_sdf_files:
            return "sdf_files"
        return "unknown"

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Provide example values for CLI config templating."""
        example = super().example_dict()
        example.update(
            {
                "reference_smiles": "CCO",
                "reference_sdf": None,
                "reference_phesa_file": None,
                "candidate_smiles": ["CCCO", "CCCCO"],
                "candidate_sdf_files": None,
                "max_confs": 200,
                "pp_weight": 0.5,
                "write_merged_aligned_candidates_sdf": False,
                "merged_aligned_candidates_sdf_name": "aligned_candidates.sdf",
            }
        )
        return example


class PhesaWorkflow(Workflow):
    """Workflow that computes PheSA similarities and writes aligned SDFs."""

    tool_name = "phesa"
    section = "descriptors"

    def __init__(self, config: PhesaConfig, **_compat):
        self.config = config

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        return default_run_directory(Path("runs"), job_id)

    def prepare_job(self) -> Job:
        """Build a job object with metadata and persisted config."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "section": self.section,
                "reporting": reporting_settings(self.config),
                "reference_source": self.config.reference_source(),
                "candidate_source": self.config.candidate_source(),
                "max_confs": self.config.max_confs,
                "pp_weight": self.config.pp_weight,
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

    @staticmethod
    def _load_pyocl():
        try:
            import pyocl  # type: ignore
        except Exception as exc:  # pragma: no cover - import environment dependent
            raise RuntimeError(
                "pyocl is required for phesa. Install pyocl-idor>=0.8.3 and configure a Java 21 or newer runtime."
            ) from exc
        return pyocl

    @staticmethod
    def _load_phesa_handlers():
        try:
            from pyocl.chem.phesa import DescriptorHandlerShape, DescriptorHandlerShapeOneConf  # type: ignore
        except Exception as exc:  # pragma: no cover - import environment dependent
            raise RuntimeError(
                "pyocl.chem.phesa is required for phesa. Install pyocl-idor>=0.8.3 and configure a Java 21 or newer runtime."
            ) from exc
        return DescriptorHandlerShape, DescriptorHandlerShapeOneConf

    def _candidate_count(self) -> int:
        if self.config.candidate_smiles is not None:
            return len(self.config.candidate_smiles)
        if self.config.candidate_sdf_files is not None:
            return len(self._candidate_records())
        return 0

    @staticmethod
    def _slugify(text: str, default: str = "candidate") -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
        return cleaned or default

    @staticmethod
    def _sdf_record_name(mol: Chem.Mol) -> str | None:
        if mol.HasProp("_Name"):
            name = mol.GetProp("_Name").strip()
            if name:
                return name
        if mol.HasProp("name"):
            name = mol.GetProp("name").strip()
            if name:
                return name
        return None

    def _candidate_records(self, materialize_dir: Path | None = None) -> list[dict[str, Any]]:
        if self.config.candidate_records_manifest:
            with self.config.candidate_records_manifest.open() as stream:
                records = [json.loads(line) for line in stream if line.strip()]
            for record in records:
                candidate_id = record.get("candidate_id")
                if not isinstance(candidate_id, str) or candidate_id != self._slugify(candidate_id):
                    raise ValueError("Invalid candidate identity in retained manifest")
                if record.get("sdf_file") and materialize_dir is not None:
                    if file_sha256(Path(record["sdf_file"])) != record.get("sdf_sha256"):
                        raise ValueError("Retained candidate content changed")
                    target = materialize_dir / f"{record['candidate_id']}.sdf"
                    copy_verified(Path(record["sdf_file"]), target)
                    record["sdf_file"] = target
            return records
        return list(self._iter_candidate_records(materialize_dir))

    def _iter_candidate_records(self, materialize_dir: Path | None = None, *, disk_ids: bool = False):
        """Yield candidates in source order so partitioning never loads an SDF library."""
        with _candidate_id_store(materialize_dir is not None or disk_ids) as used_ids:
            suffixes: dict[str, int] = {}

            def _unique_id(base: str) -> str:
                stem = self._slugify(base)
                candidate = stem
                counter = used_ids.next_suffix(stem) if hasattr(used_ids, "next_suffix") else suffixes.get(stem, 1)
                while candidate in used_ids:
                    candidate = f"{stem}_{counter}"
                    counter += 1
                if counter > 1:
                    if hasattr(used_ids, "remember_suffix"):
                        used_ids.remember_suffix(stem, counter)
                    else:
                        suffixes[stem] = counter
                used_ids.add(candidate)
                return candidate

            if self.config.candidate_smiles is not None:
                for idx, smiles in enumerate(self.config.candidate_smiles, start=1):
                    yield {
                            "candidate_id": _unique_id(f"candidate_{idx}"),
                            "source_id": f"candidate_smiles:{idx}:1",
                            "source_type": "smiles",
                            "source": smiles,
                            "smiles": smiles,
                            "sdf_file": None,
                        }
                return

            if self.config.candidate_smiles_file is not None:
                path = self.config.candidate_smiles_file
                mode = path.suffix.lower().lstrip(".")
                for index, item in enumerate(iter_smiles_file(path, self.config.candidate_smiles_column, format=mode), 1):
                    yield {"candidate_id": _unique_id(item.get("name") or f"candidate_{index}"),
                                    "source_type": "smiles_file", "source": str(path),
                            "source_id": f"candidate_smiles_file:1:{item.get('source_record_index') or index}",
                                    "source_record_index": int(item.get("source_record_index") or index), "source_record_name": item.get("name"),
                                    "smiles": item["smiles"], "sdf_file": None}
                return

            if self.config.candidate_sdf_files is not None:
                for idx, sdf_file in enumerate(self.config.candidate_sdf_files, start=1):
                    path = Path(sdf_file)
                    if not path.exists():
                        raise ValueError(f"Candidate SDF file not found: {path}")
                    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
                    file_records = 0
                    for record_index, mol in enumerate(supplier, start=1):
                        if mol is None:
                            continue
                        file_records += 1
                        record_name = self._sdf_record_name(mol)
                        candidate_id = _unique_id(record_name or f"{path.stem or f'candidate_{idx}'}_{record_index}")
                        candidate_sdf = path
                        if materialize_dir is not None:
                            candidate_sdf = materialize_dir / f"{candidate_id}.sdf"
                            candidate_sdf.parent.mkdir(parents=True, exist_ok=True)
                            writer = Chem.SDWriter(str(candidate_sdf))
                            try:
                                writer.write(mol)
                            finally:
                                writer.close()
                        yield {
                                "candidate_id": candidate_id,
                                "source_type": "sdf",
                                "source_id": f"candidates:{idx}:{record_index}",
                                "source": str(path),
                                "source_record_index": record_index,
                                "source_record_name": record_name,
                                "smiles": None,
                                "sdf_file": candidate_sdf,
                            }
                    if file_records == 0:
                        raise ValueError(f"No valid molecules could be read from candidate SDF file: {path}")
                return

            raise ValueError("No candidates configured.")

    def _load_reference(self, pyocl, DescriptorHandlerShape, DescriptorHandlerShapeOneConf):
        if self.config.reference_phesa_file:
            path = self.config.reference_phesa_file
            label = getattr(self, "_submitted_config", self.config).reference_phesa_file
            try:
                encoded = path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"Could not read reference PheSA file: {label}") from exc
            if not encoded:
                raise ValueError(f"Reference PheSA file is empty: {label}")
            ref_handler = DescriptorHandlerShape()
            try:
                ref_shape = ref_handler.decode(encoded)
            except Exception as exc:
                raise ValueError(f"Could not decode reference PheSA file: {label}") from exc
            if ref_shape is None:
                raise ValueError(f"Could not decode reference PheSA file: {label}")
            return None, ref_shape, "phesa", ref_handler

        if self.config.reference_smiles:
            ref_mol = pyocl.convert.smiles_to_stereo_molecule(self.config.reference_smiles)
            self._require_atoms(ref_mol)
            ref_handler = DescriptorHandlerShape(
                instance=None,
                single_base_conformation=False,
                max_confs=self.config.max_confs,
                pp_weight=self.config.pp_weight,
            )
            return ref_mol, ref_handler.create_descriptor(ref_mol), "smiles", ref_handler

        if self.config.reference_sdf:
            ref_mol = pyocl.convert.mol_file_to_stereo_molecule(str(self.config.reference_sdf))
            self._require_atoms(ref_mol)
            ref_handler = DescriptorHandlerShapeOneConf()
            return ref_mol, ref_handler.create_descriptor(ref_mol), "sdf", ref_handler

        raise ValueError("No reference configured.")

    @staticmethod
    def _require_atoms(molecule: Any) -> None:
        """Reject empty conversions before the native shape solver can stall."""
        count = getattr(molecule, "get_all_atoms", None)
        if molecule is None or (callable(count) and count() == 0):
            raise ValueError("PheSA conversion yielded no atoms")

    def _load_candidate(self, pyocl, record: dict[str, Any]):
        if record["smiles"] is not None:
            source = assigned_stereo(Chem.MolFromSmiles(record["smiles"]))
            return pyocl.convert.smiles_to_stereo_molecule(record["smiles"]), source
        if record["sdf_file"] is not None:
            path = str(record["sdf_file"])
            source = assigned_stereo(Chem.MolFromMolFile(path))
            if source is not None:
                return pyocl.convert.mol_to_stereo_molecule(absolute_molblock(source)), source
            return pyocl.convert.mol_file_to_stereo_molecule(path), None
        raise ValueError(f"No molecule source for candidate {record['candidate_id']}.")

    def _candidate_handler(self, DescriptorHandlerShape):
        return DescriptorHandlerShape(
            instance=None,
            single_base_conformation=False,
            max_confs=self.config.max_confs,
            pp_weight=self.config.pp_weight,
        )

    @staticmethod
    def _component_at(components: list[Any], index: int) -> float | None:
        if len(components) <= index:
            return None
        value = components[index]
        if value is None:
            return None
        return float(value)

    @staticmethod
    def _stereo_sdf_content(pyocl, stereo_mol, title: str | None = None) -> str:
        converter = getattr(pyocl.convert, "stereo_molecule_to_mol", None)
        if converter is None:
            raise RuntimeError("pyocl.convert.stereo_molecule_to_mol is not available.")
        mol_content = str(converter(stereo_mol)).rstrip()
        if title:
            # SDF titles occupy a single line. Keep the original name in the manifest.
            title = " ".join(title.splitlines()).replace("$$$$", "____")
            lines = mol_content.splitlines()
            if lines:
                lines[0] = title
                mol_content = "\n".join(lines)
            else:
                mol_content = title
        if not mol_content.endswith("$$$$"):
            mol_content = f"{mol_content}\n$$$$"
        return f"{mol_content}\n"

    @staticmethod
    def _write_stereo_sdf(pyocl, stereo_mol, path: Path, title: str | None = None) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        mol_content = PhesaWorkflow._stereo_sdf_content(pyocl, stereo_mol, title=title)
        path.write_text(mol_content, encoding="utf-8")
        return mol_content

    @staticmethod
    def _java_instance(stereo_mol):
        getter = getattr(stereo_mol, "get_instance", None)
        if callable(getter):
            return getter()
        return stereo_mol

    @staticmethod
    def _first_preprocess_transform(ref_handler):
        getter = getattr(ref_handler, "getPreProcessTransformations", None)
        if not callable(getter):
            return None
        transformations = getter()
        if transformations is None:
            return None

        size = getattr(transformations, "size", None)
        if callable(size):
            if size() == 0:
                return None
            return transformations.get(0)

        try:
            return transformations[0]
        except (IndexError, TypeError):
            return None

    def _restore_reference_sdf_frame(self, alignment: list[Any], reference_back_transform) -> None:
        """Move a PheSA alignment pair from normalized space back to the input SDF frame."""
        if reference_back_transform is None:
            raise RuntimeError("PheSA reference preprocessing transform is unavailable.")
        for stereo_mol in alignment[:2]:
            reference_back_transform.apply(self._java_instance(stereo_mol))

    @staticmethod
    def _write_scores_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        fieldnames = SCORE_COLUMNS
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in fieldnames})

    @staticmethod
    def _write_manifest_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        PhesaWorkflow._write_scores_csv(path, rows)

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute through the common lifecycle, including direct Python calls."""
        if self.config.distribution.enabled:
            raise ValueError("Use submit_workflow for distributed execution")
        context = context or context_from_job(job)
        if not context.managed_execution:
            return execute_job(job, self._execute, context, registry_path=self.config.registry_path)
        return self._execute(job, context)

    @reported_workflow("cadd_descriptors.phesa")
    def _execute(self, job: Job, context: RuntimeContext | None = None) -> Result:
        context = context or context_from_job(job)
        reporter = current_reporter()
        root = Path(job.run_directory).resolve()
        work = context.scratch_subdir(f"phesa_{job.id}") if context.allocated_runtime else root
        work.mkdir(parents=True, exist_ok=True)
        reporter.stage("input_staging", summary="Retaining and staging exact PheSA inputs")
        original = self.config
        self._submitted_config = original
        updates = {}
        rewrites = {}
        try:
            for field in ("reference_sdf", "reference_phesa_file", "candidate_smiles_file", "candidate_sdf_files", "candidate_records_manifest"):
                value = getattr(original, field)
                if value is None:
                    continue
                paths = value if isinstance(value, list) else [value]
                staged = []
                for index, source in enumerate(paths):
                    # Runtime config rebinding may supply strings without model validation.
                    source = Path(source)
                    retained = root / "inputs" / "sources" / f"{field}_{index}" / source.name
                    try:
                        copy_verified(source, retained)
                    except OSError as error:
                        label = "reference PheSA file" if field == "reference_phesa_file" else field
                        raise ValueError(f"Could not stage {label}: {source}: {error}") from error
                    target = work / "inputs" / "sources" / f"{field}_{index}" / source.name
                    if target != retained:
                        copy_verified(retained, target)
                    rewrites[str(target)] = str(source)
                    staged.append(target)
                updates[field] = staged if isinstance(value, list) else staged[0]
            self.config = original.model_copy(update=updates)
            result = self._run_science(job, work)
            reporter.stage("publication", summary="Verifying PheSA results and alignment pairs")
            rewrites[str(work)] = str(root)
            def translate(value: Any) -> Any:
                if isinstance(value, Path):
                    return Path(translate(str(value)))
                if isinstance(value, str):
                    for source, destination in rewrites.items():
                        value = value.replace(source, destination)
                    return value
                if isinstance(value, dict):
                    return {key: translate(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [translate(item) for item in value]
                return value
            for path in (work / "results").rglob("*"):
                if path.suffix in {".json", ".csv"} and path.name != "progress.json":
                    content = path.read_text(encoding="utf-8")
                    path.write_text(translate(content), encoding="utf-8")
            result.paths = translate(result.paths)
            result.extra = translate(result.extra)
            report = publish_closed_tree(work / "results", root / "results")
            if not report.complete:
                raise OSError("PheSA result publication remains incomplete")
            result.extra["artifact_sha256"] = {key: file_sha256(Path(path)) for key, path in result.paths.items() if Path(path).is_file()}
            if not reporter.flush():
                raise OSError("PheSA reporting publication remains incomplete")
            context.request_scratch_cleanup()
            return result
        except BaseException:
            context.retain_scratch("PheSA execution or publication did not finish")
            raise
        finally:
            self.config = original

    def _run_science(self, job: Job, run_dir: Path) -> Result:
        """Run the unchanged native scientific protocol with observational reporting."""
        reporter = current_reporter()
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        results_json_path = results_dir / "phesa_results.json"
        scores_csv_path = results_dir / self.config.scores_csv_name
        aligned_dir = results_dir / self.config.aligned_dir_name
        aligned_candidates_dir = aligned_dir / "candidates"
        aligned_reference_sdf = aligned_dir / "reference.sdf"
        aligned_manifest_csv = aligned_dir / "manifest.csv"
        merged_aligned_candidates_sdf = aligned_dir / self.config.merged_aligned_candidates_sdf_name
        aligned_candidates_dir.mkdir(parents=True, exist_ok=True)

        candidate_input_dir = run_dir / "inputs" / "candidates"
        candidates = []
        alignment_rows = []
        candidate_results: list[dict[str, Any]] = []
        merged_candidate_sdf_blocks: list[str] = []
        failures: list[dict[str, str]] = []
        result_obj: Result | None = None
        error: Exception | None = None

        try:
            reporter.stage("input_loading", summary="Reading candidate molecules")
            candidates = self._candidate_records(materialize_dir=candidate_input_dir)
            reporter.stage("reference_preparation", summary="Preparing reference; native conformer timing is unavailable", eta_unavailable_reason="Native reference preparation has no measurable work counter")
            pyocl = self._load_pyocl()
            DescriptorHandlerShape, DescriptorHandlerShapeOneConf = self._load_phesa_handlers()
            _ref_mol, ref_shape, reference_mode, ref_handler = self._load_reference(
                pyocl,
                DescriptorHandlerShape,
                DescriptorHandlerShapeOneConf,
            )
            reference_back_transform = (
                self._first_preprocess_transform(ref_handler) if reference_mode == "sdf" else None
            )

            first_reference_written = False
            progress = reporter.stage("candidate_scoring", total=len(candidates), unit="candidate attempts", summary="Scoring candidates; costs vary between molecules")
            for index, record in enumerate(candidates, 1):
                candidate_id = record["candidate_id"]
                reference_port = {"sdf": "reference_sdf", "smiles": "reference_smiles",
                                  "phesa": "reference_phesa_file"}[reference_mode]
                identity = {"reference_id": f"{reference_port}:1:1", "source_id": record.get("source_id")}
                try:
                    progress.update(index - 1, summary=f"Generating conformers for {candidate_id}", candidate_id=candidate_id, operation="conformer_generation")
                    candidate_mol, constraint = self._load_candidate(pyocl, record)
                    self._require_atoms(candidate_mol)
                    candidate_handler = self._candidate_handler(DescriptorHandlerShape)
                    candidate_shape = candidate_handler.create_descriptor(candidate_mol)
                    if constraint is not None:
                        verify_stereo(constraint, self._stereo_sdf_content(pyocl, candidate_shape.get_molecule()))
                    progress.update(index - 1, summary=f"Aligning {candidate_id}", operation="alignment")
                    similarity = float(candidate_handler.get_similarity(ref_shape, candidate_shape))
                    alignment = list(candidate_handler.get_previous_alignment())
                    components = list(candidate_handler.get_previous_phesa_result())
                    if len(alignment) < 2:
                        raise RuntimeError("PheSA alignment did not include reference and candidate molecules.")
                    if reference_mode == "sdf":
                        self._restore_reference_sdf_frame(alignment, reference_back_transform)

                    candidate_title = record.get("source_record_name") or candidate_id
                    candidate_sdf_content = self._stereo_sdf_content(pyocl, alignment[1], title=candidate_title)
                    if constraint is not None:
                        verify_stereo(constraint, candidate_sdf_content)

                    paired_reference = aligned_dir / "references" / f"{candidate_id}.sdf"
                    self._write_stereo_sdf(pyocl, alignment[0], paired_reference)
                    candidate_sdf = aligned_candidates_dir / f"{candidate_id}.sdf"
                    if not first_reference_written:
                        self._write_stereo_sdf(pyocl, alignment[0], aligned_reference_sdf)
                        first_reference_written = True
                    candidate_sdf.parent.mkdir(parents=True, exist_ok=True)
                    candidate_sdf.write_text(candidate_sdf_content, encoding="utf-8")

                    total_similarity = self._component_at(components, 0)
                    row = {
                        "candidate_id": candidate_id,
                        "source_type": record["source_type"],
                        "source": record["source"],
                        "source_record_index": record.get("source_record_index"),
                        "source_record_name": record.get("source_record_name"),
                        "total_similarity": total_similarity if total_similarity is not None else similarity,
                        "pharmacophore_similarity": self._component_at(components, 1),
                        "shape_similarity": self._component_at(components, 2),
                        "volume_contribution": self._component_at(components, 3),
                        "aligned_reference_sdf": str(aligned_reference_sdf),
                        "aligned_candidate_sdf": str(candidate_sdf),
                    }
                    pair = {**row, **identity, "alignment_id": candidate_id, "candidate_file": str(candidate_sdf),
                                           "candidate_sha256": file_sha256(candidate_sdf), "reference_sha256": file_sha256(paired_reference),
                                           "reference_file": str(paired_reference), "candidate_record_index": 1,
                                           "reference_record_index": 1, "coordinate_frame": "input_reference_sdf" if reference_mode == "sdf" else "native_phesa_alignment",
                                           "outcome": "succeeded", "error": ""}
                    if self.config.write_merged_aligned_candidates_sdf:
                        merged_candidate_sdf_blocks.append(candidate_sdf_content)
                        pair["merged_record_index"] = len(merged_candidate_sdf_blocks)
                    candidate_results.append(row)
                    alignment_rows.append(pair)
                except Exception as exc:  # pragma: no cover - per-candidate guard
                    logger.exception("PheSA failed for %s: %s", candidate_id, exc)
                    failures.append({"candidate_id": candidate_id, "error": str(exc)})
                    alignment_rows.append({**identity, "alignment_id": candidate_id, "candidate_id": candidate_id, "outcome": "failed", "error": str(exc)})
                finally:
                    reporter.tasks({"succeeded": len(candidate_results), "failed": len(failures), "pending": len(candidates) - index}, label="Candidates")
                    progress.update(index, summary=f"Processed {index}/{len(candidates)} candidates")

            reporter.stage("result_preparation", summary="Writing score tables and exact alignment pairs")
            status = JobStatus.COMPLETED if candidate_results and not failures else JobStatus.FAILED
            total_values = [float(row["total_similarity"]) for row in candidate_results]
            metrics: dict[str, float | int | str] = {
                "candidates_succeeded": len(candidate_results),
                "candidates_failed": len(failures),
            }
            if total_values:
                metrics["best_total_similarity"] = max(total_values)
                metrics["mean_total_similarity"] = sum(total_values) / len(total_values)

            results_payload = {
                "reference": {
                    "source_type": reference_mode,
                    "source": self.config.reference_smiles
                    or str(self.config.reference_sdf or self.config.reference_phesa_file),
                    "aligned_reference_sdf": str(aligned_reference_sdf) if aligned_reference_sdf.exists() else None,
                },
                "candidates": candidate_results,
                "failures": failures,
            }
            results_json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
            self._write_scores_csv(scores_csv_path, candidate_results)
            self._write_manifest_csv(aligned_manifest_csv, candidate_results)
            if self.config.write_merged_aligned_candidates_sdf and merged_candidate_sdf_blocks:
                merged_aligned_candidates_sdf.write_text(
                    "".join(merged_candidate_sdf_blocks),
                    encoding="utf-8",
                )

            alignment_manifest = results_dir / "alignments.csv"
            columns = PAIR_COLUMNS
            with alignment_manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, columns)
                writer.writeheader()
                writer.writerows(alignment_rows)
            paths = {
                "alignment_manifest_csv": alignment_manifest,
                "results_json": results_json_path,
                "scores_csv": scores_csv_path,
                "aligned_manifest_csv": aligned_manifest_csv,
                "aligned_candidates_dir": aligned_candidates_dir,
            }
            if aligned_reference_sdf.exists():
                paths["aligned_reference_sdf"] = aligned_reference_sdf
            if merged_aligned_candidates_sdf.exists():
                paths["merged_aligned_candidates_sdf"] = merged_aligned_candidates_sdf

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
            logger.exception("PheSA workflow failed: %s", exc)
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
                "num_candidates": len(candidates),
                "candidates_succeeded": len(candidate_results),
                "candidates_failed": len(failures),
            }
        )

        if error:
            raise error

        return result_obj
