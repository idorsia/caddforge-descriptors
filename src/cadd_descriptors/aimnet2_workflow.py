"""Common job lifecycle for molecular AIMNet2-2025 workflows."""

from __future__ import annotations

import csv
import json
import logging
from abc import abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.core.execution import default_run_directory
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.reporting import report_advance, report_stage, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.workflow import Workflow
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rdkit import Chem
from rdkit.Chem import AllChem

from .conformers.clustering import cluster_conformers
from .conformers.generation import generate_conformers, mol_from_smiles, seed_everything
from .conformers.hydration import WATER_COUNT
from .conformers.optimization import (
    FMAX,
    HYDRATED_MAX_STEPS,
    MAX_STEPS,
    WATER_SPRING,
    XH_EXTENSION,
    XH_SPRING,
    GeometryError,
    optimize_conformer,
    protonation,
)
from .conformers.ranking import select_top_n
from .potentials.aimnet2 import MODEL, Aimnet2Potential, validate_chemistry

logger = logging.getLogger(__name__)
Record = dict[str, Any]


class NoValidGeometry(GeometryError):
    def __init__(self, rejected: list[Record]):
        self.rejected = rejected
        reasons = ", ".join(dict.fromkeys(r["error"] for r in rejected))
        super().__init__(f"All {len(rejected)} representatives rejected: {reasons}")


class OptimizationOptions(BaseModel):
    """Settings shared only by the two workflows that generate coordinates."""

    model_config = ConfigDict(extra="forbid")
    optimize_geometry: bool = Field(
        True,
        description="Optimize cluster representatives with AIMNet2 before ranking. "
        "Disable to score MMFF94s coordinates directly.",
    )
    water_shell: bool = Field(
        False,
        description="Optimize with four temporary waters. Only the ligand is scored and exported.",
    )

    @model_validator(mode="after")
    def validate_water_shell(self):
        if self.water_shell and not self.optimize_geometry:
            raise ValueError("water_shell requires optimize_geometry to be enabled")
        return self


def write_table(path: Path, columns: tuple[str, ...], rows) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(
                ";".join(map(str, v)) if isinstance(v, list) else v
                for v in (row[key] for key in columns)
            )
    return path


class Aimnet2Workflow(Workflow):
    section = "descriptors"
    stage = "AIMNet2-2025 single-point calculation"

    def __init__(self, config, **_compat):
        self.config = config

    def _default_run_directory(self, job_id: str) -> Path:
        return self.config.run_directory or default_run_directory(Path("runs"), job_id)

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        root = self._default_run_directory(job_id).resolve()
        root.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=root,
            metadata={
                "input_source": self.config.input_source(),
                "model_name": MODEL,
                "section": self.section,
            },
        )
        (root / "config.json").write_text(self.config.model_dump_json(indent=2), encoding="utf-8")
        job.save_metadata(root / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    @abstractmethod
    def evaluate(self, mol: Chem.Mol, potential: Aimnet2Potential) -> Record:
        """Return scientific values for one input."""

    @abstractmethod
    def write_outputs(self, root: Path, entries: list[Record]) -> dict[str, Path]:
        """Write workflow-specific files and return their artifact bindings."""

    def summarize(self, entries: list[Record], metrics: Record) -> Record:
        return {}

    def method_metadata(self) -> Record:
        return {}

    @reported_workflow("cadd_descriptors.aimnet2")
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        root = job.run_directory or self._default_run_directory(job.id)
        results = root / "results"
        results.mkdir(parents=True, exist_ok=True)
        job.started_at = datetime.now().astimezone()
        update_status(
            job.id,
            JobStatus.RUNNING,
            started_at=job.started_at,
            registry_path=self.config.registry_path,
        )
        payload: Record = {"molecules": [], "failures": []}
        entries, failures = payload["molecules"], payload["failures"]
        result = Result(job.id, self.tool_name, JobStatus.FAILED, extra=payload)
        try:
            report_stage(self.stage)
            records = self.config.resolved_inputs()
            if not records:
                raise ValueError("No input records")
            potential = Aimnet2Potential(self.config.device)
            provenance = {**potential.provenance, **self.method_metadata()}
            payload.update(provenance)
            job.metadata.update(provenance, num_inputs=len(records))
            for ordinal, item in enumerate(records, 1):
                index = int(item.get("source_record") or ordinal)
                identity = {
                    "source_record": index,
                    "name": item.get("name"),
                    "smiles": item.get("smiles"),
                }
                try:
                    if item.get("error"):
                        raise ValueError(item["error"])
                    mol = item.get("mol")
                    if mol is None:
                        mol = mol_from_smiles(item["smiles"])
                    validate_chemistry(mol)
                    entry = self.evaluate(mol, potential)
                    entries.append({**identity, "formal_charge": Chem.GetFormalCharge(mol), **entry})
                except Exception as exc:  # noqa: BLE001 - preserve valid batch records
                    logger.warning("Record %d failed: %s", index, exc)
                    failure = {**identity, "error": str(exc)}
                    if isinstance(exc, NoValidGeometry):
                        failure["rejected_conformers"] = exc.rejected
                    failures.append(failure)
            result.metrics.update(molecules_succeeded=len(entries), molecules_failed=len(failures))
            if provenance.get("optimize_geometry"):
                result.metrics["conformers_optimized"] = sum(
                    len(e["optimization_steps"]) for e in entries
                )
                result.metrics["conformers_rejected"] = sum(
                    len(e.get("rejected_conformers", [])) for e in entries + failures
                )
            job.metadata.update(result.metrics)
            result.paths.update(self.write_outputs(results, entries))
            payload.update(self.summarize(entries, result.metrics))
            summary = results / "results.json"
            summary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
            result.paths["results_json"] = summary
            if not failures:
                result.status = JobStatus.COMPLETED
        except Exception as exc:
            # A failed output writer can leave in-memory RDKit molecules in entries.
            result.extra = {"error": str(exc)}
            raise
        finally:
            job.status = result.status
            job.finished_at = datetime.now().astimezone()
            job.save_metadata(root / "metadata.json")
            update_status(
                job.id, job.status, finished_at=job.finished_at, registry_path=self.config.registry_path
            )
            result.save(results / "result_record.json")
        return result


class RankedWorkflow(Aimnet2Workflow):
    stage = "Conformer generation and AIMNet2-2025 scoring"

    def method_metadata(self):
        return {
            "optimize_geometry": self.config.optimize_geometry,
            "water_shell": self.config.water_shell,
            "water_count": WATER_COUNT if self.config.water_shell else 0,
            "energy_scope": "isolated ligand without restraint energy",
            "optimizer": {
                "algorithm": "ASE BFGS with polar X–H restraints",
                "max_steps": HYDRATED_MAX_STEPS if self.config.water_shell else MAX_STEPS,
                "fmax_ev_per_angstrom": FMAX,
                "xh_extension_angstrom": XH_EXTENSION,
                "xh_spring_ev_per_angstrom2": XH_SPRING,
                "water_spring_ev_per_angstrom2": WATER_SPRING if self.config.water_shell else None,
            }
            if self.config.optimize_geometry
            else None,
        }

    def evaluate(self, mol: Chem.Mol, potential: Aimnet2Potential) -> Record:
        if len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError("Conformer generation requires a single connected molecule")
        if not AllChem.MMFFHasAllMoleculeParams(Chem.AddHs(mol)):
            raise ValueError(
                "Missing MMFF94s parameters. Use aimnet2-single-point with a prepared 3D SDF."
            )
        seed_everything()
        settings = self.config.to_conformer_settings()
        ensemble = generate_conformers(mol, settings)
        if protonation(ensemble) != protonation(mol):
            raise ValueError("Protonation changed during conformer generation")
        clusters, reps = cluster_conformers(ensemble, settings.rmsd_cluster_thresh)
        steps, rejected = {}, []
        candidates = list(map(int, reps))
        if self.config.optimize_geometry:
            report_stage("AIMNet2 geometry optimization", total=len(reps), unit="conformers")
            for position, cid in enumerate(candidates, 1):
                try:
                    steps[str(cid)] = optimize_conformer(
                        ensemble, cid, potential.calculator, hydrate=self.config.water_shell
                    )
                except GeometryError as exc:
                    logger.warning("Rejected conformer %s: %s", cid, exc)
                    rejected.append({"conf_id": cid, "error": str(exc)})
                report_advance(position)
            if not steps:
                raise NoValidGeometry(rejected)
            candidates = list(map(int, steps))

        report_stage("AIMNet2 ligand scoring")
        ids, energies = select_top_n(
            ensemble, candidates, settings, potential, merge_minima=self.config.optimize_geometry
        )
        return dict(
            top_conf_ids=list(map(int, ids)),
            top_aimnet2_energies_hartree=energies.tolist(),
            optimize_geometry=self.config.optimize_geometry,
            water_count=WATER_COUNT if self.config.water_shell else 0,
            optimization_steps=steps,
            rejected_conformers=rejected,
            num_rejected=len(rejected),
            num_clusters=len(clusters),
            num_representatives=len(reps),
            **self.measure(ensemble, ids, energies),
        )

    @abstractmethod
    def measure(self, ensemble, ids, energies) -> Record:
        """Compute properties of the selected representatives."""
