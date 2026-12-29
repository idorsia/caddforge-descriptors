"""Workflow and config for ANI re-ranked conformer generation."""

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
from rdkit import Chem

from cadd_descriptors.ani_utils import ConformerSettings, mol_from_smiles
from cadd_descriptors.inputs import (
    load_smiles_file,
    load_structure_file,
    records_from_smiles_list,
)

from .pipeline import extract_conformer_mol, pipeline_ranked_conformers

logger = logging.getLogger(__name__)


class AniConformersConfig(BaseConfig):
    """Validated configuration for ANI re-ranked conformer generation."""

    @classmethod
    def from_smiles(cls, smiles: str, **kwargs: Any) -> "AniConformersConfig":
        """Create a config from a single SMILES while keeping other defaults."""
        return cls(smiles=smiles, **kwargs)

    @classmethod
    def from_smiles_list(cls, smiles_list: list[str], **kwargs: Any) -> "AniConformersConfig":
        """Create a config from an inline list of SMILES."""
        return cls(smiles_list=smiles_list, **kwargs)

    @classmethod
    def from_smiles_file(cls, smiles_file: Path, **kwargs: Any) -> "AniConformersConfig":
        """Create a config from a SMILES file (headerless or with a column)."""
        return cls(smiles_file=smiles_file, **kwargs)

    @classmethod
    def from_structure_file(cls, structure_file: Path, **kwargs: Any) -> "AniConformersConfig":
        """Create a config from an SDF file."""
        return cls(structure_file=structure_file, **kwargs)

    smiles: str | None = Field(None, description="Single SMILES string to evaluate.")
    smiles_list: list[str] | None = Field(
        default=None,
        description="Inline list of SMILES strings to evaluate as a batch.",
    )
    smiles_file: Path | None = Field(
        default=None,
        description="Path to a file containing SMILES (one per line, or delimited with a column).",
    )
    structure_file: Path | None = Field(
        default=None,
        description="Path to an SDF file containing molecules.",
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
    model_name: str = Field(
        "ANI2x",
        description="TorchANI model name to use (e.g., ANI2x).",
    )
    device: str | None = Field(
        default="cpu",
        description="Torch device string (cpu, cuda, cuda:0). Auto-selects if None.",
    )
    output_sdf_name: str = Field(
        default="ranked_conformers.sdf",
        description="Filename for the output SDF containing ranked conformers.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> "AniConformersConfig":
        """Ensure exactly one input source is provided."""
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
        return self

    def to_conformer_settings(self) -> ConformerSettings:
        """Convert validated config into ConformerSettings."""
        return ConformerSettings(
            num_confs=self.num_confs,
            rmsd_cluster_thresh=self.rmsd_cluster_thresh,
            max_mmff_iters=self.max_mmff_iters,
            top_n=self.top_n,
        )

    def resolved_inputs(self) -> list[dict[str, Any]]:
        """Materialize the configured inputs into a list of records."""
        if self.smiles:
            return [{"smiles": self.smiles, "name": None, "mol": None}]
        if self.smiles_list:
            records = records_from_smiles_list(self.smiles_list)
            return [{**rec, "mol": None} for rec in records]
        if self.smiles_file:
            records = load_smiles_file(self.smiles_file, self.smiles_column)
            return [{**rec, "mol": None} for rec in records]
        if self.structure_file:
            return load_structure_file(self.structure_file)
        raise ValueError("No inputs resolved.")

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
        """Show one active molecule source and keep batch alternatives visible."""
        example = super().example_dict()
        example.update(
            {
                "smiles": "CCO",
                "smiles_list": None,
                "smiles_file": None,
                "structure_file": None,
                "smiles_column": "smiles",
            }
        )
        return example


class AniConformersWorkflow(Workflow):
    """Workflow that generates ANI re-ranked conformers."""

    tool_name = "ani-conformers"
    section = "descriptors"

    def __init__(self, config: AniConformersConfig, **_compat):
        self.config = config
        self._resolved_inputs: list[dict[str, Any]] | None = None

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        return default_run_directory(Path("runs"), job_id)

    def _input_records(self) -> list[dict[str, Any]]:
        if self._resolved_inputs is None:
            self._resolved_inputs = self.config.resolved_inputs()
        return self._resolved_inputs

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "input_source": self.config.input_source(),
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


    def _write_ranked_conformers(
        self,
        writer: Chem.SDWriter,
        source_record: int,
        mol: Chem.Mol,
        smiles: str,
        name: str | None,
        top_conf_ids: list[int],
        ani_energies: list[float],
        ani_energies_kcal: list[float],
        rdkit_energies: list[float],
    ) -> None:
        for rank, (cid, ani_energy, rdkit_energy) in enumerate(
            zip(top_conf_ids, ani_energies, rdkit_energies), start=1
        ):
            conf_mol = extract_conformer_mol(mol, cid)
            conf_mol.SetIntProp("source_record", source_record)
            conf_mol.SetIntProp("sdf_record", writer.NumMols() + 1)
            conf_mol.SetProp("source_smiles", smiles)
            if name:
                conf_mol.SetProp("source_name", name)
            conf_mol.SetProp("conformer_rank", str(rank))
            conf_mol.SetProp("conf_id", str(cid))
            conf_mol.SetProp("ani_energy_hartree", f"{ani_energy:.10f}")
            conf_mol.SetProp("ani_energy_kcal_mol", f"{ani_energies_kcal[rank - 1]:.6f}")
            conf_mol.SetProp("rdkit_energy_kcal_mol", f"{rdkit_energy:.6f}")
            writer.write(conf_mol)

    @reported_workflow("cadd_descriptors.ani_conformers")
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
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
        output_sdf_path = results_dir / self.config.output_sdf_name

        inputs = self._input_records()
        job.metadata.update(
            {
                "num_inputs": len(inputs),
                "smiles_preview": [record["smiles"] for record in inputs[:3]],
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

            writer = Chem.SDWriter(str(output_sdf_path))
            try:
                for idx, record in enumerate(inputs, start=1):
                    idx = int(record.get("source_record") or idx)
                    smiles = record.get("smiles") or ""
                    name = record.get("name")
                    mol_input = record.get("mol")
                    try:
                        mol = mol_input if isinstance(mol_input, Chem.Mol) else mol_from_smiles(smiles)
                        if not smiles:
                            smiles = Chem.MolToSmiles(mol)
                        pipeline_result = pipeline_ranked_conformers(
                            mol,
                            settings=settings,
                            device=device,
                            model_name=self.config.model_name,
                        )
                        top_conf_ids = pipeline_result["top_conf_ids"]
                        top_ani = pipeline_result["top_ani_energies_hartree"]
                        top_rdkit = pipeline_result["top_rdkit_energies_kcal_mol"]
                        hartree_to_kcal = 627.509474
                        top_ani_kcal = [float(val) * hartree_to_kcal for val in top_ani]
                        self._write_ranked_conformers(
                            writer, idx,
                            pipeline_result["mol"],
                            smiles,
                            name,
                            top_conf_ids,
                            [float(val) for val in top_ani],
                            top_ani_kcal,
                            [float(val) for val in top_rdkit],
                        )
                        molecule_results.append(
                            {
                                "index": idx,
                                "source_record": idx,
                                "first_sdf_record": writer.NumMols() - len(top_conf_ids) + 1,
                                "smiles": smiles,
                                "name": name,
                                "num_conformers_written": len(top_conf_ids),
                                "top_conf_ids": [int(cid) for cid in top_conf_ids],
                                "top_ani_energies_hartree": [float(val) for val in top_ani],
                                "top_ani_energies_kcal_mol": top_ani_kcal,
                                "top_rdkit_energies_kcal_mol": [float(val) for val in top_rdkit],
                                "num_clusters": len(pipeline_result["clusters"]),
                                "num_representatives": len(pipeline_result["rep_conf_ids"]),
                            }
                        )
                    except Exception as exc:  # pragma: no cover - per-molecule guard
                        logger.exception("Conformer workflow failed for %s: %s", smiles, exc)
                        failures.append({"source_record": str(idx), "smiles": smiles, "error": str(exc)})
            finally:
                writer.close()

            status = JobStatus.COMPLETED if not failures else JobStatus.FAILED
            metrics: dict[str, float | int | str] = {
                "molecules_succeeded": len(molecule_results),
                "molecules_failed": len(failures),
            }
            if molecule_results:
                avg_written = sum(entry["num_conformers_written"] for entry in molecule_results) / len(
                    molecule_results
                )
                metrics["mean_conformers_written"] = float(avg_written)

            results_payload = {"molecules": molecule_results, "failures": failures}
            payload = json.dumps(results_payload, indent=2)
            results_json_path.write_text(payload, encoding="utf-8")
            (results_dir / "results.json").write_text(payload, encoding="utf-8")

            table = results_dir / "ranked_conformers.csv"
            with table.open("w", encoding="utf-8", newline="") as stream:
                rows = csv.writer(stream)
                rows.writerow(("source_record", "name", "smiles", "rank", "sdf_record", "ani_energy_hartree"))
                for entry in molecule_results:
                    for rank, energy in enumerate(entry["top_ani_energies_hartree"], 1):
                        rows.writerow((entry["source_record"], entry["name"], entry["smiles"], rank,
                                       entry["first_sdf_record"] + rank - 1, energy))
            paths = {"results_json": results_json_path, "ranked_conformers_sdf": output_sdf_path,
                     "ranked_conformers_csv": table}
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
            logger.exception("Conformer workflow failed: %s", exc)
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
                "num_inputs": len(inputs),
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
