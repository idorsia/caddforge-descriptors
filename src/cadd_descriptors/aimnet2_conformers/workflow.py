"""Regenerate coordinates and rank representatives within each molecule."""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from rdkit import Chem

from ..aimnet2_workflow import OptimizationOptions, RankedWorkflow, write_table
from ..ani_conformers.workflow import AniConformersConfig
from ..conformers.generation import extract_conformer_mol, mmff_energies_for_conformers
from ..inputs import read_sdf_records
from ..potentials.aimnet2 import MEMBER, MODEL
from ..potentials.base import KCAL_MOL_PER_HARTREE


class Aimnet2ConformersConfig(AniConformersConfig, OptimizationOptions):
    """Generate, optionally optimize and rank conformers with AIMNet2-2025."""

    model_name: Literal["aimnet2-2025"] = MODEL
    top_n: int = Field(50, ge=1, description="Top AIMNet2 conformers to keep.")

    def resolved_inputs(self):
        if self.structure_file:
            return read_sdf_records(self.structure_file)
        return super().resolved_inputs()

    @field_validator("output_sdf_name")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        if Path(value).name != value or Path(value).suffix.lower() not in {".sd", ".sdf"}:
            raise ValueError("Expected an SDF filename without a directory")
        return value


class Aimnet2ConformersWorkflow(RankedWorkflow):
    tool_name = "aimnet2-conformers"

    def measure(self, ensemble, ids, energies):
        return {
            "_mols": [extract_conformer_mol(ensemble, cid) for cid in ids],
            "num_conformers_written": len(ids),
            "top_aimnet2_energies_kcal_mol": (energies * KCAL_MOL_PER_HARTREE).tolist(),
            "top_aimnet2_relative_energies_kcal_mol": (
                (energies - energies.min()) * KCAL_MOL_PER_HARTREE
            ).tolist(),
            "top_rdkit_energies_kcal_mol": mmff_energies_for_conformers(ensemble, ids).tolist(),
        }

    def write_outputs(self, root, entries):
        sdf = root / self.config.output_sdf_name
        columns = (
            "source_record",
            "name",
            "smiles",
            "rank",
            "sdf_record",
            "conf_id",
            "formal_charge",
            "aimnet2_energy_hartree",
            "aimnet2_energy_kcal_mol",
            "aimnet2_relative_energy_kcal_mol",
            "rdkit_energy_kcal_mol",
            "optimize_geometry",
            "water_count",
            "optimization_steps",
        )
        rows = []
        with Chem.SDWriter(str(sdf)) as writer:
            for entry in entries:
                entry["first_sdf_record"] = len(rows) + 1
                for i, mol in enumerate(entry.pop("_mols")):
                    row = {
                        key: entry[key] for key in ("source_record", "name", "smiles", "formal_charge")
                    }
                    row.update(
                        rank=i + 1,
                        sdf_record=len(rows) + 1,
                        conf_id=entry["top_conf_ids"][i],
                        aimnet2_energy_hartree=entry["top_aimnet2_energies_hartree"][i],
                        aimnet2_energy_kcal_mol=entry["top_aimnet2_energies_kcal_mol"][i],
                        aimnet2_relative_energy_kcal_mol=entry[
                            "top_aimnet2_relative_energies_kcal_mol"
                        ][i],
                        rdkit_energy_kcal_mol=entry["top_rdkit_energies_kcal_mol"][i],
                        optimize_geometry=entry["optimize_geometry"],
                        water_count=entry["water_count"],
                        optimization_steps=entry["optimization_steps"].get(
                            str(entry["top_conf_ids"][i]), 0
                        ),
                    )
                    # Coordinates are regenerated. Discard stale scores from an input conformer.
                    for key in ("ani_energy_hartree", "ani_energy_kcal_mol", "source_name"):
                        mol.ClearProp(key)
                    aliases = {
                        "name": "source_name",
                        "smiles": "source_smiles",
                        "rank": "conformer_rank",
                    }
                    for key, value in row.items():
                        if value is not None:
                            mol.SetProp(aliases.get(key, key), str(value))
                    mol.SetProp("model_name", MODEL)
                    mol.SetProp("model_member", MEMBER)
                    writer.write(mol)
                    rows.append(row)
        return {
            "ranked_conformers_sdf": sdf,
            "ranked_conformers_csv": write_table(root / "ranked_conformers.csv", columns, rows),
        }

    def summarize(self, entries, metrics):
        if entries:
            metrics["mean_conformers_written"] = sum(
                e["num_conformers_written"] for e in entries
            ) / len(entries)
        return {}
