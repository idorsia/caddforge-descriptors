"""Evaluate each supplied SDF geometry in place, in its original atom order."""

from pathlib import Path
from typing import Literal

import numpy as np
from caddforge.config import BaseConfig
from pydantic import ConfigDict, Field

from ..aimnet2_workflow import Aimnet2Workflow, write_table
from ..inputs import read_sdf_records
from ..potentials.aimnet2 import MODEL
from ..potentials.base import EV_PER_HARTREE, KCAL_MOL_PER_HARTREE


class Aimnet2SinglePointConfig(BaseConfig):
    """Energy and atom-resolved partial charges of fully hydrogenated structures."""

    model_config = ConfigDict(extra="forbid")
    structure_file: Path = Field(description="3D SD file with explicit hydrogen coordinates.")
    model_name: Literal["aimnet2-2025"] = MODEL
    device: str | None = Field("cpu", description="Torch device (cpu, cuda, cuda:0), or null for auto.")

    def resolved_inputs(self):
        return read_sdf_records(self.structure_file)

    def input_source(self):
        return f"file:{self.structure_file}"

    @classmethod
    def example_dict(cls):
        return {**super().example_dict(), "structure_file": "molecules.sdf"}


class Aimnet2SinglePointWorkflow(Aimnet2Workflow):
    tool_name = "aimnet2-single-point"

    def evaluate(self, mol, potential):
        if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
            raise ValueError("Expected one 3D geometry per SDF record")
        if not np.isfinite(mol.GetConformer().GetPositions()).all():
            raise ValueError("Non-finite coordinates")
        if any(a.GetNumImplicitHs() or a.GetNumExplicitHs() for a in mol.GetAtoms()):
            raise ValueError("Supply explicit hydrogen atoms with coordinates")
        prediction = potential.score(mol, [mol.GetConformer().GetId()])
        energy = float(prediction.hartree[0])
        return {
            "energy_ev": energy * EV_PER_HARTREE,
            "energy_hartree": energy,
            "energy_kcal_mol": energy * KCAL_MOL_PER_HARTREE,
            "elements": [a.GetSymbol() for a in mol.GetAtoms()],
            "atomic_charges_e": prediction.charges[0].tolist(),
        }

    def write_outputs(self, root, entries):
        energies = (
            "source_record",
            "name",
            "formal_charge",
            "energy_ev",
            "energy_hartree",
            "energy_kcal_mol",
        )
        charges = ("source_record", "atom_index", "element", "charge_e")
        atoms = (
            {
                "source_record": entry["source_record"],
                "atom_index": i,
                "element": element,
                "charge_e": q,
            }
            for entry in entries
            for i, (element, q) in enumerate(
                zip(entry["elements"], entry["atomic_charges_e"], strict=True), 1
            )
        )
        return {
            "energies_csv": write_table(root / "energies.csv", energies, entries),
            "atomic_charges_csv": write_table(root / "atomic_charges.csv", charges, atoms),
        }
