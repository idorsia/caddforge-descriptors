"""Thermal average of polar surface areas using AIMNet2-2025 energies."""

from typing import Literal

import numpy as np
from pydantic import Field

from ..aimnet2_workflow import OptimizationOptions, RankedWorkflow, write_table
from ..ani_psa.workflow import AniPsaConfig
from ..potentials.aimnet2 import MODEL
from ..surface.psa import (
    SURFACE_METHOD,
    boltzmann_weights_from_energies,
    compute_3d_psa_for_conformers,
)


class Aimnet2PsaConfig(AniPsaConfig, OptimizationOptions):
    """Generate conformers and weight their polar solvent-accessible areas by AIMNet2-2025."""

    temperature: float = Field(298.15, gt=0, allow_inf_nan=False, description="Temperature in Kelvin.")
    model_name: Literal["aimnet2-2025"] = MODEL
    top_n: int = Field(50, ge=1, description="Top AIMNet2 conformers to average.")


class Aimnet2PsaWorkflow(RankedWorkflow):
    tool_name = "aimnet2-psa"

    def method_metadata(self):
        return {**super().method_metadata(), "surface_method": SURFACE_METHOD}

    def measure(self, ensemble, ids, energies):
        psa = compute_3d_psa_for_conformers(ensemble, ids)
        weights = boltzmann_weights_from_energies(energies, self.config.temperature)
        return {
            "surface_method": SURFACE_METHOD,
            "top_psa": psa.tolist(),
            "boltzmann_weights": weights.tolist(),
            "boltzmann_avg_psa": float(np.dot(weights, psa)),
        }

    def write_outputs(self, root, entries):
        columns = (
            "source_record",
            "smiles",
            "name",
            "formal_charge",
            "boltzmann_avg_psa",
            "num_clusters",
            "num_representatives",
            "top_conf_ids",
            "top_aimnet2_energies_hartree",
            "top_psa",
            "boltzmann_weights",
            "surface_method",
            "optimize_geometry",
            "water_count",
            "num_rejected",
        )
        return {"results_csv": write_table(root / "results.csv", columns, entries)}

    def summarize(self, entries, metrics):
        if entries:
            metrics["mean_boltzmann_avg_psa"] = float(
                np.mean([r["boltzmann_avg_psa"] for r in entries])
            )
        return {"temperature_kelvin": self.config.temperature}
