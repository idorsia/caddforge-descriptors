"""Compatibility exports for the original TorchANI API."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from rdkit import Chem

from .conformers.clustering import cluster_conformers
from .conformers.generation import (
    generate_conformers,
    mmff_energies_for_conformers,
    mol_from_smiles,
    prepare_mol_for_conformers,
    seed_everything,
)
from .conformers.ranking import select_top_n
from .conformers.settings import ConformerSettings
from .potentials.ani import AniPotential

if TYPE_CHECKING:
    import torch

__all__ = [
    "ConformerSettings",
    "ani_energies_for_conformers",
    "cluster_conformers",
    "generate_conformers",
    "mmff_energies_for_conformers",
    "mol_from_smiles",
    "prepare_mol_for_conformers",
    "seed_everything",
    "select_top_n_by_ani",
]


def ani_energies_for_conformers(
    mol: Chem.Mol,
    conf_ids: list[int],
    device: torch.device | None = None,
    model_name: str = "ANI2x",
) -> np.ndarray:
    """Compute TorchANI energies (Hartree) for the given conformer IDs."""

    return AniPotential(device, model_name).score(mol, conf_ids).hartree


def select_top_n_by_ani(
    mol: Chem.Mol,
    rep_conf_ids: list[int],
    settings: ConformerSettings,
    *,
    device: torch.device | None = None,
    model_name: str = "ANI2x",
) -> tuple[list[int], np.ndarray]:
    """Re-rank cluster representatives with TorchANI and select the top-N."""

    return select_top_n(mol, rep_conf_ids, settings, AniPotential(device, model_name))
