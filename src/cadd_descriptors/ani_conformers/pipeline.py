"""ANI re-ranked conformer generation pipeline."""

from __future__ import annotations

from typing import Any
import logging
from rdkit import Chem
import torch

from cadd_descriptors.ani_utils import (
    ConformerSettings,
    cluster_conformers,
    generate_conformers,
    mmff_energies_for_conformers,
    seed_everything,
    select_top_n_by_ani,
)

logger = logging.getLogger(__name__)

__all__ = [
    "extract_conformer_mol",
    "pipeline_ranked_conformers",
]


def extract_conformer_mol(mol: Chem.Mol, conf_id: int) -> Chem.Mol:
    """Create a molecule copy containing only the specified conformer."""
    mol_copy = Chem.Mol(mol)
    mol_copy.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetConformer(conf_id))
    mol_copy.AddConformer(conf, assignId=True)
    return mol_copy


def pipeline_ranked_conformers(
    mol: Chem.Mol,
    settings: ConformerSettings | None = None,
    *,
    device: torch.device | None = None,
    model_name: str = "ANI2x",
) -> dict[str, Any]:
    """Run the ANI re-ranked conformer pipeline for a single molecule."""
    seed_everything()
    if settings is None:
        settings = ConformerSettings()

    mol = generate_conformers(mol, settings)
    logger.info("Generated %d conformers", mol.GetNumConformers())

    logger.info("Clustering conformers...")
    clusters, rep_conf_ids = cluster_conformers(mol, settings.rmsd_cluster_thresh)
    logger.info("  %d clusters; using %d representatives", len(clusters), len(rep_conf_ids))

    logger.info("Re-ranking with TorchANI...")
    top_conf_ids, top_energies_hartree = select_top_n_by_ani(
        mol,
        rep_conf_ids,
        settings,
        device=device,
        model_name=model_name,
    )

    rdkit_energies = mmff_energies_for_conformers(mol, top_conf_ids)
    return {
        "mol": mol,
        "clusters": clusters,
        "rep_conf_ids": rep_conf_ids,
        "top_conf_ids": top_conf_ids,
        "top_ani_energies_hartree": top_energies_hartree,
        "top_rdkit_energies_kcal_mol": rdkit_energies,
    }
