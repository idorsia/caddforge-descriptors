"""ANI-weighted 3D PSA pipeline for descriptors."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from cadd_descriptors.ani_utils import (
    ConformerSettings,
    ani_energies_for_conformers,
    cluster_conformers,
    generate_conformers,
    mol_from_smiles,
    seed_everything,
    select_top_n_by_ani,
)
from cadd_descriptors.surface.psa import (
    boltzmann_averaged_psa,
    boltzmann_weights_from_energies,
    compute_3d_psa_for_conformer,
    compute_3d_psa_for_conformers,
)

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

__all__ = [
    "ConformerSettings",
    "seed_everything",
    "generate_conformers",
    "cluster_conformers",
    "ani_energies_for_conformers",
    "select_top_n_by_ani",
    "compute_3d_psa_for_conformer",
    "compute_3d_psa_for_conformers",
    "boltzmann_weights_from_energies",
    "boltzmann_averaged_psa",
    "pipeline_boltzmann_3d_psa",
]



def pipeline_boltzmann_3d_psa(
    smiles: str,
    settings: ConformerSettings | None = None,
    *,
    device: torch.device | None = None,
    model_name: str = "ANI2x",
) -> dict[str, Any]:
    """Run the full ANI-weighted PSA pipeline for a single SMILES."""
    seed_everything()
    if settings is None:
        settings = ConformerSettings()

    logger.info("Generating conformers for: %s", smiles)
    mol = mol_from_smiles(smiles)
    mol = generate_conformers(mol, settings)
    logger.info("  Generated %d conformers", mol.GetNumConformers())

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
    logger.info("  Selected top %d conformers by ANI energy", len(top_conf_ids))

    logger.info("Computing 3D PSA for top conformers...")
    top_psa = compute_3d_psa_for_conformers(mol, top_conf_ids)

    logger.info("Computing Boltzmann-averaged 3D PSA...")
    boltzmann_avg_psa_val = boltzmann_averaged_psa(
        top_psa,
        top_energies_hartree,
        settings.temperature,
    )

    logger.info("Summary")
    for i, (cid, e, psa) in enumerate(zip(top_conf_ids, top_energies_hartree, top_psa)):
        logger.info(
            "Rank %2d: confId=%3d, E(ANI)= % .6f Hartree, 3D PSA= % .2f Å²",
            i + 1,
            cid,
            e,
            psa,
        )
    logger.info(
        "Boltzmann-averaged 3D PSA (@ %.1f K): %.2f Å²",
        settings.temperature,
        boltzmann_avg_psa_val,
    )

    return {
        "mol": mol,
        "clusters": clusters,
        "rep_conf_ids": rep_conf_ids,
        "top_conf_ids": top_conf_ids,
        "top_ani_energies_hartree": top_energies_hartree,
        "top_psa": top_psa,
        "boltzmann_avg_psa": boltzmann_avg_psa_val,
    }
