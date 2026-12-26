"""ANI-weighted 3D PSA pipeline for descriptors."""

from __future__ import annotations

from typing import Any
import logging

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFreeSASA
import torch

from cadd_descriptors.ani_utils import (
    ConformerSettings,
    ani_energies_for_conformers,
    cluster_conformers,
    generate_conformers,
    mol_from_smiles,
    seed_everything,
    select_top_n_by_ani,
)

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



def compute_3d_psa_for_conformer(
    mol: Chem.Mol,
    conf_id: int,
    polar_elements: tuple[str, ...] = ("N", "O", "P", "S"),
) -> float:
    """Compute 3D PSA for a single conformer."""
    radii = rdFreeSASA.classifyAtoms(mol)
    _total_sasa = rdFreeSASA.CalcSASA(mol, radii, confIdx=conf_id)

    psa = 0.0
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        atomic_num = atom.GetAtomicNum()

        is_polar_heavy = symbol in polar_elements
        is_polar_h = (
            atomic_num == 1
            and any(nbr.GetSymbol() in polar_elements for nbr in atom.GetNeighbors())
        )

        if is_polar_heavy or is_polar_h:
            psa += float(atom.GetProp("SASA"))

    return psa


def compute_3d_psa_for_conformers(
    mol: Chem.Mol,
    conf_ids: list[int],
) -> np.ndarray:
    """Compute 3D PSA for multiple conformers."""
    psa_vals = []
    for cid in conf_ids:
        psa_vals.append(compute_3d_psa_for_conformer(mol, cid))
    return np.array(psa_vals, dtype=float)


def boltzmann_weights_from_energies(
    energies_hartree: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Compute Boltzmann weights from energies (Hartree) at a given temperature."""
    HARTREE_TO_KJ_MOL = 2625.499638  # kJ/mol
    R_KJ_MOLK = 0.008314462618  # kJ/mol/K

    energies = np.asarray(energies_hartree, dtype=np.float64)
    energies_rel = (energies - energies.min()) * HARTREE_TO_KJ_MOL

    beta = 1.0 / (R_KJ_MOLK * temperature)
    exps = np.exp(-beta * energies_rel)
    weights = exps / exps.sum()

    return weights


def boltzmann_averaged_psa(
    psa_values: np.ndarray,
    energies_hartree: np.ndarray,
    temperature: float,
) -> float:
    """Compute Boltzmann-averaged 3D PSA from per-conformer PSA and energies."""
    if psa_values.shape != energies_hartree.shape:
        raise ValueError("psa_values and energies_hartree must have the same shape.")

    weights = boltzmann_weights_from_energies(energies_hartree, temperature)
    return float(np.sum(weights * psa_values))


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
