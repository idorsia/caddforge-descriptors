"""Common ETKDGv3 and MMFF94s preparation."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .settings import ConformerSettings


def seed_everything(seed: int = 42) -> None:
    """Seed numpy and torch for deterministic runs."""
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mol_from_smiles(smiles: str) -> Chem.Mol:
    """Parse a SMILES string into an RDKit Mol."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES: {smiles}")
    return mol


def prepare_mol_for_conformers(mol: Chem.Mol) -> Chem.Mol:
    """Normalize molecule before 3D conformer generation."""
    mol = Chem.Mol(mol)
    Chem.SanitizeMol(mol)
    mol = Chem.RemoveHs(mol)
    mol = Chem.AddHs(mol)
    Chem.SanitizeMol(mol)
    return mol


def generate_conformers(mol: Chem.Mol | str, settings: ConformerSettings, *, seed: int = 42) -> Chem.Mol:
    """
    Generate a 3D conformer ensemble for a molecule.

    - Sanitizes and adds hydrogens
    - Uses ETKDGv3 for embedding
    - Runs a quick MMFF minimization for each conformer
    """
    if isinstance(mol, str):
        mol = mol_from_smiles(mol)
    mol = prepare_mol_for_conformers(mol)

    params = AllChem.ETKDGv3()  # type: ignore
    params.numThreads = 0
    params.pruneRmsThresh = 0.1
    params.maxIterations = 1000
    params.randomSeed = seed

    conf_ids = AllChem.EmbedMultipleConfs(  # type: ignore
        mol,
        numConfs=settings.num_confs,
        params=params,
    )
    if not conf_ids:
        raise RuntimeError("Conformer embedding failed; try fewer conformers or different settings.")

    for cid in conf_ids:
        AllChem.MMFFOptimizeMolecule(  # type: ignore
            mol,
            mmffVariant="MMFF94s",
            confId=cid,
            maxIters=settings.max_mmff_iters,
        )
    return mol


def mmff_energies_for_conformers(
    mol: Chem.Mol,
    conf_ids: list[int],
    mmff_variant: str = "MMFF94s",
) -> np.ndarray:
    """Compute RDKit MMFF energies (kcal/mol) for the given conformers."""
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=mmff_variant)  # type: ignore
    if props is None:
        raise ValueError("MMFF parameters could not be initialized for this molecule.")

    energies = []
    for cid in conf_ids:
        ff = AllChem.MMFFGetMoleculeForceField(  # type: ignore
            mol,
            props,
            confId=cid,
        )
        energies.append(ff.CalcEnergy())
    return np.array(energies, dtype=float)


def extract_conformer_mol(mol: Chem.Mol, conf_id: int) -> Chem.Mol:
    """Create a molecule copy containing only the specified conformer."""
    mol_copy = Chem.Mol(mol)
    mol_copy.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetConformer(conf_id))
    mol_copy.AddConformer(conf, assignId=True)
    return mol_copy
