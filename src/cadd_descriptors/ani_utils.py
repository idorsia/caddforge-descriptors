"""Shared utilities for ANI-driven conformer workflows."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import warnings

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.ML.Cluster import Butina
import torch

warnings.filterwarnings(
    "ignore",
    message="The extensions: .* are not installed and will not be available.*",
    module="torchani.csrc",
)
import torchani

# Silence TorchANI extension warnings by default
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")

logger = logging.getLogger(__name__)

__all__ = [
    "ConformerSettings",
    "seed_everything",
    "mol_from_smiles",
    "prepare_mol_for_conformers",
    "generate_conformers",
    "cluster_conformers",
    "ani_energies_for_conformers",
    "select_top_n_by_ani",
    "mmff_energies_for_conformers",
]


@dataclass
class ConformerSettings:
    num_confs: int = 500  # Initial number of conformers to generate
    rmsd_cluster_thresh: float = 0.5  # RMSD threshold for clustering
    max_mmff_iters: int = 200  # MMFF optimization steps per conformer
    top_n: int = 50  # Number of top ANI conformers to keep
    temperature: float = 298.15  # K, for Boltzmann weights (ANI-PSA)


def seed_everything(seed: int = 42) -> None:
    """Seed numpy and torch for deterministic runs."""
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


def generate_conformers(
    mol: Chem.Mol | str, settings: ConformerSettings, *, seed: int = 42
) -> Chem.Mol:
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


def cluster_conformers(
    mol: Chem.Mol,
    rmsd_thresh: float,
) -> tuple[list[tuple[int, ...]], list[int]]:
    """Cluster conformers using heavy-atom RMSD and Butina clustering."""
    n_confs = mol.GetNumConformers()
    if n_confs == 0:
        raise ValueError("Molecule has no conformers.")

    dmat = AllChem.GetConformerRMSMatrix(mol, prealigned=False)  # type: ignore

    clusters = Butina.ClusterData(
        dmat,
        n_confs,
        rmsd_thresh,
        isDistData=True,
        reordering=True,
    )

    representative_conf_ids = [cluster[0] for cluster in clusters]
    return clusters, representative_conf_ids


def ani_energies_for_conformers(
    mol: Chem.Mol,
    conf_ids: list[int],
    device: torch.device | None = None,
    model_name: str = "ANI2x",
) -> np.ndarray:
    """Compute TorchANI energies (Hartree) for the given conformer IDs."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cls = getattr(torchani.models, model_name)
    model = model_cls(periodic_table_index=True).to(device)
    model.eval()

    atomic_nums = [atom.GetAtomicNum() for atom in mol.GetAtoms()]

    atomic_nums_batch = torch.tensor(
        [atomic_nums] * len(conf_ids),
        dtype=torch.long,
        device=device,
    )

    coords_list = []
    for cid in conf_ids:
        conf = mol.GetConformer(cid)
        coords_list.append(conf.GetPositions())

    coords_batch = torch.tensor(
        np.array(coords_list),
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        energies = model((atomic_nums_batch, coords_batch)).energies

    return energies.cpu().numpy()


def select_top_n_by_ani(
    mol: Chem.Mol,
    rep_conf_ids: list[int],
    settings: ConformerSettings,
    *,
    device: torch.device | None = None,
    model_name: str = "ANI2x",
) -> tuple[list[int], np.ndarray]:
    """Re-rank cluster representatives with TorchANI and select the top-N."""
    energies_hartree = ani_energies_for_conformers(
        mol,
        rep_conf_ids,
        device=device,
        model_name=model_name,
    )

    order = np.argsort(energies_hartree)
    top_k = min(settings.top_n, len(rep_conf_ids))
    selected_idx = order[:top_k]

    top_conf_ids = [rep_conf_ids[i] for i in selected_idx]
    top_energies_hartree = energies_hartree[selected_idx]

    return top_conf_ids, top_energies_hartree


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
