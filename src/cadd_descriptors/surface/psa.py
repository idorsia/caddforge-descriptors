"""Polar solvent-accessible surface area and thermal averaging."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFreeSASA

PROBE_ANGSTROM = 1.4
SURFACE_METHOD = (
    f"RDKit van der Waals radii, FreeSASA Lee–Richards, {PROBE_ANGSTROM} Å probe, "
    "N/O/P/S and attached hydrogens"
)


def ligand_radii(mol: Chem.Mol) -> list[float]:
    """Look up radii for every atom, including those shielding the polar surface."""
    table = Chem.GetPeriodicTable()
    radii = [table.GetRvdw(atom.GetAtomicNum()) for atom in mol.GetAtoms()]
    if not radii or not np.isfinite(radii).all() or min(radii) <= 0:
        raise ValueError("PSA requires a positive van der Waals radius for every atom")
    return radii


def compute_3d_psa_for_conformer(
    mol: Chem.Mol,
    conf_id: int,
    polar_elements: tuple[str, ...] = ("N", "O", "P", "S"),
) -> float:
    """Compute 3D PSA for a single conformer."""
    return _polar_surface(mol, conf_id, ligand_radii(mol), polar_elements)


def _polar_surface(mol, conf_id, radii, polar_elements=("N", "O", "P", "S")):
    opts = rdFreeSASA.SASAOpts()
    opts.algorithm = rdFreeSASA.SASAAlgorithm.LeeRichards
    opts.probeRadius = PROBE_ANGSTROM
    rdFreeSASA.CalcSASA(mol, radii, confIdx=int(conf_id), opts=opts)

    psa = 0.0
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        atomic_num = atom.GetAtomicNum()

        is_polar_heavy = symbol in polar_elements
        is_polar_h = atomic_num == 1 and any(
            nbr.GetSymbol() in polar_elements for nbr in atom.GetNeighbors()
        )

        if is_polar_heavy or is_polar_h:
            psa += float(atom.GetProp("SASA"))

    if not np.isfinite(psa) or psa < 0:
        raise ValueError("Invalid polar solvent-accessible area")
    return psa


def compute_3d_psa_for_conformers(
    mol: Chem.Mol,
    conf_ids: list[int],
) -> np.ndarray:
    """Compute 3D PSA for multiple conformers."""
    radii = ligand_radii(mol)
    return np.array([_polar_surface(mol, cid, radii) for cid in conf_ids], dtype=float)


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
