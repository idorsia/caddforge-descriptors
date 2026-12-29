"""Score a common set of cluster representatives without changing the geometry."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from ..potentials.base import Potential
from .settings import ConformerSettings


def select_top_n(
    mol: Chem.Mol,
    ids: list[int],
    settings: ConformerSettings,
    potential: Potential,
    *,
    merge_minima: bool = False,
) -> tuple[list[int], np.ndarray]:
    energies = potential.score(mol, ids).hartree
    if energies.shape != (len(ids),) or not np.isfinite(energies).all():
        raise ValueError("Expected one finite energy per conformer")
    order = np.argsort(energies)
    if merge_minima:
        # Several starting geometries can converge to the same minimum. Count
        # it once and retain its lowest-energy ID. Alignment never moves atoms.
        atom_map = [(i, i) for i in range(mol.GetNumAtoms())]
        tolerance = min(0.05, settings.rmsd_cluster_thresh)
        keep = []
        for i in order:
            if not any(
                rdMolAlign.GetAlignmentTransform(mol, mol, ids[i], ids[j], atomMap=atom_map)[0]
                < tolerance
                for j in keep
            ):
                keep.append(i)
                if len(keep) == settings.top_n:
                    break
        order = keep
    else:
        order = order[: settings.top_n]
    return [ids[i] for i in order], energies[order]
