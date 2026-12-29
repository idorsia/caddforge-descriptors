"""Guarded AIMNet2 optimization of MMFF cluster representatives."""

from __future__ import annotations

import numpy as np
from rdkit import Chem

from .hydration import water_shell

MAX_STEPS = 200
HYDRATED_MAX_STEPS = 400
FMAX = 0.01  # eV/Å, including restraint forces
XH_EXTENSION = 0.03  # Å
XH_SPRING = 100.0  # eV/Å²
WATER_SPRING = 0.5  # eV/Å²


class GeometryError(ValueError):
    """One representative could not be relaxed without changing its identity."""


def protonation(mol: Chem.Mol):
    """Retain formal charge and H counts per heavy atom across RDKit H handling."""
    return [
        (a.GetAtomicNum(), a.GetFormalCharge(), a.GetTotalNumHs(includeNeighbors=True))
        for a in mol.GetAtoms()
        if a.GetAtomicNum() != 1
    ]


def _check_stereochemistry(mol, before, after):
    """Detect inversion at specified tetrahedral centers or E/Z double bonds."""
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() not in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ):
            continue
        neighbors = [n.GetIdx() for n in atom.GetNeighbors()]
        if len(neighbors) not in (3, 4):
            continue
        base = atom.GetIdx() if len(neighbors) == 3 else neighbors[-1]
        volumes = [np.linalg.det(x[neighbors[:3]] - x[base]) for x in (before, after)]
        if volumes[0] * volumes[1] <= 0:
            raise GeometryError(f"Inverted stereocenter at atom {atom.GetIdx() + 1}")
    for bond in mol.GetBonds():
        stereo = list(bond.GetStereoAtoms())
        if len(stereo) != 2 or bond.GetStereo() in (
            Chem.BondStereo.STEREOANY,
            Chem.BondStereo.STEREONONE,
        ):
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        signs = []
        for xyz in (before, after):
            axis = xyz[j] - xyz[i]
            normal = np.cross(axis, xyz[stereo] - xyz[[i, j]])
            signs.append(normal[0] @ normal[1])
        if signs[0] * signs[1] <= 0:
            raise GeometryError(f"Changed double-bond geometry at atoms {i + 1}–{j + 1}")


def validate_geometry(mol: Chem.Mol, before: np.ndarray, after: np.ndarray) -> None:
    """Compare Cartesian connectivity to the original graph, including all waters.

    These distance tests are conservative screens. Reading the unchanged RDKit
    bond list alone would completely miss a proton transfer during optimization.
    """
    if before.shape != after.shape or after.shape != (mol.GetNumAtoms(), 3):
        raise GeometryError("Atom count changed during optimization")
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise GeometryError("Non-finite coordinates")
    numbers = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRcovalent(int(n)) for n in numbers])
    d = np.linalg.norm(after[:, None] - after, axis=2)
    np.fill_diagonal(d, np.inf)
    bonded = Chem.GetAdjacencyMatrix(mol, force=True).astype(bool)

    # Every H must have the same unique, closest heavy-atom parent. This
    # also checks transfers to/from a water before any water is removed.
    h = np.flatnonzero(numbers == 1)
    heavy = np.flatnonzero(numbers != 1)
    if len(h):
        parents = bonded[np.ix_(h, heavy)]
        if not (parents.sum(axis=1) == 1).all():
            raise GeometryError("Expected one heavy-atom parent per hydrogen")
        parent = heavy[parents.argmax(axis=1)]
        length = d[h, parent]
        other = np.where(parents, np.inf, d[np.ix_(h, heavy)]).min(axis=1)
        changed = (length > 1.22 * (radii[h] + radii[parent])) | (other < length + 0.10)
        if changed.any():
            k = np.flatnonzero(changed)[0]
            raise GeometryError(
                f"Protonation change or ambiguous hydrogen {h[k] + 1} at atom {parent[k] + 1}"
            )

    i, j = np.where(np.triu(bonded, k=1))
    reference = np.linalg.norm(before[i] - before[j], axis=1)
    covalent = radii[i] + radii[j]
    broken = (
        (np.abs(d[i, j] - reference) > 0.4) | (d[i, j] > 1.30 * covalent) | (d[i, j] < 0.70 * covalent)
    )
    if broken.any():
        k = np.flatnonzero(broken)[0]
        raise GeometryError(f"Broken or distorted bond between atoms {i[k] + 1} and {j[k] + 1}")
    # Use a tighter threshold for new bonds than for existing ones, so that
    # ordinary short H-bonds and through-space contacts remain possible.
    new = ~bonded & (d < 1.16 * (radii[:, None] + radii))
    if new.any():
        i, j = np.argwhere(new)[0]
        raise GeometryError(f"Possible new bond between atoms {i + 1} and {j + 1}")
    _check_stereochemistry(mol, before, after)


def _minimize(mol, before, anchors, calculator):
    # Keep ASE and the upstream calculator optional during discovery and scoring.
    try:
        from aimnet.calculators import AIMNet2ASE
        from ase import Atoms
        from ase.constraints import Hookean
        from ase.optimize import BFGS
    except ImportError as exc:
        raise RuntimeError("Install caddforge-descriptors[aimnet2] for ASE optimization") from exc

    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    atoms = Atoms(numbers=numbers, positions=before)
    atoms.calc = AIMNet2ASE(calculator, charge=Chem.GetFormalCharge(mol))
    restraints = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        h = atom.GetIdx()
        parent = atom.GetNeighbors()[0].GetIdx()
        if numbers[parent] != 6:
            # A flat region lets polar X–H lengths relax. Resist stretching
            # beyond the starting length + 0.03 Å, also on water O–H bonds.
            restraints.append(
                Hookean(h, parent, k=XH_SPRING, rt=atoms.get_distance(h, parent) + XH_EXTENSION)
            )
    # Soft positional restraints keep this small, nonperiodic shell local.
    # Tether both O and H to control drift and slow, free water rotations.
    for i in range(len(atoms) - 3 * len(anchors), len(atoms)):
        restraints.append(Hookean(i, before[i], k=WATER_SPRING, rt=0.0))
    atoms.set_constraint(restraints)
    optimizer = BFGS(atoms, logfile=None, maxstep=0.12)
    limit = HYDRATED_MAX_STEPS if anchors else MAX_STEPS
    try:
        converged = optimizer.run(fmax=FMAX, steps=limit)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise GeometryError(f"Numerical failure during AIMNet2 optimization: {exc}") from exc
    if not converged:
        raise GeometryError(f"AIMNet2 optimization did not converge in {limit} steps")
    if not np.array_equal(atoms.numbers, numbers):
        raise GeometryError("Atom identities changed during optimization")
    if not np.isfinite(atoms.get_forces()).all():
        raise GeometryError("Non-finite forces")
    return atoms.get_positions(), optimizer.nsteps


def optimize_conformer(mol: Chem.Mol, cid: int, calculator, *, hydrate: bool) -> int:
    """Commit only validated ligand coordinates. Keep all original atom and conformer IDs."""
    conf = mol.GetConformer(int(cid))
    before = conf.GetPositions()
    system = Chem.Mol(mol, quickCopy=True)
    anchors = []
    if hydrate:
        validate_geometry(system, before, before)
        try:
            waters, anchors = water_shell(mol, before)
        except ValueError as exc:
            raise GeometryError(str(exc)) from exc
        water = Chem.AddHs(Chem.MolFromSmiles("O"))
        for _ in anchors:
            system = Chem.CombineMols(system, water)
        before = np.vstack((before, waters))
    validate_geometry(system, before, before)
    after, steps = _minimize(system, before, anchors, calculator)
    validate_geometry(system, before, after)
    if hydrate:
        # Do not label a ligand which escaped the shell as hydrated.
        oxygens = after[mol.GetNumAtoms() :: 3]
        distances = np.linalg.norm(oxygens - after[anchors], axis=1)
        if np.any(distances > 5.0):
            raise GeometryError("Water oxygen is more than 5 Å from its assigned ligand atom")
    conf.SetPositions(after[: mol.GetNumAtoms()])
    return steps
