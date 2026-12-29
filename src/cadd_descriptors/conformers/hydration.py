"""Deterministic, finite water cluster for optional AIMNet2 optimization."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski

WATER_COUNT = 4
OH = 0.96  # Å
HOH = np.deg2rad(104.5)


def _unit(v):
    return v / np.linalg.norm(v)


def _frame(xyz):
    """Orient the sampling grid with the molecule for reproducible site selection."""
    centered = xyz - xyz.mean(axis=0)
    vectors = [v for v in centered if np.linalg.norm(v) > 1e-6]
    if not vectors:
        return np.eye(3)
    x = _unit(vectors[0])
    z = next((np.cross(x, v) for v in vectors if np.linalg.norm(np.cross(x, v)) > 1e-6), None)
    if z is None:  # A linear molecule has no preferred azimuth.
        z = np.cross(x, np.eye(3)[np.argmin(abs(x))])
    z = _unit(z)
    return np.array([x, np.cross(z, x), z])


def _directions(frame, count=64):
    # Fibonacci sphere, expressed in the ligand frame.
    i = np.arange(count)
    z = 1.0 - (2 * i + 1) / count
    r = np.sqrt(1.0 - z**2)
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z)) @ frame


def _water(oxygen, outward, acceptor, frame):
    """Aim one O–H at a ligand acceptor, or both hydrogens away from a donor."""
    axis = frame[np.argmin(np.abs(frame @ outward))]
    side = _unit(np.cross(outward, axis))
    if acceptor:
        u = -outward
        v = np.cos(HOH) * u + np.sin(HOH) * side
    else:
        u = np.cos(HOH / 2) * outward + np.sin(HOH / 2) * side
        v = np.cos(HOH / 2) * outward - np.sin(HOH / 2) * side
    return np.array([oxygen, oxygen + OH * u, oxygen + OH * v])


def water_shell(mol: Chem.Mol, xyz: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Return O,H,H coordinates and the ligand anchor of each temporary water.

    Try exposed, charged hydrogen-bond sites first. Complete the cluster on
    separated surface sites so every conformer has the same solvent count.
    """
    frame = _frame(xyz)
    grid = _directions(frame)
    numbers = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    donors = {i for (i,) in mol.GetSubstructMatches(Lipinski.HDonorSmarts)}
    acceptors = {i for (i,) in mol.GetSubstructMatches(Lipinski.HAcceptorSmarts)}
    anchors = []
    waters = []
    # Minimum starting separations from existing H and heavy atoms respectively.
    min_o = np.where(numbers == 1, 1.70, 2.60)
    min_h = np.where(numbers == 1, 1.40, 1.65)

    def place(site, oxygen, direction, acceptor=False):
        water = _water(oxygen, direction, acceptor, frame)
        distances = np.linalg.norm(water[:, None] - xyz, axis=2)
        if (distances[0] < min_o).any() or (distances[1:] < min_h).any():
            return False
        for other in waters:
            distances = np.linalg.norm(water[:, None] - other, axis=2)
            if (distances < [[2.65, 1.70, 1.70], [1.70, 1.40, 1.40], [1.70, 1.40, 1.40]]).any():
                return False
        waters.append(water)
        anchors.append(site)
        return True

    def priority(i):
        return -abs(mol.GetAtomWithIdx(i).GetFormalCharge()), i

    for site in sorted(donors | acceptors, key=priority):
        atom = mol.GetAtomWithIdx(site)
        if site in donors:
            for neighbor in atom.GetNeighbors():
                if neighbor.GetAtomicNum() == 1:
                    h = xyz[neighbor.GetIdx()]
                    outward = _unit(h - xyz[site])
                    if place(site, h + 1.85 * outward, outward):
                        break
        if len(waters) == WATER_COUNT:
            break
        if site in acceptors:
            neighbors = [a.GetIdx() for a in atom.GetNeighbors()]
            outward = (xyz[site] - xyz[neighbors]).sum(axis=0)
            radius = 2.85 if numbers[site] in (7, 8) else 3.2
            for d in grid[np.argsort(-grid @ outward, kind="stable")]:
                if place(site, xyz[site] + radius * d, d, acceptor=True):
                    break
        if len(waters) == WATER_COUNT:
            break

    # Exposed surface points along the sampling directions, including nonpolar ligands.
    radii = np.array([Chem.GetPeriodicTable().GetRvdw(int(z)) for z in numbers])
    sites = (grid @ xyz.T + radii).argmax(axis=1)
    candidates = xyz[sites] + (radii[sites] + 1.55)[:, None] * grid
    while len(waters) < WATER_COUNT:
        order = np.arange(len(grid))
        if waters:
            oxygens = np.array([w[0] for w in waters])
            nearest = np.linalg.norm(candidates[:, None] - oxygens, axis=2).min(axis=1)
            order = np.argsort(-nearest, kind="stable")
        for i in order:
            site = int(sites[i])
            if numbers[site] == 1:
                site = mol.GetAtomWithIdx(site).GetNeighbors()[0].GetIdx()
            if place(site, candidates[i], grid[i]):
                break
        else:
            raise ValueError("Could not place four non-overlapping waters")
    return np.vstack(waters), anchors
