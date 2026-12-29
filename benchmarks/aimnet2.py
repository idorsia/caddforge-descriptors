"""Historical CPU experiment with the old radii and unrestrained optimization.

Use current_psa.py for the production workflows. Coordinates are generated once per seed.
The output contains relative energies in kcal/mol, areas in Å² and RMSDs in Å.
"""

import argparse
import json
import platform
import resource
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import Atoms
from ase.optimize import BFGS
from rdkit import Chem
from rdkit.Chem import AllChem, rdFreeSASA, rdMolAlign
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from cadd_descriptors.conformers.clustering import cluster_conformers
from cadd_descriptors.conformers.generation import generate_conformers, seed_everything
from cadd_descriptors.conformers.settings import ConformerSettings
from cadd_descriptors.potentials.aimnet2 import Aimnet2Potential
from cadd_descriptors.potentials.ani import AniPotential
from cadd_descriptors.potentials.base import KCAL_MOL_PER_HARTREE
from cadd_descriptors.surface.psa import _polar_surface, boltzmann_weights_from_energies

MOLECULES = {
    "ethanol": "CCO",
    "ethylamine": "CCN",
    "hexane": "CCCCCC",
    "butanediol": "OCCCCO",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "salicylic_acid": "O=C(O)c1ccccc1O",
    "ethylammonium": "CC[NH3+]",
    "acetate": "CC(=O)[O-]",
    "glycine_zwitterion": "[NH3+]CC(=O)[O-]",
    "bromobenzene": "Brc1ccccc1",
    "phenylboronic_acid": "OB(O)c1ccccc1",
}
SETTINGS = ConformerSettings(num_confs=24, rmsd_cluster_thresh=0.1, top_n=5)


def relax(mol, cid, calculator):
    from aimnet.calculators import AIMNet2ASE

    atoms = Atoms(
        numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
        positions=mol.GetConformer(cid).GetPositions(),
    )
    atoms.calc = AIMNet2ASE(calculator, charge=Chem.GetFormalCharge(mol))
    optimizer = BFGS(atoms, logfile=None)
    if not optimizer.run(fmax=0.01, steps=200):
        raise ValueError("Unconverged after 200 steps")
    xyz = atoms.positions
    if not np.isfinite(xyz).all() or pdist(xyz).min() < 0.6:
        raise ValueError("Collapsed or non-finite geometry")
    before = mol.GetConformer(cid).GetPositions()
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if abs(np.linalg.norm(before[i] - before[j]) - np.linalg.norm(xyz[i] - xyz[j])) > 0.4:
            raise ValueError("Bond length changed by >0.4 Å")
    mol.GetConformer(cid).SetPositions(xyz)
    return optimizer.nsteps


def summarize(mol, ids, energies, vdw=False):
    radii = (
        [Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()]
        if vdw
        else rdFreeSASA.classifyAtoms(mol)
    )
    areas = np.array([_polar_surface(mol, i, radii) for i in ids])
    order = np.argsort(energies)
    keep = order[: SETTINGS.top_n]
    weights = boltzmann_weights_from_energies(energies[keep], SETTINGS.temperature)
    return {
        "ids": ids,
        "rank": [ids[i] for i in order],
        "relative_kcal_mol": ((energies - energies.min()) * KCAL_MOL_PER_HARTREE).tolist(),
        "psa": areas.tolist(),
        "weighted_psa": float(weights @ areas[keep]),
        "weights": weights.tolist(),
    }


def compare(a, b):
    x, y = (np.array(arm["relative_kcal_mol"]) for arm in (a, b))
    k = min(5, len(x))
    return {
        "spearman": float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else None,
        "top5_overlap": len(set(a["rank"][:k]) & set(b["rank"][:k])) / k,
        "mean_abs_delta_kcal_mol": float(np.mean(np.abs(x - y))),
        "weighted_psa_delta": b["weighted_psa"] - a["weighted_psa"],
    }


def measure(smiles, ani, aim):
    if not AllChem.MMFFHasAllMoleculeParams(Chem.AddHs(Chem.MolFromSmiles(smiles))):
        return {"skipped": "Missing MMFF94s parameters"}
    seed_everything()
    mol = generate_conformers(smiles, SETTINGS)
    ids = list(map(int, cluster_conformers(mol, SETTINGS.rmsd_cluster_thresh)[1]))
    out = {"representatives": len(ids), "failures": {}, "seconds": {}}
    if not any(
        a.GetFormalCharge() or a.GetSymbol() not in {"H", "C", "N", "O", "F", "S", "Cl"}
        for a in mol.GetAtoms()
    ):
        start = perf_counter()
        a = ani.score(mol, ids).hartree.astype(float)
        out["seconds"]["ani"] = perf_counter() - start
        out["A"] = summarize(mol, ids, a)
    start = perf_counter()
    b = aim.score(mol, ids).hartree
    out["seconds"]["aimnet2"] = perf_counter() - start
    out["B"] = summarize(mol, ids, b)
    out["D"] = summarize(mol, ids, b, True)
    if "A" in out:
        out["AB"] = compare(out["A"], out["B"])
    out["BD"] = compare(out["B"], out["D"])
    relaxed = Chem.Mol(mol)
    heavy = [(a.GetIdx(), a.GetIdx()) for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    start = perf_counter()
    out["relaxation"] = {}
    for cid in ids:
        try:
            steps = relax(relaxed, cid, aim.calculator)
            rmsd, _ = rdMolAlign.GetAlignmentTransform(relaxed, mol, cid, cid, atomMap=heavy)
            out["relaxation"][cid] = {"steps": steps, "heavy_rmsd": rmsd}
        except Exception as exc:  # noqa: BLE001 - report individual optimization failures
            out["failures"][cid] = str(exc)
    out["seconds"]["relaxation"] = perf_counter() - start
    kept = list(out["relaxation"])
    if kept:
        c = aim.score(relaxed, kept).hartree
        out["C"] = summarize(relaxed, kept, c)
        out["E"] = summarize(relaxed, kept, c, True)
        paired = summarize(mol, kept, b[[ids.index(i) for i in kept]])
        out["BC"] = compare(paired, out["C"])
        out["CE"] = compare(out["C"], out["E"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    aim, ani = Aimnet2Potential("cpu"), AniPotential("cpu")
    data = {
        "settings": vars(SETTINGS),
        "seed": 42,
        "model": aim.provenance,
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("rdkit", "torch", "torchani", "ase", "numpy", "scipy")},
        "initialization_seconds": perf_counter() - start,
        "molecules": {},
    }
    for name, smiles in MOLECULES.items():
        print(name, flush=True)
        row = measure(smiles, ani, aim)
        data["molecules"][name] = {"smiles": smiles, **row}
        data["elapsed_seconds"] = perf_counter() - start
        data["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if platform.system() == "Darwin" else 1024
        )
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any(r.get("failures") for r in data["molecules"].values()):
        raise SystemExit("Review relaxation failures in the report")


if __name__ == "__main__":
    main()
