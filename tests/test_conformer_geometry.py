"""Reference surface and topology tests without optional model dependencies."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdFreeSASA

from cadd_descriptors.conformers import optimization
from cadd_descriptors.conformers.hydration import WATER_COUNT, water_shell
from cadd_descriptors.conformers.optimization import GeometryError, validate_geometry
from cadd_descriptors.conformers.ranking import select_top_n
from cadd_descriptors.conformers.settings import ConformerSettings
from cadd_descriptors.potentials.base import Prediction
from cadd_descriptors.surface.psa import (
    compute_3d_psa_for_conformer,
    compute_3d_psa_for_conformers,
    ligand_radii,
)


def embed(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s")
    return mol


def test_reference_polar_area(monkeypatch):
    mol = embed("CCO")
    radii = [1.70, 1.70, 1.55, *([1.20] * 6)]
    assert ligand_radii(mol) == pytest.approx(radii)
    rdFreeSASA.CalcSASA(mol, radii, confIdx=0)
    # O atom and the attached H, with all other atoms present as occluders.
    reference = sum(float(mol.GetAtomWithIdx(i).GetProp("SASA")) for i in (2, 8))
    assert reference > 50
    monkeypatch.setattr(rdFreeSASA, "classifyAtoms", lambda mol: pytest.fail("Protein radii"))
    assert compute_3d_psa_for_conformer(mol, 0) == pytest.approx(reference)
    assert compute_3d_psa_for_conformers(mol, [0, 0]) == pytest.approx([reference] * 2)
    assert compute_3d_psa_for_conformer(embed("CCCCCC"), 0) == 0
    with pytest.raises(ValueError, match="positive"):
        ligand_radii(Chem.MolFromSmiles("C*"))


def test_geometric_connectivity_is_checked_independently_of_bond_list():
    mol = Chem.MolFromSmiles("CCC")
    xyz = np.array([[0.0, 0, 0], [1.5, 0, 0], [2, 1.4, 0]])
    validate_geometry(mol, xyz, xyz)
    for last, error in [
        ([4, 0, 0], "Broken"),
        ([0.75, 1.30, 0], "new bond"),
        ([1.5, 0, 0], "distorted"),
        ([np.nan, 0, 0], "Non-finite"),
    ]:
        other = xyz.copy()
        other[2] = last
        with pytest.raises(GeometryError, match=error):
            validate_geometry(mol, xyz, other)
    with pytest.raises(GeometryError, match="count"):
        validate_geometry(mol, xyz, xyz[:2])


def test_proton_transfer_does_not_commit_coordinates(monkeypatch):
    mol = embed("[NH3+]CC(=O)[O-]")
    neutral = Chem.MolFromSmiles("NCC(=O)O")
    assert Chem.GetFormalCharge(mol) == Chem.GetFormalCharge(neutral)
    assert optimization.protonation(mol) != optimization.protonation(neutral)
    original = mol.GetConformer().GetPositions()
    validate_geometry(mol, original, original)

    def transfer(system, xyz, anchors, calc):
        new = xyz.copy()
        new[5] = new[4] + [0.99, 0, 0]
        return new, 10

    monkeypatch.setattr(optimization, "_minimize", transfer)
    with pytest.raises(GeometryError, match="Protonation"):
        optimization.optimize_conformer(mol, 0, None, hydrate=False)
    np.testing.assert_array_equal(original, mol.GetConformer().GetPositions())


def test_stereochemical_inversion_detected():
    mol = embed("N[C@@H](C)C(=O)O")
    xyz = mol.GetConformer().GetPositions()
    with pytest.raises(GeometryError, match="stereocenter"):
        validate_geometry(mol, xyz, xyz * [-1, 1, 1])

    alkene = Chem.MolFromSmiles("C/C=C/C")
    xyz = np.array([[-0.6, 1.35, 0], [0, 0, 0], [1.34, 0, 0], [1.94, -1.35, 0]])
    cis = xyz.copy()
    cis[-1, 1] *= -1
    with pytest.raises(GeometryError, match="double-bond"):
        validate_geometry(alkene, xyz, cis)


@pytest.mark.parametrize("smiles", ["CCO", "CCCC", "[NH3+]CC(=O)[O-]", "CC(=O)[O-]", "CC[NH3+]"])
def test_deterministic_nonoverlapping_waters(smiles):
    mol = embed(smiles)
    xyz = mol.GetConformer().GetPositions()
    positions, anchors = water_shell(mol, xyz)
    assert positions.shape == (3 * WATER_COUNT, 3)
    assert all(mol.GetAtomWithIdx(i).GetAtomicNum() > 1 for i in anchors)
    repeat, sites = water_shell(mol, xyz)
    assert sites == anchors
    np.testing.assert_array_equal(positions, repeat)
    waters = positions.reshape(-1, 3, 3)
    oh = waters[:, 1:, :] - waters[:, :1, :]
    np.testing.assert_allclose(np.linalg.norm(oh, axis=2), 0.96)
    cos = (oh[:, 0, :] * oh[:, 1, :]).sum(axis=1) / 0.96**2
    np.testing.assert_allclose(np.rad2deg(np.arccos(cos)), 104.5)
    d = np.linalg.norm(xyz[:, None] - positions, axis=2)
    assert d.min() >= 1.40
    assert np.all(d[:, ::3].min(axis=0) < 3.5)
    for i, first in enumerate(waters):
        for second in waters[:i]:
            assert np.linalg.norm(first[0] - second[0]) >= 2.65


def test_converged_duplicates_keep_only_the_best_and_refill_top_n():
    mol = embed("CCO")
    original = mol.GetConformer().GetPositions()
    for shift in (np.array([3, 4, 5]), np.eye(len(original), 3)):
        conf = Chem.Conformer(mol.GetConformer())
        conf.SetPositions(original + shift)
        mol.AddConformer(conf, assignId=True)

    class Potential:
        def score(self, mol, ids):
            return Prediction(np.array([1.0, 0.0, 2.0]))

    args = mol, [0, 1, 2], ConformerSettings(top_n=2), Potential()
    assert select_top_n(*args)[0] == [1, 0]
    ids, values = select_top_n(*args, merge_minima=True)
    assert ids == [1, 2]
    np.testing.assert_array_equal(values, [0.0, 2.0])
    np.testing.assert_array_equal(mol.GetConformer().GetPositions(), original)


def test_shell_follows_ligand_rotation_and_translation():
    mol = embed("N[C@H](C)C(=O)O")
    xyz = mol.GetConformer().GetPositions()
    rotation = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0]
    original, sites = water_shell(mol, xyz)
    moved, moved_sites = water_shell(mol, xyz @ rotation + 2.3)
    assert moved_sites == sites
    np.testing.assert_allclose(moved, original @ rotation + 2.3, atol=1e-8)


def test_dissociated_water_rejects_geometry(monkeypatch):
    mol = embed("CCO")
    original = mol.GetConformer().GetPositions()

    def drift(system, xyz, anchors, calculator):
        new = xyz.copy()
        new[-3:] += 12
        return new, 10

    monkeypatch.setattr(optimization, "_minimize", drift)
    with pytest.raises(GeometryError, match="Water oxygen"):
        optimization.optimize_conformer(mol, 0, None, hydrate=True)
    np.testing.assert_array_equal(original, mol.GetConformer().GetPositions())
