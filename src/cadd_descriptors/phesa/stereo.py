"""Preserve assigned stereochemistry through native candidate generation."""

from rdkit import Chem
from rdkit.Chem import rdDepictor


def assigned_stereo(molecule: Chem.Mol | None) -> Chem.Mol | None:
    """Keep the original graph as a constraint only for assigned stereochemistry."""
    if molecule is None:
        raise ValueError("PheSA conversion yielded no atoms or an invalid candidate")
    if any(
        group.GetGroupType() != Chem.StereoGroupType.STEREO_ABSOLUTE
        for group in molecule.GetStereoGroups()
    ):
        raise ValueError("PheSA cannot represent relative or mixed stereo groups")
    if any(
        atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for atom in molecule.GetAtoms()
    ) or any(
        bond.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
        for bond in molecule.GetBonds()
    ):
        return Chem.RemoveHs(molecule)
    return None


def absolute_molblock(source: Chem.Mol) -> str:
    """Provide explicit absolute wedges for regeneration, never alter the reference."""
    copy = Chem.Mol(source)
    rdDepictor.Compute2DCoords(copy)
    copy.SetIntProp("_MolFileChiralFlag", 1)
    return Chem.MolToMolBlock(copy)


def verify_stereo(source: Chem.Mol, block: str) -> None:
    """Constrain the generated 3D graph to all specified input stereochemistry."""
    observed = Chem.MolFromMolBlock(block, removeHs=False)
    if observed is None or not observed.GetConformer().Is3D():
        raise ValueError("Cannot verify native candidate stereochemistry from 3D coordinates")
    Chem.AssignStereochemistryFrom3D(observed, replaceExistingTags=True)
    observed = Chem.RemoveHs(observed)

    # Compare the full molecular graph independently of atom order and explicit H.
    def graph(molecule: Chem.Mol) -> str:
        copy = Chem.Mol(molecule)
        Chem.RemoveStereochemistry(copy)
        for atom in copy.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(copy)

    if graph(source) != graph(observed) or not observed.HasSubstructMatch(
        source, useChirality=True
    ):
        raise ValueError("PheSA changed candidate identity or assigned stereochemistry")
