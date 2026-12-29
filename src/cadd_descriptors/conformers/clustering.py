from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.ML.Cluster import Butina


def cluster_conformers(
    mol: Chem.Mol,
    rmsd_thresh: float,
) -> tuple[list[tuple[int, ...]], list[int]]:
    """Cluster conformers using RDKit conformer RMSD and Butina clustering."""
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
