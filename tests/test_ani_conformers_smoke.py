from __future__ import annotations

from pathlib import Path

from rdkit import Chem

from cadd_descriptors.ani_conformers.workflow import AniConformersConfig, AniConformersWorkflow
from caddforge.core.job import JobStatus


def test_ani_conformers_smoke(tmp_path: Path) -> None:
    config = AniConformersConfig.from_smiles(
        "CCO",
        num_confs=6,
        rmsd_cluster_thresh=1.0,
        max_mmff_iters=50,
        top_n=2,
        device="cpu",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = AniConformersWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    output_sdf = config.run_directory / "results" / config.output_sdf_name
    assert output_sdf.exists()

    mols = [mol for mol in Chem.SDMolSupplier(str(output_sdf), removeHs=False) if mol is not None]
    assert mols
    assert all(mol.HasProp("ani_energy_hartree") for mol in mols)
    assert all(mol.HasProp("ani_energy_kcal_mol") for mol in mols)
    assert all(mol.HasProp("rdkit_energy_kcal_mol") for mol in mols)


def test_ani_conformers_from_structure_file(tmp_path: Path) -> None:
    sdf_path = tmp_path / "input.sdf"
    mol = Chem.MolFromSmiles("CCO")
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol)
    writer.close()

    config = AniConformersConfig.from_structure_file(
        sdf_path,
        num_confs=4,
        rmsd_cluster_thresh=1.2,
        max_mmff_iters=25,
        top_n=2,
        device="cpu",
        run_directory=tmp_path / "run_struct",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = AniConformersWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    output_sdf = config.run_directory / "results" / config.output_sdf_name
    assert output_sdf.exists()
