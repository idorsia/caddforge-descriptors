from __future__ import annotations

import os
from pathlib import Path

import pytest
from caddforge.core.job import JobStatus
from rdkit import Chem

from cadd_descriptors import Aimnet2ConformersConfig, Aimnet2ConformersWorkflow
from cadd_descriptors.ani_conformers.workflow import (
    AniConformersConfig,
    AniConformersWorkflow,
)

models = pytest.mark.parametrize(
    "config_type,workflow_type",
    [
        (AniConformersConfig, AniConformersWorkflow),
        pytest.param(
            Aimnet2ConformersConfig,
            Aimnet2ConformersWorkflow,
            marks=pytest.mark.skipif(
                not os.getenv("CADDFORGE_NATIVE_AIMNET2_TEST"), reason="Requires AIMNet2-2025 weights"
            ),
        ),
    ],
)


@models
def test_ani_conformers_smoke(tmp_path: Path, config_type, workflow_type) -> None:
    config = config_type.from_smiles(
        "CCO",
        num_confs=6,
        rmsd_cluster_thresh=1.0,
        max_mmff_iters=50,
        top_n=2,
        device="cpu",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = workflow_type(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    output_sdf = config.run_directory / "results" / config.output_sdf_name
    assert output_sdf.exists()

    mols = [mol for mol in Chem.SDMolSupplier(str(output_sdf), removeHs=False) if mol is not None]
    assert mols
    prefix = workflow.tool_name.split("-")[0]
    assert all(mol.HasProp(f"{prefix}_energy_hartree") for mol in mols)
    assert all(mol.HasProp(f"{prefix}_energy_kcal_mol") for mol in mols)
    assert all(mol.HasProp("rdkit_energy_kcal_mol") for mol in mols)
    if config_type is Aimnet2ConformersConfig:
        assert all(int(mol.GetProp("optimization_steps")) > 0 for mol in mols)
        assert all(mol.GetProp("water_count") == "0" for mol in mols)


@models
def test_ani_conformers_from_structure_file(tmp_path: Path, config_type, workflow_type) -> None:
    sdf_path = tmp_path / "input.sdf"
    mol = Chem.MolFromSmiles("CCO")
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol)
    writer.close()

    config = config_type.from_structure_file(
        sdf_path,
        num_confs=4,
        rmsd_cluster_thresh=1.2,
        max_mmff_iters=25,
        top_n=2,
        device="cpu",
        run_directory=tmp_path / "run_struct",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = workflow_type(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    output_sdf = config.run_directory / "results" / config.output_sdf_name
    assert output_sdf.exists()
