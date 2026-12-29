from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest
from caddforge.core.job import JobStatus

from cadd_descriptors import Aimnet2PsaConfig, Aimnet2PsaWorkflow
from cadd_descriptors.ani_psa.workflow import AniPsaConfig, AniPsaWorkflow
from cadd_descriptors.surface.psa import SURFACE_METHOD

models = pytest.mark.parametrize(
    "config_type,workflow_type",
    [
        (AniPsaConfig, AniPsaWorkflow),
        pytest.param(
            Aimnet2PsaConfig,
            Aimnet2PsaWorkflow,
            marks=pytest.mark.skipif(
                not os.getenv("CADDFORGE_NATIVE_AIMNET2_TEST"), reason="Requires AIMNet2-2025 weights"
            ),
        ),
    ],
)


@models
def test_ani_psa_workflow_smoke(tmp_path: Path, config_type, workflow_type) -> None:
    config = config_type.from_smiles(
        "CCO",
        num_confs=8,
        rmsd_cluster_thresh=1.0,
        max_mmff_iters=50,
        top_n=2,
        temperature=298.15,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = workflow_type(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["molecules_succeeded"] == 1
    assert result.metrics["molecules_failed"] == 0
    assert "mean_boltzmann_avg_psa" in result.metrics
    assert 50 < result.metrics["mean_boltzmann_avg_psa"] < 70
    assert result.extra["surface_method"] == SURFACE_METHOD
    assert next(csv.DictReader(result.paths["results_csv"].open()))["surface_method"] == SURFACE_METHOD
    if config_type is Aimnet2PsaConfig:
        assert result.extra["optimize_geometry"] and not result.extra["water_shell"]
        assert result.extra["molecules"][0]["optimization_steps"]
    assert (config.run_directory / "results" / "results.json").exists()


@models
def test_ani_psa_batch_smiles_list(tmp_path: Path, config_type, workflow_type) -> None:
    config = config_type.from_smiles_list(
        ["CCO", "CCN"],
        num_confs=6,
        rmsd_cluster_thresh=1.2,
        max_mmff_iters=25,
        top_n=2,
        temperature=298.15,
        device="cpu",
        run_directory=tmp_path / "batch_run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = workflow_type(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["molecules_succeeded"] == 2
    assert result.metrics["molecules_failed"] == 0

    results_json = json.loads((config.run_directory / "results" / "results.json").read_text())
    assert len(results_json["molecules"]) == 2
    assert (config.run_directory / "results" / "results.csv").exists()


@models
def test_ani_psa_batch_smiles_file_with_names(tmp_path: Path, config_type, workflow_type) -> None:
    smi_path = tmp_path / "mols.smi"
    smi_path.write_text("CCO\tEtOH\nCCN\tEtNH2\n", encoding="utf-8")

    config = config_type.from_smiles_file(
        smi_path,
        num_confs=6,
        rmsd_cluster_thresh=1.2,
        max_mmff_iters=25,
        top_n=2,
        temperature=298.15,
        device="cpu",
        run_directory=tmp_path / "batch_file_run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = workflow_type(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    results_json = json.loads((config.run_directory / "results" / "results.json").read_text())
    assert result.status == JobStatus.COMPLETED
    assert {entry["name"] for entry in results_json["molecules"]} == {"EtOH", "EtNH2"}
    assert all(entry["smiles"] for entry in results_json["molecules"])


@pytest.mark.parametrize("config_type", [AniPsaConfig, Aimnet2PsaConfig])
def test_ani_psa_config_requires_single_input_source(config_type) -> None:
    with pytest.raises(ValueError):
        config_type(smiles="CCO", smiles_list=["CCN"])


def test_weights_from_reported_energies() -> None:
    import math

    import numpy as np

    from cadd_descriptors.ani_psa.pipeline import boltzmann_weights_from_energies

    energies = np.array([-271.123, -271.122], dtype=np.float32)
    weights = boltzmann_weights_from_energies(energies, 298.15)
    delta = float(energies[1]) - float(energies[0])
    ratio = math.exp(-delta * 2625.499638 / (0.008314462618 * 298.15))
    np.testing.assert_allclose(weights, [1 / (1 + ratio), ratio / (1 + ratio)], rtol=1e-12)
