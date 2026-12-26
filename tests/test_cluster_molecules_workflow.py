import json
from pathlib import Path

import pandas as pd
from rdkit import Chem

from cadd_descriptors.cluster_molecules.workflow import ClusterMoleculesConfig, ClusterMoleculesWorkflow
from caddforge.core.job import JobStatus


TEST_SMILES = [
    "c1ccccc1",
    "c1ccncc1",
    "CCO",
    "CCCC",
    "CCN",
    "CCCl",
]


def _write_input(tmp_path: Path) -> Path:
    input_path = tmp_path / "mols.csv"
    pd.DataFrame({"smiles": TEST_SMILES}).to_csv(input_path, index=False)
    return input_path


def test_cluster_molecules_butina(tmp_path: Path) -> None:
    input_path = _write_input(tmp_path)
    cfg = ClusterMoleculesConfig(
        input_path=input_path,
        algorithm="butina",
        butina_cutoff=0.4,
        run_directory=tmp_path / "run",
    )
    wf = ClusterMoleculesWorkflow(cfg)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assignments = pd.read_csv(result.paths["assignments_csv"])
    assert "cluster_id" in assignments.columns
    assert len(assignments) == len(TEST_SMILES)
    centroids = pd.read_csv(result.paths["centroids_csv"])
    assert not centroids.empty


def test_cluster_molecules_reads_structured_sdf(tmp_path: Path) -> None:
    input_path = tmp_path / "molecules.sdf"
    writer = Chem.SDWriter(str(input_path))
    for index, smiles in enumerate(TEST_SMILES):
        molecule = Chem.MolFromSmiles(smiles)
        molecule.SetProp("compound_id", f"mol-{index}")
        writer.write(molecule)
    writer.close()
    cfg = ClusterMoleculesConfig(
        input_path=input_path,
        id_column="compound_id",
        algorithm="butina",
        butina_cutoff=0.4,
        run_directory=tmp_path / "run_sdf",
    )

    workflow = ClusterMoleculesWorkflow(cfg)
    result = workflow.run(workflow.prepare_job())

    assignments = pd.read_csv(result.paths["assignments_csv"])
    assert len(assignments) == len(TEST_SMILES)
    assert assignments["compound_id"].tolist() == [
        f"mol-{index}" for index in range(len(TEST_SMILES))
    ]


def test_cluster_molecules_kmedoids_exact_ram(tmp_path: Path) -> None:
    input_path = _write_input(tmp_path)
    cfg = ClusterMoleculesConfig(
        input_path=input_path,
        algorithm="kmedoids",
        kmedoids_n_clusters=2,
        kmedoids_mode="auto",
        kmedoids_max_exact_n=100,
        kmedoids_max_exact_pairs=100_000,
        kmedoids_max_iter=2,
        run_directory=tmp_path / "run_exact_ram",
    )
    wf = ClusterMoleculesWorkflow(cfg)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["kmedoids_mode"] == "exact_ram"
    planning = json.loads(Path(result.paths["planning_json"]).read_text(encoding="utf-8"))
    assert planning["mode"] == "exact_ram"
    assignments = pd.read_csv(result.paths["assignments_csv"])
    assert len(assignments) == len(TEST_SMILES)


def test_cluster_molecules_kmedoids_exact_disk(tmp_path: Path) -> None:
    input_path = _write_input(tmp_path)
    cfg = ClusterMoleculesConfig(
        input_path=input_path,
        algorithm="kmedoids",
        kmedoids_n_clusters=2,
        kmedoids_mode="exact_disk",
        kmedoids_max_iter=2,
        kmedoids_temp_dir=tmp_path / "tmp_kmedoids",
        run_directory=tmp_path / "run_exact_disk",
    )
    wf = ClusterMoleculesWorkflow(cfg)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["kmedoids_mode"] == "exact_disk"
    planning = json.loads(Path(result.paths["planning_json"]).read_text(encoding="utf-8"))
    assert planning["mode"] == "exact_disk"
    assert (tmp_path / "tmp_kmedoids" / "distance_matrix.float32.dat").exists()


def test_cluster_molecules_kmedoids_approximate(tmp_path: Path) -> None:
    input_path = _write_input(tmp_path)
    cfg = ClusterMoleculesConfig(
        input_path=input_path,
        algorithm="kmedoids",
        kmedoids_n_clusters=2,
        kmedoids_mode="auto",
        kmedoids_max_exact_n=2,
        kmedoids_max_exact_disk_n=2,
        kmedoids_max_iter=1,
        kmedoids_minibatch_size=32,
        run_directory=tmp_path / "run_approx",
    )
    wf = ClusterMoleculesWorkflow(cfg)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["kmedoids_mode"] == "approximate"
    planning = json.loads(Path(result.paths["planning_json"]).read_text(encoding="utf-8"))
    assert planning["mode"] == "approximate"
    assignments = pd.read_csv(result.paths["assignments_csv"])
    assert len(assignments) == len(TEST_SMILES)
    assert assignments["is_centroid"].sum() >= 1


def test_default_pipeline_aliases(tmp_path: Path) -> None:
    from cadd_descriptors.tool import ClusterMoleculesTool
    from caddforge.pipeline.executor import PipelineExecutor
    from caddforge.pipeline.spec import PipelineSpec, PipelineStageSpec

    cfg = ClusterMoleculesConfig(
        input_path=_write_input(tmp_path),
        algorithm="kmedoids",
        kmedoids_n_clusters=2,
        registry_path=tmp_path / "jobs.sqlite",
        run_directory=tmp_path / "run",
    )
    workflow = ClusterMoleculesWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)
    stage = PipelineStageSpec(id="groups", tool="descriptors/cluster-molecules")
    executor = PipelineExecutor(PipelineSpec(stages=[stage]), pipeline_job=job)
    artifacts = executor._artifacts_from_result(stage, result, ClusterMoleculesTool)
    assert set(artifacts) == set(result.paths)
    assert {"log", "planning_json", "assignments_csv"} <= artifacts.keys()
    assert all(artifact.path.is_file() for artifact in artifacts.values())


def test_noise_and_duplicate_numeric_sdf_titles(tmp_path: Path) -> None:
    source = tmp_path / "input.sdf"
    with Chem.SDWriter(str(source)) as writer:
        for smi in ("CCO", "CCN"):
            mol = Chem.MolFromSmiles(smi)
            mol.SetProp("_Name", "31")
            writer.write(mol)
    cfg = ClusterMoleculesConfig(
        input_path=source, id_column="_source_index", algorithm="dbscan",
        registry_path=tmp_path / "jobs.sqlite", run_directory=tmp_path / "run",
    )
    workflow = ClusterMoleculesWorkflow(cfg)
    result = workflow.run(workflow.prepare_job())
    assignments = pd.read_csv(result.paths["assignments_csv"])
    assert assignments["source_record"].tolist() == [1, 2]
    assert assignments["_source_index"].tolist() == [31, 31]
    assert assignments["cluster_id"].tolist() == [-1, -1]
    assert not assignments["is_centroid"].any()
    assert result.metrics["noise_count"] == 2
    assert result.metrics["num_clusters"] == 0
    assert pd.read_csv(result.paths["centroids_csv"]).empty


def test_missing_identifier_is_not_replaced(tmp_path: Path) -> None:
    cfg = ClusterMoleculesConfig(
        input_path=_write_input(tmp_path),
        id_column="cod",
        registry_path=tmp_path / "jobs.sqlite", run_directory=tmp_path / "run",
    )
    workflow = ClusterMoleculesWorkflow(cfg)
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.FAILED
    assert "identifier column" in result.metrics["error"]
