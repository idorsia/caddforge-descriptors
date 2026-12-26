from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from rdkit import Chem

from cadd_descriptors.phesa.workflow import PhesaConfig, PhesaWorkflow
from cadd_descriptors.tool import PhesaTool
from caddforge.core import ArtifactKind
from caddforge.core.job import JobStatus



def _distributed_runtime(tmp_path, monkeypatch):
    """Use the real shared execution path with deterministic native test doubles."""
    from caddforge.core import execution, task_graph
    from caddforge.core.tool import ToolSpec
    import caddforge.plugins
    import caddforge.pipeline.workflow as coordinator_module
    import caddforge.pipeline.executor as executor_module
    _install_fake_pyocl(monkeypatch, tmp_path)
    spec = ToolSpec("descriptors", "phesa", PhesaConfig, PhesaWorkflow, PhesaTool())
    original = caddforge.plugins.get_tool
    def resolve(section, name):
        return spec if (section, name) == ("descriptors", "phesa") else original(section, name)
    for module in (caddforge.plugins, coordinator_module, executor_module):
        monkeypatch.setattr(module, "get_tool", resolve)
    build = execution.build_backend
    # Keep both coordinator and task graph workers in this process so they
    # see the same deterministic PyOCL doubles.
    for module in (execution, task_graph):
        monkeypatch.setattr(module, "build_backend", lambda name, cfg, **kw: build(
            name, cfg, **{**kw, "local_async": False},
        ))
    return spec


@pytest.mark.parametrize("mode", ["inline", "smiles_file", "csv", "tsv", "sdf", "gzip_sdf", "gzip_csv"])
@pytest.mark.parametrize("reference_mode", ["smiles", "sdf", "encoded"])
@pytest.mark.parametrize("chunking", [{"chunk_size": 2}, {"chunks": 2}])
def test_distributed_phesa_matches_serial(tmp_path, monkeypatch, mode, chunking, reference_mode):
    from caddforge.core.execution import submit_workflow, load_result_for_job
    from caddforge.core.tool import ToolSpec
    import caddforge.plugins
    import caddforge.pipeline.workflow as pipeline_module
    _distributed_runtime(tmp_path, monkeypatch)
    monkeypatch.setattr(FakeShapeHandler, "get_previous_phesa_result", lambda self: [float(sum(map(ord, self._last_mol.label)) % 17), 0.1, 0.2, 0.3])
    if mode == "inline":
        inputs = {"candidate_smiles": ["CCO", "CCN", "CCC"]}
    elif mode in {"smiles_file", "csv", "tsv"}:
        source = tmp_path / ("library.smi" if mode == "smiles_file" else f"library.{mode}")
        delimiter = "," if mode == "csv" else "\t"
        source.write_text("CCO duplicate\nCCN duplicate\nCCC other\n" if mode == "smiles_file" else
            delimiter.join(["smiles", "name"]) + "\n" + "\n".join(delimiter.join(row) for row in [("CCO", "duplicate"), ("CCN", "duplicate"), ("CCC", "other")]))
        inputs = {"candidate_smiles_file": source}
    else:
        source = tmp_path / "library.sdf"
        _write_sdf(source, [("CCO", "duplicate"), ("CCN", "duplicate"), ("CCC", None)])
        inputs = {"candidate_sdf_files": [source]}
    if mode.startswith("gzip_"):
        import gzip
        if mode == "gzip_csv":
            source = tmp_path / "library.csv"
            source.write_text("smiles,name\nCCO,duplicate\nCCN,duplicate\nCCC,other\n")
        compressed = source.with_suffix(source.suffix + ".gz")
        with gzip.open(compressed, "wb") as stream:
            stream.write(source.read_bytes())
        inputs = {"candidate_sdf_files": [compressed]} if mode == "gzip_sdf" else {"candidate_smiles_file": compressed}
    reference = {"reference_smiles": "CCO"}
    if reference_mode == "sdf":
        path = tmp_path / "reference.sdf"
        _write_sdf(path, [("CCO", "ref")])
        reference = {"reference_sdf": path}
    elif reference_mode == "encoded":
        path = tmp_path / "reference.txt"
        path.write_text("encoded")
        monkeypatch.setattr(FakeShapeHandler, "decode", lambda self, value: "encoded_shape", raising=False)
        reference = {"reference_phesa_file": path}
    cfg = PhesaConfig(**reference, **inputs, write_merged_aligned_candidates_sdf=True,
        registry_path=tmp_path / "registry.sqlite", run_directory=tmp_path / "serial")
    serial_job = submit_workflow(PhesaWorkflow(cfg), cfg, backend_name="local", input_ports=PhesaTool.input_ports)
    serial = load_result_for_job(serial_job)
    data = cfg.model_dump()
    data.update(run_directory=tmp_path / "distributed", distribution={"enabled": True, **chunking})
    distributed_cfg = PhesaConfig.model_validate(data)
    parent = submit_workflow(PhesaWorkflow(distributed_cfg), distributed_cfg, backend_name="local")
    result = load_result_for_job(parent)
    assert result.status == JobStatus.COMPLETED
    assert result.metrics == serial.metrics
    with result.paths["scores_csv"].open() as stream:
        pooled = list(csv.DictReader(stream))
    with serial.paths["scores_csv"].open() as stream:
        original = list(csv.DictReader(stream))
    assert [r["candidate_id"] for r in pooled] == [r["candidate_id"] for r in original]
    assert [r["source_record_index"] for r in pooled] == [r["source_record_index"] for r in original]
    with result.paths["alignment_manifest_csv"].open() as stream:
        pairs = list(csv.DictReader(stream))
        with serial.paths["alignment_manifest_csv"].open() as original_stream:
            original_pairs = list(csv.DictReader(original_stream))
        assert [r["source_id"] for r in pairs] == [r["source_id"] for r in original_pairs]
        assert len({r["source_id"] for r in pairs}) == len(original)
        for index, row in enumerate(pairs, 1):
            assert row["merged_record_index"] == str(index)
            assert row["coordinate_frame"] == ("input_reference_sdf" if reference_mode == "sdf" else "native_phesa_alignment")
            assert Path(row["candidate_file"]).is_file()
            assert Path(row["reference_file"]).is_file()
            assert "tasks" in Path(row["candidate_file"]).parts


class FakeStereoMolecule:
    def __init__(self, label: str) -> None:
        self.label = label
        self.transforms: list[str] = []

    def get_instance(self) -> "FakeStereoMolecule":
        return self

    def __str__(self) -> str:
        suffix = "".join(f"|{transform}" for transform in self.transforms)
        return f"{self.label}{suffix}"


def test_distributed_collection_rejects_modified_child_scores(tmp_path, monkeypatch):
    from caddforge.core.execution import submit_workflow, load_result_for_job
    from caddforge.core.job import Job
    from cadd_descriptors.phesa.distribution import collect
    _distributed_runtime(tmp_path, monkeypatch)
    cfg = PhesaConfig(reference_smiles="CCO", candidate_smiles=["CCN"],
        registry_path=tmp_path / "registry.sqlite", run_directory=tmp_path / "child")
    child = submit_workflow(PhesaWorkflow(cfg), cfg, backend_name="local", input_ports=PhesaTool.input_ports)
    result = load_result_for_job(child)
    assert result.status == JobStatus.COMPLETED
    with result.paths["scores_csv"].open("a") as stream:
        stream.write("modified scientific scores\n")
    parent = Job("collection", "phesa", run_directory=tmp_path / "parent")
    with pytest.raises(ValueError, match="artifact content changed"):
        collect(parent, cfg, [child])


def test_distribution_preparation_failure_is_terminal_and_owned(tmp_path, monkeypatch):
    from caddforge.core.execution import submit_workflow, load_result_for_job
    from caddforge.core.job_registry import get_job_tree
    _distributed_runtime(tmp_path, monkeypatch)
    source = tmp_path / "broken.csv"
    source.write_text("smiles,name\nCCO,first\nCCN,second\nbroken,too,many\n")
    cfg = PhesaConfig(reference_smiles="CCO", candidate_smiles_file=source,
        run_directory=tmp_path / "run", registry_path=tmp_path / "registry.sqlite",
        distribution={"enabled": True, "chunk_size": 1})
    parent = submit_workflow(PhesaWorkflow(cfg), cfg, backend_name="local")
    assert load_result_for_job(parent).status == JobStatus.FAILED
    family = get_job_tree(parent.id, registry_path=cfg.registry_path)
    assert len(family) >= 3
    assert all(job.status == JobStatus.FAILED for job in family)
    assert not FakeShapeHandler.calls


@pytest.mark.parametrize("file_source", [False, True])
def test_distributed_resume_reuses_successful_chunks_and_collects_diagnostics(tmp_path, monkeypatch, file_source):
    from caddforge.core import execution
    from caddforge.core.execution import submit_workflow, load_result_for_job
    from caddforge.core.job_resume import plan_job_resume, resume_recorded_job
    from caddforge.core.tool import ToolSpec
    import caddforge.plugins
    import caddforge.pipeline.workflow as pipeline_module
    _distributed_runtime(tmp_path, monkeypatch)
    broken = [True]
    attempts = []
    create = FakeShapeHandler.create_descriptor
    def descriptor(self, molecule):
        attempts.append(molecule.label)
        if molecule.label == "smiles::CCN" and broken[0]:
            raise ValueError("synthetic candidate failure")
        return create(self, molecule)
    monkeypatch.setattr(FakeShapeHandler, "create_descriptor", descriptor)
    source = tmp_path / "candidates.smi"
    source.write_text("CCC\nCCN\nCCCC\n")
    candidates = {"candidate_smiles_file": source} if file_source else {"candidate_smiles": ["CCC", "CCN", "CCCC"]}
    cfg = PhesaConfig(reference_smiles="CCO", **candidates,
        registry_path=tmp_path / "registry.sqlite", run_directory=tmp_path / "run",
        distribution={"enabled": True, "chunk_size": 1})
    parent = submit_workflow(PhesaWorkflow(cfg), cfg, backend_name="local")
    result = load_result_for_job(parent)
    assert result.status == JobStatus.FAILED
    assert result.metrics["candidates_succeeded"] == 2
    assert result.metrics["candidates_failed"] == 1
    assert result.paths["scores_csv"].parent == tmp_path / "run/results"
    before = attempts.count("smiles::CCC"), attempts.count("smiles::CCCC")
    if file_source:
        source.unlink()  # Recovery must use the independent retained inputs.
    review = plan_job_resume(parent, registry_path=cfg.registry_path, runs_root=tmp_path)
    assert review.eligible, review.blockers
    broken[0] = False
    resumed = resume_recorded_job(parent, registry_path=cfg.registry_path, runs_root=tmp_path,
        expected_fingerprint=review.fingerprint, idempotency_key="distributed-phesa-recovery-test", local_async=False)
    assert load_result_for_job(resumed).status == JobStatus.COMPLETED
    assert resumed.id == parent.id
    assert before == (attempts.count("smiles::CCC"), attempts.count("smiles::CCCC"))


@pytest.mark.parametrize("durable", [False, True])
def test_phesa_distributed_scatter_through_pipeline_entrypoints(tmp_path, monkeypatch, durable):
    from caddforge.core import execution
    from caddforge.core.tool import ToolSpec
    from caddforge.pipeline.spec import PipelineSpec
    from caddforge.pipeline.executor import PipelineExecutor
    from caddforge.pipeline.workflow import PipelineRunConfig, PipelineWorkflow
    import caddforge.plugins
    import caddforge.pipeline.workflow as coordinator_module
    import caddforge.pipeline.executor as executor_module
    _distributed_runtime(tmp_path, monkeypatch)
    pipeline = PipelineSpec.model_validate({"defaults": {"run_directory": str(tmp_path / "runs"), "registry_path": str(tmp_path / "registry.sqlite")},
        "stages": [{"id": "similarity", "tool": "descriptors/phesa",
            "config": {"reference_smiles": "CCO", "candidate_smiles": ["CCO", "CCN", "CCC"]},
            "scatter": {"by": "candidate_smiles", "chunk_size": 2, "submission": "individual"}}]})
    if durable:
        cfg = PipelineRunConfig(pipeline=pipeline, registry_path=tmp_path / "registry.sqlite", run_directory=tmp_path / "runs/chain")
        job = PipelineWorkflow(cfg).submit(local_async=False)
        result = execution.load_result_for_job(job)
        assert result.status == JobStatus.COMPLETED, result.to_dict()
        manifest = json.loads(result.paths["artifact_manifest"].read_text())
        scores = Path(manifest["artifacts"]["similarity.scores"]["path"])
    else:
        result = PipelineExecutor(pipeline).run()
        scores = result.artifacts["similarity.scores"].path
    with scores.open() as stream:
        assert [row["candidate_id"] for row in csv.DictReader(stream)] == ["candidate_1", "candidate_2", "candidate_3"]


def test_distributed_phesa_binds_upstream_poses_and_feeds_downstream_filter(tmp_path, monkeypatch):
    from caddforge.pipeline.spec import PipelineSpec
    from caddforge.pipeline.executor import PipelineExecutor
    _distributed_runtime(tmp_path, monkeypatch)
    source = tmp_path / "poses.sdf"
    _write_sdf(source, [("CCO", "ligandA"), ("CCN", "ligandB"), ("CCC", "ligandC")])
    pipeline = PipelineSpec.model_validate({"defaults": {"run_directory": str(tmp_path / "runs"), "registry_path": str(tmp_path / "registry.sqlite")},
        "stages": [
            {"id": "extract", "type": "poses.extract", "inputs": {"poses": "library"}},
            {"id": "similarity", "tool": "descriptors/phesa", "inputs": {"candidates": "extract.poses"},
             "config": {"reference_smiles": "CCO", "distribution": {"enabled": True, "chunk_size": 2}}},
            {"id": "select", "type": "filter.tabular", "inputs": {"table": "similarity.scores"},
             "config": {"sort_by": "total_similarity", "ascending": False, "top_n": 2}},
        ]})
    from caddforge.core.artifacts import ArtifactRef
    executor = PipelineExecutor(pipeline)
    executor.artifacts["library"] = ArtifactRef(id="library", producer_stage_id="external", kind=ArtifactKind.POSE_COLLECTION, path=source)
    result = executor.run()
    with result.artifacts["similarity.scores"].path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {Path(row["source"]) for row in rows} == set(result.artifacts["extract.poses"].paths)
    assert all(row["source_record_index"] == "1" for row in rows)
    with result.artifacts["select.filtered_table"].path.open() as stream:
        assert len(list(csv.DictReader(stream))) == 2


class FakeTransform:
    applied: list[str] = []

    def __init__(self, label: str) -> None:
        self.label = label

    def apply(self, stereo_mol: FakeStereoMolecule) -> None:
        stereo_mol.transforms.append(self.label)
        FakeTransform.applied.append(stereo_mol.label)


class FakeTransformList:
    def __init__(self, transforms: list[FakeTransform]) -> None:
        self.transforms = transforms

    def size(self) -> int:
        return len(self.transforms)

    def get(self, index: int) -> FakeTransform:
        return self.transforms[index]


class FakeShapeHandler:
    calls: list[dict[str, object]] = []

    def __init__(
        self,
        *,
        instance=None,
        single_base_conformation: bool = False,
        max_confs: int | None = None,
        pp_weight: float | None = None,
    ) -> None:
        self.instance = instance
        self.single_base_conformation = single_base_conformation
        self.max_confs = max_confs
        self.pp_weight = pp_weight
        self._last_mol = None
        FakeShapeHandler.calls.append(
            {
                "single_base_conformation": single_base_conformation,
                "max_confs": max_confs,
                "pp_weight": pp_weight,
            }
        )

    def create_descriptor(self, mol):
        self._last_mol = mol
        return f"descriptor::{mol}"

    def get_similarity(self, ref_shape, candidate_shape) -> float:
        return float(self.pp_weight)

    def get_previous_alignment(self):
        return [
            FakeStereoMolecule("aligned_reference"),
            FakeStereoMolecule(f"aligned::{self._last_mol}"),
        ]

    def get_previous_phesa_result(self):
        return [self.pp_weight, self.pp_weight + 0.1, self.pp_weight + 0.2, self.pp_weight + 0.3]


class FakeOneConfHandler:
    calls = 0

    def __init__(self) -> None:
        FakeOneConfHandler.calls += 1
        self._transforms = FakeTransformList([FakeTransform("reference_frame")])

    def create_descriptor(self, mol):
        return f"oneconf::{mol}"

    def getPreProcessTransformations(self) -> FakeTransformList:
        return self._transforms


def _install_fake_pyocl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[list[str], list[str]]:
    writes: list[str] = []
    loads: list[str] = []
    FakeShapeHandler.calls = []
    FakeOneConfHandler.calls = 0
    FakeTransform.applied = []

    def _to_mol(stereo_mol) -> str:
        writes.append(str(stereo_mol))
        return f"{stereo_mol}\n"

    def _from_mol_file(path: str) -> FakeStereoMolecule:
        loads.append(path)
        return FakeStereoMolecule(f"sdf::{Path(path).name}")

    pyocl_mod = ModuleType("pyocl")
    pyocl_mod.convert = SimpleNamespace(
        smiles_to_stereo_molecule=lambda smiles: FakeStereoMolecule(f"smiles::{smiles}"),
        mol_file_to_stereo_molecule=_from_mol_file,
        stereo_molecule_to_mol=_to_mol,
    )
    chem_mod = ModuleType("pyocl.chem")
    phesa_mod = ModuleType("pyocl.chem.phesa")
    phesa_mod.DescriptorHandlerShape = FakeShapeHandler
    phesa_mod.DescriptorHandlerShapeOneConf = FakeOneConfHandler
    chem_mod.phesa = phesa_mod
    pyocl_mod.chem = chem_mod

    monkeypatch.setitem(sys.modules, "pyocl", pyocl_mod)
    monkeypatch.setitem(sys.modules, "pyocl.chem", chem_mod)
    monkeypatch.setitem(sys.modules, "pyocl.chem.phesa", phesa_mod)
    return writes, loads


def _write_sdf(path: Path, records: list[tuple[str, str | None]]) -> None:
    writer = Chem.SDWriter(str(path))
    try:
        for smiles, name in records:
            mol = Chem.MolFromSmiles(smiles)
            assert mol is not None
            if name is not None:
                mol.SetProp("_Name", name)
            writer.write(mol)
    finally:
        writer.close()


def test_phesa_config_requires_one_reference_and_one_candidate_source() -> None:
    with pytest.raises(ValueError, match="reference"):
        PhesaConfig(candidate_smiles=["CCO"])

    with pytest.raises(ValueError, match="reference"):
        PhesaConfig(reference_smiles="CCO", reference_sdf=Path("ref.sdf"), candidate_smiles=["CCN"])

    with pytest.raises(ValueError, match="candidate"):
        PhesaConfig(reference_smiles="CCO")

    with pytest.raises(ValueError, match="candidate"):
        PhesaConfig(reference_smiles="CCO", candidate_smiles=["CCN"], candidate_sdf_files=[Path("cand.sdf")])


def test_phesa_smiles_reference_uses_shape_handler_for_reference_and_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writes, _loads = _install_fake_pyocl(monkeypatch, tmp_path)
    config = PhesaConfig(
        reference_smiles="CCO",
        candidate_smiles=["CCCO", "CCCCO"],
        max_confs=17,
        pp_weight=0.25,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = PhesaWorkflow(config)

    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    assert FakeOneConfHandler.calls == 0
    assert len(FakeShapeHandler.calls) == 3
    assert all(call["max_confs"] == 17 for call in FakeShapeHandler.calls)
    assert all(call["pp_weight"] == 0.25 for call in FakeShapeHandler.calls)
    assert result.metrics["candidates_succeeded"] == 2
    assert result.metrics["best_total_similarity"] == 0.25
    assert (config.run_directory / "results" / "results.json").exists()
    assert (config.run_directory / "results" / "scores.csv").exists()
    assert (config.run_directory / "results" / "aligned" / "reference.sdf").exists()
    assert (config.run_directory / "results" / "aligned" / "references" / "candidate_1.sdf").exists()
    assert (config.run_directory / "results" / "aligned" / "candidates" / "candidate_1.sdf").exists()
    assert (config.run_directory / "results" / "aligned" / "manifest.csv").exists()
    assert result.paths["aligned_manifest_csv"].exists()
    assert "aligned_references_dir" not in result.paths
    assert FakeTransform.applied == []
    assert all("reference_frame" not in write for write in writes)


def test_phesa_sdf_reference_uses_one_conf_handler_for_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writes, _loads = _install_fake_pyocl(monkeypatch, tmp_path)
    reference = tmp_path / "reference.sdf"
    candidate = tmp_path / "candidate.sdf"
    reference.write_text("reference\n$$$$\n", encoding="utf-8")
    _write_sdf(candidate, [("CCN", "candidate")])

    config = PhesaConfig(
        reference_sdf=reference,
        candidate_sdf_files=[candidate],
        max_confs=9,
        pp_weight=0.75,
        run_directory=tmp_path / "run_sdf",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = PhesaWorkflow(config)

    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    assert FakeOneConfHandler.calls == 1
    assert len(FakeShapeHandler.calls) == 1
    assert FakeShapeHandler.calls[0]["max_confs"] == 9
    assert FakeShapeHandler.calls[0]["pp_weight"] == 0.75
    assert (config.run_directory / "results" / "aligned" / "candidates" / "candidate.sdf").exists()
    assert FakeTransform.applied == ["aligned_reference", "aligned::sdf::candidate.sdf"]
    assert "aligned_reference|reference_frame" in writes
    assert "aligned::sdf::candidate.sdf|reference_frame" in writes


def test_phesa_expands_multi_record_candidate_sdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _writes, loads = _install_fake_pyocl(monkeypatch, tmp_path)
    candidates = tmp_path / "library.sdf"
    _write_sdf(candidates, [("CCN", "Ligand A"), ("CCCO", "Ligand B")])

    config = PhesaConfig(
        reference_smiles="CCO",
        candidate_sdf_files=[candidates],
        run_directory=tmp_path / "run_multi",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = PhesaWorkflow(config)

    job = workflow.prepare_job()
    result = workflow.run(job)

    assert job.metadata["num_candidates"] == 2
    assert result.status == JobStatus.COMPLETED
    assert result.metrics["candidates_succeeded"] == 2
    assert (config.run_directory / "results" / "aligned" / "candidates" / "Ligand_A.sdf").exists()
    assert (config.run_directory / "results" / "aligned" / "candidates" / "Ligand_B.sdf").exists()
    ligand_a_sdf = config.run_directory / "results" / "aligned" / "candidates" / "Ligand_A.sdf"
    ligand_b_sdf = config.run_directory / "results" / "aligned" / "candidates" / "Ligand_B.sdf"
    assert ligand_a_sdf.read_text(encoding="utf-8").splitlines()[0] == "Ligand A"
    assert ligand_b_sdf.read_text(encoding="utf-8").splitlines()[0] == "Ligand B"
    assert str(candidates) not in loads
    assert str(config.run_directory / "inputs" / "candidates" / "Ligand_A.sdf") in loads
    assert str(config.run_directory / "inputs" / "candidates" / "Ligand_B.sdf") in loads

    with (config.run_directory / "results" / "aligned" / "manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["candidate_id"] for row in rows] == ["Ligand_A", "Ligand_B"]
    assert [row["source"] for row in rows] == [str(candidates), str(candidates)]
    assert [row["source_record_index"] for row in rows] == ["1", "2"]
    assert [row["source_record_name"] for row in rows] == ["Ligand A", "Ligand B"]


def test_phesa_writes_merged_aligned_candidate_sdf_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_pyocl(monkeypatch, tmp_path)
    candidates = tmp_path / "library.sdf"
    _write_sdf(candidates, [("CCN", "Compound 1"), ("CCCO", "Compound 2")])

    config = PhesaConfig(
        reference_smiles="CCO",
        candidate_sdf_files=[candidates],
        write_merged_aligned_candidates_sdf=True,
        run_directory=tmp_path / "run_merged",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = PhesaWorkflow(config)

    result = workflow.run(workflow.prepare_job())

    merged_sdf = config.run_directory / "results" / "aligned" / "aligned_candidates.sdf"
    assert result.paths["merged_aligned_candidates_sdf"] == merged_sdf
    assert merged_sdf.exists()
    merged_content = merged_sdf.read_text(encoding="utf-8")
    assert merged_content.count("$$$$") == 2
    assert merged_content.splitlines() == ["Compound 1", "$$$$", "Compound 2", "$$$$"]


def test_phesa_expands_mixed_single_and_multi_record_candidate_sdfs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_pyocl(monkeypatch, tmp_path)
    single = tmp_path / "single.sdf"
    multi = tmp_path / "multi.sdf"
    _write_sdf(single, [("CCN", "Ligand")])
    _write_sdf(multi, [("CCCO", "Ligand"), ("CCCCO", "Second Ligand")])

    config = PhesaConfig(
        reference_smiles="CCO",
        candidate_sdf_files=[single, multi],
        run_directory=tmp_path / "run_mixed",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = PhesaWorkflow(config)

    result = workflow.run(workflow.prepare_job())

    assert result.metrics["candidates_succeeded"] == 3
    with (config.run_directory / "results" / "scores.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["candidate_id"] for row in rows] == ["Ligand", "Ligand_1", "Second_Ligand"]


def test_phesa_uses_file_stem_and_record_index_when_sdf_record_has_no_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_pyocl(monkeypatch, tmp_path)
    candidates = tmp_path / "unnamed.sdf"
    _write_sdf(candidates, [("CCN", None), ("CCCO", None)])

    config = PhesaConfig(
        reference_smiles="CCO",
        candidate_sdf_files=[candidates],
        run_directory=tmp_path / "run_unnamed",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = PhesaWorkflow(config)

    result = workflow.run(workflow.prepare_job())

    assert result.metrics["candidates_succeeded"] == 2
    with (config.run_directory / "results" / "scores.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["candidate_id"] for row in rows] == ["unnamed_1", "unnamed_2"]
    assert [row["source_record_name"] for row in rows] == ["", ""]
    unnamed_sdf = config.run_directory / "results" / "aligned" / "candidates" / "unnamed_1.sdf"
    assert unnamed_sdf.read_text(encoding="utf-8").splitlines()[0] == "unnamed_1"


def test_phesa_result_values_follow_configured_pp_weight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_pyocl(monkeypatch, tmp_path)

    low_config = PhesaConfig(
        reference_smiles="CCO",
        candidate_smiles=["CCCO"],
        pp_weight=0.1,
        run_directory=tmp_path / "run_low",
        registry_path=tmp_path / "registry.sqlite",
    )
    low_workflow = PhesaWorkflow(low_config)
    low_result = low_workflow.run(low_workflow.prepare_job())

    high_config = PhesaConfig(
        reference_smiles="CCO",
        candidate_smiles=["CCCO"],
        pp_weight=0.9,
        run_directory=tmp_path / "run_high",
        registry_path=tmp_path / "registry.sqlite",
    )
    high_workflow = PhesaWorkflow(high_config)
    high_result = high_workflow.run(high_workflow.prepare_job())

    assert low_result.metrics["best_total_similarity"] == 0.1
    assert high_result.metrics["best_total_similarity"] == 0.9


def test_phesa_tool_ports() -> None:
    assert {port.name: port.config_field for port in PhesaTool.input_ports} == {
        "reference_sdf": "reference_sdf",
        "reference_phesa_file": "reference_phesa_file",
        "candidates": "candidate_sdf_files",
        "candidate_smiles_file": "candidate_smiles_file",
        "candidate_records_manifest": "candidate_records_manifest",
    }
    output_ports = {port.name: port for port in PhesaTool.output_ports}
    assert output_ports["scores"].kind == ArtifactKind.TABULAR_SCORES
    assert output_ports["aligned_candidates"].result_path_key == "aligned_manifest_csv"
    assert output_ports["aligned_candidates"].path_collection_column == "aligned_candidate_sdf"
    assert output_ports["merged_aligned_candidates"].result_path_key == "merged_aligned_candidates_sdf"
    assert not output_ports["merged_aligned_candidates"].required


@pytest.mark.parametrize("mask", range(8))
def test_phesa_reference_source_combinations(mask: int) -> None:
    sources = {"reference_smiles": "CCO", "reference_sdf": "ref.sdf", "reference_phesa_file": "ref.txt"}
    selected = {key: value for index, (key, value) in enumerate(sources.items()) if mask & (1 << index)}
    if len(selected) == 1:
        config = PhesaConfig(**selected, candidate_smiles=["CCN"])
        if "reference_phesa_file" in selected:
            assert config.reference_phesa_file == Path("ref.txt")
    else:
        with pytest.raises(ValueError, match="exactly one.*reference_phesa_file"):
            PhesaConfig(**selected, candidate_smiles=["CCN"])


@pytest.mark.parametrize("candidate_mode", ["smiles", "sdf"])
def test_phesa_encoded_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, candidate_mode: str) -> None:
    _install_fake_pyocl(monkeypatch, tmp_path)
    decoded = object()
    decode_calls = []
    similarity_calls = []

    def decode(self, encoded):
        decode_calls.append(encoded)
        return decoded

    def similarity(self, reference, candidate):
        assert reference is decoded
        similarity_calls.append(candidate)
        return self.pp_weight

    monkeypatch.setattr(FakeShapeHandler, "decode", decode, raising=False)
    monkeypatch.setattr(FakeShapeHandler, "get_similarity", similarity)
    reference = tmp_path / "reference.txt"
    reference.write_text(" \tencoded descriptor\n\n", encoding="utf-8")
    candidates = {"candidate_smiles": ["CCN", "CCCO"]}
    if candidate_mode == "sdf":
        sdf = tmp_path / "candidates.sdf"
        _write_sdf(sdf, [("CCN", "one"), ("CCCO", "two")])
        candidates = {"candidate_sdf_files": [sdf]}
    config = PhesaConfig(
        reference_phesa_file=reference, **candidates, max_confs=7, pp_weight=0.3,
        write_merged_aligned_candidates_sdf=True,
        run_directory=tmp_path / "run", registry_path=tmp_path / "registry.sqlite",
    )
    workflow = PhesaWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert result.status == JobStatus.COMPLETED
    assert decode_calls == ["encoded descriptor"]
    assert len(similarity_calls) == 2
    assert all(str(value).startswith("descriptor::") for value in similarity_calls)
    assert FakeOneConfHandler.calls == 0
    assert FakeTransform.applied == []
    assert len(FakeShapeHandler.calls) == 3
    assert all(call["max_confs"] == 7 and call["pp_weight"] == 0.3 for call in FakeShapeHandler.calls[1:])
    assert job.metadata["reference_source"] == f"file:{reference}"
    payload = json.loads(result.paths["results_json"].read_text())
    assert payload["reference"]["source_type"] == "phesa"
    assert payload["reference"]["source"] == str(reference)
    assert result.metrics["candidates_succeeded"] == 2
    assert result.metrics["best_total_similarity"] == 0.3
    assert result.paths["aligned_reference_sdf"].exists()
    assert result.paths["merged_aligned_candidates_sdf"].read_text().count("$$$$") == 2
    with result.paths["scores_csv"].open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(Path(row["aligned_candidate_sdf"]).exists() for row in rows)
    assert {port.name: port.kind for port in PhesaTool.input_ports}["reference_phesa_file"] == ArtifactKind.FILE


@pytest.mark.parametrize("failure", ["missing", "unreadable", "empty", "decode_error", "decode_none"])
def test_phesa_encoded_reference_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    _install_fake_pyocl(monkeypatch, tmp_path)
    reference = tmp_path / "reference.txt"
    if failure != "missing":
        reference.write_text(" \n\t" if failure == "empty" else "invalid", encoding="utf-8")
    if failure == "unreadable":
        original_read = Path.read_text

        def read_text(path, *args, **kwargs):
            if path.name == reference.name:
                raise PermissionError("unreadable")
            return original_read(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read_text)

    def decode(self, encoded):
        if failure == "decode_none":
            return None
        raise ValueError("invalid encoding")

    monkeypatch.setattr(FakeShapeHandler, "decode", decode, raising=False)
    config = PhesaConfig(
        reference_phesa_file=reference, candidate_smiles=["CCN"],
        run_directory=tmp_path / "run", registry_path=tmp_path / "registry.sqlite",
    )
    workflow = PhesaWorkflow(config)
    job = workflow.prepare_job()
    with pytest.raises(ValueError, match="PheSA file.*reference.txt"):
        workflow.run(job)
    assert job.status == JobStatus.FAILED
    record = json.loads((config.run_directory / "results" / "result_record.json").read_text())
    assert str(reference) in record["extra"]["error"]


@pytest.mark.parametrize('suffix,content', [
    ('smi', '# comment\nCCO First name\n\nCCN First name\n'),
    ('smiles', 'CCO\tFirst name\nCCN\tFirst name\n'),
    ('csv', 'smiles,name\nCCO,First name\nCCN,First name\n'),
    ('tsv', 'smiles\tname\nCCO\tFirst name\nCCN\tFirst name\n'),
])
def test_file_inputs_progress_and_pairs(tmp_path, monkeypatch, suffix, content):
    _install_fake_pyocl(monkeypatch, tmp_path)
    source = tmp_path / f'candidates.{suffix}'
    source.write_text(content)
    config = PhesaConfig(reference_smiles='CCO', candidate_smiles_file=source,
                         run_directory=tmp_path/'run', registry_path=tmp_path/'registry.sqlite')
    workflow = PhesaWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert result.status == JobStatus.COMPLETED
    rows = list(csv.DictReader(result.paths['alignment_manifest_csv'].open()))
    assert [row['candidate_id'] for row in rows] == ['First_name', 'First_name_1']
    assert all(Path(row['reference_file']).is_file() and Path(row['candidate_file']).is_file() for row in rows)
    assert all(row['reference_record_index'] == row['candidate_record_index'] == '1' for row in rows)
    progress = json.loads((config.run_directory/'results/progress.json').read_text())
    assert progress['schema_version'] == 2 and progress['status'] == 'completed'
    assert progress['task_counts'] == {'succeeded': 2, 'failed': 0, 'pending': 0}
    log = (config.run_directory/'worker.log').read_text()
    assert 'candidate_scoring' in log and 'stage ETA=' in log
    assert json.loads(result.paths['results_json'].read_text())['candidates']
    assert workflow.config is config


@pytest.mark.parametrize('content', ['', 'other,name\nCCO,one\n'])
def test_bad_file_is_terminal(tmp_path, monkeypatch, content):
    _install_fake_pyocl(monkeypatch, tmp_path)
    source = tmp_path/'bad.csv'
    source.write_text(content)
    workflow = PhesaWorkflow(PhesaConfig(reference_smiles='CCO', candidate_smiles_file=source,
        run_directory=tmp_path/'run', registry_path=tmp_path/'registry.sqlite'))
    job = workflow.prepare_job()
    with pytest.raises(ValueError):
        workflow.run(job)
    assert json.loads((job.run_directory/'results/result_record.json').read_text())['status'] == 'FAILED'
    assert json.loads((job.run_directory/'results/progress.json').read_text())['status'] == 'failed'


def test_scoring_failure_counts_as_attempt(tmp_path, monkeypatch):
    _install_fake_pyocl(monkeypatch, tmp_path)
    original = FakeShapeHandler.create_descriptor
    def create(self, mol):
        if 'CCN' in str(mol):
            raise ValueError('Synthetic invalid candidate')
        return original(self, mol)
    monkeypatch.setattr(FakeShapeHandler, 'create_descriptor', create)
    workflow = PhesaWorkflow(PhesaConfig(reference_smiles='CCO', candidate_smiles=['CCN', 'CCC'], write_merged_aligned_candidates_sdf=True,
        run_directory=tmp_path/'run', registry_path=tmp_path/'registry.sqlite'))
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.FAILED
    assert result.metrics['candidates_succeeded'] == result.metrics['candidates_failed'] == 1
    rows = list(csv.DictReader(result.paths['alignment_manifest_csv'].open()))
    assert [row['outcome'] for row in rows] == ['failed', 'succeeded']
    assert [row['source_id'] for row in rows] == ['candidate_smiles:1:1', 'candidate_smiles:2:1']
    assert [row['merged_record_index'] for row in rows] == ['', '1']


def test_template_and_gui_metadata():
    from cadd_descriptors.gui_extension import DescriptorsGuiExtension
    assert PhesaConfig.model_validate(PhesaConfig.example_dict())
    spec = next(item for item in DescriptorsGuiExtension.tools if item.tool_id == "descriptors/phesa")
    assert spec.tool_id == 'descriptors/phesa'
    assert len(spec.input_choices) == 2 and spec.terminal_diagnostics


def test_allocated_publication(tmp_path, monkeypatch):
    from caddforge.core.runtime_context import context_from_job
    _install_fake_pyocl(monkeypatch, tmp_path)
    workflow = PhesaWorkflow(PhesaConfig(reference_smiles='CCO', candidate_smiles=['CCC'],
        run_directory=tmp_path/'run', registry_path=tmp_path/'registry.sqlite'))
    job = workflow.prepare_job()
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path/'scratch')
    result = workflow.run(job, context)
    rows = list(csv.DictReader(result.paths['alignment_manifest_csv'].open()))
    assert all(str(tmp_path/'scratch') not in str(row) for row in rows)
    assert Path(rows[0]['reference_file']).is_file()


def test_measured_scoring_eta_excludes_reference(tmp_path, monkeypatch):
    from caddforge.core.reporting import current_reporter
    _install_fake_pyocl(monkeypatch, tmp_path)
    workflow = PhesaWorkflow(PhesaConfig(reference_smiles='CCO', candidate_smiles=['CCC', 'CCN'],
        run_directory=tmp_path/'run', registry_path=tmp_path/'registry.sqlite'))
    original = workflow._load_candidate
    observed = []
    def load(pyocl, record):
        stage = current_reporter().active_stage
        if record['candidate_id'] == 'candidate_1':
            assert stage.snapshot()['eta_seconds'] is None
            stage.started -= 10
        else:
            snapshot = stage.snapshot()
            observed.append(snapshot)
            assert snapshot['current'] == 1 and snapshot['total'] == 2
            assert snapshot['eta_seconds'] >= 10
        return original(pyocl, record)
    monkeypatch.setattr(workflow, '_load_candidate', load)
    workflow.run(workflow.prepare_job())
    assert len(observed) == 1


def test_publication_failure_retains_allocated_evidence(tmp_path, monkeypatch):
    from caddforge.core.runtime_context import context_from_job
    import cadd_descriptors.phesa.workflow as module
    _install_fake_pyocl(monkeypatch, tmp_path)
    workflow = PhesaWorkflow(PhesaConfig(reference_smiles='CCO', candidate_smiles=['CCC'],
        run_directory=tmp_path/'run', registry_path=tmp_path/'registry.sqlite'))
    job = workflow.prepare_job()
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path/'scratch')
    monkeypatch.setattr(module, 'publish_closed_tree', lambda *args: SimpleNamespace(complete=False))
    with pytest.raises(OSError, match='publication'):
        workflow.run(job, context)
    assert (context.scratch_dir/'.caddforge-retain').is_file()
    assert (context.scratch_dir/f'phesa_{job.id}/results/alignments.csv').is_file()
    assert job.status == JobStatus.FAILED


def test_actual_cli_template_is_complete():
    from typer.testing import CliRunner
    from caddforge.cli.main import app
    import yaml
    response = CliRunner().invoke(app, ['show-config', 'descriptors', 'phesa'])
    assert response.exit_code == 0, response.output
    data = yaml.safe_load(response.output)
    assert set(data) == set(PhesaConfig.model_fields)
    PhesaConfig.model_validate(data)


def test_reporting_settings_retained_for_managed_execution(tmp_path):
    workflow = PhesaWorkflow(PhesaConfig(reference_smiles='CCO', candidate_smiles=['CCC'],
        run_directory=tmp_path/'run', registry_path=tmp_path/'registry.sqlite',
        progress_update_interval_seconds=0.25, heartbeat_interval_seconds=0.5, log_sync_interval_seconds=0.75))
    job = workflow.prepare_job()
    assert job.metadata['reporting'] == dict(progress_update_interval_seconds=0.25,
        heartbeat_interval_seconds=0.5, log_sync_interval_seconds=0.75)


@pytest.mark.parametrize('field', [
    'reference_sdf', 'reference_phesa_file', 'candidate_smiles_file', 'candidate_sdf_files',
])
def test_allocated_staging_accepts_runtime_string_paths(tmp_path, monkeypatch, field):
    """Rebound paths survive worker serialization without requiring Pydantic coercion."""
    import pickle
    from caddforge.core.runtime_context import context_from_job

    _install_fake_pyocl(monkeypatch, tmp_path)
    source = tmp_path / ('input.smi' if field == 'candidate_smiles_file' else 'input.sdf')
    if field == 'candidate_smiles_file':
        source.write_text('CCN named candidate\n')
    elif field == 'reference_phesa_file':
        source.write_text('encoded reference')
        monkeypatch.setattr(FakeShapeHandler, 'decode', lambda self, value: 'decoded', raising=False)
    else:
        _write_sdf(source, [('CCN', 'candidate')])
    inputs = {'reference_smiles': 'CCO', 'candidate_smiles': ['CCC']}
    inputs.pop('reference_smiles' if field.startswith('reference') else 'candidate_smiles')
    inputs[field] = [source] if field == 'candidate_sdf_files' else source
    config = PhesaConfig(**inputs, run_directory=tmp_path/'run', registry_path=tmp_path/'registry.sqlite')
    # Reproduce a runtime assignment after initial model validation.
    setattr(config, field, [str(source), source] if field == 'candidate_sdf_files' else str(source))
    workflow = pickle.loads(pickle.dumps(PhesaWorkflow(config)))
    job = workflow.prepare_job()
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path/'scratch')
    result = workflow.run(job, context)
    assert result.status == JobStatus.COMPLETED
    assert result.metrics['candidates_succeeded'] == (2 if field == 'candidate_sdf_files' else 1)
    assert result.paths['alignment_manifest_csv'].is_file()
    assert isinstance(getattr(workflow.config, field)[0] if field == 'candidate_sdf_files'
                      else getattr(workflow.config, field), str)


def test_portable_phesa_roles(tmp_path):
    pytest.importorskip("caddforge.host", reason="Requires Host API candidate")
    from caddforge.host import validate_bindings

    ports = PhesaTool.host_input_ports
    assert "candidate_records_manifest" not in {p.name for p in ports}
    inspect = PhesaTool.inspect_host_input
    sdf = tmp_path / "duplicate.sdf"
    _write_sdf(sdf, [("CCC", "Name"), ("CCN", "Name")])
    batch = [inspect("candidates", sdf, i, {}) for i in range(2)]
    assert batch[0].records == ("candidates:1:1", "candidates:1:2")
    assert batch[1].records == ("candidates:2:1", "candidates:2:2")
    bindings = {"reference_smiles": [inspect("reference_smiles", "CCO", 0, {})],
                "candidates": batch}
    validate_bindings(ports, bindings)
    with pytest.raises(ValueError, match="exclusive"):
        validate_bindings(ports, dict(bindings, candidate_smiles=[inspect("candidate_smiles", "CCN", 0, {})]))
    with pytest.raises(ValueError, match="invalid count"):
        validate_bindings(ports, {"reference_sdf": [inspect("reference_sdf", sdf, 0, {})],
                                  "candidates": batch})


def test_phesa_sdf_titles_preserve_record_boundaries():
    import io

    converter = SimpleNamespace(convert=SimpleNamespace(stereo_molecule_to_mol=Chem.MolToMolBlock))
    blocks = [
        PhesaWorkflow._stereo_sdf_content(converter, Chem.MolFromSmiles(smiles), title=title)
        for smiles, title in [("CC", "A\r\n$$$$\nB"), ("CCC", "$$$$")]
    ]
    records = list(Chem.ForwardSDMolSupplier(io.BytesIO("".join(blocks).encode())))
    assert [Chem.MolToSmiles(mol) for mol in records] == ["CC", "CCC"]
    assert [mol.GetProp("_Name") for mol in records] == ["A ____ B", "____"]
