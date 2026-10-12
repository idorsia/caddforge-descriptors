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


class FakeStereoMolecule:
    def __init__(self, label: str) -> None:
        self.label = label
        self.transforms: list[str] = []

    def get_instance(self) -> "FakeStereoMolecule":
        return self

    def __str__(self) -> str:
        suffix = "".join(f"|{transform}" for transform in self.transforms)
        return f"{self.label}{suffix}"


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
    assert not (config.run_directory / "results" / "aligned" / "references").exists()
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
            if path == reference:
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
