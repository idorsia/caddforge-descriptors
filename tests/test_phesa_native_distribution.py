"""Opt-in native qualification: CADDFORGE_NATIVE_PHESA_TEST=1 pytest this file."""
import csv
import os
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get("CADDFORGE_NATIVE_PHESA_TEST") != "1", reason="Explicit Java/OpenChemLib qualification")
@pytest.mark.parametrize("reference_mode", ["smiles", "sdf", "encoded"])
def test_native_serial_and_distributed_results_agree(tmp_path, reference_mode):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from cadd_descriptors.phesa.workflow import PhesaConfig, PhesaWorkflow
    from cadd_descriptors.tool import PhesaTool
    from caddforge.core.execution import submit_workflow, load_result_for_job

    reference = {"reference_smiles": "CCO"}
    original = None
    if reference_mode == "sdf":
        original = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        assert AllChem.EmbedMolecule(original, randomSeed=123) == 0
        path = tmp_path / "reference.sdf"
        with Chem.SDWriter(str(path)) as writer:
            writer.write(original)
        reference = {"reference_sdf": path}
    elif reference_mode == "encoded":
        import pyocl
        from pyocl.chem.phesa import DescriptorHandlerShape
        handler = DescriptorHandlerShape(max_confs=2, pp_weight=0.5)
        descriptor = handler.create_descriptor(pyocl.convert.smiles_to_stereo_molecule("CCO"))
        path = tmp_path / "reference.txt"
        path.write_text(handler.encode(descriptor))
        reference = {"reference_phesa_file": path}

    results = []
    for label, distribution in (("serial", {"enabled": False}), ("distributed", {"enabled": True, "chunk_size": 2})):
        cfg = PhesaConfig(**reference, candidate_smiles=["CCO", "CCN", "CCC"], max_confs=2,
            distribution=distribution, run_directory=tmp_path / label, registry_path=tmp_path / "registry.sqlite")
        job = submit_workflow(PhesaWorkflow(cfg), cfg, backend_name="local", input_ports=PhesaTool.input_ports)
        result = load_result_for_job(job)
        assert result.status.value == "COMPLETED", result.to_dict()
        results.append(result)
    for key in ("best_total_similarity", "mean_total_similarity"):
        assert results[0].metrics[key] == pytest.approx(results[1].metrics[key], abs=1e-6)
    with results[1].paths["alignment_manifest_csv"].open() as stream:
        for row in csv.DictReader(stream):
            assert Path(row["reference_file"]).is_file()
            assert Path(row["candidate_file"]).is_file()
            assert row["reference_record_index"] == row["candidate_record_index"] == "1"
            if original is not None:
                query = Chem.RemoveHs(original)
                aligned = Chem.SDMolSupplier(row["reference_file"], removeHs=True)[0]
                mapping = aligned.GetSubstructMatch(query)
                assert len(mapping) == query.GetNumAtoms()
                for index, target in enumerate(mapping):
                    point = query.GetConformer().GetAtomPosition(index)
                    observed = aligned.GetConformer().GetAtomPosition(target)
                    assert tuple(observed) == pytest.approx(tuple(point), abs=1e-3)


@pytest.mark.skipif(os.environ.get("CADDFORGE_NATIVE_PHESA_TEST") != "1", reason="Explicit Java/OpenChemLib qualification")
def test_invalid_smiles_retains_successful_merged_positions(tmp_path):
    from cadd_descriptors.phesa.workflow import PhesaConfig, PhesaWorkflow
    from caddforge.core import JobStatus
    from rdkit import Chem

    source = tmp_path / "library.smi"
    source.write_text("CCN Dup\nC1 Dup\nCCO Dup\nCCC Dup\n")
    config = PhesaConfig(reference_smiles="CCO", candidate_smiles_file=source,
                         max_confs=2, write_merged_aligned_candidates_sdf=True,
                         run_directory=tmp_path / "run", registry_path=tmp_path / "registry.sqlite")
    workflow = PhesaWorkflow(config)
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.FAILED
    with result.paths["alignment_manifest_csv"].open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({row["candidate_id"] for row in rows}) == 4
    assert [row["source_id"] for row in rows] == [f"candidate_smiles_file:1:{i}" for i in range(1,5)]
    assert [row["merged_record_index"] for row in rows] == ["1", "", "2", "3"]
    assert "no atoms" in rows[1]["error"]
    molecules = Chem.SDMolSupplier(str(result.paths["merged_aligned_candidates_sdf"]))
    assert [Chem.MolToSmiles(mol) for mol in molecules] == ["CCN", "CCO", "CCC"]
