import gzip
import socket
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from cadd_descriptors import AdmetAIConfig, AdmetAIWorkflow, AdmetPredictor
from cadd_descriptors.admet_ai import predictor


def test_resources_and_template(monkeypatch):
    predictor.verify_resources()
    assert len(predictor.PROPERTIES) == 52
    assert sum(p.endswith(".pt") for p in predictor.MANIFEST["files"]) == 10
    assert AdmetAIConfig(**AdmetAIConfig.example_dict()).smiles == "CCO"
    with pytest.raises(ValueError):
        AdmetAIConfig(smiles="CCO", smiles_list=["C"])
    monkeypatch.setitem(
        predictor.MANIFEST["files"], "models/admet_regression/model_0.pt", "bad"
    )
    with pytest.raises(ValueError, match="verification"):
        predictor.verify_resources()


def test_inputs(tmp_path):
    for ext, sep in (("csv", ","), ("tsv", "\t")):
        path = tmp_path / f"input.{ext}.gz"
        with gzip.open(path, "wt") as stream:
            stream.write(f"smiles{sep}code\nCCO{sep}001\n{sep}002\n")
        rows = list(AdmetAIConfig(smiles_file=path, id_column="code").input_records())
        assert [r["id"] for r in rows] == ["001", "002"]
    path = tmp_path / "input.smi"
    path.write_text("CCO test\nCCO test\n")
    assert len(list(AdmetAIConfig(smiles_file=path).input_records())) == 2
    path = tmp_path / "input.sdf"
    with Chem.SDWriter(str(path)) as writer:
        writer.write(Chem.MolFromSmiles("CCO"))
    assert next(AdmetAIConfig(structure_file=path).input_records())["smiles"] == "CCO"


@pytest.mark.skipif(
    sys.version_info < (3, 11) or find_spec("chemprop") is None,
    reason="Requires the ADMET extra",
)
def test_offline_predictions(tmp_path, monkeypatch):
    from caddforge.core.artifacts import ArtifactKind, ArtifactRef
    from caddforge.pipeline.filters import run_builtin_stage

    from cadd_descriptors.setup_views import admet_analysis

    def reject(*args):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", reject)
    model = AdmetPredictor(device="cpu", batch_size=3)
    ref = pd.read_csv(Path(__file__).with_name("admet_reference.csv"))
    actual = model.predict(ref.smiles.tolist())
    assert len(actual.columns) == 57
    keys = list(predictor.PROPERTIES)
    np.testing.assert_allclose(actual[keys], ref[keys], rtol=1e-3, atol=1e-4)
    model.batch_size = 64
    np.testing.assert_allclose(
        model.predict(ref.smiles.tolist())[keys], actual[keys], rtol=1e-3, atol=1e-4
    )
    cfg = AdmetAIConfig(
        smiles_list=["CCO", "BAD", "CCO"],
        include_physchem=False,
        device="cpu",
        run_directory=tmp_path / "job",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = AdmetAIWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert result.metrics["molecules_failed"] == 1
    path = result.paths["predictions_csv"]
    table = pd.read_csv(path)
    assert table.status.tolist() == ["ok", "failed", "ok"]
    assert table.shape == (3, 46)
    assert table.hERG[0] == table.hERG[2]
    assert np.isnan(table.hERG[1])
    assert len(admet_analysis(job, result)["columns"]) == 46
    outputs = run_builtin_stage(
        stage_id="valid",
        stage_type="filter.tabular",
        inputs={
            "table": ArtifactRef(
                "table", ArtifactKind.TABULAR_SCORES, "admet", path=path
            )
        },
        config={"filters": [{"column": "status", "op": "==", "value": "ok"}]},
        output_dir=tmp_path / "filter",
    )
    assert len(pd.read_csv(next(iter(outputs.values())).path)) == 2


def test_admet_host_and_workbench(tmp_path):
    from cadd_descriptors import AdmetAITool
    from cadd_descriptors.setup_views import TOOLS

    spec = next(t for t in TOOLS if t.tool_id == "descriptors/admet-ai")
    assert spec.results[-1].path_key == "predictions_csv"
    assert {p.config_field for p in AdmetAITool.host_input_ports} == {
        "smiles",
        "smiles_list",
        "smiles_file",
        "structure_file",
    }
    path = tmp_path / "input.csv"
    path.write_text("smiles,key\nCCO,001\nBAD,002\nCCO,001\n")
    inspect = AdmetAITool.inspect_host_input
    item = inspect("smiles_file", path, 0, {"id_column": "key"})
    assert tuple(item.records) == ("1", "2", "3")
    with pytest.raises(ValueError, match="identifier"):
        inspect("smiles_file", path, 0, {"id_column": "missing"})
