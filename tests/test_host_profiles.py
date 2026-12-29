"""Installed descriptor profiles with the frozen v1 client."""

import base64
import csv
import hashlib
import io
import os
import sys
import time

import pytest

pytest.importorskip("caddforge.host.conformance")
from caddforge.host.conformance import Client, check_descriptor, check_review


@pytest.fixture
def client(tmp_path):
    return Client(
        sys.executable, dict(os.environ, CADDFORGE_HOST_ROOT=str(tmp_path / "host"))
    )


def upload(client, text):
    data = text.encode()
    return [
        client.call(
            "upload",
            suffix=".csv",
            data=base64.b64encode(data).decode(),
            sha256=hashlib.sha256(data).hexdigest(),
        )["handle"]
    ]


def execute(client, name, inputs, settings):
    tool = check_descriptor(client, "descriptors/" + name)
    review = check_review(client, tool, inputs, settings)
    job = client.call(
        "submit", review=review["review"], fingerprint=review["fingerprint"], key=name
    )["job"]
    for _ in range(30):
        status = client.call("status", job=job)["status"]
        if status in ("COMPLETED", "FAILED"):
            break
        time.sleep(0.5)
    reply = client.call("results", job=job)
    assert status == "COMPLETED", reply["rows"]
    assert reply["snapshot"] == review["snapshot"]
    files = {}
    for row in reply["rows"]:
        if row["kind"] == "artifact":
            asset = row["asset"]
            data = base64.b64decode(
                client.call("download", handle=asset["handle"])["data"]
            )
            assert hashlib.sha256(data).hexdigest() == asset["sha256"]
            files[row["name"]] = data
    return files


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def test_host_cluster(client):
    table = upload(client, "smiles,code\nCCO,001\nBAD,002\nCCN,001\n")
    tool = check_descriptor(client, "descriptors/cluster-molecules")
    failure = client.request(
        "review",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs={"molecules": table},
        settings={"id_column": "cod"},
    )
    assert failure["error"] == "validation_failed"
    assert failure["fields"][0]["loc"] == ["inputs", "molecules", 0]
    output = execute(
        client, "cluster-molecules", {"molecules": table}, {"id_column": "code"}
    )
    assignments = rows(output["assignments_csv"])
    assert [(r["source_record"], r["code"]) for r in assignments] == [
        ("1", "001"),
        ("3", "001"),
    ]
    for row in rows(output["centroids_csv"]):
        assert any(
            r["source_record"] == row["centroid_source_record"]
            and r["cluster_id"] == row["cluster_id"]
            for r in assignments
        )


def test_host_protonation(client):
    table = upload(client, "smiles,name\nNCCCN,same\nBAD,same\nCCO,same\n")
    output = execute(
        client, "dimorphite", {"smiles_file": table}, {"ignore_failed_inputs": True}
    )
    states = rows(output["protonation_csv"])
    descriptor = check_descriptor(client, "descriptors/dimorphite")
    review = check_review(client, descriptor, {"smiles_file": table}, {"ignore_failed_inputs": True})
    records = review["snapshot"]["inputs"]["smiles_file"][0]["item"]["records"]
    assert records == ["mol_1", "mol_2", "mol_3"]
    for state in states:
        assert state["input_id"] == records[int(state["input_index"]) - 1]
    literal = check_review(client, descriptor, {"smiles_list": ["CCO", "CCO"]}, {})
    assert [entry["item"]["records"] for entry in literal["snapshot"]["inputs"]["smiles_list"]] == [["mol_1"], ["mol_2"]]
    assert len([r for r in states if r["input_index"] == "1"]) > 1
    assert states[-2]["status"] == "failed"
    assert states[-1]["input_index"] == "3"
    assert len(output["protonated_smi"].splitlines()) == len(states) - 1
    tool = check_descriptor(client, "descriptors/dimorphite")
    port = next(p for p in tool["outputs"] if p["result_path_key"] == "protonated_smi")
    assert not port["semantics"].get("coordinate_frame")
    assert port["semantics"]["format"] == "smi"


@pytest.mark.parametrize("name", ["ani-psa", "ani-conformers"])
def test_host_ani(client, name):
    inputs = {"smiles_file": upload(client, "smiles,name\nCCCCCC,same\nCCO,same\n")}
    settings = {"num_confs": 6, "top_n": 3, "device": "cpu", "rmsd_cluster_thresh": 0.1}
    tool = check_descriptor(client, "descriptors/" + name)
    check_review(client, tool, inputs, settings)
    if not os.getenv("CADDFORGE_NATIVE_ANI_TEST"):
        return
    output = execute(client, name, inputs, settings)
    if name == "ani-psa":
        assert [r["source_record"] for r in rows(output["results_csv"])] == ["1", "2"]
        return
    from rdkit import Chem

    records = list(
        Chem.ForwardSDMolSupplier(
            io.BytesIO(output["ranked_conformers_sdf"]), removeHs=False
        )
    )
    ranked = rows(output["ranked_conformers_csv"])
    assert len(records) == len(ranked)
    assert {r["source_record"] for r in ranked} == {"1", "2"}
    for i, (mol, row) in enumerate(zip(records, ranked), 1):
        assert mol.GetConformer().Is3D()
        assert mol.GetProp("source_record") == row["source_record"]
        assert mol.GetProp("sdf_record") == row["sdf_record"] == str(i)
        assert mol.GetProp("conformer_rank") == row["rank"]
        assert float(mol.GetProp("ani_energy_hartree")) == pytest.approx(
            float(row["ani_energy_hartree"]), abs=1e-10
        )


def test_gui_profiles(tmp_path):
    pytest.importorskip("caddforge_gui")
    from caddforge.gui import discover_gui_extensions
    from caddforge_gui.workbench import GuiConfig, Workbench

    wb = Workbench(
        GuiConfig(runs_root=tmp_path, registry_path=tmp_path / "jobs.sqlite"),
        discover_gui_extensions(),
    )
    path = tmp_path / "mols.csv"
    path.write_text("smiles\nCCO\nCCN\n")
    for name in ("aimnet2-psa", "aimnet2-conformers", "ani-psa", "ani-conformers", "dimorphite", "cluster-molecules"):
        assert list(wb.descriptor("descriptors", name)["backends"]) == ["local"]
        key = "input_path" if name == "cluster-molecules" else "smiles_file"
        cfg, errors = wb.validate("descriptors", name, {key: path})
        assert cfg and not errors, errors

    single, _, _ = wb.resolve("descriptors", "aimnet2-single-point")
    assert [view.path_key for view in single.results[1:]] == ["energies_csv", "atomic_charges_csv"]
    psa, _, _ = wb.resolve("descriptors", "aimnet2-psa")
    assert "top_aimnet2_energies_hartree" in {c.key for c in psa.results[1].columns}
    for name in ("aimnet2-psa", "aimnet2-conformers"):
        spec, _, _ = wb.resolve("descriptors", name)
        assert {"optimize_geometry", "water_shell"} <= {key for group in spec.groups for key in group.fields}
        _, errors = wb.validate("descriptors", name, {"smiles": "CCO", "water_shell": True})
        assert not errors
    descriptor, _, _ = wb.resolve("descriptors", "ani-psa")
    columns = {c.key: c for c in descriptor.results[1].columns}
    assert columns["boltzmann_avg_psa"].unit == columns["top_psa"].unit == "Å²"
    assert columns["top_psa"].type == "string"


def test_aimnet2_installed_contracts(tmp_path):
    from caddforge.host.catalog import catalog

    tools = {t["id"]: t for t in catalog(root=tmp_path)["tools"]}
    expected = {
        "aimnet2-psa": {"results_json", "results_csv"},
        "aimnet2-conformers": {"results_json", "ranked_conformers_csv", "ranked_conformers_sdf"},
        "aimnet2-single-point": {"results_json", "energies_csv", "atomic_charges_csv"},
    }
    for name, keys in expected.items():
        tool = tools["descriptors/" + name]
        assert not tool["issues"]
        assert tool["defaults"]["model_name"] == "aimnet2-2025"
        assert "model_name" not in tool["spec"]["editable"]
        assert {p["result_path_key"] for p in tool["outputs"]} == keys
        assert all(p["semantics"] for p in tool["outputs"])
        requirements = tool["spec"]["requirements"]
        assert {r["name"] for r in requirements["local"]} >= {"aimnet", "torch", "Python"}
        assert "aimnet" not in {r["name"] for r in requirements["planning"]}
        if name != "aimnet2-single-point":
            assert tool["defaults"]["optimize_geometry"] is True
            assert tool["defaults"]["water_shell"] is False
            assert {"optimize_geometry", "water_shell"} <= set(tool["spec"]["editable"])
            assert "ase" in {r["name"] for r in requirements["local"]}
        else:
            assert {"optimize_geometry", "water_shell"}.isdisjoint(tool["defaults"])
    single = tools["descriptors/aimnet2-single-point"]
    assert [p["name"] for p in single["inputs"]] == ["structure_file"]
    ranked = tools["descriptors/aimnet2-conformers"]
    table = next(p for p in ranked["outputs"] if p["result_path_key"] == "ranked_conformers_csv")
    assert "aimnet2_energy_hartree" in {c["name"] for c in table["semantics"]["columns"]}
