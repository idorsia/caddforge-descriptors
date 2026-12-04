"""Tests for the Dimorphite-DL protonation-state enumeration tool."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest
from rdkit import Chem
from typer.testing import CliRunner
import yaml

from caddforge.core import ArtifactKind
from caddforge.core.job import JobStatus
from cadd_descriptors.dimorphite import (
    DimorphiteConfig,
    DimorphiteWorkflow,
    ProtonationSettings,
    enumerate_protonation_states,
)
from cadd_descriptors.inputs import load_smiles_file
from cadd_descriptors.tool import DimorphiteTool


ACID = "CC(=O)O"
NEUTRAL = "CCOCC"
DIAMINE = "NCCCN"


def read_table(path: Path) -> list[dict[str, str]]:
    """Read the protonation provenance table."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --- Engine wrapper -------------------------------------------------------


def test_acid_is_deprotonated_in_the_physiological_window() -> None:
    outcome = enumerate_protonation_states(ACID, ProtonationSettings())

    assert outcome.succeeded
    assert outcome.has_ionizable_site
    assert not outcome.engine_fallback
    charges = {variant.formal_charge for variant in outcome.variants}
    assert charges == {-1}
    assert all("DEPROTONATED" in variant.states for variant in outcome.variants)


def test_molecule_without_ionizable_site_is_reported_as_such() -> None:
    outcome = enumerate_protonation_states(NEUTRAL, ProtonationSettings())

    assert outcome.succeeded
    assert not outcome.has_ionizable_site
    assert [variant.formal_charge for variant in outcome.variants] == [0]


def test_unparseable_input_fails_without_raising() -> None:
    outcome = enumerate_protonation_states("not_a_smiles", ProtonationSettings())

    assert not outcome.succeeded
    assert outcome.skipped
    assert outcome.variants == ()
    assert "could not parse" in str(outcome.error)


def test_wide_window_enumerates_more_states_than_a_single_ph() -> None:
    window = enumerate_protonation_states(DIAMINE, ProtonationSettings())
    single = enumerate_protonation_states(
        DIAMINE, ProtonationSettings(ph_min=7.4, ph_max=7.4, precision=0.0)
    )

    assert len(window.variants) > 1
    assert len(single.variants) == 1
    # Both amines of a 1,3-diaminopropane are protonated at pH 7.4.
    assert single.variants[0].formal_charge == 2


def test_max_variants_bounds_the_enumeration() -> None:
    outcome = enumerate_protonation_states(
        DIAMINE, ProtonationSettings(max_variants=1)
    )

    assert len(outcome.variants) == 1


def test_variants_are_canonical_and_deduplicated() -> None:
    outcome = enumerate_protonation_states("CP(=O)(O)O", ProtonationSettings())

    smiles = [variant.smiles for variant in outcome.variants]
    assert smiles == [Chem.MolToSmiles(Chem.MolFromSmiles(value)) for value in smiles]
    assert len(set(smiles)) == len(smiles)


# --- Configuration --------------------------------------------------------


def test_exactly_one_input_source_is_required() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        DimorphiteConfig()
    with pytest.raises(ValueError, match="exactly one"):
        DimorphiteConfig(smiles=ACID, smiles_list=[NEUTRAL])


def test_inverted_ph_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="ph_min"):
        DimorphiteConfig(smiles=ACID, ph_min=9.0, ph_max=7.0)


def test_at_ph_pins_a_single_state() -> None:
    config = DimorphiteConfig.at_ph(7.4, smiles=ACID)

    assert (config.ph_min, config.ph_max, config.precision) == (7.4, 7.4, 0.0)


def test_example_dict_exposes_every_configurable_field() -> None:
    example = DimorphiteConfig.example_dict()

    assert set(example) == set(DimorphiteConfig.model_fields)
    assert example["ph_min"] == 6.4 and example["ph_max"] == 8.4


# --- Workflow -------------------------------------------------------------


def test_workflow_writes_states_table_and_smiles(tmp_path: Path) -> None:
    config = DimorphiteConfig(
        smiles_list=[ACID, NEUTRAL],
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["molecules_succeeded"] == 2
    assert result.metrics["molecules_failed"] == 0
    assert result.metrics["molecules_without_ionizable_site"] == 1
    assert result.metrics["dimorphite_dl_version"]

    rows = read_table(result.paths["protonation_csv"])
    assert [row["input_id"] for row in rows] == ["mol_1", "mol_2"]
    assert {row["status"] for row in rows} == {"ok"}
    assert {row["input_source"] for row in rows} == {"inline_smiles_list"}
    assert all(row["variant_id"].startswith(row["input_id"]) for row in rows)
    assert [row["formal_charge"] for row in rows] == ["-1", "0"]

    smiles_lines = (
        Path(result.paths["protonated_smi"]).read_text(encoding="utf-8").splitlines()
    )
    assert len(smiles_lines) == len(rows)
    for line in smiles_lines:
        smiles, variant_id = line.split("\t")
        assert Chem.MolFromSmiles(smiles) is not None
        assert variant_id

    summary = json.loads(Path(result.paths["summary_json"]).read_text(encoding="utf-8"))
    assert summary["settings"]["ph_min"] == 6.4
    assert summary["failures_total"] == 0
    assert summary["dimorphite_dl_version"]


def test_workflow_output_round_trips_into_the_shared_smiles_loader(tmp_path: Path) -> None:
    config = DimorphiteConfig(
        smiles_list=[ACID],
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    records = load_smiles_file(Path(result.paths["protonated_smi"]), "smiles")
    expected = "mol_1_p1"
    assert [record["name"] for record in records] == [expected]
    assert Chem.MolFromSmiles(str(records[0]["smiles"])) is not None


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_pipeline_scatter_keeps_original_records(tmp_path: Path, monkeypatch, chunk_size: int) -> None:
    from caddforge import plugins
    from caddforge.cli.main import app

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", lambda: [])
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_descriptors.tool:DimorphiteTool")
    import cadd_descriptors

    pythonpath = str(Path(cadd_descriptors.__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", pythonpath + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "library.smi").write_text(f"{ACID} dup\n{NEUTRAL} dup\n{ACID}\n{ACID}\n")
    config = tmp_path / "pipeline.yaml"
    config.write_text(yaml.safe_dump({
        "name": "dimorphite-scatter",
        "defaults": {"registry_path": "registry.sqlite"},
        "stages": [
            {"id": "ionize", "tool": "descriptors/dimorphite",
             "config": {"smiles_file": "library.smi"},
             "scatter": {"by": "smiles_file", "chunk_size": chunk_size, "submission": "individual"}},
            {"id": "select", "type": "filter.tabular", "inputs": {"table": "ionize.protonation_table"},
             "config": {"group_by": "input_id", "top_n_per_group": 1}},
        ],
    }))
    run = CliRunner().invoke(app, ["pipeline", "run", "--config", str(config)])
    assert run.exit_code == 0, run.output
    rows = read_table(next(tmp_path.glob("runs/**/stages/select/results/filtered_scores.csv")))
    assert {row["input_index"] for row in rows} == {"1", "2", "3", "4"}
    assert len({row["variant_id"] for row in rows}) == 4


def test_engine_fallback_and_invalid_sdf_are_audited(tmp_path: Path, monkeypatch) -> None:
    from dimorphite_dl.protonate.run import Protonate

    source = tmp_path / "library.sdf"
    source.write_text(Chem.MolToMolBlock(Chem.MolFromSmiles(ACID)) + "$$$$\n"
                      "broken\n junk\n junk\n junk\nM  END\n$$$$\n"
                      + Chem.MolToMolBlock(Chem.MolFromSmiles(NEUTRAL)) + "$$$$\n")
    monkeypatch.setattr(Protonate, "_validate_generated_smiles", lambda *args: [])
    workflow = DimorphiteWorkflow(DimorphiteConfig.at_ph(
        7.4, structure_file=source, run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    ))
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.FAILED
    rows = read_table(result.paths["protonation_csv"])
    assert [(row["input_index"], row["status"]) for row in rows] == [
        ("1", "failed"), ("2", "failed"), ("3", "ok"),
    ]
    assert rows[0]["engine_fallback"] == "true"
    assert result.paths["protonated_smi"].read_text().splitlines() == [f"{NEUTRAL}\tmol_3_p1"]


def test_failed_input_fails_the_job_but_keeps_the_audit_row(tmp_path: Path) -> None:
    config = DimorphiteConfig(
        smiles_list=[ACID, "not_a_smiles"],
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.FAILED
    assert result.metrics["molecules_failed"] == 1
    assert result.metrics["molecules_succeeded"] == 1
    rows = read_table(result.paths["protonation_csv"])
    failed = [row for row in rows if row["status"] == "failed"]
    assert len(failed) == 1
    assert failed[0]["input_smiles"] == "not_a_smiles"
    assert failed[0]["error"]
    assert result.extra["failures_total"] == 1


def test_ignore_failed_inputs_completes_a_partial_library(tmp_path: Path) -> None:
    config = DimorphiteConfig(
        smiles_list=[ACID, "not_a_smiles"],
        ignore_failed_inputs=True,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["molecules_failed"] == 1


def test_all_inputs_failing_never_completes(tmp_path: Path) -> None:
    config = DimorphiteConfig(
        smiles_list=["not_a_smiles"],
        ignore_failed_inputs=True,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.FAILED
    assert result.metrics["molecules_succeeded"] == 0


def test_repeated_input_names_stay_distinguishable(tmp_path: Path) -> None:
    smiles_file = tmp_path / "library.smi"
    smiles_file.write_text(f"{ACID}\tdup\n{NEUTRAL}\tdup\n", encoding="utf-8")
    config = DimorphiteConfig(
        smiles_file=smiles_file,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    rows = read_table(result.paths["protonation_csv"])
    assert {row["input_id"] for row in rows} == {"mol_1", "mol_2"}
    assert {row["input_name"] for row in rows} == {"dup"}
    assert len({row["variant_id"] for row in rows}) == len(rows)
    assert {row["input_source"] for row in rows} == {f"file:{smiles_file}"}


def test_space_delimited_smiles_file_keeps_names(tmp_path: Path) -> None:
    smiles_file = tmp_path / "library.smi"
    smiles_file.write_text(f"{ACID} acetic acid\n{NEUTRAL} ether\n", encoding="utf-8")

    records = load_smiles_file(smiles_file, "smiles")

    assert [record["smiles"] for record in records] == [ACID, NEUTRAL]
    assert [record["name"] for record in records] == ["acetic acid", "ether"]


def test_sdf_input_uses_record_names(tmp_path: Path) -> None:
    structure_file = tmp_path / "library.sdf"
    writer = Chem.SDWriter(str(structure_file))
    for index, smiles in enumerate((ACID, NEUTRAL)):
        molecule = Chem.MolFromSmiles(smiles)
        molecule.SetProp("_Name", f"record-{index}")
        writer.write(molecule)
    writer.close()

    config = DimorphiteConfig(
        structure_file=structure_file,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    rows = read_table(result.paths["protonation_csv"])
    assert {row["input_name"] for row in rows} == {"record-0", "record-1"}


def test_single_ph_configuration_is_recorded_in_outputs(tmp_path: Path) -> None:
    config = DimorphiteConfig.at_ph(
        7.4,
        smiles=DIAMINE,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    rows = read_table(result.paths["protonation_csv"])
    assert len(rows) == 1
    assert rows[0]["formal_charge"] == "2"
    summary = json.loads(Path(result.paths["summary_json"]).read_text(encoding="utf-8"))
    assert summary["settings"] == {
        "ph_min": 7.4,
        "ph_max": 7.4,
        "precision": 0.0,
        "max_variants": 128,
        "validate_output": True,
        "canonicalize_output": True,
    }


def test_progress_and_engine_version_are_logged(tmp_path: Path) -> None:
    config = DimorphiteConfig(
        smiles=ACID,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    workflow.run(workflow.prepare_job())

    captured = (tmp_path / "run/worker.log").read_text()
    assert "Dimorphite-DL" in captured
    assert "Protonating molecules: 1 molecules" in captured
    assert "stage ETA=" in captured


# --- Plugin contract ------------------------------------------------------


def test_plugin_declares_pipeline_ports_and_split_contracts() -> None:
    assert (DimorphiteTool.section, DimorphiteTool.name) == ("descriptors", "dimorphite")
    assert DimorphiteTool.config_cls is DimorphiteConfig
    assert DimorphiteTool.workflow_cls is DimorphiteWorkflow

    inputs = {port.name: port for port in DimorphiteTool.input_ports}
    assert inputs["smiles_file"].config_field == "smiles_file"
    assert inputs["structure_file"].kind == ArtifactKind.MOLECULE_COLLECTION
    assert not any(port.required for port in DimorphiteTool.input_ports)

    outputs = {port.name: port for port in DimorphiteTool.output_ports}
    assert outputs["protonated_smiles"].result_path_key == "protonated_smi"
    assert outputs["protonation_table"].kind == ArtifactKind.TABULAR_SCORES
    assert outputs["summary"].result_path_key == "summary_json"

    contracts = {contract.input_field: contract for contract in DimorphiteTool.split_contracts}
    assert set(contracts) == {"smiles_file", "structure_file"}
    assert all(contract.collect and not contract.legacy_scatter for contract in contracts.values())


def test_declared_output_ports_match_the_produced_result(tmp_path: Path) -> None:
    config = DimorphiteConfig(
        smiles=ACID,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DimorphiteWorkflow(config)
    result = workflow.run(workflow.prepare_job())

    for port in DimorphiteTool.output_ports:
        assert port.result_path_key in result.paths
        assert Path(result.paths[port.result_path_key]).exists()


# --- CLI ------------------------------------------------------------------


def test_show_config_exposes_every_field_and_round_trips(tmp_path: Path, monkeypatch) -> None:
    """Exercise the real CLI, plugin discovery and YAML serialization."""
    from caddforge import plugins
    from caddforge.cli.main import app

    # Isolate the CLI from unrelated installed tool distributions, and resolve
    # this plugin from the local sources under test.
    monkeypatch.setattr(plugins, "_iter_tool_entry_points", lambda: [])
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_descriptors.tool:DimorphiteTool")

    listing = CliRunner().invoke(app, ["list-tools"])
    assert listing.exit_code == 0, listing.output
    assert "dimorphite" in listing.output

    shown = CliRunner().invoke(app, ["show-config", "descriptors", "dimorphite"])
    assert shown.exit_code == 0, shown.output
    payload = yaml.safe_load(shown.output)
    assert set(payload) == set(DimorphiteConfig.model_fields)

    config_path = tmp_path / "dimorphite.yaml"
    config_path.write_text(shown.output, encoding="utf-8")
    parsed = DimorphiteConfig.from_yaml(config_path)

    assert parsed.smiles == "CC(=O)Oc1ccccc1C(=O)O"
    assert (parsed.ph_min, parsed.ph_max, parsed.precision) == (6.4, 8.4, 1.0)
    assert parsed.max_variants == 128
