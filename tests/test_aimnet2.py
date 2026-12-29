"""Offline contracts for the three AIMNet2 workflows plus real calculator checks."""

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from caddforge.core.job import JobStatus
from rdkit import Chem
from rdkit.Chem import AllChem

from cadd_descriptors import (
    Aimnet2ConformersConfig,
    Aimnet2ConformersWorkflow,
    Aimnet2PsaConfig,
    Aimnet2PsaWorkflow,
    Aimnet2SinglePointConfig,
    Aimnet2SinglePointWorkflow,
)
from cadd_descriptors.conformers import optimization
from cadd_descriptors.conformers.hydration import WATER_COUNT
from cadd_descriptors.inputs import read_sdf_records
from cadd_descriptors.potentials.aimnet2 import MEMBER, Aimnet2Potential
from cadd_descriptors.potentials.base import EV_PER_HARTREE, KCAL_MOL_PER_HARTREE
from cadd_descriptors.potentials.cpu import molecular_neighbors
from cadd_descriptors.surface.psa import SURFACE_METHOD, compute_3d_psa_for_conformer

NATIVE = os.getenv("CADDFORGE_NATIVE_AIMNET2_TEST") == "1"


def test_discovery_defers_neural_runtimes():
    """The Host starts a fresh Python process for each catalog request."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from cadd_descriptors import setup_views
assert setup_views.TOOLS
assert not {"torch", "torchani", "aimnet", "ase"}.intersection(sys.modules)
""",
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
    )


class Calculator:
    """Return a descending energy series and conserve the supplied formal charge."""

    def __init__(self):
        self.inputs = []

    def __call__(self, batch):
        self.inputs.append(batch)
        q = batch["charge"]
        charges = torch.zeros_like(batch["numbers"], dtype=torch.float64)
        charges[:, 0] = q
        energy = -torch.arange(len(q), dtype=torch.float64) * EV_PER_HARTREE / 1000
        return {"energy": energy, "charges": charges}


def stub(device="cpu"):
    model = Aimnet2Potential.__new__(Aimnet2Potential)
    model.device = torch.device(device)
    model.calculator = Calculator()
    model.provenance = {"model_member": MEMBER, "model_name": "aimnet2-2025", "device": device}
    return model


@pytest.fixture
def fake(monkeypatch):
    created = []

    def factory(device):
        created.append(stub(device))
        return created[-1]

    monkeypatch.setattr("cadd_descriptors.aimnet2_workflow.Aimnet2Potential", factory)
    monkeypatch.setattr(optimization, "_minimize", lambda mol, xyz, anchors, calc: (xyz.copy(), 7))
    return created


def execute(tmp_path, cls, **kwargs):
    config, workflow = cls
    cfg = config(
        **kwargs,
        device="cpu",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    worker = workflow(cfg)
    result = worker.run(worker.prepare_job())
    assert (tmp_path / "run/results/result_record.json").is_file()
    assert json.loads(result.paths["results_json"].read_text()) == result.extra
    return result


PSA = Aimnet2PsaConfig, Aimnet2PsaWorkflow
CONFS = Aimnet2ConformersConfig, Aimnet2ConformersWorkflow
SINGLE = Aimnet2SinglePointConfig, Aimnet2SinglePointWorkflow


def structure(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    return Chem.MolToMolBlock(mol) + "$$$$\n"


def test_conformer_selection_and_artifacts(tmp_path, fake):
    result = execute(
        tmp_path,
        CONFS,
        smiles_list=["OCCCCO", "CC[NH3+]"],
        num_confs=24,
        top_n=3,
        rmsd_cluster_thresh=0.1,
    )
    assert result.status == JobStatus.COMPLETED
    assert len(fake) == 1
    sdf = list(Chem.SDMolSupplier(str(result.paths["ranked_conformers_sdf"]), removeHs=False))
    rows = list(csv.DictReader(result.paths["ranked_conformers_csv"].open()))
    assert len(rows) == len(sdf) >= 4
    for i, (row, mol) in enumerate(zip(rows, sdf), 1):
        assert row["sdf_record"] == str(i) == mol.GetProp("sdf_record")
        assert row["rank"] == mol.GetProp("conformer_rank")
        assert row["optimize_geometry"] == mol.GetProp("optimize_geometry") == "True"
        assert row["optimization_steps"] == mol.GetProp("optimization_steps") == "7"
        assert row["water_count"] == mol.GetProp("water_count") == "0"
        assert mol.GetConformer().Is3D() and mol.HasProp("rdkit_energy_kcal_mol")
        assert row["aimnet2_energy_hartree"] == mol.GetProp("aimnet2_energy_hartree")
        assert float(row["aimnet2_relative_energy_kcal_mol"]) == pytest.approx(
            (int(row["rank"]) - 1) * KCAL_MOL_PER_HARTREE / 1000
        )
    assert rows[-1]["formal_charge"] == "1"
    assert fake[0].calculator.inputs[-1]["charge"].eq(1).all()


def test_weighted_psa(tmp_path, fake):
    result = execute(
        tmp_path,
        PSA,
        smiles="OCCCCO",
        num_confs=24,
        top_n=3,
        rmsd_cluster_thresh=0.1,
        temperature=298.15,
    )
    row = result.extra["molecules"][0]
    assert len(row["top_conf_ids"]) == 3
    assert np.ptp(row["top_psa"]) > 0
    weights = np.exp(-np.arange(3) * 2.625499638 / (0.008314462618 * 298.15))
    weights /= weights.sum()
    np.testing.assert_allclose(row["boltzmann_weights"], weights)
    assert row["boltzmann_avg_psa"] == pytest.approx(weights @ row["top_psa"])
    assert result.metrics["mean_boltzmann_avg_psa"] == row["boltzmann_avg_psa"]
    assert result.extra["surface_method"] == SURFACE_METHOD
    assert "van der Waals" in SURFACE_METHOD
    assert result.extra["optimize_geometry"] is True
    assert result.extra["water_shell"] is False
    assert row["num_rejected"] == 0
    assert all(psa > 80 for psa in row["top_psa"])
    assert next(csv.DictReader(result.paths["results_csv"].open()))["surface_method"] == SURFACE_METHOD


def test_single_point_exact_inputs_and_failures(tmp_path, fake):
    path = tmp_path / "in.sdf"
    path.write_text(structure("CC[NH3+]") + "broken\n$$$$\n" + structure("CC(=O)[O-]"))
    records = read_sdf_records(path)
    result = execute(tmp_path, SINGLE, structure_file=path)
    assert result.status == JobStatus.FAILED
    assert result.extra["failures"][0]["source_record"] == 2
    assert [r["source_record"] for r in result.extra["molecules"]] == [1, 3]
    charges = list(csv.DictReader(result.paths["atomic_charges_csv"].open()))
    for item, batch in zip(records[::2], fake[0].calculator.inputs, strict=True):
        mol = item["mol"]
        np.testing.assert_array_equal(
            batch["coord"][0], mol.GetConformer().GetPositions().astype(np.float32)
        )
        assert batch["numbers"][0].tolist() == [a.GetAtomicNum() for a in mol.GetAtoms()]
        rows = [r for r in charges if int(r["source_record"]) == item["source_record"]]
        assert [r["element"] for r in rows] == [a.GetSymbol() for a in mol.GetAtoms()]
        assert [int(r["atom_index"]) for r in rows] == list(range(1, mol.GetNumAtoms() + 1))
        assert sum(float(r["charge_e"]) for r in rows) == Chem.GetFormalCharge(mol)


def test_single_point_rejects_missing_h_or_2d(tmp_path, fake):
    path = tmp_path / "in.sdf"
    path.write_text(
        Chem.MolToMolBlock(Chem.MolFromSmiles("CCO"))
        + "$$$$\n"
        + Chem.MolToMolBlock(Chem.RemoveHs(Chem.MolFromMolBlock(structure("CCO"))))
        + "$$$$\n"
    )
    result = execute(tmp_path, SINGLE, structure_file=path)
    assert result.metrics["molecules_failed"] == 2
    assert "3D" in result.extra["failures"][0]["error"]
    assert "hydrogen" in result.extra["failures"][1]["error"]
    assert not fake[0].calculator.inputs


def test_chemistry_boundaries(tmp_path, fake):
    result = execute(
        tmp_path, PSA, smiles_list=["[Na+]", "[CH3]", "CC.C", "OB(O)c1ccccc1", "CCBr"], num_confs=4
    )
    assert result.metrics["molecules_succeeded"] == 1
    for item, word in zip(
        result.extra["failures"], ["Na", "radical", "connected", "MMFF"], strict=True
    ):
        assert word in item["error"]


def test_batches_units_and_invalid_predictions():
    mol = Chem.MolFromMolBlock(structure("CCO"), removeHs=False)
    other = Chem.Conformer(mol.GetConformer())
    other.SetAtomPosition(0, (10.0, 11.0, 12.0))
    mol.AddConformer(other, assignId=True)
    model = stub()
    prediction = model.score(mol, [1, 0] * 33)
    assert [len(b["charge"]) for b in model.calculator.inputs] == [64, 2]
    assert model.calculator.inputs[1]["coord"][0, 0].tolist() == [10.0, 11.0, 12.0]
    assert prediction.hartree[1] == pytest.approx(-0.001)
    for value, charge, message in [(float("nan"), 0, "Non-finite"), (0.0, 1, "formal charge")]:
        model.calculator = lambda batch, value=value, charge=charge: {
            "energy": torch.tensor([value]),
            "charges": torch.full((1, mol.GetNumAtoms()), charge),
        }
        with pytest.raises(ValueError, match=message):
            model.score(mol, [0])


def test_cpu_neighbors_do_not_cross_systems():
    data = {
        "coord": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [6.0, 0.0, 0.0]]),
        "mol_idx": torch.tensor([0, 0, 1, 1]),
    }
    result = molecular_neighbors(data, 5.0)
    assert result["nbmat"].tolist() == [[4, 1], [0, 4], [4, 4], [4, 4], [4, 4]]
    assert result["nbmat_lr"].tolist() == [[4, 1], [0, 4], [4, 3], [2, 4], [4, 4]]


@pytest.mark.skipif(not NATIVE, reason="Requires the AIMNet2-2025 weights")
def test_real_single_point_and_direct_calculator(tmp_path):
    path = tmp_path / "mols.sdf"
    path.write_text(structure("CCO") + structure("CC[NH3+]") + structure("CC(=O)[O-]"))
    result = execute(tmp_path, SINGLE, structure_file=path)
    assert result.status == JobStatus.COMPLETED
    assert result.extra["model_member"] == MEMBER
    calc = Aimnet2Potential().calculator
    for item, row in zip(read_sdf_records(path), result.extra["molecules"], strict=True):
        mol = item["mol"]
        direct = calc(
            {
                "coord": mol.GetConformer().GetPositions(),
                "numbers": [a.GetAtomicNum() for a in mol.GetAtoms()],
                "charge": Chem.GetFormalCharge(mol),
            }
        )
        assert row["energy_ev"] == pytest.approx(direct["energy"].item(), abs=1e-5)
        np.testing.assert_allclose(
            row["atomic_charges_e"], direct["charges"].detach().numpy(), atol=1e-5
        )
        assert sum(row["atomic_charges_e"]) == pytest.approx(Chem.GetFormalCharge(mol), abs=0.001)


def test_missing_runtime_and_cache_are_actionable(monkeypatch):
    import sys
    from types import ModuleType

    monkeypatch.setitem(sys.modules, "aimnet.calculators", None)
    with pytest.raises(RuntimeError, match=r"caddforge-descriptors\[aimnet2\]"):
        Aimnet2Potential()
    if sys.version_info >= (3, 11):
        module = ModuleType("aimnet.calculators")

        class Unavailable:
            def __init__(self, *args, **kwargs):
                raise OSError("offline")

        module.AIMNet2Calculator = Unavailable
        monkeypatch.setitem(sys.modules, "aimnet.calculators", module)
        with pytest.raises(RuntimeError, match="AIMNET_CACHE_DIR.*offline"):
            Aimnet2Potential()


def test_regenerated_sdf_retains_positions_across_bad_records(tmp_path, fake):
    path = tmp_path / "input.sdf"
    path.write_text(
        "bad record\n$$$$\n" + structure("CCO").replace("$$$$", ">  <ani_energy_hartree>\n123\n\n$$$$")
    )
    result = execute(tmp_path, CONFS, structure_file=path, num_confs=4)
    assert result.status == JobStatus.FAILED
    assert result.extra["failures"][0]["source_record"] == 1
    mol = Chem.SDMolSupplier(str(result.paths["ranked_conformers_sdf"]))[0]
    assert mol.GetProp("source_record") == "2"
    assert not mol.HasProp("ani_energy_hartree")


@pytest.mark.skipif(not NATIVE, reason="Requires the AIMNet2-2025 weights")
def test_portable_cpu_matches_upstream_on_supported_workers():
    from cadd_descriptors.potentials.cpu import (
        needs_portable_neighbors,
        portable_calculator,
    )

    if needs_portable_neighbors(torch.device("cpu")):
        pytest.skip("Native Warp CPU kernels require AVX/F16C")
    from aimnet.calculators import AIMNet2Calculator

    from cadd_descriptors.conformers.generation import generate_conformers
    from cadd_descriptors.conformers.settings import ConformerSettings
    from cadd_descriptors.potentials.aimnet2 import MODEL

    mol = generate_conformers("OCCCCO", ConformerSettings(num_confs=8))
    ids = [1, 0]
    native = Aimnet2Potential("cpu")
    expected = native.score(mol, ids)
    native.calculator = portable_calculator(AIMNet2Calculator)(MODEL, device="cpu", deterministic=True)
    actual = native.score(mol, ids)
    np.testing.assert_allclose(actual.hartree, expected.hartree, atol=1e-5, rtol=0)
    np.testing.assert_allclose(actual.charges, expected.charges, atol=1e-5, rtol=0)


@pytest.mark.parametrize("tool", [CONFS, PSA])
def test_opt_out_and_invalid_settings(tmp_path, fake, monkeypatch, tool):
    config = tool[0](smiles="CCO")
    assert config.optimize_geometry and not config.water_shell
    with pytest.raises(ValueError, match="requires optimize_geometry"):
        tool[0](smiles="CCO", optimize_geometry=False, water_shell=True)
    with pytest.raises(ValueError):
        Aimnet2SinglePointConfig(structure_file="input.sdf", optimize_geometry=True)
    with pytest.raises(ValueError):
        Aimnet2PsaConfig(smiles="CCO", radii="legacy")

    def unexpected(*args, **kwargs):
        pytest.fail("Requested MMFF single points should never invoke ASE")

    monkeypatch.setattr(optimization, "_minimize", unexpected)
    result = execute(tmp_path, tool, smiles="CCO", num_confs=4, optimize_geometry=False)
    assert result.status == JobStatus.COMPLETED
    assert result.extra["optimizer"] is None and not result.extra["optimize_geometry"]
    assert result.extra["molecules"][0]["optimization_steps"] == {}
    assert fake[0].calculator.inputs


@pytest.mark.parametrize("tool", [CONFS, PSA])
def test_temporary_waters_removed_before_scoring_and_export(tmp_path, fake, monkeypatch, tool):
    expected = []

    def relax(system, xyz, anchors, calculator):
        assert len(anchors) == WATER_COUNT == 4
        assert Chem.GetFormalCharge(system) == 1
        assert len(Chem.GetMolFrags(system)) == 1 + WATER_COUNT
        n = system.GetNumAtoms() - 3 * WATER_COUNT
        assert [a.GetAtomicNum() for a in system.GetAtoms()][n:] == [8, 1, 1] * WATER_COUNT
        updated = xyz.copy()
        updated[:n] *= 1.01
        expected.append(updated[:n])
        return updated, 13

    monkeypatch.setattr(optimization, "_minimize", relax)
    result = execute(tmp_path, tool, smiles="CC[NH3+]", num_confs=4, water_shell=True)
    assert result.status == JobStatus.COMPLETED
    assert result.extra["water_count"] == 4 and result.extra["water_shell"]
    assert result.extra["optimizer"]["max_steps"] == 400
    assert "isolated ligand" in result.extra["energy_scope"]
    (batch,) = fake[0].calculator.inputs
    assert batch["charge"].tolist() == [1.0]
    np.testing.assert_allclose(batch["coord"][0].numpy(), expected[0], atol=1e-6)
    (row,) = result.extra["molecules"]
    if tool == CONFS:
        (mol,) = Chem.SDMolSupplier(str(result.paths["ranked_conformers_sdf"]), removeHs=False)
        assert mol.GetProp("water_count") == "4" and mol.GetProp("optimization_steps") == "13"
        assert Chem.GetFormalCharge(mol) == 1 and len(Chem.GetMolFrags(mol)) == 1
        np.testing.assert_allclose(mol.GetConformer().GetPositions(), expected[0], atol=0.000051)
    else:
        mol = Chem.AddHs(Chem.MolFromSmiles("CC[NH3+]"))
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetPositions(expected[0].copy())
        mol.AddConformer(conf)
        assert row["boltzmann_avg_psa"] == pytest.approx(compute_3d_psa_for_conformer(mol, 0))


def test_rejected_representatives_never_enter_ranking(tmp_path, fake, monkeypatch):
    calls = []

    def relax(system, xyz, anchors, calculator):
        calls.append(xyz)
        if len(calls) == 1:
            raise optimization.GeometryError("Unconverged")
        if len(calls) == 2:
            return xyz * 2, 28
        return xyz.copy(), 9

    monkeypatch.setattr(optimization, "_minimize", relax)
    result = execute(tmp_path, PSA, smiles="OCCCCO", num_confs=20, rmsd_cluster_thresh=0.1)
    assert result.status == JobStatus.COMPLETED
    (row,) = result.extra["molecules"]
    assert row["num_rejected"] == 2 and len(row["rejected_conformers"]) == 2
    assert result.metrics["conformers_rejected"] == 2
    assert result.metrics["conformers_optimized"] == len(calls) - 2
    assert len(calls) == row["num_representatives"] > 2
    assert row["rejected_conformers"][0]["error"] == "Unconverged"
    assert not {r["conf_id"] for r in row["rejected_conformers"]}.intersection(row["top_conf_ids"])
    assert len(fake[0].calculator.inputs[0]["coord"]) == len(calls) - 2
    assert sum(row["boltzmann_weights"]) == pytest.approx(1)


def test_proton_transfer_to_water_rejects_entire_record(tmp_path, fake, monkeypatch):
    def transfer(mol, xyz, anchors, calculator):
        pos = xyz.copy()
        n = len(xyz) - WATER_COUNT * 3
        h = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1)
        pos[h] = pos[n] + [0.97, 0, 0]
        return pos, 3

    monkeypatch.setattr(optimization, "_minimize", transfer)
    result = execute(tmp_path, CONFS, smiles="CC[NH3+]", num_confs=3, water_shell=True)
    assert result.status == JobStatus.FAILED and not result.extra["molecules"]
    assert "Protonation" in result.extra["failures"][0]["error"]
    assert result.metrics["conformers_rejected"] == len(
        result.extra["failures"][0]["rejected_conformers"]
    )
    assert not fake[0].calculator.inputs
    assert not result.paths["ranked_conformers_sdf"].read_text().strip()


@pytest.mark.skipif(not NATIVE, reason="Requires AIMNet2 weights and ASE")
@pytest.mark.parametrize("wet", [False, True])
def test_native_glycine_stays_zwitterionic(tmp_path, wet):
    from cadd_descriptors.conformers.generation import generate_conformers
    from cadd_descriptors.conformers.settings import ConformerSettings

    smiles = "[NH3+]CC(=O)[O-]"
    result = execute(tmp_path, CONFS, smiles=smiles, num_confs=4, top_n=1, water_shell=wet)
    assert result.status == JobStatus.COMPLETED, result.extra
    (mol,) = Chem.SDMolSupplier(str(result.paths["ranked_conformers_sdf"]), removeHs=False)
    assert len(Chem.GetMolFrags(mol)) == 1 and mol.GetNumAtoms() == 10
    assert mol.GetAtomWithIdx(0).GetFormalCharge() == 1
    assert mol.GetAtomWithIdx(4).GetFormalCharge() == -1
    assert int(mol.GetProp("optimization_steps")) > 0
    assert int(mol.GetProp("water_count")) == (4 if wet else 0)
    ref = generate_conformers(smiles, ConformerSettings(num_confs=4))
    before = ref.GetConformer(int(mol.GetProp("conf_id"))).GetPositions()
    xyz = mol.GetConformer().GetPositions()
    optimization.validate_geometry(mol, before, xyz)
    assert not np.allclose(before, xyz, atol=0.001)
    assert np.all(np.linalg.norm(xyz[5:8] - xyz[0], axis=1) < 1.20)
    score = Aimnet2Potential().score(mol, [0]).hartree[0]
    # The SD writer rounds positions to four decimal places.
    assert float(mol.GetProp("aimnet2_energy_hartree")) == pytest.approx(score, abs=2e-5)
