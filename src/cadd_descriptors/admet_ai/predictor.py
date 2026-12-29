"""Offline ADMET-AI v2.0.1 inference. See LICENSE.txt for upstream terms."""

import csv
import hashlib
import json
import sys
from pathlib import Path

from rdkit import Chem

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
with (ROOT / "admet.csv").open(encoding="utf8") as stream:
    PROPERTIES = {row["id"]: row for row in csv.DictReader(stream)}
INSTALL = (
    "ADMET-AI requires Python >=3.11 and pip install 'caddforge-descriptors[admet]'"
)


def verify_resources():
    for name, digest in MANIFEST["files"].items():
        path = ROOT / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"ADMET-AI resource failed verification: {name}")


class AdmetPredictor:
    """Reuse both pretrained ensembles across batches. Input order is preserved."""

    def __init__(self, device="auto", batch_size=64, include_physchem=True):
        if sys.version_info < (3, 11):
            raise RuntimeError(INSTALL)
        if device not in ("auto", "cpu", "cuda") or batch_size < 1:
            raise ValueError("Expected auto, cpu or cuda and a positive batch size")
        verify_resources()
        try:
            import torch
            from chemprop.models import load_model
            from chemprop.models.utils import load_output_columns
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.device = device
        self.batch_size = batch_size
        self.include_physchem = include_physchem
        self.columns = [
            key
            for key, prop in PROPERTIES.items()
            if include_physchem or prop["category"] != "Physicochemical"
        ]
        self.ensembles = []
        for kind in ("classification", "regression"):
            paths = [
                ROOT / "models" / f"admet_{kind}" / f"model_{i}.pt" for i in range(5)
            ]
            names = load_output_columns(paths[0])
            expected = {
                key
                for key, prop in PROPERTIES.items()
                if prop["category"] != "Physicochemical" and prop["task_type"] == kind
            }
            if set(names) != expected or any(
                load_output_columns(p) != names for p in paths
            ):
                raise ValueError(f"Unexpected {kind} model outputs")
            models = [
                load_model(p, multicomponent=False).eval().to(device) for p in paths
            ]
            self.ensembles.append((names, models))

    def _score(self, mols, smiles):
        import torch
        from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader

        dataset = MoleculeDataset([MoleculeDatapoint(mol=mol) for mol in mols])
        loader = build_dataloader(
            dataset, batch_size=len(mols), shuffle=False, drop_last=False, num_workers=0
        )
        with torch.inference_mode():
            graph, *_ = next(iter(loader))
            graph.to(self.device)
            rows = [{} for _ in mols]
            for names, models in self.ensembles:
                values = torch.stack([model(graph) for model in models]).mean(0)
                if not torch.isfinite(values).all():
                    raise ValueError("Non-finite ADMET-AI predictions")
                for row, scores in zip(rows, values.tolist(), strict=True):
                    row.update(zip(names, scores, strict=True))
        if self.include_physchem:
            from .physchem import compute_physicochemical_properties

            props = compute_physicochemical_properties(smiles, mols).to_dict("records")
            for row, values in zip(rows, props, strict=True):
                row.update(values)
        return rows

    def iter_predictions(self, records):
        from itertools import islice

        source = iter(records)
        while batch := list(islice(source, self.batch_size)):
            mols, valid = [], []
            for row in batch:
                text = row["smiles"]
                mol = Chem.MolFromSmiles(text) if text else None
                if mol is None or not mol.GetNumAtoms():
                    row.update(
                        status="failed", error=row.get("error") or "Invalid SMILES"
                    )
                else:
                    mols.append(mol)
                    valid.append(row)
            if valid:
                scores = self._score(mols, [r["smiles"] for r in valid])
                for row, values in zip(valid, scores, strict=True):
                    row.update(values, status="ok", error="")
            yield from batch

    def predict(self, smiles):
        """Return a DataFrame with identities, status and property columns."""
        import pandas as pd

        if isinstance(smiles, str):
            smiles = [smiles]
        records = (
            dict(source_record=i, id=str(i), smiles=(value or "").strip())
            for i, value in enumerate(smiles, 1)
        )
        return pd.DataFrame(
            self.iter_predictions(records), columns=[*IDENTITY, *self.columns]
        )


IDENTITY = ("source_record", "id", "smiles", "status", "error")
