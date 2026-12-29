"""TorchANI energy adapter."""

from __future__ import annotations

import os

from rdkit import Chem

from .base import Prediction, resolve_device, tensors


class AniPotential:
    def __init__(self, device=None, model_name="ANI2x"):
        os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")
        import torchani

        self.device = resolve_device(device)
        factory = getattr(torchani.models, model_name)
        self.model = factory(periodic_table_index=True).to(self.device).eval()

    def score(self, mol: Chem.Mol, conf_ids: list[int]) -> Prediction:
        import torch

        with torch.no_grad():
            energies = self.model(tensors(mol, conf_ids, self.device)).energies
        return Prediction(energies.cpu().numpy())
