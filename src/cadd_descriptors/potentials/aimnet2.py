"""AIMNet2-2025 molecular single points, including upstream Coulomb and D3 terms."""

from __future__ import annotations

import sys
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
from rdkit import Chem

from .base import EV_PER_HARTREE, Prediction, resolve_device, tensors

if TYPE_CHECKING:
    import torch

MODEL = "aimnet2-2025"
MEMBER = "aimnet2-b973c-2025-d3_0"
ELEMENTS = frozenset(["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"])
INSTALL = "Install caddforge-descriptors[aimnet2] with Python 3.11+ and PyTorch >=2.10"


def validate_chemistry(mol: Chem.Mol) -> None:
    if not mol.GetNumAtoms():
        raise ValueError("Empty molecule")
    unsupported = {a.GetSymbol() for a in mol.GetAtoms()} - ELEMENTS
    if unsupported:
        raise ValueError("Unsupported AIMNet2-2025 elements: " + ", ".join(sorted(unsupported)))
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("AIMNet2-2025 supports closed-shell molecules only (radical detected)")


class Aimnet2Potential:
    def __init__(self, device: str | torch.device | None = "cpu"):
        if sys.version_info < (3, 11):
            raise RuntimeError(INSTALL)
        try:
            import torch
            from aimnet.calculators import AIMNet2Calculator

            from .cpu import needs_portable_neighbors, portable_calculator
        except ImportError as exc:
            raise RuntimeError(f"{INSTALL}. {exc}") from exc
        self.device = resolve_device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Use a CPU or CUDA device for AIMNet2-2025")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use device: cpu or install a CUDA runtime.")
        try:
            portable = needs_portable_neighbors(self.device)
            factory = portable_calculator(AIMNet2Calculator) if portable else AIMNet2Calculator
            self.calculator = factory(MEMBER, device=str(self.device), deterministic=portable)
        except Exception as exc:
            raise RuntimeError(
                f"Cannot load {MODEL} on {self.device}. Check the device and weights "
                f"(aimnet download {MODEL}, AIMNET_CACHE_DIR). {exc}"
            ) from exc
        self.provenance = {
            "model_name": MODEL,
            "model_member": MEMBER,
            "portable_neighbors": portable,
            "aimnet_version": version("aimnet"),
            "device": str(self.device),
        }

    def score(self, mol: Chem.Mol, conf_ids: list[int]) -> Prediction:
        import torch

        validate_chemistry(mol)
        if not conf_ids:
            raise ValueError("No conformers to score")
        charge = Chem.GetFormalCharge(mol)
        energies, charges = [], []
        for start in range(0, len(conf_ids), 64):
            ids = conf_ids[start : start + 64]
            numbers, coords = tensors(mol, ids, self.device)
            inputs = {
                "numbers": numbers,
                "coord": coords,
                "charge": torch.full((len(ids),), float(charge), device=self.device),
            }
            with torch.no_grad():
                result = self.calculator(inputs)
            energy = result["energy"].detach().double().cpu().numpy()
            partial = result["charges"].detach().double().cpu().numpy()
            if energy.shape != (len(ids),) or partial.shape != (len(ids), mol.GetNumAtoms()):
                raise ValueError("Unexpected AIMNet2 energy or atomic charge dimensions")
            if not np.isfinite(energy).all() or not np.isfinite(partial).all():
                raise ValueError("Non-finite AIMNet2 energy or charge")
            if np.any(np.abs(partial.sum(axis=1) - charge) > 0.001):
                raise ValueError(
                    f"Atomic charges differ from formal charge {charge} by more than 0.001 e"
                )
            energies.append(energy / EV_PER_HARTREE)
            charges.append(partial)
        return Prediction(np.concatenate(energies), np.concatenate(charges))
