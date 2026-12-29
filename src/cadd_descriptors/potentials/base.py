"""In-memory molecular potential interface. Coordinates are always in angstrom."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from rdkit import Chem

if TYPE_CHECKING:
    import torch

EV_PER_HARTREE = 27.211386245981
KCAL_MOL_PER_HARTREE = 627.509474


@dataclass(frozen=True)
class Prediction:
    """One energy per conformer and optional per-atom charges in input order."""

    hartree: np.ndarray
    charges: np.ndarray | None = None


class Potential(Protocol):
    def score(self, mol: Chem.Mol, conf_ids: list[int]) -> Prediction: ...


def resolve_device(device: str | torch.device | None) -> torch.device:
    import torch

    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def tensors(mol: Chem.Mol, ids: list[int], device: torch.device):
    import torch

    numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    coords = np.stack([mol.GetConformer(int(cid)).GetPositions() for cid in ids])
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite coordinates")
    return (
        torch.tensor([numbers] * len(ids), dtype=torch.long, device=device),
        torch.as_tensor(coords, dtype=torch.float32, device=device),
    )
