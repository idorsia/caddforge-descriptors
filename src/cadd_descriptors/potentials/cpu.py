"""Portable neighbor matrices for x86 workers without AVX/F16C."""

import platform

import torch


def needs_portable_neighbors(device: torch.device) -> bool:
    # Warp adds +f16c even for generic x86 kernels. Running those on pre-AVX
    # CPUs terminates the worker (SIGILL), before Python can report an error.
    return (
        device.type == "cpu"
        and platform.machine().lower() in {"amd64", "x86_64"}
        and torch.backends.cpu.get_cpu_capability() == "DEFAULT"
    )


def molecular_neighbors(data: dict, cutoff: float) -> dict:
    """Packed AIMNet layout for isolated, equal-size molecules, including ASE B=1."""
    if "cell" in data:
        raise ValueError("Periodic cells are unsupported")
    coords = data["coord"]
    total = len(coords)
    size = int((data["mol_idx"] == 0).sum())
    if total % size or not torch.equal(data["mol_idx"], torch.arange(total) // size):
        raise ValueError("Only batches of conformers of one molecule are supported")
    xyz = coords.detach().reshape(-1, size, 3)
    dist = torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist")
    indices = torch.arange(total, dtype=torch.int32).view(-1, 1, size).expand(-1, size, -1)
    # Index 'total' is the dummy atom added by AIMNet2Calculator.pad_input.
    others = indices.masked_fill(torch.eye(size, dtype=torch.bool), total)

    def padded(matrix):
        rows = matrix.reshape(total, size)
        return torch.nn.functional.pad(rows, (0, 0, 0, 1), value=total)

    data["nbmat"] = padded(others.masked_fill(dist >= cutoff, total))
    full = padded(others)
    data.update(nbmat_lr=full, nbmat_coulomb=full, nbmat_dftd3=full)
    return data


def portable_calculator(base):
    """Keep upstream Coulomb and differentiable D3, replacing only neighbor construction."""

    class MolecularCalculator(base):
        def make_nbmat(self, data, *, streaming_coulomb=False):
            return molecular_neighbors(data, self.cutoff)

    return MolecularCalculator
