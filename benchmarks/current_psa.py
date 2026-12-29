"""Recheck the corrected production workflows against the original CPU benchmark."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from caddforge.core.job import JobStatus

from cadd_descriptors import (
    Aimnet2PsaConfig,
    Aimnet2PsaWorkflow,
    AniPsaConfig,
    AniPsaWorkflow,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(Path(__file__).with_name("aimnet2_cpu.json").read_text())
    molecules = reference["molecules"]
    inputs = [v["smiles"] for v in molecules.values() if "B" in v]
    paired = [v["smiles"] for v in molecules.values() if "A" in v]
    hydrated = [
        molecules[k]["smiles"] for k in ("ethanol", "ethylammonium", "acetate", "glycine_zwitterion")
    ]
    settings = reference["settings"]
    report = {
        "settings": settings,
        "versions": {name: version(name) for name in ("rdkit", "ase", "aimnet", "torch", "torchani")},
    }
    with TemporaryDirectory() as tmp:
        for name, seeds, options in [
            ("ani", paired, {}),
            ("score_only", inputs, {"optimize_geometry": False}),
            ("optimized", inputs, {}),
            ("water_shell", hydrated, {"water_shell": True}),
        ]:
            config, workflow = (
                (AniPsaConfig, AniPsaWorkflow)
                if name == "ani"
                else (Aimnet2PsaConfig, Aimnet2PsaWorkflow)
            )
            worker = workflow(
                config(
                    smiles_list=seeds,
                    **settings,
                    **options,
                    device="cpu",
                    registry_path=Path(tmp) / "registry.sqlite",
                    run_directory=Path(tmp) / name,
                )
            )
            print(name, flush=True)
            result = worker.run(worker.prepare_job())
            report[name] = result.extra
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            if result.status != JobStatus.COMPLETED:
                raise RuntimeError(result.extra)
            for row in result.extra["molecules"]:
                print(row["smiles"], row["num_representatives"], row["boltzmann_avg_psa"], flush=True)


if __name__ == "__main__":
    main()
