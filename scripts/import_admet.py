"""Refresh only approved ADMET-AI assets from the original Zenodo ZIP."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

SHA256 = "036be55e6b1d7f7bdf3df77c8d28272caa105738cfe88652686be7a76f6f81b4"
ROOT = Path(__file__).resolve().parents[1] / "src/cadd_descriptors/admet_ai"
MODELS = [
    f"models/admet_{kind}/model_{i}.pt"
    for kind in ("classification", "regression")
    for i in range(5)
]


def refresh(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected ADMET-AI archive")
    files = {name: "admet_ai/resources/" + name for name in MODELS}
    files.update(
        {
            "admet.csv": "admet_ai/resources/data/admet.csv",
            "LICENSE.txt": "LICENSE.txt",
            "physchem.py": "admet_ai/physchem.py",
        }
    )
    hashes = {}
    with ZipFile(path) as archive:
        for name, source in files.items():
            data = archive.read("swansonk14-admet_ai-c65bf04/" + source)
            if name == "physchem.py":
                data = data.replace(b"from tqdm import tqdm", b"").replace(
                    b'tqdm(mols, desc="Computing physchem properties")', b"mols"
                )
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
    import csv

    with (ROOT / "admet.csv").open(encoding="utf8") as stream:
        endpoints = [row["id"] for row in csv.DictReader(stream)]
    manifest = dict(
        version="2.0.1",
        doi="10.5281/zenodo.18728250",
        archive_sha256=SHA256,
        files=hashes,
        endpoints=endpoints,
    )
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    refresh(Path(sys.argv[1]))
