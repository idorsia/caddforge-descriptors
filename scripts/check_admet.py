"""Check the ADMET payload of a built sdist or wheel against the approved inventory."""

import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path

from import_admet import MODELS, ROOT, SHA256


def check(path):
    expected = json.loads((ROOT / "manifest.json").read_text())
    resources = set(MODELS) | {"physchem.py", "admet.csv", "LICENSE.txt"}
    if expected["archive_sha256"] != SHA256 or set(expected["files"]) != resources:
        raise ValueError("Unreviewed ADMET manifest")
    wheel = path.suffix == ".whl"
    with zipfile.ZipFile(path) if wheel else tarfile.open(path) as archive:
        names = archive.namelist() if wheel else archive.getnames()
        files = {}
        for name in names:
            if "drugbank" in name.lower() or name.endswith(".zip"):
                raise ValueError(f"Unexpected payload {name}")
            if "cadd_descriptors/admet_ai/" in name and not name.endswith("/"):
                key = name.split("cadd_descriptors/admet_ai/")[-1]
                files[key] = (
                    archive.read(name) if wheel else archive.extractfile(name).read()
                )
        if set(files) != resources | {
            "manifest.json",
            "__init__.py",
            "predictor.py",
            "workflow.py",
        }:
            raise ValueError(f"Invalid ADMET inventory in {path}")
        if json.loads(files["manifest.json"]) != expected:
            raise ValueError("Manifest mismatch")
        for name, sha in expected["files"].items():
            if hashlib.sha256(files[name]).hexdigest() != sha:
                raise ValueError(f"Modified ADMET resource {name}")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        check(Path(filename))
