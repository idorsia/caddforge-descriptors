"""Ensure tests import local sources."""

from __future__ import annotations

import sys
from pathlib import Path


def pytest_configure() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    core_src = root.parent / "caddforge-core" / "src"
    for path in (src, core_src):
        if path.exists():
            sys.path.insert(0, str(path))

    for name in list(sys.modules):
        if name == "cadd_descriptors" or name.startswith("cadd_descriptors."):
            sys.modules.pop(name, None)
