"""Portable PheSA metadata and inspected input identities."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from caddforge.core import InputPort, OutputPort
from caddforge.host import (
    Capabilities,
    Cardinality,
    Column,
    HostSpec,
    InputSemantics,
    Item,
    OutputSemantics,
    Requirement,
    Requirements,
)
from rdkit import Chem

from cadd_descriptors.inputs import iter_smiles_file

MANY = Cardinality(1, None)
ENGINE = (
    Requirement(
        kind="package",
        name="pyocl-idor",
        versions=">=0.8.3",
        remedy="Install pyocl-idor 0.8.3 or newer",
    ),
    Requirement(
        kind="executable",
        name="java",
        versions=">=21",
        arguments=("-version",),
        version_pattern=r'(?:openjdk|java) version "([0-9.]+)',
        remedy="Configure Java 21 or newer on PATH and in JAVA_HOME",
    ),
)
SPEC = HostSpec(
    requirements=Requirements(
        planning=(Requirement(kind="package", name="rdkit", remedy="Install RDKit"),),
        local=ENGINE,
        allocated=ENGINE,
    ),
    editable=(
        "max_confs",
        "pp_weight",
        "candidate_smiles_column",
        "write_merged_aligned_candidates_sdf",
    ),
    setup=Capabilities(optional=("workbench.v1",)),
    execution=Capabilities(),
    results=Capabilities(),
)


def inputs(ports: tuple[InputPort, ...]) -> tuple[InputPort, ...]:
    """Exclude private retained manifests. Preserve pipeline file contracts."""
    declarations = {
        "reference_sdf": InputSemantics(
            "reference", ("sdf",), alternative_group="reference"
        ),
        "reference_phesa_file": InputSemantics(
            "reference", ("phesa",), alternative_group="reference"
        ),
        "candidates": InputSemantics(
            "candidate",
            ("sdf",),
            binding="files",
            items=MANY,
            records_per_item=MANY,
            ordered=True,
            alternative_group="candidates",
        ),
        "candidate_smiles_file": InputSemantics(
            "candidate",
            ("smi", "smiles", "txt", "csv", "tsv"),
            records_per_item=MANY,
            ordered=True,
            alternative_group="candidates",
        ),
    }
    return tuple(
        replace(p, semantics=declarations[p.name])
        for p in ports
        if p.name in declarations
    ) + (
        InputPort(
            "reference_smiles",
            "text",
            "reference_smiles",
            required=False,
            semantics=InputSemantics(
                "reference", ("smiles",), binding="value", alternative_group="reference"
            ),
        ),
        InputPort(
            "candidate_smiles",
            "text",
            "candidate_smiles",
            required=False,
            semantics=InputSemantics(
                "candidate",
                ("smiles",),
                binding="values",
                items=MANY,
                ordered=True,
                alternative_group="candidates",
            ),
        ),
    )


def outputs(ports: tuple[OutputPort, ...]) -> tuple[OutputPort, ...]:
    """Point clients at the pair manifest and its exact merged-record positions."""
    columns = (
        Column("candidate_id", "derived_id"),
        Column("total_similarity", "similarity", ranking="descending"),
    )
    semantics = {
        "scores": OutputSemantics(
            "scores",
            "csv",
            "table",
            columns=columns,
            records_per_item=Cardinality(0, None),
        ),
        "alignments": OutputSemantics(
            "alignment_pairs",
            "csv",
            "table",
            columns=(
                *columns,
                Column("source_id", "source_id"),
                Column("reference_id", "reference_id"),
                Column("coordinate_frame", "coordinate_frame"),
                Column("outcome", "status"),
                Column(
                    "merged_record_index", "merged_aligned_candidates:one_based_record"
                ),
            ),
            records_per_item=MANY,
            ordering="source",
        ),
        "aligned_reference": OutputSemantics(
            "representative_reference", "sdf", "structure", purpose="intermediate"
        ),
        "aligned_candidates_dir": OutputSemantics(
            "candidate_files", "directory", "artifact", purpose="intermediate"
        ),
        "aligned_candidates": OutputSemantics(
            "candidate_manifest",
            "csv",
            "table",
            purpose="intermediate",
            records_per_item=Cardinality(0, None),
        ),
        "merged_aligned_candidates": OutputSemantics(
            "aligned_candidates",
            "sdf",
            "structure",
            ordering="source",
            records_per_item=MANY,
            unit="Å",
        ),
    }
    return tuple(replace(p, semantics=semantics[p.name]) for p in ports)


def inspect_input(
    name: str, value: str | Path, index: int, settings: dict[str, Any]
) -> Item:
    """Use physical source positions even when records share a title."""
    positions = [1]
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("Empty SMILES")
        fmt = "smiles"
    elif name == "reference_phesa_file":
        if len(value.read_text().strip().splitlines()) != 1:
            raise ValueError("Expected one encoded reference")
        fmt = "phesa"
    elif name == "candidate_smiles_file":
        fmt = value.suffix.lstrip(".").lower()
        positions = [
            row["source_record_index"]
            for row in iter_smiles_file(
                value, settings.get("candidate_smiles_column", "smiles"), format=fmt
            )
        ]
    else:
        fmt = "sdf"
        positions = []
        for i, molecule in enumerate(Chem.SDMolSupplier(str(value), removeHs=False), 1):
            if molecule is None:
                raise ValueError(f"Invalid molecule at record {i}")
            positions.append(i)
    return Item(format=fmt, records=tuple(f"{name}:{index + 1}:{i}" for i in positions))
