"""Host v1 declarations for molecular collections and their derived records."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from caddforge.config import BaseConfig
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

from .inputs import load_smiles_file, load_structure_file

MANY = Cardinality(1, None)
ROWS = Cardinality(0, None)
SOURCE = Column("source_record", "one-based source record")
TABLES = {
    "predictions_csv": (SOURCE, Column("id", "input identifier"), Column("smiles", "input SMILES"),
                        Column("status", "status"), Column("error", "diagnostic")),
    "results_csv": (
        SOURCE,
        Column(
            "boltzmann_avg_psa",
            "Legacy Boltzmann PSA (unclassified atoms may have zero radius)",
            unit="Å²",
        ),
    ),
    "ranked_conformers_csv": (
        SOURCE,
        Column("rank", "rank within seed", ranking="ascending"),
        Column("sdf_record", "ranked_conformers_sdf:one_based_record"),
        Column("ani_energy_hartree", "ANI energy", unit="Hartree", ranking="ascending"),
    ),
    "assignments_csv": (
        SOURCE,
        Column("cluster_id", "cluster membership (-1 indicates noise)"),
        Column("is_centroid", "representative"),
    ),
    "centroids_csv": (
        Column("cluster_id", "cluster membership (-1 indicates noise)"),
        Column("centroid_source_record", "one-based source record"),
    ),
    "protonation_csv": (
        Column("input_index", "one-based source record"),
        Column("input_id", "source_id"),
        Column("variant_id", "derived_id"),
        Column("variant_index", "state within seed"),
        Column("protonated_smiles", "SMILES without coordinates"),
        Column("status", "status"),
    ),
}


def describe(port: OutputPort) -> OutputPort:
    """Describe worker data independently of mutable file names."""
    key = port.result_path_key
    if key in TABLES:
        metadata = OutputSemantics(
            key,
            "csv",
            "table",
            records_per_item=ROWS,
            columns=TABLES[key],
            ordering="unspecified" if key == "centroids_csv" else "source",
        )
    elif key == "ranked_conformers_sdf":
        metadata = OutputSemantics(
            "regenerated conformers ranked within each seed",
            "sdf",
            "structure",
            records_per_item=ROWS,
            ordering="source",
            coordinate_frame="regenerated",
            unit="Å",
        )
    elif key == "protonated_smi":
        metadata = OutputSemantics(
            "protonation states without coordinates",
            "smi",
            "artifact",
            records_per_item=ROWS,
            ordering="source",
        )
    else:
        metadata = OutputSemantics("scientific summary", "json", "artifact")
    return replace(port, semantics=metadata)


def inspect(
    tool: type, name: str, value: Path | str, index: int, settings: dict[str, Any]
) -> Item:
    """Use the parser that will assign the source positions on the worker."""
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("Missing SMILES")
        identifier = f"mol_{index + 1}" if tool.name == "dimorphite" else str(index + 1)
        return Item(format="smiles", records=(identifier,))
    fmt = value.suffix.lower().lstrip(".")
    column = settings.get("smiles_column", "smiles")
    if tool.name == "admet-ai":
        from caddforge.core.compression import logical_suffix
        config = tool.config_cls(**{name: value}, smiles_column=column, id_column=settings.get("id_column"))
        return Item(format=logical_suffix(value).lstrip("."),
                    records=tuple(str(r["source_record"]) for r in config.input_records()))
    if name == "molecules":
        workflow = tool.workflow_cls(
            tool.config_cls(input_path=value, smiles_column=column)
        )
        if fmt == "sdf":
            positions = [i + 1 for i in workflow._load_sdf_file(value).index]
        elif fmt in {"smi", "smiles"}:
            positions = [i + 1 for i in workflow._load_smiles_file(value).index]
        else:
            import csv

            with value.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, delimiter="," if fmt == "csv" else "\t")
                header = next(reader, [])
                if settings.get("id_column") and settings["id_column"] not in header:
                    raise ValueError("Missing identifier column")
                if column not in header or len(header) != len(set(header)):
                    raise ValueError("Expected unique headers including SMILES column")
                positions = []
                for ordinal, row in enumerate(reader, 1):
                    if len(row) != len(header):
                        raise ValueError(f"Malformed record {ordinal}")
                    positions.append(ordinal)
    elif tool.name == "dimorphite":
        config = tool.config_cls(**{name: value}, smiles_column=column)
        return Item(format=fmt, records=tuple(row["id"] for row in config.input_records()))
    else:
        entries = (
            load_structure_file(value)
            if name == "structure_file"
            else load_smiles_file(value, column)
        )
        positions = [int(row["source_record"]) for row in entries]
    return Item(format=fmt, records=tuple(map(str, positions)))


def configure(tool: type, packages: tuple[str, ...]) -> None:
    """Advertise supported inputs and keep worker-owned paths out of editable settings."""
    ports = []
    for port in tool.input_ports:
        if port.name == "records_manifest":
            continue
        formats = {
            "structure_file": ("sdf", "sd"),
            "smiles_file": ("smi", "smiles", "txt", "csv", "tsv"),
            "molecules": ("sdf", "smi", "smiles", "csv", "tsv"),
        }[port.name]
        ports.append(
            replace(
                port,
                semantics=InputSemantics(
                    "seed",
                    formats,
                    records_per_item=MANY,
                    ordered=True,
                    alternative_group=None if port.required else "seeds",
                ),
            )
        )
    if "smiles" in tool.config_cls.model_fields:
        for field in ("smiles", "smiles_list"):
            multiple = field == "smiles_list"
            ports.append(
                InputPort(
                    field,
                    "text",
                    field,
                    required=False,
                    semantics=InputSemantics(
                        "seed",
                        ("smiles",),
                        binding="values" if multiple else "value",
                        items=MANY if multiple else Cardinality(),
                        ordered=multiple,
                        alternative_group="seeds",
                    ),
                )
            )
    tool.host_input_ports = tuple(ports)
    tool.host_output_ports = tuple(
        describe(p) for p in tool.output_ports if p.name not in {"log", "planning_json"}
    )
    excluded = {
        *BaseConfig.model_fields,
        *(port.config_field for port in tool.input_ports),
        "smiles",
        "smiles_list",
        "output_sdf_name",
        "kmedoids_temp_dir",
        "model_name",
    }
    dependencies = tuple(
        Requirement(kind="package", name=package, remedy=f"Install {package}")
        for package in ("rdkit", *packages)
    )
    planning = dependencies
    if "chemprop" in packages:
        from .admet_ai.predictor import INSTALL
        planning = (dependencies[0],)
        dependencies = (Requirement(kind="python", name="Python", versions=">=3.11", remedy=INSTALL),
                        *(Requirement(kind="package", name=name, versions=spec, remedy=INSTALL)
                          for name, spec in (("rdkit", ">=2025.9.5"), ("chemprop", "==2.2.2"),
                                             ("torch", ">=2.8,<3"), ("lightning", ">=2.6.1,<3"))))
    tool.host_spec = HostSpec(
        editable=tuple(
            key
            for key in tool.config_cls.model_fields
            if key not in excluded and not key.endswith("_filename")
        ),
        requirements=Requirements(planning=planning, local=dependencies),
        setup=Capabilities(optional=("workbench.v1",)),
        execution=Capabilities(),
        results=Capabilities(),
    )
    tool.inspect_host_input = staticmethod(partial(inspect, tool))
