"""Input helpers shared by descriptor workflows."""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path
from typing import Iterable

from rdkit import Chem

__all__ = [
    "load_smiles_file",
    "records_from_smiles_list",
    "normalize_smiles_records",
    "load_structure_file",
    "read_sdf_records",
]


def load_smiles_file(path: Path, smiles_column: str, *, format: str | None = None) -> list[dict[str, str | None]]:
    """Load SMILES from a delimited file or headerless .smi."""
    if not path.exists():
        raise ValueError(f"SMILES file not found: {path}")

    if format is not None:
        return list(iter_smiles_file(path, smiles_column, format=format))

    content = path.read_text(encoding="utf-8").splitlines()
    if not content:
        raise ValueError(f"SMILES file is empty: {path}")

    delimiter = "\t" if "\t" in content[0] or path.suffix.lower() in {".tsv", ".smi"} else ","

    if path.suffix.lower() in {".csv", ".tsv"} or (smiles_column and _looks_tabular(content[0]) and smiles_column in content[0]):
        reader = csv.DictReader(content, delimiter=delimiter)
        if not reader.fieldnames or smiles_column not in reader.fieldnames:
            raise ValueError(
                f"Column '{smiles_column}' not found in SMILES file headers: {reader.fieldnames}"
            )
        records = []
        for ordinal, row in enumerate(reader, 1):
            if None in row or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("Expected distinct columns and a matching CSV row")
            smiles_val = (row.get(smiles_column) or "").strip()
            name_val = None
            if "name" in row and row["name"]:
                name_val = row["name"].strip()
            if smiles_val:
                records.append({"source_record": str(ordinal), "smiles": smiles_val, "name": name_val or None})
    else:
        reader = csv.reader(content, delimiter=delimiter)
        records = []
        for ordinal, row in enumerate(reader, 1):
            if not row:
                continue
            fields = list(row)
            # A headerless SMILES file may separate the name with spaces rather
            # than the detected delimiter. Splitting on the first whitespace keeps
            # the SMILES intact instead of reading "CCO ethanol" as one molecule.
            if len(fields) == 1 and any(char.isspace() for char in fields[0].strip()):
                fields = fields[0].strip().split(maxsplit=1)
            smiles_val = (fields[0] or "").strip()
            if not smiles_val or smiles_val.startswith("#"):
                continue
            name_val = fields[1].strip() if len(fields) > 1 and fields[1] else None
            records.append({"source_record": str(ordinal), "smiles": smiles_val, "name": name_val})

    records = normalize_smiles_records(records)
    if not records:
        raise ValueError(f"No SMILES strings could be read from {path}")
    return records


def records_from_smiles_list(smiles_values: Iterable[str]) -> list[dict[str, str | None]]:
    """Build record dicts from an inline list of SMILES."""
    return normalize_smiles_records({"smiles": value, "name": None, "source_record": str(i)}
                                    for i, value in enumerate(smiles_values, 1))


def normalize_smiles_records(
    records: Iterable[dict[str, str | None]]
) -> list[dict[str, str | None]]:
    """Strip and drop empty SMILES entries while preserving names."""
    normalized: list[dict[str, str | None]] = []
    for record in records:
        smiles_val = (record.get("smiles") or "").strip()
        if not smiles_val:
            continue
        name_val = record.get("name").strip() if record.get("name") else None
        normalized.append({**record, "smiles": smiles_val, "name": name_val})
    return normalized


def read_sdf_records(path: Path) -> list[dict]:
    """Keep one-based source positions even across malformed SD records."""
    if path.suffix.lower() not in {".sd", ".sdf"}:
        raise ValueError("Expected an SDF file")
    records = []
    with path.open("rb") as stream:
        block = []
        for line in stream:
            if line.strip() == b"$$$$":
                records.append(_parse_sd_record(block, len(records) + 1))
                block = []
            else:
                block.append(line)
        if any(line.strip() for line in block):
            records.append(_parse_sd_record(block, len(records) + 1))
    if not records:
        raise ValueError("Empty SDF file")
    return records


def _parse_sd_record(lines: list[bytes], index: int) -> dict:
    try:
        record = BytesIO(b"".join(lines) + b"$$$$\n")
        mol = next(Chem.ForwardSDMolSupplier(record, removeHs=False), None)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError("Unreadable or empty SDF record")
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        if not name and mol.HasProp("name"):
            name = mol.GetProp("name")
        return {"source_record": index, "name": name or None, "mol": mol,
                "smiles": Chem.MolToSmiles(mol)}
    except (ValueError, RuntimeError, KeyError) as exc:
        return dict(source_record=index, error=str(exc))


def load_structure_file(path: Path) -> list[dict[str, str | None | Chem.Mol]]:
    """Load molecules from an SDF file."""
    if not path.exists():
        raise ValueError(f"Structure file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".sdf", ".sd"}:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    else:
        raise ValueError(f"Unsupported structure format for {path} (expected .sdf).")

    records: list[dict[str, str | None | Chem.Mol]] = []
    for ordinal, mol in enumerate(supplier, 1):
        if mol is None:
            continue
        name_val = mol.GetProp("_Name") if mol.HasProp("_Name") else None
        if not name_val and mol.HasProp("name"):
            name_val = mol.GetProp("name")
        smiles_val = Chem.MolToSmiles(mol)
        records.append({"source_record": str(ordinal), "smiles": smiles_val, "name": name_val, "mol": mol})

    if not records:
        raise ValueError(f"No valid molecules could be read from {path}")
    return records


def _looks_tabular(first_line: str) -> bool:
    return "," in first_line or "\t" in first_line


def iter_smiles_file(path: Path, smiles_column: str, *, format: str):
    """Stream validated SMILES records with their original line/row indices."""
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if format in {"csv", "tsv"}:
            reader = csv.DictReader(stream, delimiter="\t" if format == "tsv" else ",", strict=True)
            if not reader.fieldnames or smiles_column not in reader.fieldnames:
                raise ValueError(f"Column '{smiles_column}' not found in SMILES file headers: {reader.fieldnames}")
            for index, row in enumerate(reader, 1):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed SMILES table row {reader.line_num}")
                for record in normalize_smiles_records([{"smiles": row.get(smiles_column), "name": row.get("name")}]):
                    count += 1
                    yield {**record, "source_record_index": str(index)}
        else:
            for index, line in enumerate(stream, 1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.strip().split(maxsplit=1)
                count += 1
                yield {"smiles": parts[0], "name": parts[1] if len(parts)>1 else None, "source_record_index": str(index)}
    if not count:
        raise ValueError(f"No SMILES strings could be read from {path}")
