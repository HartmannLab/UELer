"""Class names for class images (pixel annotations), read from a mapping CSV.

Two layouts are read:

- **Pixie** (ark-analysis): ``pixel_meta_cluster_mapping.csv`` beside the
  ``pixel_masks/`` folder, and ``cell_meta_cluster_mapping.csv`` beside
  ``cell_masks/``. When Pixie writes the masks it adds a ``cluster_id`` column
  to the mapping, and that number is the pixel value in the mask (1..N, ranked
  over the sorted meta-cluster numbers; 0 is background). The name is
  ``<kind>_meta_cluster_rename`` when present, else ``<kind>_meta_cluster``.
  The mapping has one row per SOM cluster, so a class appears on several rows.
- **Plain**: any other CSV, read as class number in the first column and name
  in the second.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional

__all__ = ["read_class_names", "find_class_names_file"]

#: Pixie's column holding the mask value, added when the masks are written.
PIXIE_ID_COLUMN = "cluster_id"
#: Suffix of Pixie's mapping files: ``pixel_meta_cluster_mapping.csv``.
PIXIE_MAPPING_SUFFIX = "_meta_cluster_mapping.csv"


def _as_int(value) -> Optional[int]:
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if number != number or number != int(number):  # NaN or a fraction
        return None
    return int(number)


def _pixie_name_column(columns: List[str]) -> Optional[str]:
    for suffix in ("_meta_cluster_rename", "_meta_cluster"):
        match = next((c for c in columns if c.endswith(suffix)), None)
        if match is not None:
            return match
    return None


def read_class_names(path) -> Dict[int, str]:
    """``{class number: name}`` from a mapping CSV (see the module notes for the layouts).

    Raises ``ValueError`` for a Pixie mapping without ``cluster_id`` (the masks
    have not been written from it yet, so its numbers are not the mask values)
    and for a file with fewer than two columns.
    """
    with open(Path(path).expanduser(), newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return {}
    header = [cell.strip() for cell in rows[0]]
    body = rows[1:]

    name_column = _pixie_name_column(header)
    if name_column is not None:
        if PIXIE_ID_COLUMN not in header:
            raise ValueError(
                f"'{path}' is a Pixie mapping without a '{PIXIE_ID_COLUMN}' column; Pixie adds it "
                "when it writes the masks, and only then do its numbers match the mask values"
            )
        id_index, name_index = header.index(PIXIE_ID_COLUMN), header.index(name_column)
    else:
        if len(header) < 2:
            raise ValueError(f"'{path}' needs two columns: class number and name")
        id_index, name_index = 0, 1
        if _as_int(header[0]) is not None:  # no header row
            body = rows

    names: Dict[int, str] = {}
    for row in body:
        if len(row) <= max(id_index, name_index):
            continue
        number = _as_int(row[id_index])
        name = row[name_index].strip()
        if number is None or not name:
            continue
        names.setdefault(number, name)
    return names


def find_class_names_file(folder) -> Optional[Path]:
    """The Pixie mapping that names the class images in *folder*, or ``None``.

    A folder named ``<kind>_masks`` (``pixel_masks``, ``cell_masks``) is named
    by ``<kind>_meta_cluster_mapping.csv`` in the folder itself or one level up,
    where Pixie writes it.
    """
    folder = Path(os.path.abspath(str(folder)))
    if not folder.name.endswith("_masks"):
        return None
    kind = folder.name[: -len("_masks")]
    file_name = kind + PIXIE_MAPPING_SUFFIX
    for candidate in (folder / file_name, folder.parent / file_name):
        if candidate.is_file():
            return candidate
    return None
