"""Write UELer's data and annotations out as SpatialData.

Two exports, both taking the viewer as input, since it already knows how to
open every layout UELer reads (folder, OME-TIFF, BioImage Archive,
SpatialData), its masks, its cell table with the plugins' columns, its
data-mapping keys and its map descriptors:

* :func:`write_spatialdata_table` puts the cell table, with every column the
  viewer added or changed and the cell sets as boolean columns, back into the
  SpatialData store the viewer was opened on, as a **new** table element by
  default; or writes it on its own to an ``.h5ad`` file or a ``.zarr`` store.
* :func:`export_spatialdata` writes the whole dataset (images, masks, cell
  table) into a new SpatialData ``.zarr`` store.

``spatialdata`` is imported lazily, as in :mod:`ueler.spatialdata_backend`.
"""

from __future__ import annotations

import json
import logging
import math
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .spatialdata_backend import _require_spatialdata

logger = logging.getLogger(__name__)

__all__ = [
    "cell_set_columns",
    "export_spatialdata",
    "safe_name",
    "write_spatialdata_table",
]

#: ``uns`` key holding the exported cell sets' metadata, as a JSON string.
CELL_SETS_KEY = "ueler_cell_sets"
#: ``uns`` key mapping renamed ``obs`` columns back to their names in UELer.
RENAMED_KEY = "ueler_renamed_columns"
#: ``uns`` key mapping exported element names back to FOV names.
FOV_NAMES_KEY = "ueler_fov_names"

_INVALID = re.compile(r"[^0-9A-Za-z_.-]+")


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------
def safe_name(name: Any, taken: Optional[set] = None) -> str:
    """*name* reduced to what SpatialData accepts for elements and columns.

    Runs of other characters become ``_``; a name SpatialData would refuse
    (empty, ``.``/``..``, starting with ``__``, ``_index``) gets a prefix. With
    *taken* (lower-cased names already used), a ``_2``, ``_3``… suffix keeps it
    unique case-insensitively, and the result is added to *taken*.
    """
    text = _INVALID.sub("_", str(name)).strip()
    if text in ("", ".", "..", "_index") or text.startswith("__") or text.startswith("."):
        text = "x" + text.lstrip("_.") if text.strip("_.") else "x"
    if taken is not None:
        base, n = text, 2
        while text.lower() in taken:
            text = f"{base}_{n}"
            n += 1
        taken.add(text.lower())
    return text


def _rename_columns(frame: pd.DataFrame, keep: Iterable[str] = ()) -> Dict[str, str]:
    """Rename *frame*'s columns in place to safe names; return ``{new: old}``.

    Columns in *keep* are left as they are (they are already valid: they came
    from a stored SpatialData table).
    """
    keep = set(keep)
    taken = {str(c).lower() for c in frame.columns if str(c) in keep}
    renames: Dict[str, str] = {}
    for column in frame.columns:
        if str(column) in keep:
            continue
        new = safe_name(column, taken)
        if new != column:
            renames[column] = new
    if renames:
        frame.columns = [renames.get(c, c) for c in frame.columns]
    return {new: str(old) for old, new in renames.items()}


def _writable(frame: pd.DataFrame) -> pd.DataFrame:
    """*frame* with object columns turned into types every AnnData writer accepts.

    Text columns become ``category`` (missing values stay missing); all-numeric
    object columns become numbers; anything mixed becomes text.
    """
    out = frame.copy()
    for column in out.columns:
        series = out[column]
        if series.dtype != object:
            continue
        present = series.dropna()
        if present.map(lambda v: isinstance(v, str)).all():
            out[column] = series.astype("category")
            continue
        numeric = pd.to_numeric(present, errors="coerce")
        if numeric.notna().all():
            out[column] = pd.to_numeric(series, errors="coerce")
            continue
        out[column] = series.map(lambda v: v if pd.isna(v) else str(v)).astype("category")
    return out


# ---------------------------------------------------------------------------
# Cell sets
# ---------------------------------------------------------------------------
def _cell_set_store(viewer):
    """The viewer's cell-set store, or ``None`` when nothing was ever saved."""
    from .viewer.cell_set_store import CellSetStore
    from .viewer.checkpoint_store import dataset_storage_dir

    base = getattr(viewer, "base_folder", None)
    if not base:
        return None
    storage = getattr(viewer, "settings_root", None)
    # Look before opening: the store creates its folder, and an export should not.
    if not (dataset_storage_dir(base, storage) / "cell_sets" / "index.json").exists():
        return None
    return CellSetStore(base, storage_root=storage)


def cell_set_columns(viewer, *, prefix: str = "cellset_") -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """The viewer's saved cell sets as boolean columns over ``viewer.cell_table``.

    Returns ``(columns, metadata)``: a DataFrame with one boolean column per set,
    positionally aligned with ``viewer.cell_table``, and one metadata dict per
    set (column, name, parent, tags, note, cells, rows, missing). A child set is
    named ``<prefix><parent>_<child>``, a ★ favourites child
    ``<prefix><parent>_favourites``.
    """
    from .viewer.cell_set_store import FAVOURITES, indices_from_cells

    table = getattr(viewer, "cell_table", None)
    store = _cell_set_store(viewer)
    if table is None or store is None:
        return pd.DataFrame(index=pd.RangeIndex(0 if table is None else len(table))), []

    entries = store.list_sets()
    by_id = {entry["id"]: entry for entry in entries}
    taken: set = {str(c).lower() for c in table.columns}
    columns: Dict[str, np.ndarray] = {}
    metadata: List[Dict[str, Any]] = []
    for entry in entries:
        parent = by_id.get(entry.get("container")) if entry.get("container") else None
        own = "favourites" if entry.get("role") == FAVOURITES else entry.get("name", "")
        label = f"{parent.get('name', '')}_{own}" if parent else own
        column = safe_name(f"{prefix}{label}", taken)
        cells = store.read_cells(entry["id"])
        indices, missing = indices_from_cells(viewer, cells)
        member = np.zeros(len(table), dtype=bool)
        positions = table.index.get_indexer(list(indices))
        member[positions[positions >= 0]] = True
        columns[column] = member
        metadata.append(
            {
                "column": column,
                "name": entry.get("name", ""),
                "parent": parent.get("name") if parent else None,
                "tags": list(entry.get("tags", [])),
                "note": entry.get("note", ""),
                "frozen": bool(entry.get("frozen", False)),
                "cells": int(len(cells)),
                "rows": int(member.sum()),
                "missing": int(missing),
            }
        )
    frame = pd.DataFrame(columns, index=pd.RangeIndex(len(table)))
    return frame, metadata


# ---------------------------------------------------------------------------
# Table write-back
# ---------------------------------------------------------------------------
def _spatialdata_source(viewer):
    from .spatialdata_backend import SpatialDataSource

    source = getattr(viewer, "_data_source", None) or getattr(viewer, "data_source", None)
    if not isinstance(source, SpatialDataSource):
        raise ValueError(
            "write_spatialdata_table needs a viewer opened on a SpatialData store with "
            "run_viewer_spatialdata. To write any other dataset as SpatialData, use "
            "export_spatialdata(viewer, path)."
        )
    if source.table_name is None:
        raise ValueError("The SpatialData object the viewer opened has no table to write back.")
    return source


def _values_differ(left: pd.Series, right: pd.Series) -> bool:
    from .cell_table import _values_equal

    return not _values_equal(left, right)


def build_table(viewer, *, cell_sets: bool = True, for_spatialdata: bool = True):
    """The stored table extended by the viewer's columns; see :func:`write_spatialdata_table`."""
    import anndata as ad  # type: ignore

    source = _spatialdata_source(viewer)
    stored = source.sdata.tables[source.table_name]
    current = viewer.get_cell_table_adata()
    if current is None or current.n_obs != stored.n_obs:
        raise ValueError(
            "The viewer's cell table no longer has one row per row of the stored table "
            f"({0 if current is None else current.n_obs} vs {stored.n_obs}); it cannot be written back."
        )

    obs = stored.obs.copy()
    added: List[str] = []
    for column in current.obs.columns:
        if column == source.fov_column and column not in stored.obs.columns:
            continue  # UELer's own FOV column; region_key already says the same
        values = current.obs[column]
        if column in obs.columns and not _values_differ(values, obs[column]):
            continue
        obs[column] = values.to_numpy()
        added.append(str(column))

    sets: List[Dict[str, Any]] = []
    if cell_sets:
        frame, sets = cell_set_columns(viewer)
        for column in frame.columns:
            obs[column] = frame[column].to_numpy()
            added.append(str(column))

    renamed: Dict[str, str] = {}
    if for_spatialdata:
        renamed = _rename_columns(obs, keep=[c for c in stored.obs.columns if c not in added])
        added = [next((n for n, o in renamed.items() if o == c), c) for c in added]
    obs = _writable(obs)

    uns = dict(stored.uns)
    if sets:
        uns[CELL_SETS_KEY] = json.dumps(sets)
    if renamed:
        uns[RENAMED_KEY] = json.dumps(renamed)
    table = ad.AnnData(
        X=stored.X,
        obs=obs,
        var=stored.var.copy(),
        obsm=dict(stored.obsm),
        varm=dict(stored.varm),
        obsp=dict(stored.obsp),
        varp=dict(stored.varp),
        layers=dict(stored.layers),
        uns=uns,
    )
    return table, {"columns": added, "cell_sets": sets, "renamed": renamed}


def _tables_on_disk(sdata) -> set:
    try:
        paths = sdata.elements_paths_on_disk()
    except Exception:  # pragma: no cover - older/newer API
        return set()
    return {p.split("/", 1)[1] for p in paths if p.startswith("tables/")}


def write_spatialdata_table(
    viewer,
    *,
    name: Optional[str] = None,
    path: Optional[str | Path] = None,
    cell_sets: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Write the viewer's cell table back into its SpatialData store.

    The new table is the stored one (same ``X``, ``var``, ``obsm``, ``layers``,
    ``obs_names`` and ``region``/``region_key``/``instance_key``) with ``obs``
    extended by every column the viewer added or changed (FlowSOM clusters,
    heatmap meta-clusters, Cell Annotation labels, columns written from a
    selection) and, with *cell_sets*, one boolean column per saved cell set.
    Column names SpatialData would refuse are made safe; ``uns["ueler_renamed_columns"]``
    maps them back.

    Where it goes:

    * by default, a new table element ``<table>_ueler`` in the same
      SpatialData object, also written to its store when the object is backed
      by one. The stored table is not modified;
    * *name* picks the element's name. A name already in use, including the
      original table's, is refused unless *overwrite* is true;
    * *path* ending in ``.h5ad`` or ``.zarr`` writes the table on its own (an
      AnnData file, or a SpatialData store holding only this table) and leaves
      the viewer's store alone.

    Returns a summary: ``table``, ``path``, ``columns`` (written), ``cell_sets``
    (their metadata) and ``renamed``.
    """
    source = _spatialdata_source(viewer)
    sdata = source.sdata
    name = name or f"{source.table_name}_ueler"
    if safe_name(name) != name:
        raise ValueError(f"'{name}' is not a valid SpatialData element name; try '{safe_name(name)}'.")

    if path is not None:
        target = Path(path).expanduser()
        suffix = target.suffix.lower()
        if suffix not in (".h5ad", ".zarr"):
            raise ValueError(f"path must end in .h5ad or .zarr, not '{target.name}'.")
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} exists; pass overwrite=True to replace it.")
        table, summary = build_table(viewer, cell_sets=cell_sets, for_spatialdata=suffix == ".zarr")
        if suffix == ".h5ad":
            table.write_h5ad(target)
        else:
            sd = _require_spatialdata()
            with warnings.catch_warnings():
                # The labels the table annotates stay in the original store; that is the point.
                warnings.filterwarnings("ignore", message="The table is annotating", category=UserWarning)
                sd.SpatialData(tables={name: table}).write(target, overwrite=overwrite)
        logger.info("[SpatialData] wrote table '%s' to %s.", name, target)
        return {"table": name, "path": str(target), **summary}

    exists = name in sdata.tables or name in _tables_on_disk(sdata)
    if exists and not overwrite:
        what = "the table the viewer opened" if name == source.table_name else "an existing table"
        raise FileExistsError(
            f"'{name}' is {what}; pass overwrite=True to replace it, or choose another name."
        )
    table, summary = build_table(viewer, cell_sets=cell_sets)
    store = getattr(sdata, "path", None)
    if store is not None and name in _tables_on_disk(sdata):
        # write_element refuses to overwrite inside the store it reads from;
        # the documented way is delete, then write. The table is in memory.
        sdata.delete_element_from_disk(name)
    sdata.tables[name] = table
    if store is not None:
        sdata.write_element(name)
        logger.info("[SpatialData] wrote table '%s' into %s.", name, store)
    else:
        logger.info("[SpatialData] added table '%s' to the in-memory object.", name)
    return {"table": name, "path": None if store is None else str(store), **summary}


# ---------------------------------------------------------------------------
# Whole-dataset export
# ---------------------------------------------------------------------------
def _scale_factors(shape: Sequence[int], chunk: int) -> List[int]:
    """Factor-2 pyramid steps until the larger side is at most about *chunk*."""
    side = max(int(s) for s in shape)
    steps = int(math.ceil(math.log2(side / chunk))) if side > chunk else 0
    return [2] * steps


def _data_source(viewer):
    return getattr(viewer, "_data_source", None) or getattr(viewer, "data_source", None)


def _frame_index(viewer, fov: str) -> int:
    by_fov = getattr(viewer, "frame_index_by_fov", {}) or {}
    return int(by_fov.get(fov, getattr(viewer, "current_frame_index", 0) or 0))


def _open_channels(viewer, fov: str, channels: Optional[Sequence[str]]):
    """``(names, arrays, close)`` of *fov* at full resolution, read lazily.

    Uses a fresh reader rather than the viewer's caches, so the export leaves
    the viewer's state, downsample factor and memory as they are.
    """
    from .data_loader import (
        OMEFovWrapper,
        load_channel_struct_fov,
        load_one_channel_fov,
    )

    mode = getattr(viewer, "_fov_mode", "folder")
    source = _data_source(viewer)
    wrapper = None
    names: List[str]
    if mode == "ome-tiff":
        path = viewer._ome_tiff_path(fov)
        if path is None:
            raise FileNotFoundError(f"no OME-TIFF file for FOV '{fov}'")
        wrapper = OMEFovWrapper(path, ds_factor=1)
    elif mode == "bia" and source is not None:
        opened = source.open_fov(fov, 1)
        if isinstance(opened, OMEFovWrapper):
            wrapper = opened
        else:
            names = list(opened.keys())
    else:
        struct = load_channel_struct_fov(fov, viewer.base_folder)
        if struct is None:
            raise FileNotFoundError(f"no channel images for FOV '{fov}'")
        names = list(struct.keys())

    if wrapper is not None:
        wrapper.set_downsample_factor(1)
        wrapper.set_frame_index(_frame_index(viewer, fov))
        names = list(wrapper.get_channel_names())

    wanted = [n for n in names if channels is None or n in set(channels)]
    arrays = []
    for channel in wanted:
        if wrapper is not None:
            array = wrapper[channel]
        elif mode == "bia":
            array = source.load_channel(fov, channel, {}, compute_stats=False)
        else:
            array = load_one_channel_fov(fov, viewer.base_folder, {}, (channel,), compute_stats=False)
        arrays.append(array)
    close = getattr(wrapper, "close", None) or (lambda: None)
    return wanted, arrays, close


def _masks(viewer, fov: str) -> Dict[str, Any]:
    from .data_loader import load_masks_for_fov

    if not getattr(viewer, "masks_available", False) or not getattr(viewer, "masks_folder", None):
        return {}
    source = _data_source(viewer)
    if getattr(viewer, "_fov_mode", None) == "bia" and source is not None:
        source.prefetch_masks(fov)
    # Read from disk, not from the viewer's mask cache: the cache may have
    # labels hidden for display, and the export should carry the masks as they are.
    return load_masks_for_fov(fov, viewer.masks_folder, set())


def _map_transforms(viewer) -> Dict[str, Dict[str, Tuple[float, float, float]]]:
    """``{fov: {slide: (pixel_um, x0_um, y0_um)}}`` from the viewer's map descriptors."""
    out: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    for slide_id, descriptor in (getattr(viewer, "_map_descriptors", {}) or {}).items():
        for spec in getattr(descriptor, "fovs", ()):
            width, height = spec.frame_size_px
            if spec.fov_size_um is None or width <= 0 or height <= 0:
                continue
            pixel = float(spec.fov_size_um) / float(width)
            cx, cy = spec.center_um
            out.setdefault(spec.name, {})[str(slide_id)] = (
                pixel,
                cx - pixel * width / 2.0,
                cy - pixel * height / 2.0,
            )
    return out


def _transformations(sd, placements: Mapping[str, Tuple[float, float, float]]):
    from spatialdata.transformations import Identity, Scale, Sequence as Seq, Translation  # type: ignore

    out = {"global": Identity()}
    for slide, (pixel, x0, y0) in placements.items():
        out[safe_name(slide)] = Seq(
            [Scale([pixel, pixel], axes=("y", "x")), Translation([y0, x0], axes=("y", "x"))]
        )
    return out


def _export_table(viewer, fov_elements: Mapping[str, str], label_elements: Mapping[str, Dict[str, str]], cell_sets: bool):
    """The cell table for :func:`export_spatialdata`, and what was dropped."""
    sd = _require_spatialdata()
    from spatialdata.models import TableModel  # type: ignore

    table = getattr(viewer, "cell_table", None)
    if table is None:
        return None, {}
    fov_key, label_key = viewer.fov_key, viewer.label_key
    mask_key = getattr(viewer, "mask_key", None)
    if fov_key not in table.columns:
        logger.warning("[SpatialData] the cell table has no FOV column '%s'; not exported.", fov_key)
        return None, {"table": f"no FOV column '{fov_key}'"}

    adata = viewer.get_cell_table_adata()
    frame = viewer.cell_table
    positions = np.arange(len(frame))
    fovs = frame[fov_key].astype(str).to_numpy()
    keep = np.isin(fovs, list(fov_elements))
    notes: Dict[str, Any] = {}
    if (~keep).any():
        notes["rows_outside_exported_fovs"] = int((~keep).sum())

    regions = {fov: layers[mask_key] for fov, layers in label_elements.items() if mask_key in layers}
    annotate = bool(regions) and label_key in frame.columns
    labels = pd.to_numeric(frame[label_key], errors="coerce") if label_key in frame.columns else None
    if annotate:
        has_region = np.isin(fovs, list(regions))
        has_label = labels.notna().to_numpy()
        if (keep & ~has_region).any():
            notes["rows_without_mask"] = int((keep & ~has_region).sum())
        if (keep & has_region & ~has_label).any():
            notes["rows_without_label"] = int((keep & has_region & ~has_label).sum())
        keep &= has_region & has_label

    rows = positions[keep]
    out = adata[rows].copy()
    if cell_sets:
        sets_frame, sets = cell_set_columns(viewer)
        for column in sets_frame.columns:
            out.obs[column] = sets_frame[column].to_numpy()[rows]
        if sets:
            out.uns[CELL_SETS_KEY] = json.dumps(sets)

    if any(element != fov for fov, element in fov_elements.items()):
        # FOV names SpatialData refused were changed for the image elements; the
        # FOV column follows, so the store reopens with one consistent name per
        # FOV. uns["ueler_fov_names"] keeps the original names.
        out.obs[fov_key] = [fov_elements[f] for f in fovs[rows]]

    x_key, y_key = getattr(viewer, "x_key", None), getattr(viewer, "y_key", None)
    if "spatial" not in out.obsm and x_key in frame.columns and y_key in frame.columns:
        out.obsm["spatial"] = frame[[x_key, y_key]].to_numpy(dtype=float)[rows]

    renamed = _rename_columns(out.obs)
    if renamed:
        out.uns[RENAMED_KEY] = json.dumps(renamed)
    label_column = next((n for n, o in renamed.items() if o == label_key), label_key)
    var_renamed = _rename_columns(out.var)
    if var_renamed:
        notes["renamed_var_columns"] = var_renamed
    for key in [k for k in list(out.uns) if safe_name(k) != k]:
        out.uns[safe_name(key)] = out.uns.pop(key)
    out.obs = _writable(out.obs)
    out.obs_names_make_unique()

    if not annotate:
        return TableModel.parse(out), notes
    region_key = safe_name("region", {str(c).lower() for c in out.obs.columns})
    out.obs[region_key] = pd.Categorical(
        [regions[f] for f in fovs[rows]], categories=sorted(set(regions.values()))
    )
    out.obs[label_column] = labels.to_numpy()[rows].astype(np.int64)
    return (
        TableModel.parse(
            out,
            region=sorted(set(regions.values())),
            region_key=region_key,
            instance_key=label_column,
        ),
        notes,
    )


def export_spatialdata(
    viewer,
    path: str | Path,
    *,
    fovs: Optional[Sequence[str]] = None,
    channels: Optional[Sequence[str]] = None,
    masks: bool = True,
    cell_table: bool = True,
    cell_sets: bool = True,
    chunk: int = 1024,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Write the viewer's dataset into a new SpatialData ``.zarr`` store.

    * **Images:** one image element per FOV with its channels at full
      resolution (``c, y, x``, channel names as ``c``), read lazily and written
      chunk by chunk, dtype kept, chunked ``(1, chunk, chunk)``, with a pyramid
      of factor-2 levels down to about *chunk* pixels.
    * **Masks:** one label element ``<fov>_<mask>`` per mask layer, read from
      disk as they are (labels hidden for display are exported too).
    * **Cell table:** with the plugins' columns and, with *cell_sets*, one
      boolean column per saved cell set; restricted to the exported FOVs and
      annotating the ``<fov>_<Mask key>`` labels (``region_key="region"``,
      ``instance_key`` = the Label key). ``obsm["spatial"]`` is filled from the
      X/Y keys when it is missing.
    * **Map positions:** a FOV placed by a map descriptor also gets a
      transformation to a coordinate system named after its slide, in µm.

    Names SpatialData would refuse are made safe; ``uns["ueler_fov_names"]``
    maps the image elements back to the FOV names. *fovs* and *channels*
    restrict the export. A FOV whose channels differ in size, or a mask that
    does not match its image, is skipped and listed in the returned
    ``skipped``. For a z or t stack, the frame the viewer shows is exported.

    Returns a summary: ``path``, ``images``, ``labels``, ``table_rows``,
    ``skipped`` and ``notes``.
    """
    sd = _require_spatialdata()
    from spatialdata.models import Image2DModel, Labels2DModel  # type: ignore

    from .data_loader import _ensure_dask

    _, da = _ensure_dask()
    target = Path(path).expanduser()
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True to replace it.")

    available = list(getattr(viewer, "available_fovs", []) or [])
    if fovs is not None:
        unknown = [f for f in fovs if f not in available]
        if unknown:
            raise KeyError(f"FOV(s) not in the viewer: {', '.join(map(str, unknown))}.")
        available = [f for f in available if f in set(fovs)]

    placements = _map_transforms(viewer)
    taken: set = set()
    images: Dict[str, Any] = {}
    labels: Dict[str, Any] = {}
    fov_elements: Dict[str, str] = {}
    label_elements: Dict[str, Dict[str, str]] = {}
    skipped: Dict[str, str] = {}

    for fov in available:
        try:
            names, arrays, close = _open_channels(viewer, fov, channels)
        except Exception as exc:
            skipped[fov] = f"could not open: {exc}"
            continue
        try:
            arrays = [a for a in arrays if a is not None]
            if not arrays or len(arrays) != len(names):
                skipped[fov] = "no channel images"
                continue
            shapes = {tuple(np.shape(a))[-2:] for a in arrays}
            if len(shapes) != 1 or any(np.ndim(a) != 2 for a in arrays):
                skipped[fov] = f"channels differ in shape ({sorted(shapes)})"
                continue
            shape = shapes.pop()
            dtype = np.result_type(*[a.dtype for a in arrays])
            stack = da.stack([da.asarray(a).astype(dtype, copy=False) for a in arrays])
            stack = stack.rechunk((1, chunk, chunk))
            element = safe_name(fov, taken)
            transforms = _transformations(sd, placements.get(fov, {}))
            images[element] = Image2DModel.parse(
                stack,
                dims=("c", "y", "x"),
                c_coords=[str(n) for n in names],
                transformations=transforms,
                scale_factors=_scale_factors(shape, chunk) or None,
                chunks=(1, chunk, chunk),
            )
            fov_elements[fov] = element

            if masks:
                for layer, mask in sorted(_masks(viewer, fov).items()):
                    if mask is None:
                        continue
                    if tuple(np.shape(mask)) != shape:
                        skipped[f"{fov}_{layer}"] = (
                            f"mask is {tuple(np.shape(mask))}, image is {shape}"
                        )
                        continue
                    label_name = safe_name(f"{element}_{layer}", taken)
                    lazy = da.asarray(mask)
                    if not np.issubdtype(lazy.dtype, np.integer):
                        lazy = lazy.astype(np.int64)
                    labels[label_name] = Labels2DModel.parse(
                        lazy.rechunk((chunk, chunk)),
                        dims=("y", "x"),
                        transformations=_transformations(sd, placements.get(fov, {})),
                        scale_factors=_scale_factors(shape, chunk) or None,
                        chunks=(chunk, chunk),
                    )
                    label_elements.setdefault(fov, {})[layer] = label_name
        finally:
            try:
                close()
            except Exception:  # pragma: no cover - best effort
                logger.debug("[SpatialData] closing the reader of %s failed.", fov, exc_info=True)

    if not images:
        raise ValueError(
            "Nothing to export: no FOV could be read"
            + (f" ({'; '.join(f'{k}: {v}' for k, v in skipped.items())})" if skipped else "")
            + "."
        )

    tables: Dict[str, Any] = {}
    notes: Dict[str, Any] = {}
    if cell_table:
        table, notes = _export_table(viewer, fov_elements, label_elements, cell_sets)
        if table is not None:
            table.uns[FOV_NAMES_KEY] = json.dumps({e: f for f, e in fov_elements.items()})
            tables["table"] = table

    sdata = sd.SpatialData(images=images, labels=labels, tables=tables)
    sdata.write(target, overwrite=overwrite)
    summary = {
        "path": str(target),
        "images": list(images),
        "labels": list(labels),
        "table_rows": int(tables["table"].n_obs) if tables else 0,
        "skipped": skipped,
        "notes": notes,
    }
    logger.info(
        "[SpatialData] exported %d FOV(s), %d label element(s) and %d table row(s) to %s.",
        len(images),
        len(labels),
        summary["table_rows"],
        target,
    )
    for element, reason in skipped.items():
        logger.warning("[SpatialData] skipped '%s': %s.", element, reason)
    return summary
