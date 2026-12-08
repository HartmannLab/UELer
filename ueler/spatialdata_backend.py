"""Read SpatialData stores and plain OME-Zarr images into the viewer.

This module plugs into the same ``ImageMaskViewer(data_source=...)`` surface
the BioImage Archive loader uses (``ueler/bia_loader.py``):

* every 2D (or 3D) image element becomes one FOV, served by
  :class:`ZarrFovWrapper`, a subclass of :class:`ueler.data_loader.OMEFovWrapper`
  so the viewer's pyramid-level selection and channel access run unchanged;
* every label element that lines up with an image becomes a mask layer of that
  FOV, written once to a flat local cache as ``<fov>_<layer>.tiff`` so
  :func:`ueler.data_loader.load_masks_for_fov` reads it unchanged;
* the table annotating those labels becomes the cell table, through the AnnData
  path of :meth:`ImageMaskViewer.set_cell_table`, with a FOV column derived from
  the table's ``region_key``.

``spatialdata`` (and ``zarr``) are imported lazily, inside functions, so
``import ueler`` keeps working without them. They are installed by the
``spatialdata`` extra, which needs Python 3.12 or newer.
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .data_loader import OMEFovWrapper, _ensure_dask

logger = logging.getLogger(__name__)

__all__ = [
    "ZarrFovWrapper",
    "SpatialDataSource",
    "OMEZarrDataSource",
    "open_spatialdata",
    "resolve_zip",
    "is_spatialdata",
    "is_ome_zarr",
]

_INSTALL_HINT = (
    'SpatialData support needs the optional "spatialdata" extra, which requires '
    'Python 3.12 or newer: pip install "ueler-viewer[spatialdata]"'
)

#: Axes a SpatialData image may carry; ``t`` is not part of the SpatialData models.
_IMAGE_AXES = set("czyx")


def _require_spatialdata():
    try:
        import spatialdata  # type: ignore
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return spatialdata


def _require_zarr():
    try:
        import zarr  # type: ignore
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return zarr


def is_spatialdata(obj: Any) -> bool:
    """``True`` for an in-memory :class:`spatialdata.SpatialData` object.

    Checked by class name so the test does not import ``spatialdata``.
    """
    return any(
        cls.__name__ == "SpatialData" and cls.__module__.startswith("spatialdata")
        for cls in type(obj).__mro__
    )


# ---------------------------------------------------------------------------
# Image wrapper
# ---------------------------------------------------------------------------


def _unique_names(names: Iterable[Any]) -> List[str]:
    """String channel names with duplicates suffixed, so every name maps to one index."""
    out: List[str] = []
    seen: Counter = Counter()
    for raw in names:
        name = str(raw)
        if seen[name]:
            candidate = f"{name}_{seen[name]}"
            while candidate in seen:
                seen[name] += 1
                candidate = f"{name}_{seen[name]}"
            out.append(candidate)
            seen[candidate] += 1
        else:
            out.append(name)
        seen[name] += 1
    return out


class ZarrFovWrapper(OMEFovWrapper):
    """One FOV backed by Zarr-held (Dask) pyramid levels.

    Subclasses :class:`OMEFovWrapper` so the viewer's ``isinstance`` checks,
    level selection (``_select_level``), channel slicing (``_slice_channel``),
    downsample and frame handling, and the dict-like channel access are shared.
    Only construction, level materialisation and closing differ: the levels are
    Dask arrays already, so nothing is read until a channel slice is computed.

    Parameters
    ----------
    levels:
        Pyramid levels, full resolution first. Each is a Dask (or NumPy) array
        whose dimensions follow *axes*.
    axes:
        Dimension names of every level, e.g. ``"cyx"`` or ``("c", "z", "y", "x")``.
        Case-insensitive.
    channel_names:
        One name per entry of the ``c`` axis. Missing or mismatched names fall
        back to ``Channel_<i>``.
    ds_factor:
        Initial downsample factor.
    name:
        A label for logs and ``path``; not opened.
    """

    def __init__(
        self,
        levels: Sequence[Any],
        axes: Sequence[str],
        channel_names: Optional[Sequence[Any]],
        ds_factor: int = 1,
        *,
        name: str = "",
    ):
        # OMEFovWrapper.__init__ opens a TIFF file; set the same state here instead.
        self.path = name
        self.ds_factor = max(1, int(ds_factor) or 1)
        self.is_ome_tiff = True
        self._opener = None
        self._remote_handle = None
        self._tif = None
        self._series = None
        self._series_index = 0
        self._channel_cache = {}
        self._level_specs = []
        self._level_count = 0
        self._closed = False
        self.frame_axis = None
        self.frame_count = 1
        self.current_frame_index = 0

        if not levels:
            raise ValueError(f"No image levels given for '{name}'.")
        axes_str = "".join(str(a) for a in axes).upper()
        if "Y" not in axes_str or "X" not in axes_str:
            raise ValueError(f"Image '{name}' has axes {axes_str!r}; it needs y and x.")
        self.axes = axes_str

        base_shape = tuple(int(d) for d in levels[0].shape)
        base_y = self._axis_size(base_shape, axes_str, "Y") or 1
        for idx, array in enumerate(levels):
            shape = tuple(int(d) for d in array.shape)
            if len(shape) != len(axes_str):
                raise ValueError(
                    f"Level {idx} of '{name}' has shape {shape}, which does not match axes {axes_str!r}."
                )
            level_y = self._axis_size(shape, axes_str, "Y") or base_y
            self._level_specs.append(
                {
                    "level_index": idx,
                    "axes": axes_str,
                    "shape": shape,
                    # From the shape ratio, so a pyramid need not halve per level.
                    "scale": max(1, int(round(base_y / level_y))),
                    "array": array,
                }
            )
        # Keep the levels sorted by resolution; _select_level relies on level 0 being the largest.
        self._level_specs.sort(key=lambda spec: spec["scale"])
        for idx, spec in enumerate(self._level_specs):
            spec["level_index"] = idx
        self._levels_source = [spec["array"] for spec in self._level_specs]
        self._level_count = len(self._level_specs)

        frame_axis, frame_count = self._detect_frame_axis(axes_str, self._level_specs[0]["shape"])
        self.frame_axis = frame_axis
        self.frame_count = max(1, frame_count)

        n_channels = self._infer_channel_count() if "C" in axes_str else 1
        names = list(channel_names) if channel_names is not None else []
        if len(names) != n_channels:
            if names:
                logger.warning(
                    "[ZarrFovWrapper] '%s': %d channel names for %d channels; using Channel_<i>.",
                    name,
                    len(names),
                    n_channels,
                )
            names = [f"Channel_{i}" for i in range(n_channels)]
        self.channel_names = _unique_names(names)
        self._name_to_index = {n: i for i, n in enumerate(self.channel_names)}

    def _get_level_array(self, level: Dict[str, object]):
        array = level.get("array")
        if array is None:
            array = self._levels_source[int(level["level_index"])]
        if not hasattr(array, "dask"):
            _, da = _ensure_dask()
            array = da.from_array(array, chunks="auto")
        level["array"] = array
        return array

    def _slice_channel(self, level: Dict[str, object], channel_idx: int, residual: int):
        arr = self._get_level_array(level)
        if "C" in level["axes"]:
            return super()._slice_channel(level, channel_idx, residual)
        # No channel axis: one channel, so do not index the first axis as one.
        slices = []
        for axis in level["axes"]:
            if axis in ("Y", "X"):
                slices.append(slice(None, None, residual))
            elif axis == self.frame_axis:
                slices.append(self.current_frame_index)
            else:
                slices.append(0)
        return arr[tuple(slices)]

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._channel_cache.clear()
        self._closed = True


def _xarray_levels(element: Any) -> Tuple[List[Any], Tuple[str, ...], Optional[List[Any]]]:
    """Return (dask levels, dims, channel coordinate) of a SpatialData image element.

    *element* is a ``DataArray`` (single scale) or a ``DataTree`` whose children
    ``scale0``, ``scale1``, ... each hold one ``DataArray``.
    """
    if hasattr(element, "children") and element.children:
        arrays = []
        for key in sorted(element.children, key=_scale_order):
            node = element[key]
            variables = list(node.data_vars) if hasattr(node, "data_vars") else []
            if not variables:
                continue
            arrays.append(node[variables[0]])
        if not arrays:
            raise ValueError("Multiscale image element has no levels.")
    else:
        arrays = [element]
    first = arrays[0]
    dims = tuple(str(d) for d in first.dims)
    channels = list(first.coords["c"].values) if "c" in first.coords else None
    return [a.data for a in arrays], dims, channels


def _scale_order(key: str) -> Tuple[int, str]:
    match = re.search(r"(\d+)$", str(key))
    return (int(match.group(1)) if match else 0, str(key))


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------


def _affine_xy(element: Any, coordinate_system: str) -> Optional[np.ndarray]:
    """3x3 (x, y) affine from *element*'s pixels to *coordinate_system*, or ``None``."""
    from spatialdata.transformations import get_transformation  # type: ignore

    try:
        transform = get_transformation(element, to_coordinate_system=coordinate_system)
    except Exception:
        return None
    try:
        return np.asarray(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
            dtype=float,
        )
    except Exception:
        return None


def _coordinate_systems(element: Any) -> List[str]:
    from spatialdata.transformations import get_transformation  # type: ignore

    try:
        return list(get_transformation(element, get_all=True).keys())
    except Exception:
        return []


def _label_to_image_scale(label: Any, image: Any) -> Tuple[Optional[Tuple[float, float]], str]:
    """How many image pixels one label pixel spans, as ``(sy, sx)``.

    Returns ``(None, reason)`` when the two elements share no coordinate system
    or are related by anything other than a pure scale (translation, rotation,
    shear), which phase 1 does not resample.
    """
    shared = [cs for cs in _coordinate_systems(image) if cs in set(_coordinate_systems(label))]
    if not shared:
        return None, "it shares no coordinate system with the image"
    cs = "global" if "global" in shared else shared[0]
    a_img = _affine_xy(image, cs)
    a_lab = _affine_xy(label, cs)
    if a_img is None or a_lab is None:
        return None, f"its transformation to '{cs}' could not be read"
    try:
        rel = np.linalg.inv(a_img) @ a_lab
    except np.linalg.LinAlgError:
        return None, f"the image's transformation to '{cs}' is not invertible"
    if not np.allclose(rel[0, 1], 0) or not np.allclose(rel[1, 0], 0):
        return None, f"it is rotated or sheared relative to the image in '{cs}'"
    if not np.allclose(rel[:2, 2], 0, atol=1e-6):
        return None, f"it is translated relative to the image in '{cs}'"
    sx, sy = float(rel[0, 0]), float(rel[1, 1])
    if sx <= 0 or sy <= 0:
        return None, f"it is flipped relative to the image in '{cs}'"
    return (sy, sx), ""


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------


def _layer_name(label_name: str, image_name: str) -> str:
    """Mask layer name for a label element: its name without what it shares with the image.

    The shared part is the longest common prefix ending in ``_``, so the usual
    namings give one layer name across FOVs: ``fovA_cells`` with image ``fovA``
    gives ``cells``, and ``point16_labels`` with image ``point16_image`` gives
    ``labels``. A label named exactly like its image gives ``labels``.
    """
    if label_name == image_name:
        return "labels"
    probe = image_name + "_"
    cut = 0
    for i, (a, b) in enumerate(zip(label_name, probe)):
        if a != b:
            break
        if a == "_":
            cut = i + 1
    rest = label_name[cut:]
    return rest or label_name


class _ZarrSourceBase:
    """Shared parts of the data-source surface ``ImageMaskViewer`` calls.

    Every FOV is served as a :class:`ZarrFovWrapper`, so ``load_channel`` (used
    only for folder-layout sources) is never reached.
    """

    fov_mode = "ome-tiff"
    has_annotations = False
    annotations_folder = None
    #: The BIA cell-table hooks in ``runner.py`` look for these; this source's
    #: table is attached directly by ``run_viewer_spatialdata`` instead.
    has_cell_table = False
    cell_table_is_parquet = False

    def __init__(self, cache_dir: os.PathLike | str):
        self.cache_dir = Path(cache_dir)
        self._masks_dir = self.cache_dir / "masks_flat"
        # The mask files are a per-session extraction of the store's labels; drop
        # any left by an earlier session so a changed store never shows stale masks.
        if self._masks_dir.is_dir():
            for stale in self._masks_dir.glob("*.tif*"):
                try:
                    stale.unlink()
                except OSError:
                    logger.debug("[SpatialData] could not remove stale mask %s", stale)

    def list_fovs(self) -> List[str]:  # pragma: no cover - overridden
        raise NotImplementedError

    def _build_wrapper(self, fov: str, ds_factor: int) -> ZarrFovWrapper:  # pragma: no cover
        raise NotImplementedError

    def open_fov(self, fov: str, ds_factor: int) -> ZarrFovWrapper:
        return self._build_wrapper(fov, ds_factor)

    def load_channel(self, fov: str, channel: str, channel_max_values, compute_stats: bool = True):
        wrapper = self.open_fov(fov, 1)
        return wrapper[channel]

    @property
    def has_masks(self) -> bool:
        return False

    @property
    def masks_folder(self) -> Optional[str]:
        return str(self._masks_dir) if self.has_masks else None

    def prefetch_masks(self, fov: str) -> None:
        return None

    def prefetch_annotations(self, fov: str) -> None:
        return None


class SpatialDataSource(_ZarrSourceBase):
    """Data source over one :class:`spatialdata.SpatialData` object.

    Parameters
    ----------
    sdata:
        The SpatialData object (in memory or backed by a Zarr store).
    cache_dir:
        Local folder for the flat mask cache (``<cache_dir>/masks_flat``).
    image_elements:
        Restrict the FOVs to these image elements. Default: every image element
        with ``y`` and ``x`` axes.
    table:
        Name of the table element to use as the cell table. Default: the only
        table, or the first table annotating any of the FOVs' label elements.
    """

    def __init__(
        self,
        sdata: Any,
        *,
        cache_dir: os.PathLike | str,
        image_elements: Optional[Sequence[str]] = None,
        table: Optional[str] = None,
    ):
        _require_spatialdata()
        super().__init__(cache_dir)
        self.sdata = sdata
        self.skipped: Dict[str, str] = {}

        names = list(sdata.images.keys())
        if image_elements is not None:
            missing = [n for n in image_elements if n not in names]
            if missing:
                raise KeyError(
                    f"Image element(s) not in the SpatialData object: {', '.join(missing)}. "
                    f"Available: {', '.join(names) or 'none'}."
                )
            names = list(image_elements)
        self._fovs: List[str] = []
        for name in names:
            _, dims, _ = _xarray_levels(sdata.images[name])
            if not set(dims) <= _IMAGE_AXES or "y" not in dims or "x" not in dims:
                self._skip(name, f"image axes {dims} are not supported")
                continue
            self._fovs.append(name)

        # label element -> (fov, mask layer name, (sy, sx) label-to-image scale)
        self.label_map: Dict[str, Tuple[str, str, Tuple[float, float]]] = {}
        #: The FOV column :meth:`cell_table` added to ``obs`` (``None`` before it runs).
        self.fov_column: Optional[str] = None
        self._assign_labels()
        self.table_name = self._choose_table(table)

    # -- discovery ----------------------------------------------------------
    def _skip(self, element: str, reason: str) -> None:
        self.skipped[element] = reason
        logger.warning("[SpatialData] skipping '%s': %s.", element, reason)

    def list_fovs(self) -> List[str]:
        return list(self._fovs)

    def _assign_labels(self) -> None:
        sdata = self.sdata
        fovs = self._fovs
        for label_name in sdata.labels.keys():
            element = sdata.labels[label_name]
            levels, dims, _ = _xarray_levels(element)
            if tuple(dims) != ("y", "x"):
                self._skip(label_name, f"label axes {dims} are not 2D (y, x)")
                continue
            fov = self._fov_for_label(label_name, levels[0].shape)
            if fov is None:
                self._skip(label_name, "it could not be matched to one image element")
                continue
            scale, reason = _label_to_image_scale(element, sdata.images[fov])
            if scale is None:
                self._skip(label_name, reason)
                continue
            self.label_map[label_name] = (fov, _layer_name(label_name, fov), scale)

    def _fov_for_label(self, label_name: str, label_shape: Tuple[int, ...]) -> Optional[str]:
        """Which image a label element belongs to.

        In order: the only image; the image whose name prefixes the label name
        (longest match); the only image with the same coordinate systems and
        y/x shape.
        """
        fovs = self._fovs
        if len(fovs) == 1:
            return fovs[0]
        prefixed = [f for f in fovs if label_name == f or label_name.startswith(f"{f}_")]
        if prefixed:
            return max(prefixed, key=len)
        label_cs = set(_coordinate_systems(self.sdata.labels[label_name]))
        same = []
        for fov in fovs:
            levels, dims, _ = _xarray_levels(self.sdata.images[fov])
            shape = levels[0].shape
            hw = (shape[dims.index("y")], shape[dims.index("x")])
            if tuple(hw) == tuple(label_shape[-2:]) and label_cs & set(
                _coordinate_systems(self.sdata.images[fov])
            ):
                same.append(fov)
        return same[0] if len(same) == 1 else None

    # -- images ---------------------------------------------------------------
    def _build_wrapper(self, fov: str, ds_factor: int) -> ZarrFovWrapper:
        if fov not in self._fovs:
            raise KeyError(f"No image element '{fov}' in the SpatialData object.")
        levels, dims, channels = _xarray_levels(self.sdata.images[fov])
        return ZarrFovWrapper(levels, dims, channels, ds_factor, name=fov)

    # -- masks ----------------------------------------------------------------
    @property
    def has_masks(self) -> bool:
        return bool(self.label_map)

    def mask_layers(self) -> List[str]:
        return sorted({layer for _, layer, _ in self.label_map.values()})

    def prefetch_masks(self, fov: str) -> None:
        """Write this FOV's label elements to ``<cache>/masks_flat/<fov>_<layer>.tiff``.

        Skips files already written, so switching back to a FOV costs nothing.
        A label at a different resolution from its image is resampled to the
        image's full-resolution grid by nearest neighbour.
        """
        from .data_loader import _ensure_tifffile

        tifffile = _ensure_tifffile()
        self._masks_dir.mkdir(parents=True, exist_ok=True)
        image_levels, image_dims, _ = _xarray_levels(self.sdata.images[fov]) if fov in self._fovs else (None, None, None)
        for label_name, (label_fov, layer, (sy, sx)) in self.label_map.items():
            if label_fov != fov:
                continue
            target = self._masks_dir / f"{fov}_{layer}.tiff"
            if target.exists():
                continue
            levels, _, _ = _xarray_levels(self.sdata.labels[label_name])
            data = np.asarray(levels[0])
            if image_levels is not None and not (np.isclose(sy, 1) and np.isclose(sx, 1)):
                shape = image_levels[0].shape
                height, width = shape[image_dims.index("y")], shape[image_dims.index("x")]
                rows = np.clip((np.arange(height) / sy).astype(int), 0, data.shape[0] - 1)
                cols = np.clip((np.arange(width) / sx).astype(int), 0, data.shape[1] - 1)
                data = data[np.ix_(rows, cols)]
            if not np.issubdtype(data.dtype, np.integer):
                data = data.astype(np.int64)
            tmp = target.with_suffix(".tiff.part")
            tifffile.imwrite(tmp, data)
            os.replace(tmp, target)

    # -- table ----------------------------------------------------------------
    def _choose_table(self, table: Optional[str]) -> Optional[str]:
        tables = list(getattr(self.sdata, "tables", {}).keys())
        if table is not None:
            if table not in tables:
                raise KeyError(
                    f"Table '{table}' not in the SpatialData object. Available: {', '.join(tables) or 'none'}."
                )
            return table
        if not tables:
            return None
        for name in tables:
            regions = self._table_regions(name)
            if regions & set(self.label_map):
                return name
        return tables[0] if len(tables) == 1 else None

    def _table_attrs(self, name: str) -> Dict[str, Any]:
        adata = self.sdata.tables[name]
        return dict(adata.uns.get("spatialdata_attrs", {}) or {})

    def _table_regions(self, name: str) -> set:
        region = self._table_attrs(name).get("region")
        if region is None:
            return set()
        if isinstance(region, str):
            return {region}
        return {str(r) for r in region}

    def cell_table(self, fov_column: str = "fov") -> Tuple[Optional[Any], Dict[str, Optional[str]]]:
        """The table prepared for the viewer, and the data-mapping keys to use.

        Returns ``(adata, keys)``. *adata* shares ``X``, ``layers``, ``var`` and
        ``obsm`` with the stored table and has a copy of ``obs`` with one added
        column, *fov_column*, holding each row's FOV (from ``region_key``
        through the label element it names). Rows annotating a label element
        that was skipped get no FOV. *keys* maps ``fov_key``, ``label_key``,
        ``mask_key``, ``x_key`` and ``y_key`` to column or layer names, or
        ``None`` where none fits.

        The stored table is never modified.
        """
        keys: Dict[str, Optional[str]] = dict.fromkeys(
            ("fov_key", "label_key", "mask_key", "x_key", "y_key")
        )
        if self.table_name is None:
            return None, keys
        import anndata as ad  # type: ignore

        source = self.sdata.tables[self.table_name]
        attrs = self._table_attrs(self.table_name)
        region_key = attrs.get("region_key")
        instance_key = attrs.get("instance_key")

        obs = source.obs.copy()
        column = fov_column
        while column in obs.columns and column != region_key:
            column = f"ueler_{column}"
        if region_key and region_key in obs.columns:
            region_to_fov = {name: fov for name, (fov, _, _) in self.label_map.items()}
            derived = obs[region_key].astype(str).map(region_to_fov)
            existing = obs.get(fov_column)
            if (
                existing is not None
                and fov_column != region_key
                and existing.astype(str).equals(derived.astype(str))
            ):
                # The table already says which FOV each row is on, in the same
                # names (a store UELer exported): use it rather than add a copy.
                column = fov_column
            else:
                obs[column] = derived.astype("category")
            layers = Counter(
                self.label_map[r][1]
                for r in obs[region_key].astype(str).unique()
                if r in self.label_map
            )
            if layers:
                keys["mask_key"] = layers.most_common(1)[0][0]
            keys["fov_key"] = column
        elif len(self._fovs) == 1:
            obs[column] = self._fovs[0]
            keys["fov_key"] = column
        if keys["fov_key"] == column and column != region_key and column not in source.obs.columns:
            self.fov_column = column
        if instance_key and instance_key in obs.columns:
            keys["label_key"] = instance_key

        adata = ad.AnnData(
            X=source.X,
            obs=obs,
            var=source.var,
            obsm=dict(source.obsm),
            layers=dict(source.layers),
            uns={k: v for k, v in source.uns.items() if k != "spatialdata_attrs"},
        )
        spatial = adata.obsm.get("spatial") if hasattr(adata.obsm, "get") else None
        if spatial is not None and np.ndim(spatial) == 2 and np.shape(spatial)[1] >= 2:
            # SpatialData stores centroids as (x, y); flatten_anndata names them spatial1, spatial2.
            keys["x_key"], keys["y_key"] = "spatial1", "spatial2"
        return adata, keys


class OMEZarrDataSource(_ZarrSourceBase):
    """Data source over one plain OME-Zarr (OME-NGFF) image: one FOV, no masks or table."""

    def __init__(self, path: os.PathLike | str, *, cache_dir: os.PathLike | str, fov_name: Optional[str] = None):
        super().__init__(cache_dir)
        self.path = str(path)
        self._levels, self._axes, self._channels = read_ome_zarr_levels(self.path)
        stem = Path(self.path.rstrip("/")).name
        for suffix in (".zarr", ".ome"):
            if stem.lower().endswith(suffix):
                stem = stem[: -len(suffix)]
        self.fov_name = fov_name or stem or "image"

    def list_fovs(self) -> List[str]:
        return [self.fov_name]

    def _build_wrapper(self, fov: str, ds_factor: int) -> ZarrFovWrapper:
        if fov != self.fov_name:
            raise KeyError(f"No FOV '{fov}' in {self.path}.")
        return ZarrFovWrapper(self._levels, self._axes, self._channels, ds_factor, name=fov)


# ---------------------------------------------------------------------------
# Plain OME-Zarr
# ---------------------------------------------------------------------------


def _ome_attrs(group: Any) -> Dict[str, Any]:
    attrs = dict(group.attrs)
    # NGFF 0.5 (Zarr v3) nests the metadata under "ome"; 0.4 keeps it at the top.
    return dict(attrs.get("ome", attrs))


def is_ome_zarr(path: os.PathLike | str) -> bool:
    """``True`` when *path* is a Zarr group with OME-NGFF ``multiscales`` metadata."""
    zarr = _require_zarr()
    try:
        group = zarr.open_group(str(path), mode="r")
    except Exception:
        return False
    return "multiscales" in _ome_attrs(group)


def read_ome_zarr_levels(path: os.PathLike | str) -> Tuple[List[Any], Tuple[str, ...], Optional[List[str]]]:
    """Return (Dask levels, axes, channel names) of the first multiscale image at *path*."""
    zarr = _require_zarr()
    _, da = _ensure_dask()
    group = zarr.open_group(str(path), mode="r")
    attrs = _ome_attrs(group)
    multiscales = attrs.get("multiscales")
    if not multiscales:
        raise ValueError(f"{path} has no OME-NGFF 'multiscales' metadata.")
    meta = multiscales[0]
    axes_meta = meta.get("axes") or ["t", "c", "z", "y", "x"][-group[meta["datasets"][0]["path"]].ndim:]
    axes = tuple(a["name"] if isinstance(a, dict) else str(a) for a in axes_meta)
    levels = [da.from_zarr(group[d["path"]]) for d in meta["datasets"]]
    if "t" in axes:
        # The viewer has no time axis for OME-Zarr; show the first time point.
        t_idx = axes.index("t")
        levels = [lvl[(slice(None),) * t_idx + (0,)] for lvl in levels]
        axes = tuple(a for a in axes if a != "t")
    channels = None
    omero = attrs.get("omero") or {}
    if omero.get("channels"):
        channels = [ch.get("label") or f"Channel_{i}" for i, ch in enumerate(omero["channels"])]
    return levels, axes, channels


# ---------------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------------


def open_spatialdata(source: Any) -> Any:
    """Return a SpatialData object for *source*.

    *source* is a SpatialData object (returned as is) or a path or URL that
    :func:`spatialdata.read_zarr` accepts.
    """
    if is_spatialdata(source):
        return source
    sd = _require_spatialdata()
    return sd.read_zarr(str(source) if isinstance(source, Path) else source)


def _is_url(source: str) -> bool:
    return "://" in source and not source.startswith("file://")


def resolve_zip(source: str, workspace: os.PathLike | str) -> str:
    """Return a local ``.zarr`` path for a zipped store (local path or URL).

    The archive is downloaded once to ``<workspace>/downloads`` (for a URL) and
    extracted once to ``<workspace>/extracted/<archive stem>``. The store is the
    extracted folder itself when it holds Zarr metadata, otherwise its only
    ``*.zarr`` subfolder.
    """
    import zipfile

    workspace = Path(workspace)
    name = source.rstrip("/").split("/")[-1].split("?")[0]
    if _is_url(source):
        from .bia_loader import _download

        archive = _download(source, workspace / "downloads" / name)
    else:
        archive = Path(source).expanduser()
        if not archive.is_file():
            raise FileNotFoundError(f"'{archive}' does not exist")
    stem = name[: -len(".zip")] if name.lower().endswith(".zip") else name
    target = workspace / "extracted" / stem
    marker = target / ".ueler_extracted"
    if not marker.exists():
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            root = target.resolve()
            for member in zf.namelist():
                # Refuse members that would land outside the target folder.
                if not (target / member).resolve().is_relative_to(root):
                    raise ValueError(f"Unsafe path in archive {archive}: {member}")
            zf.extractall(target)
        marker.touch()
    return str(_find_zarr_root(target))


def _find_zarr_root(folder: Path) -> Path:
    def is_zarr(p: Path) -> bool:
        return any((p / meta).exists() for meta in ("zarr.json", ".zgroup", ".zattrs"))

    if is_zarr(folder):
        return folder
    candidates = [p for p in folder.rglob("*.zarr") if p.is_dir() and is_zarr(p)]
    top = [p for p in candidates if not any(q != p and q in p.parents for q in candidates)]
    if len(top) == 1:
        return top[0]
    subdirs = [p for p in folder.iterdir() if p.is_dir() and is_zarr(p)]
    if len(subdirs) == 1:
        return subdirs[0]
    raise ValueError(f"Could not find one Zarr store in {folder} (found {len(top) or len(subdirs)}).")
