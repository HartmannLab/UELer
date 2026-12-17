"""Data loading helpers for the UELer viewer package."""

from __future__ import annotations

import glob
import logging
import math
import os
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np

TIFF_PATTERNS: Tuple[str, ...] = ("*.tiff", "*.tif")
_CHUNK_SIZE = (1024, 1024)


logger = logging.getLogger(__name__)


def _list_tiff_files(folder: str) -> List[str]:
    files: List[str] = []
    for pattern in TIFF_PATTERNS:
        files.extend(glob.glob(os.path.join(folder, pattern)))
    files.sort()
    return files


def _ensure_dask():
    try:
        import dask  # type: ignore
        import dask.array as da  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "dask and dask[array] are required to load UELer imagery."
        ) from exc
    return dask, da


def _ensure_imread():
    try:
        from dask_image.imread import imread  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "dask-image is required to read TIFF assets for UELer."
        ) from exc
    return imread


def _ensure_measure():
    try:
        from skimage import measure  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "scikit-image is required to post-process mask rasters for UELer."
        ) from exc
    return measure


def _coerce_float(value, fallback: float | None = None) -> float | None:
    if value is None:
        return fallback
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result


def _previous_channel_record(record, dtype_fallback: float) -> Tuple[float, float]:
    if isinstance(record, dict):
        prev_display = _coerce_float(record.get("display_max"), 0.0) or 0.0
        prev_dtype = _coerce_float(record.get("dtype_max"), dtype_fallback) or dtype_fallback
        return prev_display, prev_dtype
    if record is not None and np.isfinite(record):
        prev_display = float(record)
        return prev_display, max(prev_display, dtype_fallback)
    return 0.0, dtype_fallback


def load_channel_struct_fov(fov_name: str, base_folder: str) -> Dict[str, None] | None:
    fov_path = os.path.join(base_folder, fov_name)
    rescaled_path = os.path.join(fov_path, "rescaled")
    channel_folder = rescaled_path if os.path.isdir(rescaled_path) else fov_path

    tiff_files = _list_tiff_files(channel_folder)
    if not tiff_files:
        logger.warning("No TIFF files found in %s. Skipping %s.", channel_folder, fov_name)
        return None

    channels: Dict[str, None] = {}
    for tiff_file in tiff_files:
        channel_name = os.path.splitext(os.path.basename(tiff_file))[0]
        channels[channel_name] = None
    return channels


def merge_channel_max(channel_name, channel_max_values, display_max, dtype_max):
    if channel_name is None or channel_max_values is None:
        return False

    display_candidate = _coerce_float(display_max)
    if display_candidate is None or not np.isfinite(display_candidate):
        return False

    dtype_candidate = _coerce_float(dtype_max, display_candidate)
    if dtype_candidate is None or not np.isfinite(dtype_candidate):
        dtype_candidate = display_candidate

    prev_display, prev_dtype = _previous_channel_record(channel_max_values.get(channel_name), dtype_candidate)

    new_display = max(prev_display, display_candidate)
    new_dtype = max(prev_dtype, dtype_candidate, new_display)

    if isinstance(channel_max_values.get(channel_name), dict) and (
        new_display == prev_display and new_dtype == prev_dtype
    ):
        return False

    channel_max_values[channel_name] = {
        "display_max": new_display,
        "dtype_max": new_dtype,
    }
    return True


def _build_channel_stat_tasks(channel_image):
    """Return (percentile_task, max_task) as Dask delayed objects without computing."""
    dask, da = _ensure_dask()
    axes = tuple(range(channel_image.ndim))
    try:
        percentile_task = da.nanpercentile(channel_image, 99.9, axis=axes)
    except (ValueError, NotImplementedError):
        percentile_task = da.nanmax(channel_image, axis=axes)
    max_task = da.nanmax(channel_image, axis=axes)
    return percentile_task, max_task


def _channel_stat_values(channel_image) -> Tuple[float, float]:
    """(99.9th percentile, max) of an in-memory channel.

    The same values ``_build_channel_stat_tasks`` computes lazily, for a
    raster that is already decoded. NumPy releases the GIL here, so several
    channels can be reduced in parallel threads.
    """
    data = np.asarray(channel_image)
    if np.issubdtype(data.dtype, np.integer):  # no NaN to skip
        return float(np.percentile(data, 99.9)), float(data.max())
    return float(np.nanpercentile(data, 99.9)), float(np.nanmax(data))


def _apply_channel_stat_values(channel_name, percentile_value, absolute_max, dtype, channel_max_values) -> None:
    """Apply already-computed stat values to channel_max_values (no Dask computation)."""
    if percentile_value is None or np.isnan(percentile_value):
        percentile_value = absolute_max

    if dtype is not None and np.issubdtype(dtype, np.integer):
        dtype_limit = float(np.iinfo(dtype).max)
    elif dtype is not None and np.issubdtype(dtype, np.floating):
        dtype_limit = float(np.finfo(dtype).max)
    else:
        dtype_limit = float(absolute_max) if absolute_max is not None else 65535.0

    display_max = float(np.clip(percentile_value, 0, dtype_limit))
    if not np.isfinite(display_max) or display_max <= 0:
        display_max = float(np.clip(absolute_max, 0, dtype_limit))
        if display_max == 0:
            display_max = min(dtype_limit, 1.0)

    merge_channel_max(channel_name, channel_max_values, display_max, dtype_limit)


def _update_channel_max(channel_name, channel_image, channel_max_values) -> None:
    if channel_image is None:
        return

    dask, da = _ensure_dask()
    percentile_task, max_task = _build_channel_stat_tasks(channel_image)
    percentile_value, absolute_max = dask.compute(percentile_task, max_task)
    _apply_channel_stat_values(
        channel_name, percentile_value, absolute_max,
        getattr(channel_image, "dtype", None), channel_max_values,
    )


def _ensure_channel_folder(base_folder: str, fov_name: str) -> str:
    fov_path = os.path.join(base_folder, fov_name)
    rescaled_path = os.path.join(fov_path, "rescaled")
    return rescaled_path if os.path.isdir(rescaled_path) else fov_path


def load_one_channel_fov(fov_name, base_folder, channel_max_values, requested_channel, compute_stats=True):
    channel_folder = _ensure_channel_folder(base_folder, fov_name)
    tiff_files = _list_tiff_files(channel_folder)
    if not tiff_files:
        logger.warning("No TIFF files found in %s. Skipping %s.", channel_folder, fov_name)
        return None

    imread = _ensure_imread()
    channel_image = None

    for tiff_file in tiff_files:
        channel_name = os.path.splitext(os.path.basename(tiff_file))[0]
        if channel_name not in requested_channel:
            continue

        channel_image = imread(tiff_file)
        if getattr(channel_image, "ndim", 0) == 3 and channel_image.shape[0] == 1:
            channel_image = channel_image[-1, :, :]
        channel_image = channel_image.rechunk(_CHUNK_SIZE)

        if compute_stats:
            _update_channel_max(channel_name, channel_image, channel_max_values)

    return channel_image


def load_images_for_fov(fov_name, base_folder, channel_max_values, requested_channels=None):
    channel_folder = _ensure_channel_folder(base_folder, fov_name)
    tiff_files = _list_tiff_files(channel_folder)
    if not tiff_files:
        logger.warning("No TIFF files found in %s. Skipping %s.", channel_folder, fov_name)
        return None

    imread = _ensure_imread()
    channels: Dict[str, object] = {}

    if requested_channels is None:
        requested_channels = [os.path.splitext(os.path.basename(tiff_files[0]))[0]]

    for tiff_file in tiff_files:
        channel_name = os.path.splitext(os.path.basename(tiff_file))[0]
        channel_image = None
        if channel_name in requested_channels:
            channel_image = imread(tiff_file)
            if getattr(channel_image, "ndim", 0) == 3 and channel_image.shape[0] == 1:
                channel_image = channel_image[-1, :, :]
            channel_image = channel_image.rechunk(_CHUNK_SIZE)
            _update_channel_max(channel_name, channel_image, channel_max_values)
        channels[channel_name] = channel_image

    return channels


MASK_EXTENSIONS = (".tiff", ".tif")

#: Seconds :func:`discover_mask_suffixes` may spend scanning a mask folder.
#: It runs during viewer construction, so the cap is what keeps a slow or
#: very large network directory from making the viewer unopenable (#142).
MASK_DISCOVERY_BUDGET = 2.0


def discover_mask_suffixes(masks_folder, fov_names, *, limit=3, budget=MASK_DISCOVERY_BUDGET):
    """Mask suffixes present in *masks_folder*, derived from filenames alone.

    :func:`load_masks_for_fov` learns the suffixes as a side effect of reading
    the TIFFs, one FOV at a time, so the ``mask_names_set`` it fills is only
    ever as complete as the FOVs already visited -- at startup that is usually
    one and sometimes none.  A dropdown of mask layers needs the list *before*
    that (#142), so this re-derives it from the same ``{fov}_{suffix}.tif[f]``
    convention without opening a single image.

    *limit* caps how many FOV prefixes are recognised: by the convention the
    list is the same for all of them, but scanning more than one still matters
    because an individual FOV may be missing a mask the rest of the set has.

    **One streaming pass, under a deadline.**  This runs inside
    ``ImageMaskViewer.__init__``, where a cohort's mask folder may hold tens of
    thousands of entries on shared network storage.  ``glob`` would materialise
    the whole listing once per FOV; ``os.scandir`` streams it, and the *budget*
    (seconds, ``None`` to disable) is checked as it goes, so a directory too
    slow or too large to finish yields whatever was found rather than stalling
    the constructor.  Discovery is an optimisation -- the dropdown falls back to
    the suffixes ``mask_names_set`` accumulates -- so giving up early is always
    preferable to making the viewer unopenable.
    """
    if not masks_folder:
        return []
    prefixes = []
    for fov_name in fov_names or ():
        if limit is not None and len(prefixes) >= limit:
            break
        name = str(fov_name)
        if name:
            prefixes.append(name + "_")
    if not prefixes:
        return []

    deadline = (time.monotonic() + budget) if budget else None
    suffixes = set()
    scanned = 0
    try:
        with os.scandir(str(masks_folder)) as entries:
            for scanned, entry in enumerate(entries, start=1):
                # Checking the clock every entry would cost more than the match;
                # every 512 bounds the overrun to a fraction of a directory.
                if deadline is not None and scanned % 512 == 0 and time.monotonic() > deadline:
                    logger.debug(
                        "[masks] suffix discovery gave up after %d entries in %s; "
                        "using the %d suffix(es) found so far.",
                        scanned, masks_folder, len(suffixes),
                    )
                    break
                stem, extension = os.path.splitext(entry.name)
                if extension.lower() not in MASK_EXTENSIONS:
                    continue
                for prefix in prefixes:
                    if stem.startswith(prefix) and len(stem) > len(prefix):
                        suffixes.add(stem[len(prefix):])
                        break
    except OSError:
        # A missing folder, a path that is not a directory, or an unreadable
        # mount: all of them mean "no suffixes to offer", never an error.
        logger.debug("[masks] could not scan %s for mask suffixes.", masks_folder, exc_info=True)
        return []
    return sorted(suffixes)


def _squeeze_to_2d(array):
    """Drop leading and trailing size-1 axes until a single-plane image is 2-D.

    ``dask_image.imread`` puts a page axis in front of every TIFF, so a label
    image saved as ``(H, W)`` reads as ``(1, H, W)``, one saved as ``(H, W, 1)``
    reads as ``(1, H, W, 1)``, and a one-plane stack ``(1, H, W)`` reads as
    ``(1, 1, H, W)``. Only singleton axes at either end are removed, so a
    genuine multi-plane image keeps its shape and is reported by the caller.
    """
    while getattr(array, "ndim", 0) > 2 and array.shape[0] == 1:
        array = array[0]
    while getattr(array, "ndim", 0) > 2 and array.shape[-1] == 1:
        array = array[..., 0]
    return array


def load_masks_for_fov(fov_name, masks_folder, mask_names_set):
    measure = _ensure_measure()
    mask_dict: Dict[str, object] = {}

    pattern = os.path.join(masks_folder, f"{fov_name}_*")
    mask_files: List[str] = []
    for ext in (".tiff", ".tif"):
        mask_files.extend(glob.glob(pattern + ext))

    imread = _ensure_imread()

    for mask_file in mask_files:
        filename = os.path.basename(mask_file)
        name_without_ext = os.path.splitext(filename)[0]

        prefix = f"{fov_name}_"
        if not name_without_ext.startswith(prefix):
            continue
        mask_name = name_without_ext[len(prefix):]

        mask_image = _squeeze_to_2d(imread(mask_file))
        if getattr(mask_image, "ndim", 0) != 2:
            logger.warning(
                "Mask '%s' in FOV '%s' has unexpected dimensions %s.", mask_name, fov_name, mask_image.shape
            )

        mask_dtype = getattr(mask_image, "dtype", None)
        needs_label = mask_dtype is not None and (
            np.issubdtype(mask_dtype, np.bool_)
            or (
                np.issubdtype(mask_dtype, np.unsignedinteger)
                and np.iinfo(mask_dtype).max == 1
            )
        )
        if needs_label:
            # measure.label requires a full numpy array (global connected-components).
            # Wrap as a dask.delayed so the TIFF read + labeling only happens on
            # .compute(), keeping the cache footprint near zero between renders.
            _dask, _da = _ensure_dask()
            shape = mask_image.shape
            delayed_labeled = _dask.delayed(measure.label)(mask_image)
            mask_image = _da.from_delayed(delayed_labeled, shape=shape, dtype=np.int64)
        mask_image = mask_image.rechunk(_CHUNK_SIZE)

        mask_dict[mask_name] = mask_image
        mask_names_set.add(mask_name)

    return mask_dict


def load_annotations_for_fov(fov_name, annotations_folder, annotation_names_set):
    """``{name: array}`` from ``<folder>/<fov>_<name>.tif(f)`` files.

    *annotations_folder* is one folder or a sequence of folders; when the same
    name is found in several, the first folder wins and the others are skipped.
    """
    annotation_dict: Dict[str, object] = {}

    if isinstance(annotations_folder, (str, os.PathLike)) or annotations_folder is None:
        folders = [annotations_folder]
    else:
        folders = list(annotations_folder)
    folders = [str(f) for f in folders if f and os.path.isdir(str(f))]
    if not folders:
        return annotation_dict

    imread = _ensure_imread()

    annotation_files: List[str] = []
    for folder in folders:
        pattern = os.path.join(folder, f"{fov_name}_*")
        for ext in (".tiff", ".tif"):
            annotation_files.extend(sorted(glob.glob(pattern + ext)))

    for annotation_file in annotation_files:
        filename = os.path.basename(annotation_file)
        stem, _ = os.path.splitext(filename)
        prefix = f"{fov_name}_"
        if not stem.startswith(prefix):
            continue
        annotation_name = stem[len(prefix):]
        if annotation_name in annotation_dict:
            logger.warning(
                "Annotation '%s' of FOV '%s' exists in more than one folder; using the first, ignoring %s.",
                annotation_name, fov_name, annotation_file,
            )
            continue
        array = _squeeze_to_2d(imread(annotation_file))
        if getattr(array, "ndim", 0) != 2:
            logger.warning(
                "Annotation '%s' in FOV '%s' has unexpected dimensions %s.", annotation_name, fov_name, array.shape
            )

        if not np.issubdtype(getattr(array, "dtype", np.int32), np.integer):
            array = array.astype(np.int32)

        annotation_dict[annotation_name] = array
        annotation_names_set.add(annotation_name)

    return annotation_dict


def _ensure_tifffile():
    try:
        import tifffile  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "tifffile is required to read OME-TIFF metadata for UELer."
        ) from exc
    return tifffile


def extract_ome_channel_names(path: str, opener=None) -> List[str]:
    tifffile = _ensure_tifffile()
    try:
        if opener is not None:
            with opener(path) as handle:
                with tifffile.TiffFile(handle) as tif:
                    xml_str = tif.ome_metadata
        else:
            with tifffile.TiffFile(path) as tif:
                xml_str = tif.ome_metadata
    except Exception:
        return []

    if not xml_str:
        return []

    try:
        root = ET.fromstring(xml_str)
        # Try standard OME namespace
        ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
        channels = root.findall(".//ome:Channel", ns)
        if not channels:
             # Try without namespace or older
             channels = [elem for elem in root.iter() if elem.tag.endswith("Channel")]
        
        channel_names = []
        for i, ch in enumerate(channels):
            name = ch.attrib.get("Name")
            if not name:
                name = ch.attrib.get("ID", f"Channel_{i}")
            channel_names.append(name)
        return channel_names
    except Exception:
        return []


def open_ome_tiff_as_dask(path: str):
    imread = _ensure_imread()
    return imread(path)


def find_ome_tiff_files(base_folder: str) -> List[str]:
    """Return TIFF files in base_folder that contain OME metadata.

    Matches conventional `.ome.tif(f)` names first, then inspects other `.tif(f)`
    files via `tifffile` to see if they advertise OME metadata. Files are
    returned as absolute paths, sorted for stable ordering.
    """

    tifffile = _ensure_tifffile()
    seen = set()
    ome_paths: List[str] = []

    patterns = ("*.ome.tif", "*.ome.tiff", "*.tif", "*.tiff")
    for pattern in patterns:
        for path in glob.glob(os.path.join(base_folder, pattern)):
            if os.path.isdir(path):
                continue
            if path in seen:
                continue

            # Treat standard OME suffixes as OME without extra I/O.
            if pattern.startswith("*.ome"):
                ome_paths.append(path)
                seen.add(path)
                continue

            try:
                with tifffile.TiffFile(path) as tif:
                    if getattr(tif, "is_ome", False):
                        ome_paths.append(path)
                        seen.add(path)
                        continue
                    ome_xml = getattr(tif, "ome_metadata", None)
                    if ome_xml:
                        ome_paths.append(path)
                        seen.add(path)
                        continue
            except Exception:
                # Non-OME or unreadable; ignore silently to avoid blocking other files.
                continue

    ome_paths.sort()
    return ome_paths


class OMEFovWrapper:
    def __init__(self, path: str, ds_factor: int, opener=None):
        self.path = path
        self.ds_factor = max(1, int(ds_factor) or 1)
        self.is_ome_tiff = True
        # ``opener`` yields a seekable file-like object for remote paths (issue
        # #110 BIA streaming). When set, tifffile reads over that handle instead
        # of a local path, enabling HTTP byte-range access to the pyramid.
        self._opener = opener
        self._remote_handle = None
        self._channel_cache: Dict[Tuple[str, int, int], object] = {}
        self._level_specs: List[Dict[str, object]] = []
        self._level_count = 0
        self._series_index = 0
        self._closed = False
        self.axes: str = ""
        self.frame_axis: Optional[str] = None
        self.frame_count: int = 1
        self.current_frame_index: int = 0

        tifffile = _ensure_tifffile()
        self._tif = None
        self._series = None
        open_errors: List[BaseException] = []

        for attempt in ({}, {"is_ome": False}):
            tif = None
            handle = None
            try:
                if self._opener is not None:
                    handle = self._opener(path)
                    tif = tifffile.TiffFile(handle, **attempt)
                else:
                    tif = tifffile.TiffFile(path, **attempt)
                series = tif.series[self._series_index]
                self._tif = tif
                self._series = series
                self._remote_handle = handle
                if attempt:
                    logger.warning(
                        "[OMEFovWrapper] falling back to non-OME series parsing for %s after error: %s",
                        path,
                        open_errors[0] if open_errors else "",
                    )
                break
            except RuntimeError as exc:
                open_errors.append(exc)
                if tif is not None:
                    try:
                        tif.close()
                    except Exception:
                        pass
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass
                # Retry without OME parsing when keyframe metadata is incompatible
                if "incompatible keyframe" in str(exc):
                    continue
                raise

        if self._series is None or self._tif is None:
            last_error = open_errors[-1] if open_errors else RuntimeError(
                f"Failed to open OME series for {path}"
            )
            raise last_error
        self._init_levels()

        self.channel_names = extract_ome_channel_names(path, opener=self._opener)
        n_channels = self._infer_channel_count()
        if not self.channel_names or len(self.channel_names) != n_channels:
            self.channel_names = [f"Channel_{i}" for i in range(n_channels)]
        elif len(self.channel_names) > n_channels:
            self.channel_names = self.channel_names[:n_channels]
        elif len(self.channel_names) < n_channels:
            self.channel_names.extend(
                f"Channel_{i}" for i in range(len(self.channel_names), n_channels)
            )

        self._name_to_index = {name: idx for idx, name in enumerate(self.channel_names)}

    def _init_levels(self) -> None:
        levels = list(getattr(self._series, "levels", ()))
        if not levels:
            levels = [self._series]
        base_axes = getattr(levels[0], "axes", getattr(self._series, "axes", ""))
        base_shape = getattr(levels[0], "shape", self._series.shape)
        base_y = self._axis_size(base_shape, base_axes, "Y") or 1
        self.axes = base_axes or ""

        for idx, level in enumerate(levels):
            axes = getattr(level, "axes", base_axes)
            shape = tuple(int(dim) for dim in getattr(level, "shape", base_shape))
            level_y = self._axis_size(shape, axes, "Y") or base_y
            scale = max(1, int(round(base_y / level_y)))
            self._level_specs.append(
                {
                    "level_index": idx,
                    "axes": axes,
                    "shape": shape,
                    "scale": scale,
                    "array": None,
                }
            )

        self._level_count = len(self._level_specs)
        frame_axis, frame_count = self._detect_frame_axis(base_axes, base_shape)
        self.frame_axis = frame_axis
        self.frame_count = max(1, frame_count)

    @staticmethod
    def _axis_size(shape: Tuple[int, ...], axes: str, label: str) -> Optional[int]:
        try:
            idx = axes.index(label)
        except ValueError:
            return None
        return int(shape[idx]) if 0 <= idx < len(shape) else None

    def _infer_channel_count(self) -> int:
        if not self._level_specs:
            return 1
        axes = self._level_specs[0]["axes"]
        shape = self._level_specs[0]["shape"]
        idx = self._axis_index(axes, "C")
        if idx is not None:
            return int(shape[idx])
        if len(shape) == 2:
            return 1
        return int(shape[0])

    @staticmethod
    def _axis_index(axes: str, label: str) -> Optional[int]:
        try:
            return axes.index(label)
        except ValueError:
            return None

    def _detect_frame_axis(self, axes: str, shape: Tuple[int, ...]) -> Tuple[Optional[str], int]:
        for candidate in ("T", "Z", "S"):
            idx = self._axis_index(axes, candidate)
            if idx is not None:
                size = self._axis_size(shape, axes, candidate)
                return candidate, int(size or 0)
        return None, 1

    @property
    def shape(self) -> Tuple[int, int]:
        if not self._level_specs:
            return (0, 0)
        level0 = self._level_specs[0]
        shape = level0["shape"]
        axes = level0["axes"]

        y_idx = self._axis_index(axes, "Y")
        x_idx = self._axis_index(axes, "X")

        # Fallback if axes not found (assume Y, X order if 2D, or similar)
        if y_idx is None:
            y_idx = 0 if len(shape) >= 2 else 0
        if x_idx is None:
            x_idx = 1 if len(shape) >= 2 else 0

        h = int(shape[y_idx]) if y_idx < len(shape) else 0
        w = int(shape[x_idx]) if x_idx < len(shape) else 0
        return (h, w)

    @property
    def metadata(self) -> Dict[str, object]:
        return {
            "axes": self.axes,
            "channel_names": list(self.channel_names),
            "frame_axis": self.frame_axis,
            "frame_count": self.frame_count,
            "shape": self.shape,
        }

    def get_channel_names(self) -> List[str]:
        return self.channel_names

    def set_downsample_factor(self, ds_factor: int) -> None:
        ds = max(1, int(ds_factor) or 1)
        if ds != self.ds_factor:
            self.ds_factor = ds
            self._channel_cache.clear()

    def set_frame_index(self, frame_index: int) -> None:
        if self.frame_axis is None:
            return
        try:
            idx = int(frame_index)
        except (TypeError, ValueError):
            idx = 0
        idx = max(0, min(idx, max(0, self.frame_count - 1)))
        if idx != self.current_frame_index:
            self.current_frame_index = idx
            self._channel_cache.clear()

    def _select_level(self, ds_factor: int) -> Tuple[Dict[str, object], int]:
        ds = max(1, int(ds_factor) or 1)
        
        # Helper to get dimensions
        def get_dims(level):
            shape = level["shape"]
            axes = level["axes"]
            h = self._axis_size(shape, axes, "Y")
            w = self._axis_size(shape, axes, "X")
            # Fallback if axes missing
            if h is None: h = shape[0] if len(shape) >= 2 else 1
            if w is None: w = shape[1] if len(shape) >= 2 else 1
            return h, w

        base_level = self._level_specs[0]
        base_h, base_w = get_dims(base_level)
        
        expected_h = max(1, base_h // ds)
        expected_w = max(1, base_w // ds)

        candidates = sorted(self._level_specs, key=lambda l: l["scale"], reverse=True)

        for level in candidates:
            level_scale = max(1, int(level.get("scale", 1)))
            residual = max(1, int(math.ceil(ds / level_scale)))
            h, w = get_dims(level)
            actual_h = math.ceil(h / residual)
            actual_w = math.ceil(w / residual)

            if actual_h >= expected_h and actual_w >= expected_w:
                return level, residual

        return base_level, ds

    def _get_level_array(self, level: Dict[str, object]):
        cached = level.get("array")
        if cached is not None:
            return cached
        _, da = _ensure_dask()
        level_param = level["level_index"] if self._level_count > 1 else None
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[OMEFovWrapper] materializing pyramid level %s (scale=%s) for %s",
                level.get("level_index"),
                level.get("scale"),
                self.path,
            )
        store = self._series.aszarr(level=level_param)
        array = da.from_zarr(store)
        level["array"] = array
        return array

    def _slice_channel(self, level: Dict[str, object], channel_idx: int, residual: int):
        arr = self._get_level_array(level)
        axes = level["axes"]
        slices = []
        for axis in axes:
            if axis == "C":
                slices.append(channel_idx)
            elif axis == "Y":
                slices.append(slice(None, None, residual))
            elif axis == "X":
                slices.append(slice(None, None, residual))
            elif axis in {"Z", "T", "S"}:
                if axis == self.frame_axis:
                    slices.append(self.current_frame_index)
                else:
                    slices.append(0)
            else:
                slices.append(slice(None))

        if "C" not in axes and arr.ndim >= 3:
            slices[0] = channel_idx

        return arr[tuple(slices)]

    def close(self) -> None:
        if self._closed:
            return
        self._channel_cache.clear()
        for level in self._level_specs:
            level["array"] = None
        try:
            self._tif.close()
        except Exception:
            pass
        if self._remote_handle is not None:
            try:
                self._remote_handle.close()
            except Exception:
                pass
            self._remote_handle = None
        self._closed = True

    def __del__(self):
        self.close()

    def get(self, key, default=None):
        if key in self._name_to_index:
            return self[key]
        return default

    def keys(self):
        return self.channel_names

    def __getitem__(self, channel_name: str):
        if channel_name not in self._name_to_index:
            return None

        frame_idx = self.current_frame_index if self.frame_axis is not None else 0
        cache_key = (channel_name, self.ds_factor, frame_idx)
        cached = self._channel_cache.get(cache_key)
        if cached is not None:
            return cached

        level, residual = self._select_level(self.ds_factor)
        idx = self._name_to_index[channel_name]
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[OMEFovWrapper] slicing channel %s (ds=%s, level_scale=%s) for %s",
                channel_name,
                self.ds_factor,
                level.get("scale"),
                self.path,
            )
        sliced = self._slice_channel(level, idx, residual)
        self._channel_cache[cache_key] = sliced
        return sliced

    def values(self):
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[OMEFovWrapper] values() requested for %s (%d channels); this may materialize arrays",
                self.path,
                len(self.channel_names),
            )
        return [self[name] for name in self.channel_names]

    def items(self):
        return [(name, self[name]) for name in self.channel_names]

    def __contains__(self, key):
        return key in self._name_to_index

