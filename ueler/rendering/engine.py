"""Shared rendering engine for viewer, plugins, and exports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple

import math

try:  # pragma: no cover - optional dependency is validated via higher-level tests
    from skimage.segmentation import find_boundaries  # type: ignore
except Exception:  # pragma: no cover - allow environments without skimage
    find_boundaries = None  # type: ignore[assignment]

if find_boundaries is not None:  # pragma: no cover - bootstrap stub detection
    try:
        import sys

        module_name = getattr(find_boundaries, "__module__", None)
        module = sys.modules.get(module_name) if module_name else None
        if module is not None and getattr(module, "__bootstrap_stub__", False):
            find_boundaries = None  # type: ignore[assignment]
        elif isinstance(module_name, str) and module_name.startswith("tests."):
            find_boundaries = None  # type: ignore[assignment]
    except Exception:
        find_boundaries = None  # type: ignore[assignment]

import numpy as np


ColorTuple = Tuple[float, float, float]
Region = Tuple[int, int, int, int]

#: ``reader(channel, source, region_xy, downsample) -> array | None``. Returns
#: ``source[ymin:ymax:d, xmin:xmax:d]`` from somewhere faster than ``source``
#: (see ``ueler.rendering.channel_cache``), or ``None`` to read ``source``.
ChannelReader = Callable[[str, object, Region, int], Optional[np.ndarray]]


def _to_numpy(array) -> np.ndarray:
    """Materialise array-like inputs (NumPy or Dask) as ``float32`` arrays."""
    try:
        materialised = array.compute()
    except AttributeError:
        materialised = np.asarray(array)
    return np.asarray(materialised, dtype=np.float32)


def _slice_and_materialise(array, region: Region, downsample: int) -> np.ndarray:
    ymin, ymax = region[2], region[3]
    xmin, xmax = region[0], region[1]
    y_slice = slice(ymin, ymax, downsample)
    x_slice = slice(xmin, xmax, downsample)
    try:
        sliced = array[y_slice, x_slice]
    except TypeError:  # pragma: no cover - defensive guard for non-sliceable inputs
        sliced = array
    return _to_numpy(sliced)


def _slice_downsampled(array, region_ds: Region) -> np.ndarray:
    ymin, ymax = region_ds[2], region_ds[3]
    xmin, xmax = region_ds[0], region_ds[1]
    y_slice = slice(ymin, ymax)
    x_slice = slice(xmin, xmax)
    try:
        sliced = array[y_slice, x_slice]
    except TypeError:  # pragma: no cover - defensive guard for non-sliceable inputs
        sliced = array
    try:
        return sliced.compute()
    except AttributeError:
        return np.asarray(sliced)


@dataclass(frozen=True)
class ChannelRenderSettings:
    color: ColorTuple
    contrast_min: float
    contrast_max: float


@dataclass(frozen=True)
class AnnotationRenderSettings:
    array: np.ndarray
    colormap: np.ndarray
    alpha: float
    mode: str = "combined"


@dataclass(frozen=True)
class MaskRenderSettings:
    array: np.ndarray
    color: ColorTuple
    alpha: float = 1.0
    mode: str = "fill"
    outline_thickness: int = 1
    downsample_factor: int = 1


@dataclass(frozen=True)
class AnnotationOverlaySnapshot:
    name: str
    alpha: float
    mode: str
    palette: Mapping[str, str]


@dataclass(frozen=True)
class MaskOverlaySnapshot:
    name: str
    color: ColorTuple
    alpha: float = 1.0
    mode: str = "outline"
    outline_thickness: int = 1


@dataclass(frozen=True)
class MaskPainterSnapshot:
    mask_name: str
    identifier: str
    active_classes: Tuple[str, ...]
    class_colors: Mapping[str, str]
    class_visible: Mapping[str, bool]
    class_fill: Mapping[str, bool]
    class_opacity: Mapping[str, int]
    default_color: str
    global_fill: bool = False
    global_fill_opacity: int = 35
    # Fill and border are independent switches (issue #132). ``show_borders`` defaults to True so
    # snapshots written before it existed keep drawing the outlines they always drew.
    show_borders: bool = True
    border_opacity: int = 100
    border_color_mode: str = "mask_type_color"
    border_custom_color: str = "#FFFFFF"
    mask_type_color: str = "#FFFFFF"
    outline_thickness: int = 1
    # Continuous (gradient) coloring — issue #115. Defaults keep existing
    # categorical construction sites valid.
    color_mode: str = "categorical"
    continuous_column: str = ""
    colormap: str = "viridis"
    vmin: float = 0.0
    vmax: float = 1.0
    arcsinh: bool = False
    arcsinh_cofactor: float = 5.0
    continuous_opacity: int = 100
    continuous_fill: bool = True


@dataclass(frozen=True)
class OverlaySnapshot:
    include_annotations: bool
    include_masks: bool
    skip_image_layer: bool = False
    annotation: Optional[AnnotationOverlaySnapshot] = None
    masks: Tuple[MaskOverlaySnapshot, ...] = ()
    mask_painter: Optional[MaskPainterSnapshot] = None


def _infer_region(channel_arrays: Mapping[str, object], selected: Sequence[str]) -> Region:
    # Check if the container itself knows the shape (e.g. OMEFovWrapper)
    if hasattr(channel_arrays, "shape") and hasattr(channel_arrays, "is_ome_tiff"):
        shape = channel_arrays.shape
        if len(shape) >= 2:
            return (0, shape[1], 0, shape[0])

    for channel in selected:
        candidate = channel_arrays.get(channel)
        if candidate is None:
            continue
        shape = getattr(candidate, "shape", None)
        if shape and len(shape) >= 2:
            height, width = int(shape[0]), int(shape[1])
            return (0, width, 0, height)
        # Materialise to infer shape when metadata is missing
        materialised = _to_numpy(candidate)
        return (0, materialised.shape[1], 0, materialised.shape[0])
    raise ValueError("No channel data available to infer region dimensions.")


def _ensure_region_within_bounds(region: Region, bounds: Region) -> Region:
    xmin = max(bounds[0], min(bounds[1], region[0]))
    xmax = max(xmin + 1, min(bounds[1], region[1]))
    ymin = max(bounds[2], min(bounds[3], region[2]))
    ymax = max(ymin + 1, min(bounds[3], region[3]))
    return (xmin, xmax, ymin, ymax)


def _coerce_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric):
        return None
    return numeric


def _normalise_roi_region(
    x_min: Optional[float],
    x_max: Optional[float],
    y_min: Optional[float],
    y_max: Optional[float],
    fallback: Region,
) -> Region:
    if None in (x_min, x_max, y_min, y_max):
        return fallback

    xmin = int(math.floor(min(x_min, x_max)))
    xmax = int(math.ceil(max(x_min, x_max)))
    ymin = int(math.floor(min(y_min, y_max)))
    ymax = int(math.ceil(max(y_min, y_max)))

    if xmax <= xmin:
        xmax = xmin + 1
    if ymax <= ymin:
        ymax = ymin + 1
    return (xmin, xmax, ymin, ymax)


def _resolve_roi_region(roi_definition: Mapping[str, float], fallback: Region) -> Region:
    x_min = _coerce_float(roi_definition.get("x_min"))
    x_max = _coerce_float(roi_definition.get("x_max"))
    y_min = _coerce_float(roi_definition.get("y_min"))
    y_max = _coerce_float(roi_definition.get("y_max"))

    if None not in (x_min, x_max, y_min, y_max):
        return _normalise_roi_region(x_min, x_max, y_min, y_max, fallback)

    x_center = _coerce_float(roi_definition.get("x"))
    y_center = _coerce_float(roi_definition.get("y"))
    width = _coerce_float(roi_definition.get("width"))
    height = _coerce_float(roi_definition.get("height"))

    if None not in (x_center, y_center, width, height) and width > 0 and height > 0:
        half_w = width / 2.0
        half_h = height / 2.0
        return _normalise_roi_region(
            x_center - half_w,
            x_center + half_w,
            y_center - half_h,
            y_center + half_h,
            fallback,
        )

    return fallback


def scale_outline_thickness(thickness: float | int, downsample: int) -> int:
    """Scale a requested outline thickness for the provided downsample factor."""

    try:
        base = float(thickness)
    except (TypeError, ValueError):
        base = 1.0

    if not np.isfinite(base) or base <= 0.0:
        base = 1.0

    try:
        factor = int(downsample)
    except (TypeError, ValueError):
        factor = 1

    factor = max(1, factor)

    scaled = max(1.0, base / factor)
    # round-half-up to avoid Banker's rounding reducing the requested thickness
    return max(1, int(math.floor(scaled + 0.5)))


def thicken_outline(outline_mask: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return outline_mask.astype(bool, copy=False)
    baseline = outline_mask.astype(bool, copy=False)
    return _binary_dilation_4(baseline, iterations)


def _derive_downsampled_region(region: Region, downsample: int) -> Region:
    xmin, xmax, ymin, ymax = region
    xmin_ds = xmin // downsample
    ymin_ds = ymin // downsample

    width = max(1, int(math.ceil(max(0, xmax - xmin) / downsample)))
    height = max(1, int(math.ceil(max(0, ymax - ymin) / downsample)))

    xmax_ds = xmin_ds + width
    ymax_ds = ymin_ds + height
    return (xmin_ds, xmax_ds, ymin_ds, ymax_ds)


def _normalise_color(color: ColorTuple) -> np.ndarray:
    return np.asarray(color, dtype=np.float32).reshape(1, 1, 3)


def _label_boundaries(mask_labels: np.ndarray) -> np.ndarray:
    """Stand-in for ``skimage.segmentation.find_boundaries(mode="inner")``.

    Kept behaviourally identical to skimage: only labelled pixels adjacent to a
    *different* label are outlined. Pixels that merely sit on the array border are
    not boundaries — treating them as such made outlines differ depending on
    whether skimage was importable, and drew a frame around every rendered tile.
    """

    labels = mask_labels.astype(np.int64, copy=False)
    boundaries = np.zeros(labels.shape, dtype=bool)
    if labels.size == 0:
        return boundaries

    interior = labels != 0

    north = np.zeros_like(boundaries)
    north[1:, :] = labels[1:, :] != labels[:-1, :]

    south = np.zeros_like(boundaries)
    south[:-1, :] = labels[:-1, :] != labels[1:, :]

    east = np.zeros_like(boundaries)
    east[:, :-1] = labels[:, :-1] != labels[:, 1:]

    west = np.zeros_like(boundaries)
    west[:, 1:] = labels[:, 1:] != labels[:, :-1]

    boundaries |= (north | south | east | west) & interior

    return boundaries


def _binary_dilation_4(mask_bool: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return mask_bool
    result = mask_bool.astype(bool, copy=False)
    if result.size == 0:
        return result
    for _ in range(iterations):
        expanded = result.copy()
        if result.shape[0] > 1:
            expanded[0, :] |= result[1, :]
            expanded[-1, :] |= result[-2, :]
        if result.shape[1] > 1:
            expanded[:, 0] |= result[:, 1]
            expanded[:, -1] |= result[:, -2]
        if result.shape[0] > 2 and result.shape[1] > 2:
            expanded[1:-1, 1:-1] |= result[:-2, 1:-1]
            expanded[1:-1, 1:-1] |= result[2:, 1:-1]
            expanded[1:-1, 1:-1] |= result[1:-1, :-2]
            expanded[1:-1, 1:-1] |= result[1:-1, 2:]
        result = expanded
    return result


def _resolve_mask_pixels(mask_array: np.ndarray, mask: MaskRenderSettings) -> np.ndarray:
    mode = (mask.mode or "fill").lower()
    if mode == "outline":
        labels = mask_array.astype(np.int64, copy=False)
        baseline = (
            find_boundaries(labels, mode="inner")
            if find_boundaries is not None
            else _label_boundaries(labels)
        )
        thickness = scale_outline_thickness(
            getattr(mask, "outline_thickness", 1),
            getattr(mask, "downsample_factor", 1),
        )
        if thickness > 1:
            baseline = thicken_outline(baseline, thickness - 1)
        return baseline
    if mode == "fill":
        return mask_array.astype(bool, copy=False)
    raise ValueError(f"Unsupported mask render mode: {mask.mode}")


def _blend_mask_pixels(result: np.ndarray, affected: np.ndarray, colour: np.ndarray, alpha: float) -> None:
    if alpha >= 1.0:
        result[affected] = colour
        return
    existing = result[affected]
    result[affected] = (1.0 - alpha) * existing + alpha * colour


def _composite_channels(
    channel_arrays: Mapping[str, object],
    selected_channels: Sequence[str],
    channel_settings: Mapping[str, ChannelRenderSettings],
    region_xy: Region,
    downsample_factor: int,
    canvas_shape: Tuple[int, int],
    region_ds: Optional[Region] = None,
    channel_reader: Optional[ChannelReader] = None,
) -> np.ndarray:
    composite = np.zeros((canvas_shape[0], canvas_shape[1], 3), dtype=np.float32)

    is_ome_tiff = hasattr(channel_arrays, "is_ome_tiff") and channel_arrays.is_ome_tiff

    for channel in selected_channels:
        settings = channel_settings.get(channel)
        if settings is None:
            raise KeyError(f"Missing render settings for channel '{channel}'")

        region_array = None
        if is_ome_tiff and region_ds is not None:
            region_array = _slice_downsampled(channel_arrays[channel], region_ds)
        elif channel_reader is not None:
            region_array = channel_reader(channel, channel_arrays[channel], region_xy, downsample_factor)
        if region_array is None:
            region_array = _slice_and_materialise(channel_arrays[channel], region_xy, downsample_factor)
        
        min_val = float(settings.contrast_min)
        max_val = float(settings.contrast_max)
        if not np.isfinite(min_val):
            min_val = 0.0
        if not np.isfinite(max_val):
            max_val = min_val + 1.0
        scale = max(max_val - min_val, np.finfo(np.float32).eps)

        # float32 throughout, in place. ``uint16 - python float`` promotes to
        # float64, and ``normalised[..., None] * color`` builds an H×W×3
        # temporary per channel; together they made this loop ~9× slower than
        # the arithmetic needs (2048² × 10 channels: ~570 → ~60 ms). The result
        # matches the float64 path to float32 rounding (~2e-7).
        normalised = np.array(region_array, dtype=np.float32, copy=True)
        normalised -= np.float32(min_val)
        normalised *= np.float32(1.0 / scale)
        np.clip(normalised, 0.0, 1.0, out=normalised)

        # Handle potential shape mismatch (e.g. due to rounding differences in downsampling)
        h_reg, w_reg = normalised.shape[:2]
        h_comp, w_comp = composite.shape[:2]
        if h_reg != h_comp or w_reg != w_comp:
            h_common = min(h_reg, h_comp)
            w_common = min(w_reg, w_comp)
            target = composite[:h_common, :w_common]
            normalised = normalised[:h_common, :w_common]
        else:
            target = composite

        # Add the channel into each colour plane it contributes to; a pure
        # red/green/blue marker touches one plane, not three.
        for plane, weight in enumerate(_normalise_color(settings.color).ravel()):
            if weight == 0.0:
                continue
            if weight == 1.0:
                target[..., plane] += normalised
            else:
                target[..., plane] += normalised * weight

    np.clip(composite, 0.0, 1.0, out=composite)
    return composite


def _apply_annotation_overlay(
    composite: np.ndarray,
    annotation: Optional[AnnotationRenderSettings],
    region_ds: Region,
) -> np.ndarray:
    if annotation is None or annotation.mode not in {"annotation", "combined"}:
        return composite

    annotation_region = _slice_downsampled(annotation.array, region_ds)
    if not annotation_region.size:
        return composite

    annotation_int = annotation_region.astype(np.int64, copy=False)
    colormap = np.asarray(annotation.colormap, dtype=np.float32)
    if colormap.ndim != 2 or colormap.shape[1] != 3:
        raise ValueError("annotation colormap must have shape (N, 3)")

    max_index = colormap.shape[0] - 1
    safe_indices = np.clip(annotation_int, 0, max_index)
    overlay_rgb = colormap[safe_indices]
    alpha = float(np.clip(annotation.alpha, 0.0, 1.0))
    blended = (1.0 - alpha) * composite + alpha * overlay_rgb
    return np.clip(blended, 0.0, 1.0)


def _apply_mask_overlays(
    composite: np.ndarray,
    masks: Optional[Iterable[MaskRenderSettings]],
    region_ds: Region,
) -> np.ndarray:
    if not masks:
        return composite

    result = composite.copy()
    for mask in masks:
        mask_region = _slice_downsampled(mask.array, region_ds)
        if mask_region.shape[:2] != composite.shape[:2]:
            raise ValueError(
                "Mask dimensions do not match composite output for the requested region"
            )
        if not np.any(mask_region):
            continue
        affected = _resolve_mask_pixels(mask_region, mask)
        if not np.any(affected):
            continue
        colour = _normalise_color(mask.color)
        alpha = float(np.clip(mask.alpha, 0.0, 1.0))
        _blend_mask_pixels(result, affected, colour, alpha)
    return result


def render_fov_to_array(
    fov_name: str,
    channel_arrays: Mapping[str, object],
    selected_channels: Sequence[str],
    channel_settings: Mapping[str, ChannelRenderSettings],
    *,
    downsample_factor: int,
    region_xy: Optional[Region] = None,
    region_ds: Optional[Region] = None,
    annotation: Optional[AnnotationRenderSettings] = None,
    masks: Optional[Iterable[MaskRenderSettings]] = None,
    skip_image_layer: bool = False,
    channel_reader: Optional[ChannelReader] = None,
) -> np.ndarray:
    if downsample_factor < 1:
        raise ValueError("downsample_factor must be >= 1")

    selected_tuple = tuple(selected_channels)
    missing_channels = [ch for ch in selected_tuple if ch not in channel_arrays]
    if missing_channels:
        raise KeyError(
            f"FOV '{fov_name}' does not provide channels: {', '.join(missing_channels)}"
        )

    if selected_tuple:
        bounds = _infer_region(channel_arrays, selected_tuple)
        region_xy = _ensure_region_within_bounds(region_xy or bounds, bounds)
    elif region_xy is None:
        raise ValueError(
            "region_xy is required when rendering without selected channels"
        )

    region_ds = region_ds or _derive_downsampled_region(region_xy, downsample_factor)

    ymin_ds, ymax_ds = region_ds[2], region_ds[3]
    xmin_ds, xmax_ds = region_ds[0], region_ds[1]
    height = max(1, ymax_ds - ymin_ds)
    width = max(1, xmax_ds - xmin_ds)

    if skip_image_layer or not selected_tuple:
        composite = np.zeros((height, width, 3), dtype=np.float32)
    else:
        composite = _composite_channels(
            channel_arrays,
            selected_tuple,
            channel_settings,
            region_xy,
            downsample_factor,
            (height, width),
            region_ds=region_ds,
            channel_reader=channel_reader,
        )
    composite = _apply_annotation_overlay(composite, annotation, region_ds)
    composite = _apply_mask_overlays(composite, masks, region_ds)
    return composite.astype(np.float32, copy=False)


def _pad_region_to_requested_size(
    array: np.ndarray,
    requested_xy: Region,
    region_ds: Region,
    downsample_factor: int,
    pad_color: ColorTuple,
) -> np.ndarray:
    """Pad a clamped crop back to the size that was originally requested.

    A crop centred near a FOV border is clamped to the available data, so it comes back
    smaller than ``size_px``. Displaying that array at a fixed tile width silently rescales
    it, which makes cells look bigger or smaller than they are (issue #128). Padding restores
    the requested extent, placing the real pixels at the offset the missing rows/columns
    would have occupied so the cell stays put inside the tile.
    """

    full_width = max(1, int(math.ceil((requested_xy[1] - requested_xy[0]) / downsample_factor)))
    full_height = max(1, int(math.ceil((requested_xy[3] - requested_xy[2]) / downsample_factor)))

    height, width = array.shape[:2]
    if height == full_height and width == full_width:
        return array

    # Offsets are derived on the downsampled grid the array itself was sliced on, so the
    # padded seam lands on a whole output pixel.
    col_offset = region_ds[0] - (requested_xy[0] // downsample_factor)
    row_offset = region_ds[2] - (requested_xy[2] // downsample_factor)
    col_offset = int(min(max(col_offset, 0), max(0, full_width - width)))
    row_offset = int(min(max(row_offset, 0), max(0, full_height - height)))

    channels = array.shape[2] if array.ndim == 3 else 1
    colour = np.asarray(pad_color, dtype=np.float32).reshape(-1)
    if colour.size < channels:
        colour = np.resize(colour, channels)
    canvas = np.empty((full_height, full_width, channels), dtype=array.dtype)
    canvas[:, :] = colour[:channels].astype(array.dtype, copy=False)

    rows = min(height, full_height - row_offset)
    cols = min(width, full_width - col_offset)
    if rows > 0 and cols > 0:
        placed = array if array.ndim == 3 else array[..., np.newaxis]
        canvas[row_offset : row_offset + rows, col_offset : col_offset + cols] = placed[:rows, :cols]
    return canvas


def render_crop_to_array(
    fov_name: str,
    channel_arrays: Mapping[str, object],
    selected_channels: Sequence[str],
    channel_settings: Mapping[str, ChannelRenderSettings],
    *,
    center_xy: Tuple[float, float],
    size_px: int,
    downsample_factor: int,
    annotation: Optional[AnnotationRenderSettings] = None,
    masks: Optional[Iterable[MaskRenderSettings]] = None,
    skip_image_layer: bool = False,
    pad_to_size: bool = False,
    pad_color: ColorTuple = (1.0, 1.0, 1.0),
    channel_reader: Optional[ChannelReader] = None,
) -> np.ndarray:
    """Render a square cutout centred on ``center_xy``.

    The region is always clamped to the FOV, so a crop near a border is smaller than
    ``size_px`` unless ``pad_to_size`` is set, in which case the missing strip is filled with
    ``pad_color`` and the output is exactly the requested size. Callers that re-derive the
    clamped region themselves (e.g. batch export overlay registration) must leave
    ``pad_to_size`` off. ``channel_reader`` is passed to :func:`render_fov_to_array`.
    """

    bounds = _infer_region(channel_arrays, selected_channels)
    half_size = max(1, int(size_px) // 2)
    center_x = int(round(center_xy[0]))
    center_y = int(round(center_xy[1]))
    requested_xy = (
        center_x - half_size,
        center_x + half_size,
        center_y - half_size,
        center_y + half_size,
    )
    region_xy = _ensure_region_within_bounds(requested_xy, bounds)
    region_ds = _derive_downsampled_region(region_xy, downsample_factor)
    array = render_fov_to_array(
        fov_name,
        channel_arrays,
        selected_channels,
        channel_settings,
        downsample_factor=downsample_factor,
        region_xy=region_xy,
        region_ds=region_ds,
        annotation=annotation,
        masks=masks,
        skip_image_layer=skip_image_layer,
        channel_reader=channel_reader,
    )
    if not pad_to_size:
        return array
    return _pad_region_to_requested_size(
        array,
        requested_xy,
        region_ds,
        max(1, int(downsample_factor)),
        pad_color,
    )


def render_roi_to_array(
    fov_name: str,
    channel_arrays: Mapping[str, object],
    selected_channels: Sequence[str],
    channel_settings: Mapping[str, ChannelRenderSettings],
    *,
    roi_definition: Mapping[str, float],
    downsample_factor: int,
    annotation: Optional[AnnotationRenderSettings] = None,
    masks: Optional[Iterable[MaskRenderSettings]] = None,
    skip_image_layer: bool = False,
) -> np.ndarray:
    has_bounds = {"x_min", "x_max", "y_min", "y_max"}.issubset(roi_definition)
    has_center = {"x", "y", "width", "height"}.issubset(roi_definition)
    if not has_bounds and not has_center:
        raise ValueError(
            "roi_definition must include either (x_min, x_max, y_min, y_max) or (x, y, width, height)"
        )

    bounds = _infer_region(channel_arrays, selected_channels)
    region_xy = _resolve_roi_region(roi_definition, bounds)
    region_xy = _ensure_region_within_bounds(region_xy, bounds)
    region_ds = _derive_downsampled_region(region_xy, downsample_factor)
    return render_fov_to_array(
        fov_name,
        channel_arrays,
        selected_channels,
        channel_settings,
        downsample_factor=downsample_factor,
        region_xy=region_xy,
        region_ds=region_ds,
        annotation=annotation,
        masks=masks,
        skip_image_layer=skip_image_layer,
    )


# ==============================================================================
# Cell Color Registry
# ==============================================================================
# Global registry for cell-level mask colors set by the mask painter.
# This allows all rendering contexts (main viewer, cell gallery, ROI gallery,
# batch export) to access the same painted color mappings.

# Nested dict: fov -> {mask_id -> color}.  Keyed by FOV for O(1) per-FOV access.
_CELL_COLOR_REGISTRY: dict[str, dict[int, str]] = {}


def set_cell_color(fov: str, mask_id: int, color: str) -> None:
    """Register a color for a specific cell (mask ID) in a specific FOV.
    
    This is typically called by the mask painter plugin when applying colors
    to cell classes. The color mappings are then available to all rendering
    components.
    
    Args:
        fov: The FOV name where the cell resides
        mask_id: The mask/label ID of the cell
        color: The color string (e.g., "#00FFFF" for cyan)
    """
    _CELL_COLOR_REGISTRY.setdefault(fov, {})[mask_id] = color


def set_cell_colors_bulk(entries: dict[str, dict[int, str]]) -> None:
    """Register colors for many cells across multiple FOVs in one call.

    Significantly faster than calling :func:`set_cell_color` in a loop because
    the per-FOV sub-dicts are updated with a single ``dict.update()`` each,
    avoiding per-cell Python overhead.

    Args:
        entries: Mapping of ``fov -> {mask_id -> color}`` pairs to merge into
            the registry.  Existing entries for the same cells are overwritten.
    """
    for fov, colors in entries.items():
        _CELL_COLOR_REGISTRY.setdefault(fov, {}).update(colors)


def get_cell_color(fov: str, mask_id: int) -> Optional[str]:
    """Retrieve the painted color for a specific cell.
    
    Args:
        fov: The FOV name where the cell resides
        mask_id: The mask/label ID of the cell
    
    Returns:
        The color string if one has been set, None otherwise
    """
    return _CELL_COLOR_REGISTRY.get(fov, {}).get(mask_id)


def clear_cell_colors(fov: Optional[str] = None) -> None:
    """Clear painted colors for a specific FOV or all FOVs.
    
    Args:
        fov: If provided, only clear colors for this FOV. If None, clear all colors.
    """
    if fov is None:
        _CELL_COLOR_REGISTRY.clear()
    else:
        _CELL_COLOR_REGISTRY.pop(fov, None)


def get_all_cell_colors_for_fov(fov: str) -> dict[int, str]:
    """Get all painted colors for cells in a specific FOV.
    
    Args:
        fov: The FOV name
    
    Returns:
        Dictionary mapping mask_id -> color for all cells in the FOV
    """
    return dict(_CELL_COLOR_REGISTRY.get(fov, {}))


__all__ = [
    "AnnotationOverlaySnapshot",
    "AnnotationRenderSettings",
    "ChannelRenderSettings",
    "MaskOverlaySnapshot",
    "MaskPainterSnapshot",
    "MaskRenderSettings",
    "OverlaySnapshot",
    "scale_outline_thickness",
    "thicken_outline",
    "render_crop_to_array",
    "render_fov_to_array",
    "render_roi_to_array",
    "set_cell_color",
    "set_cell_colors_bulk",
    "get_cell_color",
    "clear_cell_colors",
    "get_all_cell_colors_for_fov",
]
