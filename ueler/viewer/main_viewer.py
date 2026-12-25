# viewer.py

import contextlib
import logging
import html as html_lib
import math
import os
import glob
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.text import Annotation
import cv2
from collections import OrderedDict
from types import SimpleNamespace
from ipywidgets import IntText, Output, Dropdown, FloatSlider, Checkbox, Button, HTML, VBox, HBox, Layout, Widget
from ueler.viewer.untabled_labels import (
    HIDE as UNTABLED_HIDE,
    KEEP as UNTABLED_KEEP,
    MAX_CHECK_PIXELS as UNTABLED_MAX_PIXELS,
    UntabledLabelsNotice,
    keep_only_labels,
    untabled_summary,
)
from IPython.display import display
import pandas as pd
# Import modules
from ueler import cell_table as cell_table_utils
from ueler import cell_table_source
from ueler.viewer.decorators import update_status_bar
from ueler.constants import PREDEFINED_COLORS, DOWNSAMPLE_FACTORS, DOWNSAMPLE_MAX_DIMENSION, UICOMPNENTS_SKIP, DEFAULT_MASK_COLOR, SELECTION_COLOR
from ueler.data_loader import (
    load_annotations_for_fov,
    load_channel_struct_fov,
    load_images_for_fov,
    load_masks_for_fov,
    load_one_channel_fov,
    discover_mask_suffixes,
    merge_channel_max,
    OMEFovWrapper,
    find_ome_tiff_files,
    _build_channel_stat_tasks,
    _apply_channel_stat_values,
    _channel_stat_values,
)
from ueler.image_utils import (
    calculate_downsample_factor,
    generate_edges,
    get_axis_limits_with_padding,
    select_downsample_factor,
)
from ueler.viewer.images import load_asset_bytes
from ueler.viewer.scale_bar import compute_scale_bar_spec, effective_pixel_size_nm
from .ui_components import create_widgets, display_ui, update_wide_plugin_panel
from .roi_manager import ROIManager
from .settings_paths import resolve_settings_root
from ueler.viewer.plugin.roi_manager_plugin import ROIManagerPlugin
import json

from .image_display import DRAG_PREVIEW_PX, ImageDisplay, adopt_current_view, canvas_is_interactive
from .selection import SelectionHub
from .selection_style import SelectionStyle, paint_selection
from .frame_encoding import available_frame_formats, install_frame_encoder
from .ipympl_guard import install_canvas_message_guard
from .widget_frontend_check import warn_about_widget_frontend
from .confirm_dialog import confirm_via, escape_name

#: Fill colour of the pixel highlight (the pixels of a selected SOM node).
PIXEL_HIGHLIGHT_COLOR = "#ffd400"
from .data_mapping import (
    CELL_TABLE_FIELDS,
    MASK_FIELD,
    apply_batch_key_options,
    apply_options,
    column_options,
    default_markers,
    marker_options,
)
from .widget_restore import restore_widget_value, restore_widget_values
from .setup_dialog import (
    build_setup_steps,
    load_seen_steps,
    record_seen_steps,
    setup_state_path,
)
import importlib
from ueler.viewer.plugin.plugin_base import PluginBase
from ueler.viewer.annotation_palette_editor import AnnotationPaletteEditor
from ueler.viewer.color_palettes import (
    DEFAULT_COLOR,
    apply_color_defaults,
    build_discrete_colormap,
    merge_palette_updates,
    normalize_hex_color,
)
from ueler.viewer.mask_color_overlay import apply_registry_colors, collect_mask_regions
from ueler.rendering.channel_cache import ChannelLevelCache
from ueler.rendering import (
    AnnotationOverlaySnapshot,
    AnnotationRenderSettings,
    ChannelRenderSettings,
    MaskOverlaySnapshot,
    MaskPainterSnapshot,
    MaskRenderSettings,
    OverlaySnapshot,
    render_fov_to_array,
)
from ueler.export.job import Job, JobItem
# viewer/main_viewer.py

from ueler.viewer.palette_store import (
    PaletteStoreError,
    load_registry as load_palette_registry,
    read_palette_file,
    resolve_palette_path,
    save_registry as save_palette_registry,
    write_palette_file,
)
from ueler.viewer.map_descriptor_loader import MapDescriptorLoader, SlideDescriptor
from .tooltip_utils import resolve_cell_record
from .virtual_map_layer import MapPixelHit, VirtualMapLayer

from weakref import WeakKeyDictionary

from skimage.io import imsave
from skimage.segmentation import find_boundaries
from ueler.rendering.engine import scale_outline_thickness, thicken_outline, get_all_cell_colors_for_fov
# from dask.distributed import LocalCluster, Client

# # Create a LocalCluster with a memory limit of 4 GB per worker
# cluster = LocalCluster(memory_limit='8GB')

# # Connect to the cluster
# client = Client(cluster)

# main_viewer.py

__all__ = ["ImageMaskViewer"]


logger = logging.getLogger(__name__)


ANNOTATION_PALETTE_FILE_SUFFIX = ".pixelannotations.json"
ANNOTATION_PALETTE_VERSION = "1.0.0"
ANNOTATION_REGISTRY_FILENAME = "pixel_annotation_sets_index.json"
ANNOTATION_PALETTE_FOLDER_NAME = "pixel_annotation_palettes"

MAP_DESCRIPTOR_RELATIVE_PATH = Path("maps")
_MAP_MODE_FLAG = os.getenv("ENABLE_MAP_MODE", "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MapCellPosition:
    """Stitched-map coordinates for a single cell."""

    x_px: float
    y_px: float
    pixel_scale: float


@dataclass(frozen=True)
class MapPixelLocalization:
    """Reverse map lookup describing the owning FOV for a map pixel."""

    map_id: str
    fov_name: str
    local_x_px: float
    local_y_px: float
    pixel_scale: float


@dataclass(frozen=True)
class MaskHit:
    """Mask lookup result for hover/click interactions."""

    fov_name: str
    mask_name: str
    mask_id: int
    local_x_px: float
    local_y_px: float
    map_id: Optional[str] = None
    cell_record: Optional[pd.Series] = None


def _unique_annotation_values(array):
    """Return the sorted unique values from an annotation array."""
    try:
        data = array.compute()
    except AttributeError:
        data = np.asarray(array)
    except Exception:
        return np.array([], dtype=np.int32)

    try:
        values = np.unique(np.asarray(data))
    except Exception:
        return np.array([], dtype=np.int32)

    finite_values = values[np.isfinite(values)] if np.issubdtype(values.dtype, np.inexact) else values
    if finite_values.size == 0:
        return np.array([], dtype=np.int32)
    return finite_values.astype(np.int32, copy=False)


def _channel_color_dropdown_layout(color_options: Optional[Sequence[str]] = None) -> Layout:
    """Content-driven compact color dropdown sizing for per-channel header rows."""
    options = [str(opt) for opt in (color_options or ())]
    longest = max((len(opt) for opt in options), default=8)
    width_ch = min(14, max(7, longest + 1))
    width = f'{width_ch}ch'
    return Layout(
        width=width,
        min_width='68px',
        max_width=width,
        flex='0 0 auto',
        margin='0 0 0 -5px',
        box_sizing='border-box',
    )


def _channel_visibility_checkbox_layout() -> Layout:
    """Compact fixed-size checkbox layout for per-channel visibility controls."""
    return Layout(width='20px', min_width='20px', max_width='20px', margin='0')


def _channel_slider_layout() -> Layout:
    """Slider row layout tuned for maximum usable track length."""
    return Layout(
        width='calc(100% - 5px)',
        max_width='calc(100% - 5px)',
        min_width='0',
        box_sizing='border-box',
        flex='0 0 auto',
    )


def _channel_marker_label_layout() -> Layout:
    """Marker label layout for per-channel header rows."""
    return Layout(flex='1 1 auto', min_width='0', overflow='hidden')


def _channel_header_row_layout() -> Layout:
    """Row layout for visibility checkbox + marker label + color dropdown."""
    return Layout(
        display='flex',
        align_items='center',
        justify_content='flex-start',
        gap='4px',
        min_height='30px',
        overflow='hidden',
        width='100%',
        max_width='calc(100% - 5px)',
        min_width='0',
        box_sizing='border-box',
    )


def _channel_group_holds(group, visibility_checkbox, color_dropdown, contrast_min_slider, contrast_max_slider) -> bool:
    """True when the cached channel row *group* still holds these controls."""
    try:
        header, low, high = group.children
        return (
            low is contrast_min_slider
            and high is contrast_max_slider
            and header.children[0] is visibility_checkbox
            and header.children[2] is color_dropdown
        )
    except (AttributeError, TypeError, ValueError, IndexError):
        return False


def _channel_group_layout() -> Layout:
    """Grouped channel block layout containing header, Min, and Max rows."""
    return Layout(
        width='100%',
        max_width='calc(100% - 5px)',
        min_width='0',
        box_sizing='border-box',
        gap='2px',
        flex='0 0 auto',
    )


def _channel_count(channels: Sequence[str]) -> str:
    """``"1 channel"`` / ``"3 channels"``, for the Marker Sets hint line."""
    count = len(channels)
    return f"{count} channel{'s' if count != 1 else ''}"


def _dedupe_channel_sequence(channels: Sequence[str]) -> Tuple[str, ...]:
    """Return channels in first-seen order with duplicates removed."""
    ordered = []
    seen = set()
    for ch in channels:
        name = str(ch)
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return tuple(ordered)


_CHANNEL_POOL = None


def _channel_thread_pool():
    """Threads for decoding channels and reducing them to contrast statistics.

    Created on first use and shared. TIFF decompression and NumPy's percentile
    release the GIL, so the channels of one FOV or map tile are processed in
    parallel.
    """
    global _CHANNEL_POOL
    if _CHANNEL_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _CHANNEL_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1), thread_name_prefix="ueler-channels")
    return _CHANNEL_POOL


def _cached_channel_reader(cache, fov_name):
    """Engine ``channel_reader`` serving *fov_name*'s channels from *cache*."""
    if cache is None:
        return None

    def reader(channel, source, region_xy, downsample_factor):
        return cache.read_region(fov_name, channel, source, region_xy, downsample_factor)

    return reader


_NO_PENDING_RENDER = object()


@contextlib.contextmanager
def _batched_display_updates(viewer, render=True):
    """Turn the ``update_display`` calls made inside the block into one render.

    Changing a FOV or the channel selection sets many widgets, and each one's
    observer asks for a render; without batching a single user action rendered
    two or three times. Inside the block ``update_display`` only records that a
    render was asked for (and at which downsample factor, the last one wins).
    When the outermost block exits, one render runs if any was asked for.

    With ``render=False`` the requests made inside the block are dropped. That
    is for a block whose caller is already rendering and will pick up the
    changes itself; requests that were pending before the block are kept.
    """
    depth = getattr(viewer, "_display_batch_depth", 0)
    pending_before = getattr(viewer, "_pending_display_factor", _NO_PENDING_RENDER)
    viewer._display_batch_depth = depth + 1
    completed = False
    try:
        yield
        completed = True
    finally:
        viewer._display_batch_depth = depth
        if not render:
            viewer._pending_display_factor = pending_before
        elif depth == 0:
            factor = getattr(viewer, "_pending_display_factor", _NO_PENDING_RENDER)
            viewer._pending_display_factor = _NO_PENDING_RENDER
            # After an error the state may be half-updated; let the error
            # surface rather than render it (or mask it with a render error).
            if completed and factor is not _NO_PENDING_RENDER:
                viewer.update_display(factor)


def _open_setup_dialog(viewer, *, ask_all: bool) -> bool:
    """Open the setup dialog on *viewer*: the unanswered steps, or with *ask_all* every step that applies.

    A function, not a method, so light viewer stand-ins can borrow the methods that call it.
    """
    ui_component = getattr(viewer, "ui_component", None)
    dialog = getattr(ui_component, "setup_dialog", None)
    if dialog is None or not getattr(viewer, "_widget_displayed", False):
        return False
    path = setup_state_path(viewer)
    steps = build_setup_steps(viewer, seen=() if ask_all else load_seen_steps(path))
    if not steps:
        return False
    return dialog.open(steps, on_close=lambda keys: record_seen_steps(path, keys))


class ImageMaskViewer:
    def __init__(self, base_folder, masks_folder=None, annotations_folder=None, debug=False,
                 data_source=None, settings_path=None):
        self.initialized = False
        # Must run before the first Canvas is built: ipympl binds the handler as
        # a bound method in Canvas.__init__, so a canvas created earlier keeps
        # the unguarded one.  See ueler/viewer/ipympl_guard.py.
        install_canvas_message_guard()
        # Six plugins render as anywidget subclasses, and a frontend that cannot
        # resolve the anywidget JS shows them as empty boxes with nothing in the
        # kernel log.  See ueler/viewer/widget_frontend_check.py.
        # Kept so the scatter panel can name the problem next to an empty plot.
        self.widget_frontend_status = warn_about_widget_frontend()
        # Optional remote data source (issue #110, BIA streaming). When set, FOV
        # discovery and per-FOV image/mask reads route through it instead of the
        # local filesystem; ``base_folder`` is then a local workspace directory
        # used only for persistent ``.UELer`` state.
        self._data_source = data_source
        # Set True by display_ui() once the widget tree is sent to the browser.
        # draw_idle() and on_draw-triggered renders are suppressed until then so
        # that deferred ipympl comm events don't fire against a hidden canvas and
        # crash the kernel (most visible when auto_display=False).
        self._widget_displayed = False
        self.base_folder = base_folder
        # issue #137: settings_path optionally relocates the .UELer folder to
        # <settings_path>/<base_folder name>/.UELer instead of <base_folder>/.UELer.
        self.settings_path = settings_path
        self.settings_root = resolve_settings_root(base_folder, settings_path)
        self.settings_folder = self.settings_root / ".UELer"
        try:
            self.settings_folder.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            # Fail here, at the top of __init__, with an actionable message —
            # otherwise the same OSError surfaces later from whichever consumer
            # (ROIManager, widget-state save, ...) happens to touch the folder
            # first, with no hint that settings_path exists to fix it.
            message = (
                f"UELer could not create its settings folder at '{self.settings_folder}' ({err}). "
                f"If '{base_folder}' is read-only or otherwise restricted, pass "
                "settings_path=... to run_viewer()/ImageMaskViewer() to store UELer's "
                "settings (ROIs, widget state, palettes, checkpoints) somewhere else."
            )
            logger.error(message)
            print(f"⚠️ {message}")
            raise
        if self._data_source is not None:
            # Masks / annotations are served (and cached to flat local dirs) by
            # the remote source; use those dirs so the existing loaders run as-is.
            self.masks_folder = self._data_source.masks_folder if self._data_source.has_masks else None
            self.annotations_folder = (
                self._data_source.annotations_folder if self._data_source.has_annotations else None
            )
        else:
            self.masks_folder = masks_folder
            if annotations_folder is None:
                candidate = os.path.join(self.base_folder, "annotations")
                self.annotations_folder = candidate if os.path.isdir(candidate) else None
            else:
                self.annotations_folder = annotations_folder

        # Add this flag
        self.masks_available = self.masks_folder is not None
        # Further annotation folders, added with add_pixel_annotations(); UELer's
        # own pixel_annotations/ folder is always read too (see _annotation_folders).
        self._extra_annotation_folders: List[str] = []
        self.annotations_available = bool(self._annotation_folders())

        # This is the surfix for the mask to be linked
        self.mask_key = None

        # Initialize the cell table
        self.cell_table = None
        # When the table came from an AnnData object (#123) the object itself is
        # kept here and ``cell_table`` holds a DataFrame view of it;
        # ``cell_table_columns`` records which columns came from obs/var/obsm.
        # Both stay ``None`` for a plain DataFrame or CSV table.
        self.cell_table_adata = None
        self.cell_table_columns = None
        # The store ``cell_table`` is read from (#141).  ``None`` or an
        # ``InMemorySource`` means every column is already in the frame; a lazy
        # source (Parquet) means ``cell_table`` holds the spine plus whatever has
        # been materialised, and ``cell_table_schema`` is the truth about which
        # columns exist.
        self._cell_table_source = None

        # Cell-table row indices that the linked plots (scatter, histogram,
        # chart-heatmap) last pushed to the main viewer as a mask highlight.
        # ``image_display.selected_masks_label`` only ever holds ``(fov, mask,
        # mask_id)`` triples for the active FOV, so this FOV-independent record is
        # what lets the highlight be re-projected onto the next FOV instead of
        # vanishing on a switch (#119).  ``None`` means the highlight currently on
        # screen did not come from a plot selection (a click, a lasso, or a
        # cutoff/cluster highlight), in which case there is nothing to re-project.
        self.linked_selection_indices = None

        # Map mode scaffolding (feature-flagged)
        self._map_mode_enabled = _MAP_MODE_FLAG
        self._map_mode_messages = []
        self._map_descriptors = {}
        self._map_fov_lookup: Dict[str, str] = {}
        self._map_tile_cache_capacity = 6
        # Rendered map tiles are kept within this many bytes (see
        # VirtualMapLayer._cache_store); a count limit evicted the whole-map
        # overview as soon as a few zoomed-in tiles had been rendered.
        self._map_tile_cache_max_bytes = 256 * 1024 * 1024
        self._map_tile_cache = OrderedDict()
        self._map_layers = {}
        self._active_map_id = None
        self._map_mode_active = False
        self._visible_map_fovs = ()
        self._map_pixel_size_nm = None
        self._map_canvas_size = None
        self._last_viewport_px: Optional[Tuple[float, float, float, float, int]] = None
        self._skip_image_layer = False
        # When True, update_display returns immediately without rendering.
        # Used to suppress the cascade of renders triggered by widget observers
        # during load_widget_states (which fires one observer per widget).
        self._suspend_display_updates: bool = False
        # Maximum tiles rendered in a single VirtualMapLayer.render() call.
        # Limits sequential TIFF loads on slow network file systems for large
        # maps that exceed this count.  Set to 0 to disable the limit.
        self._map_render_tile_limit: int = 80
        # When False, _batch_compute_channel_stats is a no-op.  Upfront batch
        # precomputation is disabled to avoid OOM on large datasets.
        self._map_batch_stats_enabled: bool = False
        # When True, channel stats are computed lazily for each tile the first
        # time it is rendered.  The running max is merged into channel_max_values
        # so contrast sliders grow progressively as the user pans around the map.
        self._map_lazy_stats_enabled: bool = True
        # Tracks (fov_name, channel) pairs for which lazy stats have already been
        # computed in the current session.  Cleared when a new map is activated.
        self._stats_computed_fovs: set = set()

        # Specifiy the keys for the x, y and label columns in the cell table
        self.x_key = "X"
        self.y_key = "Y"
        self.label_key = "label"
        self.mask_key = "mask"
        self.fov_key = "fov"
        # Optional: the column saying which batch a cell came from ("" = one batch).
        self.batch_key = ""

        self._debug = debug
        if debug:
            # Raise the ueler package logger to DEBUG so plugin traces
            # (e.g. [heatmap], [cell_annotation]) reach the kernel console.
            logging.getLogger("ueler").setLevel(logging.DEBUG)

        # Frame selection for stacked imagery (OME-TIFF)
        self.current_frame_index: int = 0
        self.frame_index_by_fov: Dict[str, int] = {}
        self.ome_fov_metadata: Dict[str, Mapping[str, object]] = {}

        # Initialize variables
        self._fov_mode = "folder"

        if self._data_source is not None:
            # Remote (BIA) discovery: FOV list and the underlying folder/ome mode
            # come from the data source; local scanning is skipped entirely.
            self._fov_mode = "bia"
            self.available_fovs = sorted(self._data_source.list_fovs())
            if not self.available_fovs:
                raise ValueError("No FOVs found in the BIA study.")
        else:
            # Get potential FOV directories (excluding hidden ones like .UELer)
            subdirs = [d for d in os.listdir(self.base_folder)
                       if os.path.isdir(os.path.join(self.base_folder, d))
                       and not d.startswith(".")]

            # Check which of these are actually valid FOVs
            valid_fov_folders = [fov for fov in subdirs if self._has_tiff_files(fov)]
            valid_fov_folders.sort()

            ome_files = find_ome_tiff_files(self.base_folder)

            if valid_fov_folders:
                 self._fov_mode = "folder"
                 self.available_fovs = valid_fov_folders
            elif ome_files:
                 self._fov_mode = "ome-tiff"
                 self.available_fovs = []
                 for f in ome_files:
                     name = os.path.basename(f)
                     if name.endswith(".ome.tif"):
                         name = name[:-8]
                     elif name.endswith(".ome.tiff"):
                         name = name[:-9]
                     else:
                         name = os.path.splitext(name)[0]
                     self.available_fovs.append(name)
                 self.available_fovs.sort()
            else:
                 self.available_fovs = []

            if not self.available_fovs:
                raise ValueError("No FOVs found in the base folder.")

        if self._map_mode_enabled:
            self._initialize_map_descriptors()
        if self._debug:
            logger.debug("[INIT DEBUG] _initialize_map_descriptors done")

        # Initialize caches and other variables
        self.max_cache_size = 100

        # Initialize current downsample factor
        self.downsample_factors = DOWNSAMPLE_FACTORS
        self.current_downsample_factor = 8  # Initial downsample factor
        # (fov, boolean full-resolution array) drawn over the image; set by the Heatmap
        # plugin to show the pixels of a selected SOM node (see set_pixel_highlight).
        self.pixel_highlight = None
        # While the view is dragged with the pan tool, render at most this many
        # pixels across it; the frame on release is sharp again. Coarse frames
        # are cheaper to composite and much smaller to send to the browser.
        # Set to 0 (or None) to keep every drag frame sharp.
        self.drag_preview_px = DRAG_PREVIEW_PX
        # Image format of the frames that replace most of the canvas (see
        # ueler/viewer/frame_encoding.py); set from Advanced Settings.
        self.frame_format = "png"

        self.image_cache = OrderedDict()
        # Decoded channel rasters, so pan/zoom do not re-read and re-decompress
        # each TIFF on every render. Byte-budgeted (``set_max_bytes``); see
        # ueler/rendering/channel_cache.py.
        self.channel_level_cache = ChannelLevelCache()
        self.mask_cache = OrderedDict()
        self.edge_masks_cache = {}
        self.label_masks_cache = {}
        self.annotation_cache = OrderedDict()
        self.annotation_label_cache = {}
        self.annotation_names_set = set()
        self.annotation_names = []
        self.annotation_palettes = {}
        self.annotation_class_labels = {}
        self.annotation_class_ids = {}
        self.annotation_palette_folder: Optional[Path] = None
        self.annotation_palette_registry_records: Dict[str, Dict[str, str]] = {}
        self.active_annotation_palette_set_name: Optional[str] = None
        self.annotation_display_enabled = False
        self.active_annotation_name: Optional[str] = None
        self.annotation_overlay_mode = "combined"
        self.annotation_label_display_mode = "id"
        self.annotation_overlay_alpha = 0.5
        self.mask_outline_thickness = 1
        self._suspend_mask_outline_sync = False
        self._control_section_titles = []
        self.pixel_size_nm = 390.0
        self.scale_bar_fraction = 0.1
        self._suspend_pixel_size_observer = False

        self.channel_names_set = set()
        self.channel_max_values = {}
        self.mask_names_set = set()
        self.predefined_colors = PREDEFINED_COLORS
        self._status_image = {}

        # ROI management
        self.roi_manager = ROIManager(self.base_folder, settings_dir=self.settings_folder)
        self.roi_plugin: Optional[ROIManagerPlugin] = None
        self.active_marker_set_name: Optional[str] = None

        # Initialize marker sets
        self.marker_sets = {}

        # Initialize current_label_masks
        self.current_label_masks = {}
        self.full_resolution_label_masks = {}

        # Load the status images
        self.load_status_images()
        if self._debug:
            logger.debug("[INIT DEBUG] load_status_images done")

        # Load the first FOV and set image dimensions
        initial_fov = self.available_fovs[0]
        if self._debug:
            logger.debug(f"[INIT DEBUG] loading initial FOV: {initial_fov}")
        self.load_fov(initial_fov)
        fov_images = self.image_cache[initial_fov]
        if isinstance(fov_images, OMEFovWrapper):
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "[viewer] Using OME metadata for %s dimensions; reported shape=%s",
                    initial_fov,
                    fov_images.shape,
                )
            self.height, self.width = fov_images.shape  # full-res Y/X from OME metadata
        else:
            try:
                first_channel_name, first_channel_image = next(iter(fov_images.items()))
            except StopIteration as exc:
                raise ValueError(f"No channel data found for FOV '{initial_fov}'.") from exc
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "[viewer] Sampling channel %s for %s dimensions; this loads data with shape=%s",
                    first_channel_name,
                    initial_fov,
                    getattr(first_channel_image, "shape", None),
                )
            self.height, self.width = first_channel_image.shape
        if self._debug:
            logger.debug(f"[INIT DEBUG] initial FOV loaded, size={self.width}x{self.height}")

        # Calculate the downsample factor based on image size
        initial_factor = select_downsample_factor(
            self.width,
            self.height,
            max_dimension=DOWNSAMPLE_MAX_DIMENSION,
            allowed_factors=self.downsample_factors,
        )
        self.on_downsample_factor_changed(initial_factor)
        if self._debug:
            logger.debug(f"[INIT DEBUG] downsample factor set to {self.current_downsample_factor}")

        # Initialize image output and image display
        self.image_output = Output()
        if self._debug:
            logger.debug("[INIT DEBUG] creating ImageDisplay + plt.show()")
        with self.image_output:
            self.image_display = ImageDisplay(self.width, self.height)
            self.image_display.main_viewer = self
            canvas = getattr(getattr(self.image_display, "fig", None), "canvas", None)
            if canvas is not None and hasattr(canvas, "get_diff_image"):
                install_frame_encoder(
                    canvas,
                    lambda: getattr(self, "frame_format", "png"),
                    lambda: bool(getattr(self.image_display, "_coarse_view_rendered", False)),
                )
            plt.show()
        if self._debug:
            logger.debug("[INIT DEBUG] ImageDisplay created")

        # Grid-view output (hidden until the user activates channel grid mode)
        self.grid_output = Output()
        self.grid_output.layout.display = 'none'
        self._grid_display = None

        # Initialize widgets
        if self._debug:
            logger.debug("[INIT DEBUG] calling create_widgets")
        create_widgets(self)
        self._wire_selection_bar()
        if self._debug:
            logger.debug("[INIT DEBUG] create_widgets done; calling _refresh_map_controls")
        self._refresh_map_controls()
        if self._debug:
            logger.debug("[INIT DEBUG] _refresh_map_controls done")
        pixel_widget = getattr(self.ui_component, "pixel_size_inttext", None)
        if pixel_widget is not None:
            try:
                self.pixel_size_nm = max(1.0, float(pixel_widget.value))
            except (TypeError, ValueError):
                self.pixel_size_nm = 390.0
                self._suspend_pixel_size_observer = True
                try:
                    pixel_widget.value = int(self.pixel_size_nm)
                finally:
                    self._suspend_pixel_size_observer = False
        mask_slider = getattr(self.ui_component, "mask_outline_thickness_slider", None)
        if mask_slider is not None:
            mask_slider.observe(self._on_mask_outline_slider_change, names="value")
            self._set_mask_outline_slider_value(self.mask_outline_thickness)
        self.annotation_palette_editor = AnnotationPaletteEditor(
            self.apply_annotation_palette_changes,
            self.close_annotation_editor,
        )
        self.ui_component.annotation_editor_host.children = (self.annotation_palette_editor,)
        self.ui_component.annotation_editor_host.layout.display = ""
        self._initialize_annotation_palette_manager()
        self._refresh_annotation_control_states()
        if self._debug:
            logger.debug("[INIT DEBUG] annotation palette manager ready")

        # Setup widget observers
        if self._debug:
            logger.debug("[INIT DEBUG] calling setup_widget_observers")
        self.setup_widget_observers()
        if self._debug:
            logger.debug("[INIT DEBUG] setup_widget_observers done")

        # Setup event connections
        if self._debug:
            logger.debug("[INIT DEBUG] calling setup_event_connections")
        self.setup_event_connections()
        if self._debug:
            logger.debug("[INIT DEBUG] setup_event_connections done")

        # Initial setup
        if self._debug:
            logger.debug("[INIT DEBUG] calling update_marker_set_dropdown")
        marker_set_dropdown = getattr(self.ui_component, "marker_set_dropdown", None)
        if marker_set_dropdown is not None and hasattr(marker_set_dropdown, "observe"):
            marker_set_dropdown.observe(self._on_marker_set_choice, names="value")
        self.update_marker_set_dropdown()
        # Start-up sets up the controls, loads the first FOV, restores the
        # saved widget states and reconciles the downsample factor; each step
        # asks for a render. Batched, the viewer renders once, at the end.
        with _batched_display_updates(self):
            if self._debug:
                logger.debug("[INIT DEBUG] calling update_controls")
            self.update_controls(None)
            if self._debug:
                logger.debug("[INIT DEBUG] update_controls done; calling on_image_change")
            self.on_image_change(None)
            if self._debug:
                logger.debug("[INIT DEBUG] on_image_change done; calling update_display")
            self.update_display(self.current_downsample_factor)
            if self._debug:
                logger.debug("[INIT DEBUG] update_display done")

            self.SidePlots = SimpleNamespace()
            self.BottomPlots = SimpleNamespace()
            if self._debug:
                logger.debug("[INIT DEBUG] SidePlots/BottomPlots set")

            # Suppress the per-widget update_display observers that fire while
            # restoring saved states, then do exactly one render at the end.
            if self._debug:
                logger.debug("[INIT DEBUG] entering load_widget_states")
            self._suspend_display_updates = True
            try:
                self.load_widget_states(os.path.join(str(self.settings_folder), 'widget_states.json'))
            finally:
                self._suspend_display_updates = False
            # Reconcile the initial downsample factor now that the saved
            # "Downsample" preference has been restored.  select_downsample_factor
            # runs at init before create_widgets, so it cannot see the checkbox and
            # always downsamples by image size; without this the viewer downsamples
            # on load even when Downsample is off (reply to #116).  When Downsample
            # is on the reconciled value matches the size-based factor; when off the
            # viewer starts at native resolution, matching the zoom (on_draw) path.
            enable_ds = getattr(self.ui_component, "enable_downsample_checkbox", None)
            if enable_ds is not None and not getattr(enable_ds, "value", True):
                reconciled_factor = 1
            else:
                reconciled_factor = select_downsample_factor(
                    self.width,
                    self.height,
                    max_dimension=DOWNSAMPLE_MAX_DIMENSION,
                    allowed_factors=self.downsample_factors,
                )
            self.on_downsample_factor_changed(reconciled_factor)
            # One render after widget-state restoration so the display reflects
            # the restored channel/contrast/FOV selections (fixes #84).
            self.update_display(self.current_downsample_factor)
        if self._debug:
            logger.debug(
                f"[INIT DEBUG] load_widget_states done; reconciled downsample factor={self.current_downsample_factor}"
            )

        # Fill the Data mapping dropdowns from the dataset itself (#142).  At
        # this point only the masks folder is known -- a cell table attached
        # later refreshes again from ``after_all_plugins_loaded``.
        try:
            self.refresh_data_mapping_options()
        except Exception:
            logger.debug("[viewer] Initial data-mapping option refresh failed.", exc_info=True)

        # Setup attribute observers
        if self._debug:
            logger.debug("[INIT DEBUG] calling setup_attr_observers")
        self.setup_attr_observers()

        self.initialized = True
        if self._debug:
            logger.debug("[INIT DEBUG] __init__ COMPLETE")
    
    def _has_tiff_files(self, fov_name):
        """Check if a directory contains .tif or .tiff files, including in 'rescaled' subdirectory."""
        import glob
        
        fov_path = os.path.join(self.base_folder, fov_name)
        
        # Check for 'rescaled' subfolder first
        rescaled_path = os.path.join(fov_path, 'rescaled')
        if os.path.isdir(rescaled_path):
            channel_folder = rescaled_path
        else:
            channel_folder = fov_path
        
        # Get list of TIFF files in the channel folder
        tiff_files = glob.glob(os.path.join(channel_folder, '*.tiff'))
        tiff_files += glob.glob(os.path.join(channel_folder, '*.tif'))
        
        return bool(tiff_files)

    def _initialize_map_descriptors(self) -> None:
        """Load map descriptors when map mode is enabled."""

        descriptor_root = self.settings_folder / MAP_DESCRIPTOR_RELATIVE_PATH
        loader = MapDescriptorLoader()
        result = loader.load_from_directory(descriptor_root)
        self._map_descriptors = self._drop_unavailable_map_fovs(result.slides)
        self._map_fov_lookup.clear()
        self._map_layers.clear()
        self._map_tile_cache.clear()
        for map_id, descriptor in self._map_descriptors.items():
            for spec in getattr(descriptor, "fovs", ()):  # type: ignore[attr-defined]
                try:
                    name = str(getattr(spec, "name"))
                except Exception:
                    continue
                if not name:
                    continue
                if name in self._map_fov_lookup and self._map_fov_lookup[name] != map_id:
                    self._record_map_mode_warning(
                        f"FOV '{name}' appears in multiple map descriptors; using '{self._map_fov_lookup[name]}'"
                    )
                    continue
                self._map_fov_lookup[name] = map_id
        if hasattr(self, "ui_component"):
            self._refresh_map_controls()

        for message in result.warnings:
            self._record_map_mode_warning(message)
        for message in result.errors:
            self._record_map_mode_warning(message)

    def _drop_unavailable_map_fovs(self, slides: Mapping[str, SlideDescriptor]) -> Dict[str, SlideDescriptor]:
        """Remove map FOVs that have no image data in the base folder.

        A map descriptor may list more FOVs than the base folder holds (e.g. a
        slide export covering a whole cohort, opened against a subset). Those
        tiles cannot be rendered, so they are dropped here with one warning per
        map; a map left with no FOVs is dropped entirely.
        """
        available = set(getattr(self, "available_fovs", None) or ())
        if not available:
            return dict(slides)
        kept: Dict[str, SlideDescriptor] = {}
        for map_id, descriptor in slides.items():
            fovs = tuple(getattr(descriptor, "fovs", ()))
            present = tuple(spec for spec in fovs if str(getattr(spec, "name", "")) in available)
            missing = [str(getattr(spec, "name", "")) for spec in fovs if str(getattr(spec, "name", "")) not in available]
            if missing:
                preview = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
                self._record_map_mode_warning(
                    f"{len(missing)} of {len(fovs)} FOVs in map '{map_id}' were not found in the base folder and are skipped: {preview}"
                )
            if not present:
                self._record_map_mode_warning(
                    f"Map '{map_id}' has no FOVs in the base folder; it is not available."
                )
                continue
            kept[map_id] = descriptor if not missing else dataclass_replace(descriptor, fovs=present)
        return kept

    def _record_map_mode_warning(self, message: str) -> None:
        text = f"[Map mode] {message}"
        if text in self._map_mode_messages:
            return
        self._map_mode_messages.append(text)
        logger.warning(text)
        try:
            logger.warning(f"Map mode warning: {message}")
        except Exception:  # pragma: no cover - console output best effort
            pass

    def _refresh_map_controls(self) -> None:
        ui = getattr(self, "ui_component", None)
        if ui is None:
            return

        toggle = getattr(ui, "map_mode_toggle", None)
        selector = getattr(ui, "map_selector", None)
        summary = getattr(ui, "map_summary", None)
        container = getattr(ui, "map_controls_box", None)

        has_maps = bool(self._map_descriptors)
        if container is not None:
            container.layout.display = "" if has_maps else "none"

        if toggle is not None:
            toggle.disabled = not (self._map_mode_enabled and has_maps)
            if not has_maps:
                toggle.value = False

        options = []
        if has_maps:
            for map_id, descriptor in sorted(self._map_descriptors.items()):
                tiles = len(descriptor.fovs)
                label = f"{map_id} ({tiles} tile{'s' if tiles != 1 else ''})"
                options.append((label, map_id))

        selected_value = None
        if selector is not None:
            selector.options = options
            if options:
                values = [value for _label, value in options]
                if self._active_map_id in values:
                    selected_value = self._active_map_id
                else:
                    selected_value = values[0]
                if selector.value != selected_value:
                    selector.value = selected_value
            else:
                selector.value = None
            selector.disabled = not (self._map_mode_active or (has_maps and bool(options) and toggle is not None and toggle.value))
            selected_value = selector.value

        if summary is not None:
            summary.value = self._compose_map_summary(selected_value)

    def _compose_map_summary(self, map_id: Optional[str]) -> str:
        if not map_id:
            return ""
        descriptor = self._map_descriptors.get(map_id)
        if descriptor is None:
            return ""
        try:
            layer = self._get_map_layer(map_id)
        except Exception:
            tiles = len(descriptor.fovs)
            return f"<span style='font-size:90%'>Tiles: {tiles}</span>"

        width_px, height_px, base_pixel = self._compute_map_canvas_dimensions(layer)
        bounds = layer.map_bounds()
        width_um = max(0.0, bounds[1] - bounds[0])
        height_um = max(0.0, bounds[3] - bounds[2])
        tiles = len(descriptor.fovs)
        return (
            "<span style='font-size:90%'>Tiles: {tiles} | Canvas: {width_px}x{height_px}px | "
            "Span: {width_um:.0f}x{height_um:.0f} um</span>"
        ).format(
            tiles=tiles,
            width_px=width_px,
            height_px=height_px,
            width_um=width_um,
            height_um=height_um,
        )

    def _compute_map_canvas_dimensions(self, layer) -> Tuple[int, int, float]:
        bounds = layer.map_bounds()
        base_pixel = max(1e-9, float(layer.base_pixel_size_um()))
        width_um = max(0.0, bounds[1] - bounds[0])
        height_um = max(0.0, bounds[3] - bounds[2])
        width_px = max(1, int(math.ceil(width_um / base_pixel)))
        height_px = max(1, int(math.ceil(height_um / base_pixel)))
        return width_px, height_px, base_pixel

    def _select_default_map_id(self) -> Optional[str]:
        if not self._map_descriptors:
            return None
        return sorted(self._map_descriptors.keys())[0]

    def _map_id_for_fov(self, fov_name: Optional[str]) -> Optional[str]:
        if not fov_name:
            return None
        return self._map_fov_lookup.get(str(fov_name))

    def _set_map_canvas_dimensions(self, width_px: int, height_px: int) -> None:
        self.width = width_px
        self.height = height_px
        display = getattr(self, "image_display", None)
        if display is None:
            return
        display.width = width_px
        display.height = height_px
        display.ax.set_xlim(0, width_px)
        display.ax.set_ylim(height_px, 0)
        try:
            display.img_display.set_extent((0, width_px, height_px, 0))
            placeholder = np.zeros((1, 1, 3), dtype=np.float32)
            display.img_display.set_data(placeholder)
            display.combined = placeholder
        except Exception:
            pass
        # Pre-populate the draw-event centre so that the first async draw_event
        # fired by the ipympl frontend after map activation sees an "unchanged"
        # centre and short-circuits before calling update_display / tile loading.
        # Without this, the initial background draw triggers a full map render
        # (loading all visible tiles) before the user has interacted with the
        # canvas, which can exhaust memory on large datasets.
        display.prev_center_x = width_px / 2.0
        display.prev_center_y = height_px / 2.0
        # Seed the viewport size trackers so on_draw's size-equality check is
        # initialised to the full canvas dimensions.  This preserves the
        # memory-safety guard: subsequent background draw events from ipympl
        # short-circuit without triggering a full tile load, while actual user
        # zoom (which changes size) bypasses the short-circuit correctly.
        display.prev_viewport_width = float(width_px)
        display.prev_viewport_height = float(height_px)
        # Signal that the very first on_draw AFTER the widget becomes visible
        # must bypass the short-circuit and render real tiles.  This is needed
        # because the pre-display update_display() call fires before ipympl has
        # sent anything to the browser; the draw_idle() produced there never
        # reaches the client, so the widget appears with the 1×1 black
        # placeholder until forced here.
        display._map_needs_initial_render = True
        self._sync_navigation_home_view()

    def _sync_canvas_to_current_fov(self) -> None:
        selector = getattr(self.ui_component, "image_selector", None)
        if selector is None:
            return
        fov_name = selector.value
        if not fov_name:
            return
        channels = tuple(getattr(self.ui_component.channel_selector, "value", ()))
        try:
            self.load_fov(fov_name, channels)
        except Exception:
            pass
        fov_images = self.image_cache.get(fov_name, {})
        first_channel = next(iter(fov_images.values()), None)
        if first_channel is None:
            return
        height, width = first_channel.shape
        self._set_map_canvas_dimensions(width, height)

    def _sync_navigation_home_view(self) -> None:
        display = getattr(self, "image_display", None)
        if display is None:
            return
        ax = getattr(display, "ax", None)
        if ax is None:
            return
        fig = getattr(display, "fig", None)
        canvas = getattr(fig, "canvas", None) if fig is not None else None
        toolbar = getattr(canvas, "toolbar", None) if canvas is not None else None
        if toolbar is None:
            return
        nav_stack = getattr(toolbar, "_nav_stack", None)
        if nav_stack is None and hasattr(toolbar, "push_current"):
            try:
                toolbar.push_current()
            except Exception:
                nav_stack = None
            else:
                nav_stack = getattr(toolbar, "_nav_stack", None)
        elements = getattr(nav_stack, "_elements", None) if nav_stack is not None else None
        if (not elements) and hasattr(toolbar, "push_current"):
            try:
                toolbar.push_current()
            except Exception:
                elements = None
            else:
                nav_stack = getattr(toolbar, "_nav_stack", None)
                elements = getattr(nav_stack, "_elements", None) if nav_stack is not None else None
        if not elements:
            return
        try:
            nav_entry = elements[0]
        except Exception:
            return
        if not hasattr(nav_entry, "get"):
            return
        record = nav_entry.get(ax)
        if record is None:
            view_limits = {"xlim": ax.get_xlim(), "ylim": ax.get_ylim()}
            nav_entry[ax] = (view_limits, ())
            return
        existing_view, existing_bboxes = record
        new_view = dict(existing_view)
        new_view["xlim"] = ax.get_xlim()
        new_view["ylim"] = ax.get_ylim()
        nav_entry[ax] = (new_view, existing_bboxes)

    @update_status_bar
    def on_map_mode_toggle(self, change):
        new_value = bool(change.get("new"))
        if self._debug:
            logger.debug(f"[INIT DEBUG] on_map_mode_toggle fired: new_value={new_value}, _map_mode_active={self._map_mode_active}")
        if new_value == self._map_mode_active:
            return
        # Grid view is incompatible with map mode — deactivate it cleanly
        if new_value:
            grid_cb = getattr(getattr(self, "ui_component", None), "grid_view_checkbox", None)
            if grid_cb is not None and grid_cb.value:
                grid_cb.value = False  # triggers on_grid_view_toggle(False)
            if grid_cb is not None:
                grid_cb.disabled = True
        else:
            grid_cb = getattr(getattr(self, "ui_component", None), "grid_view_checkbox", None)
            if grid_cb is not None:
                grid_cb.disabled = False
        if new_value:
            map_id = getattr(self.ui_component, "map_selector", None)
            candidate = map_id.value if map_id is not None else None
            if not candidate:
                candidate = self._select_default_map_id()
                if map_id is not None:
                    map_id.value = candidate
            if candidate is None:
                toggle = getattr(self.ui_component, "map_mode_toggle", None)
                if toggle is not None:
                    toggle.value = False
                return
            self._activate_map_mode(candidate)
            self._refresh_map_controls()
            self._refresh_annotations_for_scope()
            self.inform_plugins('on_map_mode_activate')
        else:
            self._deactivate_map_mode()
            self._refresh_map_controls()
            self._refresh_annotations_for_scope()
            self.inform_plugins('on_map_mode_deactivate')

        self.update_display(self.current_downsample_factor)
        self.inform_plugins('on_fov_change')

    @update_status_bar
    def on_map_selector_change(self, change):
        new_value = change.get("new") if isinstance(change, dict) else None
        if not new_value:
            return
        if new_value not in self._map_descriptors:
            return
        self._active_map_id = new_value
        if self._map_mode_active:
            self._activate_map_mode(new_value)
            self._refresh_map_controls()
            self._refresh_annotations_for_scope()
            self.inform_plugins('on_map_mode_activate')
            self.update_display(self.current_downsample_factor)
            self.inform_plugins('on_fov_change')
        else:
            self._refresh_map_controls()

    def _load_masks_into_cache(self, fov_name: str) -> None:
        """Load masks for *fov_name* into the mask/edge/label caches (Phase 4 lazy pyramid)."""
        if fov_name in self.mask_cache:
            # Already loaded — just refresh LRU order
            self.mask_cache.move_to_end(fov_name)
            return

        masks_dict = load_masks_for_fov(fov_name, self.masks_folder, self.mask_names_set)
        if masks_dict:
            masks_dict = self._apply_untabled_label_choice(fov_name, masks_dict)
            self.mask_cache[fov_name] = masks_dict
            self.mask_cache.move_to_end(fov_name)

            self.edge_masks_cache[fov_name] = {}
            self.label_masks_cache[fov_name] = {}
            for mask_name, mask in masks_dict.items():
                if mask is None or mask.size == 0:
                    logger.warning(f"Warning: Mask '{mask_name}' in FOV '{fov_name}' is empty or invalid.")
                    continue

                self.edge_masks_cache[fov_name][mask_name] = {}
                # Phase 4: store only factor=1; other levels computed on demand via
                # _get_label_mask_at_factor.
                self.label_masks_cache[fov_name][mask_name] = {1: mask}
        else:
            self.mask_cache[fov_name] = {}
            self.edge_masks_cache[fov_name] = {}
            self.label_masks_cache[fov_name] = {}

        # Evict least-recently-used if cache exceeds capacity
        while len(self.mask_cache) > self.max_cache_size:
            removed_fov, _ = self.mask_cache.popitem(last=False)
            self.edge_masks_cache.pop(removed_fov, None)
            self.label_masks_cache.pop(removed_fov, None)
            logger.info(f"Removed FOV '{removed_fov}' from mask cache.")

    def _get_label_mask_at_factor(self, fov_name: str, mask_name: str, factor: int):
        """Return the downsampled label mask for *fov_name*/*mask_name* at *factor*.

        Computes and caches the downsampled array on first access (lazy pyramid).
        """
        factor_dict = self.label_masks_cache.get(fov_name, {}).get(mask_name)
        if factor_dict is None:
            return None
        if factor not in factor_dict:
            full_res = factor_dict.get(1)
            if full_res is None:
                return None
            factor_dict[factor] = full_res[::factor, ::factor]
        return factor_dict[factor]

    def _activate_map_mode(self, map_id: str) -> None:
        if self._debug:
            logger.debug(f"[INIT DEBUG] _activate_map_mode: map_id={map_id!r}")
        if map_id not in self._map_descriptors:
            raise KeyError(map_id)
        if self._debug:
            logger.debug("[INIT DEBUG] _activate_map_mode: calling _get_map_layer")
        layer = self._get_map_layer(map_id)
        if self._debug:
            logger.debug("[INIT DEBUG] _activate_map_mode: computing canvas dimensions")
        width_px, height_px, base_pixel = self._compute_map_canvas_dimensions(layer)
        if self._debug:
            logger.debug(f"[INIT DEBUG] _activate_map_mode: canvas={width_px}x{height_px}px, pixel={base_pixel}um")
        self._map_mode_active = True
        self._active_map_id = map_id
        self._map_pixel_size_nm = base_pixel * 1000.0
        self._map_canvas_size = (width_px, height_px)
        selector = getattr(self.ui_component, "map_selector", None)
        if selector is not None and selector.value != map_id:
            selector.value = map_id
        image_selector = getattr(self.ui_component, "image_selector", None)
        if image_selector is not None:
            image_selector.disabled = True
        if selector is not None:
            selector.disabled = False
        if self._debug:
            logger.debug(f"[INIT DEBUG] _activate_map_mode: calling _set_map_canvas_dimensions({width_px}, {height_px})")
        self._set_map_canvas_dimensions(width_px, height_px)
        descriptor = self._map_descriptors[map_id]
        tile_names = [spec.name for spec in getattr(descriptor, 'fovs', ())]
        if self._debug:
            logger.debug(f"[INIT DEBUG] _activate_map_mode: {len(tile_names)} tiles, _batch_compute_channel_stats follows (enabled={self._map_batch_stats_enabled})")
        channel_selector = getattr(getattr(self, 'ui_component', None), 'channel_selector', None)
        selected_channels = list(getattr(channel_selector, 'value', ())) if channel_selector is not None else []
        self._batch_compute_channel_stats(tile_names, selected_channels)
        if self._debug:
            logger.debug("[INIT DEBUG] _activate_map_mode: _batch_compute_channel_stats done")
        # Reset lazy-stats tracking so the new map starts fresh.
        self._stats_computed_fovs = set()
        try:
            factor = select_downsample_factor(
                width_px,
                height_px,
                allowed_factors=getattr(self, "downsample_factors", DOWNSAMPLE_FACTORS),
                minimum=1,
            )
            self.on_downsample_factor_changed(factor)
        except Exception:
            pass
        display = getattr(self, "image_display", None)
        if display is not None and getattr(self, "initialized", False) and getattr(self, "_widget_displayed", False):
            # The widget is on screen, so the caller's render reaches the
            # browser: make it at the factor the screen needs and record the
            # whole-map view, so the next draw does not render every tile a
            # second time at another factor (and decode each channel again).
            display._map_needs_initial_render = False
            adopt_current_view(display)
        if self._debug:
            logger.debug("[INIT DEBUG] _activate_map_mode: DONE")

    def _deactivate_map_mode(self) -> None:
        self._map_mode_active = False
        self._map_pixel_size_nm = None
        self._map_canvas_size = None
        self._visible_map_fovs = ()
        image_selector = getattr(self.ui_component, "image_selector", None)
        if image_selector is not None:
            image_selector.disabled = False
        map_selector = getattr(self.ui_component, "map_selector", None)
        if map_selector is not None:
            map_selector.disabled = True
        self._sync_canvas_to_current_fov()

    def _batch_compute_channel_stats(self, tile_names, channels) -> None:
        """Compute channel display stats for all tiles in one parallelised Dask batch.

        Skipped entirely when ``self._map_batch_stats_enabled`` is ``False``.
        Set that flag to ``True`` to re-enable upfront stat precomputation.

        All (tile, channel) Dask tasks are collected first and then fired with a
        single dask.compute() call so Dask's threaded scheduler reads TIFFs in
        parallel instead of serially.

        To prevent OOM on very large maps (hundreds of tiles), already-cached tiles
        are always processed while newly-loaded tiles are capped at
        ``_BATCH_NEW_TILE_LIMIT`` per call.  Remaining tiles receive per-tile stats
        the first time they are rendered.
        """
        if not getattr(self, '_map_batch_stats_enabled', False):
            return

        _BATCH_NEW_TILE_LIMIT = 20

        if not channels or not tile_names:
            return
        try:
            import dask as _dask
            from ueler.data_loader import _build_channel_stat_tasks, _apply_channel_stat_values
        except ImportError:
            return

        # 1. Partition tile names into cached vs. new, then cap new loads to avoid OOM.
        cached_set = set(self.image_cache.keys())
        bounded: list[str] = []
        new_count = 0
        for name in tile_names:
            if name in cached_set:
                bounded.append(name)
            elif new_count < _BATCH_NEW_TILE_LIMIT:
                bounded.append(name)
                new_count += 1
        tile_names = bounded

        # 2. Ensure all selected lazy arrays are loaded (no stats yet — compute_stats=False
        #    because _map_mode_active is True at this point).
        for fov_name in tile_names:
            try:
                self.load_fov(fov_name, requested_channels=tuple(channels))
            except Exception:
                pass

        task_list = []
        task_meta = []  # list of (channel_name, dtype)
        # 3. Collect Dask tasks and metadata for every (fov, channel) pair.
        for fov_name in tile_names:
            img_entry = self.image_cache.get(fov_name)
            if img_entry is None:
                continue
            for ch in channels:
                if isinstance(img_entry, dict):
                    arr = img_entry.get(ch)
                else:
                    # OMEFovWrapper — skip; stats handled by _ensure_channel_max_computed
                    arr = None
                if arr is None:
                    continue
                try:
                    pt, mt = _build_channel_stat_tasks(arr)
                except Exception:
                    continue
                task_list.extend([pt, mt])
                task_meta.append((ch, getattr(arr, "dtype", None)))

        if not task_list:
            return

        # 4. Single batched compute — all TIFFs read in parallel.
        try:
            results = _dask.compute(*task_list)
        except Exception:
            return

        # 5. Apply results.
        for i, (ch, dtype) in enumerate(task_meta):
            percentile_value = results[i * 2]
            absolute_max = results[i * 2 + 1]
            try:
                _apply_channel_stat_values(ch, percentile_value, absolute_max, dtype, self.channel_max_values)
            except Exception:
                pass

        # 6. Sync UI controls for each unique channel.
        for ch in set(channels):
            try:
                self._sync_channel_controls(ch)
            except Exception:
                pass

    def _update_stats_for_visited_tile(self, fov_name: str, channels: Tuple[str, ...]) -> None:
        """Lazily compute channel display stats for a single tile that has just been rendered.

        Called from ``_render_fov_region`` the first time a tile/channel pair is
        visited.  The render has just decoded each channel into
        ``self.channel_level_cache``, so the reduction runs on that in-memory
        copy; only a channel the cache could not hold is read from its lazy
        array again.  The resulting max
        values are merged via ``merge_channel_max`` (keeps running maximum) and the
        contrast sliders are updated if the range grew.

        Controlled by ``self._map_lazy_stats_enabled`` (default ``True``).
        Skips OMEFovWrapper tiles — those are handled by
        ``_ensure_channel_max_computed``.
        """
        if not getattr(self, '_map_lazy_stats_enabled', True):
            return

        img_entry = self.image_cache.get(fov_name)
        if img_entry is None or isinstance(img_entry, OMEFovWrapper):
            return

        try:
            import dask as _dask
        except ImportError:
            return

        task_list = []
        task_meta = []  # list of (channel, dtype) for task_list's pairs
        decoded_meta = []  # list of (channel, dtype, decoded array)
        stats_key_prefix = f"{fov_name}\x00"
        level_cache = getattr(self, "channel_level_cache", None)

        for ch in channels:
            key = stats_key_prefix + ch
            if key in self._stats_computed_fovs:
                continue
            arr = img_entry.get(ch) if isinstance(img_entry, dict) else None
            if arr is None:
                continue
            # The render just decoded this channel into the channel cache;
            # reduce that copy instead of reading the file again.
            decoded = level_cache.peek_full(fov_name, ch, arr) if level_cache is not None else None
            if decoded is not None:
                decoded_meta.append((ch, getattr(arr, "dtype", None), decoded))
                continue
            try:
                pt, mt = _build_channel_stat_tasks(arr)
            except Exception:
                continue
            task_list.extend([pt, mt])
            task_meta.append((ch, getattr(arr, "dtype", None)))

        stats = []  # list of (channel, dtype, percentile, max)
        if decoded_meta:
            try:
                pairs = list(_channel_thread_pool().map(_channel_stat_values, [d for _, _, d in decoded_meta]))
            except Exception:
                pairs = []
            stats.extend((ch, dtype, pct, mx) for (ch, dtype, _), (pct, mx) in zip(decoded_meta, pairs))
        if task_list:
            try:
                results = _dask.compute(*task_list)
            except Exception:
                results = ()
            stats.extend(
                (ch, dtype, results[i * 2], results[i * 2 + 1])
                for i, (ch, dtype) in enumerate(task_meta)
                if results
            )
        if not stats:
            return

        changed_channels = set()
        for ch, dtype, percentile_value, absolute_max in stats:
            try:
                prev = self.channel_max_values.get(ch)
                _apply_channel_stat_values(ch, percentile_value, absolute_max, dtype, self.channel_max_values)
                if self.channel_max_values.get(ch) != prev:
                    changed_channels.add(ch)
            except Exception:
                pass
            self._stats_computed_fovs.add(stats_key_prefix + ch)

        for ch in changed_channels:
            try:
                self._sync_channel_controls(ch)
            except Exception:
                pass

    def _render_map_view(
        self,
        selected_channels: Sequence[str],
        downsample_factor: int,
        viewport_pixels: Tuple[int, int, int, int],
    ) -> Tuple[np.ndarray, Tuple[str, ...]]:
        if not self._active_map_id:
            return np.zeros((1, 1, 3), dtype=np.float32), ()
        layer = self._get_map_layer(self._active_map_id)
        base_pixel = layer.base_pixel_size_um()
        bounds = layer.map_bounds()
        try:
            bounds_min_x = float(bounds[0])
            bounds_min_y = float(bounds[2])
        except (TypeError, ValueError, IndexError):
            bounds_min_x = 0.0
            bounds_min_y = 0.0

        xmin, xmax, ymin, ymax = viewport_pixels
        xmin_um = bounds_min_x + xmin * base_pixel
        xmax_um = bounds_min_x + xmax * base_pixel
        ymin_um = bounds_min_y + ymin * base_pixel
        ymax_um = bounds_min_y + ymax * base_pixel
        layer.set_viewport(
            xmin_um,
            xmax_um,
            ymin_um,
            ymax_um,
            downsample_factor=downsample_factor,
        )
        combined = layer.render(tuple(selected_channels))
        return combined, layer.last_visible_fovs()
    def _get_map_layer(self, map_id: str) -> VirtualMapLayer:
        if not self._map_mode_enabled:
            raise RuntimeError("Map mode is disabled.")
        descriptor = self._map_descriptors.get(map_id)
        if descriptor is None:
            raise KeyError(map_id)
        layer = self._map_layers.get(map_id)
        if layer is None:
            allowed = tuple(getattr(self, "downsample_factors", DOWNSAMPLE_FACTORS))
            layer = VirtualMapLayer(
                self,
                descriptor,
                allowed_downsample=allowed,
                cache=self._map_tile_cache,
                cache_capacity=max(self._map_tile_cache_capacity, len(descriptor.fovs)),
                cache_max_bytes=getattr(self, "_map_tile_cache_max_bytes", None),
            )
            self._map_layers[map_id] = layer
        return layer

    def _invalidate_map_tiles_for_fov(self, fov_name: str) -> None:
        if not self._map_layers:
            return
        for layer in self._map_layers.values():
            try:
                layer.invalidate_for_fov(fov_name)
            except Exception:
                if self._debug:
                    logger.debug(f"[viewer] Failed to invalidate map cache for {fov_name}")

    def _invalidate_all_map_tiles(self) -> None:
        cache = getattr(self, "_map_tile_cache", None)
        if cache is not None:
            cache.clear()

    def is_no_image_mode_enabled(self) -> bool:
        checkbox = getattr(getattr(self, "ui_component", None), "no_image_checkbox", None)
        if checkbox is not None:
            try:
                return bool(getattr(checkbox, "value", False))
            except Exception:
                return bool(getattr(self, "_skip_image_layer", False))
        return bool(getattr(self, "_skip_image_layer", False))

    def on_no_image_toggle(self, change):
        self._skip_image_layer = bool(change.get("new"))
        if self._map_mode_active:
            self._invalidate_all_map_tiles()
        self.update_display(self.current_downsample_factor)
        self.inform_plugins('on_no_image_toggle')

    def on_lasso_select_toggle(self, change):
        image_display = getattr(self, "image_display", None)
        if image_display is None:
            return
        if change.get("new"):
            blocked = self._lasso_blocked_reason()
            if blocked:
                # Nothing a loop could select: say why and release the toggle
                # instead of arming a selector that ends in an empty result.
                self._on_lasso_complete()
                self.set_lasso_hint(blocked, warning=True)
                return
            image_display.enable_lasso_selector(on_complete=self._on_lasso_complete)
            if self._selected_mask_names():
                self.set_lasso_hint("Draw a loop around the cells and release to select them; a loop around cells that are all selected unselects them. Holding <b>Ctrl</b> and dragging draws a loop without this toggle.")
            else:
                self.set_lasso_hint(
                    "No mask is shown, and the lasso selects cells of the masks shown: tick one under <b>Masks</b>, then draw the loop.",
                    warning=True,
                )
        else:
            image_display.disable_lasso_selector()
            if getattr(self, "_lasso_hint_armed", False):
                self.set_lasso_hint("")

    def _on_lasso_complete(self):
        toggle = getattr(getattr(self, "ui_component", None), "lasso_select_toggle", None)
        if toggle is not None:
            toggle.value = False

    def _lasso_blocked_reason(self) -> str:
        """Why a lasso cannot select anything here, or ``""`` when it can."""
        image_display = getattr(self, "image_display", None)
        canvas = getattr(getattr(image_display, "fig", None), "canvas", None)
        if canvas is not None and not canvas_is_interactive(canvas):
            return "The canvas is a static image, so it cannot take a lasso. Run <code>%matplotlib widget</code> in the notebook, then start the viewer again."
        if not getattr(self, "masks_available", False) or not getattr(self, "mask_names", None):
            return "No segmentation masks are loaded. The lasso selects cells of a mask, so start the viewer with a mask folder to use it."
        return ""

    def set_lasso_hint(self, text: str, *, warning: bool = False) -> None:
        """Show a lasso message (HTML) in the selection bar; ``""`` removes it."""
        self._lasso_hint_armed = bool(text) and getattr(getattr(self, "image_display", None), "_lasso_active", False)
        bar = getattr(getattr(self, "ui_component", None), "selection_bar", None)
        if bar is not None:
            bar.set_message(text, warning=warning)

    def report_lasso_result(self, added: int, total: int) -> None:
        """After a loop: the bar shows the selection; an empty loop gets its reason."""
        if added:
            self.set_lasso_hint("")  # the selection summary takes over
            return
        if not self._selected_mask_names():
            self.set_lasso_hint("No cells selected: no mask is shown. Tick one under <b>Masks</b> and draw the loop again.", warning=True)
        else:
            self.set_lasso_hint("No cells inside the loop. Turn on <b>Lasso Select</b>, or hold <b>Ctrl</b> and drag, and draw around the cells.", warning=True)

    # ------------------------------------------------------------------
    # How a selection looks (ueler/viewer/selection_style.py)
    # ------------------------------------------------------------------
    def _ui_value(self, name: str):
        widget = getattr(getattr(self, "ui_component", None), name, None)
        return getattr(widget, "value", None)

    @property
    def selection_style(self) -> SelectionStyle:
        """The selection style set under Advanced Settings → Selection and colours.

        Read afresh from the widgets on every call, so whatever draws a
        selection always uses the current values; a viewer without those
        widgets (a test stub) gets the defaults.
        """
        return SelectionStyle.build(
            self._ui_value("selection_color_picker"),
            self._ui_value("selection_outline_width_slider"),
            self._ui_value("selection_fill_opacity_slider"),
            self._ui_value("plot_base_color_picker"),
        )

    @property
    def selection_outline_color(self) -> str:
        """The selection colour as ``#rrggbb``; the Gallery's outline picker starts from it."""
        return self.selection_style.color

    @property
    def default_mask_color(self) -> str:
        """The colour name a mask gets when it has no saved colour of its own."""
        value = self._ui_value("default_mask_color_dropdown")
        return value if value in self.predefined_colors else DEFAULT_MASK_COLOR

    def on_selection_style_change(self, change=None) -> None:
        """Redraw the selection in the image and recolour the plots and the Gallery.

        Handlers get the selection colour in force before this change, so the
        Gallery's outline picker can tell whether it still follows the global
        colour or was overridden.
        """
        previous_color = self.__dict__.get("_applied_selection_color", SELECTION_COLOR)
        self.__dict__["_applied_selection_color"] = self.selection_style.color
        if getattr(self, "initialized", False):
            display = getattr(self, "image_display", None)
            if display is not None:
                try:
                    display.update_patches()
                except Exception:
                    logger.debug("[selection] redraw after a style change failed", exc_info=True)
            grid = getattr(self, "_grid_display", None)
            if grid is not None:
                try:
                    grid._update_grid_patches()
                except Exception:
                    logger.debug("[selection] grid redraw after a style change failed", exc_info=True)
        # Called directly, not through ``inform_plugins``, which would hide an
        # AttributeError raised inside the handler.
        side = getattr(self, "SidePlots", None)
        for attr_name in dir(side) if side is not None else ():
            plugin = getattr(side, attr_name, None)
            handler = getattr(plugin, "on_selection_style_change", None)
            if isinstance(plugin, PluginBase) and callable(handler):
                try:
                    handler(previous_color=previous_color)
                except Exception:
                    logger.warning("[selection] %s could not follow the selection style", attr_name, exc_info=True)

    def on_default_mask_color_change(self, change) -> None:
        """Move the masks still drawn in the previous default to the new one.

        A mask whose colour was chosen by hand (anything but the previous
        default) keeps it; masks loaded later start from the new default.
        """
        old, new = change.get("old"), change.get("new")
        if new not in self.predefined_colors:
            return
        controls = getattr(getattr(self, "ui_component", None), "mask_color_controls", {}) or {}
        for dropdown in controls.values():
            if getattr(dropdown, "value", None) == old:
                dropdown.value = new

    # ------------------------------------------------------------------
    # The current selection (ueler/viewer/selection.py) and its bar
    # ------------------------------------------------------------------
    @property
    def selection_hub(self) -> SelectionHub:
        """The current selection, whichever view made it; created on first use."""
        hub = self.__dict__.get("_selection_hub")
        if hub is None:
            hub = SelectionHub()
            hub.subscribe(self._on_selection_hub_change)
            self.__dict__["_selection_hub"] = hub
        return hub

    def _plots_follow_image(self) -> bool:
        """Whether any plot follows the image selection (Follow main viewer)."""
        side = getattr(self, "SidePlots", None)
        for name in ("chart_output", "histogram_output", "heatmap_output"):
            plugin = getattr(side, name, None)
            box = getattr(getattr(plugin, "ui_component", None), "follow_mv_checkbox", None)
            if box is not None and bool(getattr(box, "value", False)):
                return True
        return False

    def publish_image_selection(self, source: str, recipe=None) -> None:
        """Publish the image's selection after a click or a lasso.

        *recipe* says how it was made (see :mod:`ueler.viewer.selection`); it is
        what the session log and a saved cell set keep.
        """
        image_display = getattr(self, "image_display", None)
        if image_display is None:
            return
        if not image_display.selected_masks_label:
            self.selection_hub.clear(recipe=recipe)
            return
        from ueler.viewer.plugin import _chart_common

        indices = _chart_common.viewer_selection_indices(self)
        delivered = {"image"} | ({"plots"} if self._plots_follow_image() else set())
        self.selection_hub.publish(indices, source, delivered, recipe)

    def cells_in_shown_fov(self, indices) -> Optional[int]:
        """How many of *indices* belong to the FOV on screen; ``None`` in map mode or if unknown."""
        if getattr(self, "_map_mode_active", False):
            return None
        try:
            from ueler.viewer.plugin import _chart_common

            current = self.ui_component.image_selector.value
            if self.cell_table is None or self.fov_key not in self.cell_table.columns:
                return None
            # Only this FOV's rows are searched, not the whole table (see fov_row_positions).
            positions = _chart_common.fov_row_positions(self, current)
            return int(self.cell_table.index[positions].isin(list(indices)).sum())
        except Exception:
            return None

    def _selection_summary(self, selection) -> str:
        count = len(selection)
        if not count:
            return ""
        text = f"<b>{count:,} {'cell' if count == 1 else 'cells'}</b> · {html_lib.escape(selection.source_label)}"
        in_fov = self.cells_in_shown_fov(selection.indices)
        if in_fov is not None:
            text += f" · {in_fov:,} in this FOV"
            if in_fov and not selection.shows_in("image"):
                text += ", not outlined in the image"
        return text

    def _on_selection_hub_change(self, selection) -> None:
        bar = getattr(getattr(self, "ui_component", None), "selection_bar", None)
        if bar is None:
            return
        if selection.indices and not getattr(getattr(self, "image_display", None), "_lasso_active", False):
            bar.set_message("")  # a new selection supersedes an older message
        bar.show_selection(
            self._selection_summary(selection),
            selection.delivered,
            bool(selection.indices),
            selection.source_target,
        )
        set_history = getattr(bar, "set_history", None)
        if callable(set_history):
            hub = self.__dict__.get("_selection_hub")
            if hub is not None:
                set_history(hub.can_go_back(), hub.can_go_forward())

    def refresh_selection_bar(self) -> None:
        """Re-read the counts, e.g. after a FOV switch."""
        self._on_selection_hub_change(self.selection_hub.current)

    def _wire_selection_bar(self) -> None:
        bar = getattr(getattr(self, "ui_component", None), "selection_bar", None)
        if bar is None:
            return
        for target in ("image", "gallery", "plots"):
            bar.on_action(target, lambda t=target: self.toggle_selection_target(t))
        bar.on_action("clear", self.ask_clear_selection)
        bar.on_action("back", lambda: self.step_selection(-1))
        bar.on_action("forward", lambda: self.step_selection(+1))

    def step_selection(self, direction: int) -> None:
        """Undo (``-1``) or redo (``+1``): restore the previous or next selection.

        The restored selection replaces the current one in every view that
        showed the current one, so going back looks like undo: a selection
        outlined in the image is replaced by the earlier one there. It also goes
        back to the view it was made in (an image lasso is outlined again).
        Other views are left alone, and the bar buttons send it on as usual.
        """
        from ueler.viewer.selection import SOURCE_TARGETS

        hub = self.selection_hub
        shown = [target for target in ("image", "gallery", "plots") if hub.current.shows_in(target)]
        if hub.go(direction) is None:
            return
        restored = bool(hub.current.indices)
        home = SOURCE_TARGETS.get(hub.current.recipe.get("source", ""), "")
        if restored and home and home not in shown:
            shown.append(home)
        for target in shown:
            if restored:
                getattr(self, f"send_selection_to_{target}")()
            else:
                getattr(self, f"remove_selection_from_{target}")()

    def toggle_selection_target(self, target: str) -> None:
        """A bar button: send the selection to *target*, or take it back out.

        The view the selection was made in is never unlinked (its button is
        disabled); ✕ is the way to drop the selection itself.
        """
        selection = self.selection_hub.current
        if not selection.indices or target == selection.source_target:
            return
        actions = {
            "image": (self.send_selection_to_image, self.remove_selection_from_image),
            "gallery": (self.send_selection_to_gallery, self.remove_selection_from_gallery),
            "plots": (self.send_selection_to_plots, self.remove_selection_from_plots),
        }
        send, remove = actions[target]
        if target in selection.delivered:
            remove()
        else:
            send()

    def remove_selection_from_image(self) -> None:
        image_display = getattr(self, "image_display", None)
        if image_display is not None and image_display.selected_masks_label:
            image_display.clear_patches()
        self.selection_hub.mark_removed("image")

    def remove_selection_from_gallery(self) -> None:
        gallery = getattr(getattr(self, "SidePlots", None), "cell_gallery_output", None)
        if gallery is not None:
            gallery.set_selected_cells([])
        self.selection_hub.mark_removed("gallery")

    def remove_selection_from_plots(self) -> None:
        side = getattr(self, "SidePlots", None)
        chart = getattr(side, "chart_output", None)
        if chart is not None and hasattr(chart, "_commit_scatter_selection"):
            chart._commit_scatter_selection(set(), push_highlight=False, origin="hub")
        histogram = getattr(side, "histogram_output", None)
        if histogram is not None and hasattr(histogram, "show_external_selection"):
            histogram.show_external_selection(set(), push_highlight=False)
        self.selection_hub.mark_removed("plots")

    def send_selection_to_image(self) -> None:
        selection = self.selection_hub.current
        if not selection.indices:
            return
        from ueler.viewer.plugin import _chart_common

        # A cell set outlines on the mask layer it was made on.
        mask = selection.recipe.get("mask") if selection.source == "set" else None
        _chart_common.sync_mask_highlights_from_selection(self, set(selection.indices), mask_name=mask)
        self.selection_hub.mark_delivered("image")

    def send_selection_to_gallery(self) -> None:
        selection = self.selection_hub.current
        gallery = getattr(getattr(self, "SidePlots", None), "cell_gallery_output", None)
        if not selection.indices or gallery is None:
            return
        gallery.set_selected_cells(sorted(selection.indices, key=str))
        self.selection_hub.mark_delivered("gallery")

    def send_selection_to_plots(self) -> None:
        selection = self.selection_hub.current
        if not selection.indices:
            return
        side = getattr(self, "SidePlots", None)
        chart = getattr(side, "chart_output", None)
        if chart is not None and hasattr(chart, "_commit_scatter_selection"):
            chart._commit_scatter_selection(set(selection.indices), push_highlight=False, origin="hub")
        histogram = getattr(side, "histogram_output", None)
        if histogram is not None and hasattr(histogram, "show_external_selection"):
            histogram.show_external_selection(set(selection.indices), push_highlight=False)
        self.selection_hub.mark_delivered("plots")

    def ask_clear_selection(self) -> None:
        """The bar's ✕: confirm, then unselect everywhere.

        Clearing drops a selection that may have taken several gates or loops to
        build, so it goes through the shared dialog (undo brings it back). With
        no front end to ask with, it clears directly, as deleting a marker set
        does: the selection lives only in this session.
        """
        selection = self.selection_hub.current
        if not selection.indices:
            return
        count = len(selection)
        asked = self.confirm(
            f"The selection of <b>{count:,} {'cell' if count == 1 else 'cells'}</b> "
            f"({html_lib.escape(selection.source_label)}) will be removed from the image, "
            "the plots and the Gallery. <b>Undo</b> (↶) in the selection bar brings it back.",
            self.clear_selection_everywhere,
            title="Unselect everything?",
            confirm_label="Unselect",
        )
        if not asked:
            self.clear_selection_everywhere()

    def clear_selection_everywhere(self, recipe=None) -> None:
        """Clear the image, the plots, the Gallery and the current selection.

        *recipe* says what asked for it (✕, a right click on the background);
        it goes into the selection history with the clear.
        """
        gallery = getattr(getattr(self, "SidePlots", None), "cell_gallery_output", None)
        if gallery is not None and "gallery" in self.selection_hub.current.delivered:
            gallery.set_selected_cells([])
        image_display = getattr(self, "image_display", None)
        if image_display is not None and image_display.selected_masks_label:
            image_display.clear_patches()
        side = getattr(self, "SidePlots", None)
        chart = getattr(side, "chart_output", None)
        if chart is not None and hasattr(chart, "_commit_scatter_selection"):
            chart._commit_scatter_selection(set(), push_highlight=False, origin="hub")
        histogram = getattr(side, "histogram_output", None)
        if histogram is not None and hasattr(histogram, "clear_selection"):
            histogram.clear_selection()
        self.selection_hub.clear(recipe=recipe)

    def _map_state_signature(
        self,
        selected_channels: Tuple[str, ...],
        downsample_factor: int,
    ):
        if not self._map_mode_enabled:
            return None
        controls = getattr(self, "ui_component", None)
        if controls is None:
            return None

        try:
            outline = int(self.mask_outline_thickness)
        except Exception:
            outline = 1

        channel_entries = []
        color_controls = getattr(controls, "color_controls", {})
        contrast_min_controls = getattr(controls, "contrast_min_controls", {})
        contrast_max_controls = getattr(controls, "contrast_max_controls", {})
        for channel in selected_channels:
            color_widget = color_controls.get(channel)
            color_key = color_widget.value if color_widget is not None else None
            if isinstance(color_key, str):
                color_value = self.predefined_colors.get(color_key, color_key)
            else:
                color_value = color_key
            min_widget = contrast_min_controls.get(channel)
            max_widget = contrast_max_controls.get(channel)
            try:
                min_val = float(min_widget.value)
            except Exception:
                min_val = 0.0
            try:
                max_val = float(max_widget.value)
            except Exception:
                max_val = 0.0
            channel_entries.append(
                (channel, color_value, round(min_val, 6), round(max_val, 6))
            )

        mask_entries = []
        mask_display_controls = getattr(controls, "mask_display_controls", {})
        mask_color_controls = getattr(controls, "mask_color_controls", {})
        if self.masks_available and mask_display_controls:
            for mask_name, checkbox in mask_display_controls.items():
                if not bool(getattr(checkbox, "value", False)):
                    continue
                color_widget = mask_color_controls.get(mask_name)
                color_key = color_widget.value if color_widget is not None else None
                if isinstance(color_key, str):
                    color_value = self.predefined_colors.get(color_key, color_key)
                else:
                    color_value = color_key
                mask_entries.append((mask_name, color_value))
        mask_signature = tuple(sorted(mask_entries))

        annotation_signature = None
        if (
            self.annotations_available
            and self.annotation_display_enabled
            and self.active_annotation_name
        ):
            name = self.active_annotation_name
            palette = tuple(
                sorted((str(k), str(v)) for k, v in self.annotation_palettes.get(name, {}).items())
            )
            labels = tuple(
                sorted((str(k), str(v)) for k, v in self.annotation_class_labels.get(name, {}).items())
            )
            try:
                alpha = round(float(self.annotation_overlay_alpha), 6)
            except Exception:
                alpha = 0.5
            annotation_signature = (
                name,
                alpha,
                str(self.annotation_overlay_mode),
                str(self.annotation_label_display_mode),
                palette,
                labels,
            )

        display = getattr(self, "image_display", None)
        if display is not None:
            selected_cells = getattr(display, "selected_cells", ())
            try:
                painter_selected = tuple(sorted(selected_cells))
            except Exception:
                painter_selected = ()
        else:
            painter_selected = ()

        painter_signature = (bool(self._is_mask_painter_enabled()), painter_selected)

        return (
            "v2",
            int(downsample_factor),
            bool(self.is_no_image_mode_enabled()),
            tuple(channel_entries),
            mask_signature,
            annotation_signature,
            outline,
            painter_signature,
        )
    
    def resolve_cell_map_position(
        self,
        fov_name: str,
        x_value: float,
        y_value: float,
        *,
        map_id: Optional[str] = None,
    ) -> Optional[MapCellPosition]:
        """Translate FOV-local cell coordinates to stitched-map pixels."""

        if map_id is None:
            map_id = self._active_map_id
        if not (self._map_mode_enabled and map_id and fov_name):
            return None

        try:
            layer = self._get_map_layer(map_id)
        except Exception:
            return None

        geometry_getter = getattr(layer, "tile_geometry", None)
        if not callable(geometry_getter):
            return None

        tile = geometry_getter(str(fov_name))
        if tile is None:
            return None

        base_pixel_um = float(layer.base_pixel_size_um())
        if not math.isfinite(base_pixel_um) or base_pixel_um <= 0.0:
            return None

        try:
            pixel_size_um = float(tile.pixel_size_um)
        except Exception:
            return None
        if not math.isfinite(pixel_size_um) or pixel_size_um <= 0.0:
            return None

        try:
            bounds = layer.map_bounds()
            bounds_min_x = float(bounds[0])
            bounds_min_y = float(bounds[2])
        except (TypeError, ValueError, IndexError):
            bounds_min_x = 0.0
            bounds_min_y = 0.0

        try:
            local_x = float(x_value)
            local_y = float(y_value)
        except (TypeError, ValueError):
            return None

        offset_x_um = float(getattr(tile, "x_min_um", 0.0)) - bounds_min_x
        offset_y_um = float(getattr(tile, "y_min_um", 0.0)) - bounds_min_y

        map_x_um = offset_x_um + local_x * pixel_size_um
        map_y_um = offset_y_um + local_y * pixel_size_um

        x_px = map_x_um / base_pixel_um
        y_px = map_y_um / base_pixel_um
        if not (math.isfinite(x_px) and math.isfinite(y_px)):
            return None

        pixel_scale = pixel_size_um / base_pixel_um if base_pixel_um > 0 else 1.0
        if not math.isfinite(pixel_scale) or pixel_scale <= 0.0:
            pixel_scale = 1.0

        return MapCellPosition(x_px=x_px, y_px=y_px, pixel_scale=pixel_scale)

    def resolve_map_pixel_to_fov(
        self,
        x_value: float,
        y_value: float,
        *,
        map_id: Optional[str] = None,
    ) -> Optional[MapPixelLocalization]:
        if map_id is None:
            map_id = self._active_map_id
        if not (self._map_mode_enabled and map_id):
            return None

        try:
            layer = self._get_map_layer(map_id)
        except Exception:
            return None

        hit = layer.localize_map_pixel(x_value, y_value)
        if hit is None:
            return None

        try:
            map_id_str = str(map_id)
            fov_name = str(hit.fov_name)
            local_x_px = float(hit.local_x_px)
            local_y_px = float(hit.local_y_px)
            pixel_scale = float(hit.pixel_scale)
        except Exception:
            return None

        return MapPixelLocalization(
            map_id=map_id_str,
            fov_name=fov_name,
            local_x_px=local_x_px,
            local_y_px=local_y_px,
            pixel_scale=pixel_scale,
        )

    def _selected_mask_names(self) -> Tuple[str, ...]:
        controls = getattr(self.ui_component, "mask_display_controls", {})
        if not isinstance(controls, dict):
            return ()
        selected = []
        for name, checkbox in controls.items():
            try:
                if bool(getattr(checkbox, "value", False)):
                    selected.append(str(name))
            except Exception:
                continue
        return tuple(selected)

    def _ensure_mask_cache(self, fov_name: str) -> None:
        if not self.masks_available:
            return
        if fov_name in self.mask_cache:
            return
        try:
            self.load_fov(fov_name)
        except Exception:
            if self._debug:
                logger.debug(f"[viewer] Failed to prime mask cache for {fov_name}")

    def _get_mask_array(self, fov_name: str, mask_name: str):
        self._ensure_mask_cache(fov_name)
        label_entry = self.label_masks_cache.get(fov_name, {}).get(mask_name)
        mask_candidate = None
        if isinstance(label_entry, dict):
            mask_candidate = label_entry.get(1)
        if mask_candidate is None:
            mask_candidate = self.mask_cache.get(fov_name, {}).get(mask_name)
        if mask_candidate is None:
            return None
        try:
            return mask_candidate.compute()
        except AttributeError:
            return np.asarray(mask_candidate)
        except Exception:
            return None

    def _tooltip_columns(self) -> Tuple[str, ...]:
        """Cell-table columns the hover tooltip shows: the displayed channels,
        then the labels ticked in the annotation panel."""
        selector = getattr(getattr(self, "ui_component", None), "channel_selector", None)
        names = list(getattr(selector, "value", ()) or ())
        names.extend(getattr(self, "selected_tooltip_labels", ()) or ())
        return tuple(dict.fromkeys(str(name) for name in names if name))

    def _ensure_tooltip_columns(self) -> None:
        """Materialise the tooltip's columns before the hovered row is read.

        A lazy (Parquet) cell table holds only the spine until a column is asked
        for (#141), so the row the tooltip reads had no marker or label values
        and the tooltip showed nothing but the mask ID.  Each column is fetched
        once, complete, on the first hover that needs it; ``ensure_columns`` is a
        no-op for an eager table and for names that are not columns (a channel
        with no matching marker column).
        """
        try:
            self.ensure_columns(self._tooltip_columns())
        except Exception:
            logger.warning("[viewer] Could not load the tooltip's cell-table columns.", exc_info=True)

    def _lookup_mask_hit(
        self,
        fov_name: str,
        local_x: float,
        local_y: float,
        *,
        map_id: Optional[str] = None,
    ) -> Optional[MaskHit]:
        if not self.masks_available:
            return None

        mask_names = self._selected_mask_names()
        if not mask_names:
            return None

        try:
            ix = int(math.floor(local_x))
            iy = int(math.floor(local_y))
        except (TypeError, ValueError):
            return None
        if ix < 0 or iy < 0:
            return None

        for mask_name in mask_names:
            mask_array = self._get_mask_array(fov_name, mask_name)
            if mask_array is None or mask_array.size == 0:
                continue
            if iy >= mask_array.shape[0] or ix >= mask_array.shape[1]:
                continue
            try:
                mask_value = int(mask_array[iy, ix])
            except Exception:
                continue
            if mask_value == 0:
                continue

            cell_row = None
            if self.cell_table is not None:
                self._ensure_tooltip_columns()
                try:
                    cell_row = resolve_cell_record(
                        self.cell_table,
                        fov_value=fov_name,
                        mask_name=mask_name,
                        mask_id=mask_value,
                        fov_key=self.fov_key,
                        label_key=self.label_key,
                        mask_key=self.mask_key,
                    )
                except Exception:
                    cell_row = None

            return MaskHit(
                fov_name=str(fov_name),
                mask_name=str(mask_name),
                mask_id=int(mask_value),
                local_x_px=float(local_x),
                local_y_px=float(local_y),
                map_id=map_id,
                cell_record=cell_row,
            )

        return None

    def resolve_mask_hit_at_viewport(self, x_px: float, y_px: float) -> Optional[MaskHit]:
        if not self.masks_available:
            return None

        if self._map_mode_active and self._active_map_id:
            localization = self.resolve_map_pixel_to_fov(x_px, y_px, map_id=self._active_map_id)
            if localization is None:
                return None
            return self._lookup_mask_hit(
                localization.fov_name,
                localization.local_x_px,
                localization.local_y_px,
                map_id=localization.map_id,
            )

        selector = getattr(self.ui_component, "image_selector", None)
        fov_name = selector.value if selector is not None else None
        if not fov_name:
            return None
        return self._lookup_mask_hit(fov_name, x_px, y_px)

    def _update_map_mask_highlights(self) -> None:
        display = getattr(self, "image_display", None)
        if display is None:
            return

        base_image = display._materialize_combined()
        if base_image is None:
            return

        selections = getattr(display, "selected_masks_label", None)
        if not (self._map_mode_active and self._active_map_id and selections):
            display.img_display.set_data(base_image)
            display.fig.canvas.draw_idle()
            return

        try:
            layer = self._get_map_layer(self._active_map_id)
        except Exception:
            display.img_display.set_data(base_image)
            display.fig.canvas.draw_idle()
            return

        tile_viewports = layer.last_tile_viewports()
        if not tile_viewports:
            display.img_display.set_data(base_image)
            display.fig.canvas.draw_idle()
            return

        overlay = np.array(base_image, copy=True)
        applied = False
        style = self.selection_style

        for selection in selections:
            fov_name = getattr(selection, "fov", None)
            mask_name = getattr(selection, "mask", None)
            mask_id = getattr(selection, "mask_id", None)
            if not (fov_name and mask_name and isinstance(mask_id, int)):
                continue

            viewport_info = tile_viewports.get(str(fov_name))
            if viewport_info is None:
                continue

            region_xy = getattr(viewport_info, "region_xy", None)
            region_ds = getattr(viewport_info, "region_ds", None)
            if region_xy is None or region_ds is None:
                continue

            mask_array = self._get_mask_array(str(fov_name), str(mask_name))
            if mask_array is None or mask_array.size == 0:
                continue

            try:
                x_min_px, x_max_px, y_min_px, y_max_px = (int(region_xy[0]), int(region_xy[1]), int(region_xy[2]), int(region_xy[3]))
            except Exception:
                continue

            if x_min_px >= x_max_px or y_min_px >= y_max_px:
                continue

            try:
                mask_region = mask_array[y_min_px:y_max_px, x_min_px:x_max_px]
            except Exception:
                continue
            if mask_region.size == 0:
                continue

            downsample = max(1, int(getattr(viewport_info, "downsample_factor", 1)))
            mask_region = mask_region[::downsample, ::downsample]
            if mask_region.size == 0:
                continue

            try:
                mask_binary = mask_region == mask_id
            except Exception:
                continue
            if not np.any(mask_binary):
                continue

            dest_x0 = max(0, int(getattr(viewport_info, "dest_x0", 0)))
            dest_x1 = max(dest_x0, int(getattr(viewport_info, "dest_x1", dest_x0)))
            dest_y0 = max(0, int(getattr(viewport_info, "dest_y0", 0)))
            dest_y1 = max(dest_y0, int(getattr(viewport_info, "dest_y1", dest_y0)))

            if dest_x0 >= dest_x1 or dest_y0 >= dest_y1:
                continue

            section_view = overlay[dest_y0:dest_y1, dest_x0:dest_x1]
            if section_view.size == 0:
                continue

            # ``paint_selection`` clips the cell to the tile's section.
            if paint_selection(
                section_view,
                mask_binary.astype(np.uint8),
                style,
                downsample_factor=downsample,
            ):
                applied = True

        if applied:
            display.img_display.set_data(overlay)
        else:
            display.img_display.set_data(base_image)
        display.fig.canvas.draw_idle()

    def _apply_map_painter_overlay(self) -> None:
        """Overlay mask painter colors on the current map view.

        This method is analogous to ``_update_map_mask_highlights`` but reads
        from the global cell-color registry (populated by the mask painter
        plugin) instead of the highlight selection set.  It applies colored
        outlines for each class directly onto the already-rendered stitched
        map image, bypassing the per-tile render cache.

        Call order in ``update_display``:
            1. ``_apply_map_painter_overlay()`` — paint class colors onto base
            2. ``_update_map_mask_highlights()`` — overlay selection highlights
               on top
        """
        if not (self._map_mode_active and self._active_map_id and self._is_mask_painter_enabled()):
            return

        display = getattr(self, "image_display", None)
        if display is None:
            return

        base_image = display._materialize_combined()
        if base_image is None:
            return

        try:
            layer = self._get_map_layer(self._active_map_id)
        except Exception:
            return

        tile_viewports = layer.last_tile_viewports()
        if not tile_viewports:
            return

        mask_key = getattr(self, "mask_key", None)
        if not mask_key:
            return

        overlay = np.array(base_image, copy=True)
        applied = False
        painter = self._get_mask_painter()

        for fov_name, viewport_info in tile_viewports.items():
            if painter is not None:
                state_maps_helper = getattr(painter, "get_effective_state_maps_for_fov", None)
                if callable(state_maps_helper):
                    (cell_colors, border_color_map_for_fov,
                     mode_map_for_fov, opacity_map_for_fov) = state_maps_helper(str(fov_name))
                else:
                    color_helper = getattr(painter, "get_effective_color_map_for_fov", None)
                    cell_colors = color_helper(str(fov_name)) if callable(color_helper) else get_all_cell_colors_for_fov(str(fov_name))
                    mode_helper = getattr(painter, "get_effective_mode_map_for_fov", None)
                    mode_map_for_fov = mode_helper(str(fov_name)) if callable(mode_helper) else painter.get_mode_map_for_fov(str(fov_name))
                    opacity_helper = getattr(painter, "get_effective_opacity_map_for_fov", None)
                    opacity_map_for_fov = opacity_helper(str(fov_name)) if callable(opacity_helper) else painter.get_opacity_map_for_fov(str(fov_name))
                    border_color_helper = getattr(painter, "get_effective_border_color_map_for_fov", None)
                    border_color_map_for_fov = border_color_helper(str(fov_name)) if callable(border_color_helper) else {}
            else:
                cell_colors = get_all_cell_colors_for_fov(str(fov_name))
                mode_map_for_fov = {}
                opacity_map_for_fov = {}
                border_color_map_for_fov = {}
            if not cell_colors:
                continue

            mask_array = self._get_mask_array(str(fov_name), str(mask_key))
            if mask_array is None or mask_array.size == 0:
                continue

            region_xy = getattr(viewport_info, "region_xy", None)
            if region_xy is None:
                continue

            try:
                x_min_px = int(region_xy[0])
                x_max_px = int(region_xy[1])
                y_min_px = int(region_xy[2])
                y_max_px = int(region_xy[3])
            except Exception:
                continue

            if x_min_px >= x_max_px or y_min_px >= y_max_px:
                continue

            try:
                mask_region = mask_array[y_min_px:y_max_px, x_min_px:x_max_px]
            except Exception:
                continue
            if mask_region.size == 0:
                continue

            downsample = max(1, int(getattr(viewport_info, "downsample_factor", 1)))
            mask_region_ds = mask_region[::downsample, ::downsample]
            if mask_region_ds.size == 0:
                continue

            dest_x0 = max(0, int(getattr(viewport_info, "dest_x0", 0)))
            dest_x1 = max(dest_x0, int(getattr(viewport_info, "dest_x1", dest_x0)))
            dest_y0 = max(0, int(getattr(viewport_info, "dest_y0", 0)))
            dest_y1 = max(dest_y0, int(getattr(viewport_info, "dest_y1", dest_y0)))

            if dest_x0 >= dest_x1 or dest_y0 >= dest_y1:
                continue

            section_view = overlay[dest_y0:dest_y1, dest_x0:dest_x1]
            if section_view.size == 0:
                continue

            show_borders = painter.get_show_borders() if painter is not None else True
            border_alpha = painter.get_border_alpha() if painter is not None else 1.0

            rows = min(section_view.shape[0], mask_region_ds.shape[0])
            cols = min(section_view.shape[1], mask_region_ds.shape[1])
            if rows <= 0 or cols <= 0:
                continue

            painted = apply_registry_colors(
                section_view[:rows, :cols],
                fov=str(fov_name),
                mask_regions={str(mask_key): mask_region_ds[:rows, :cols]},
                outline_thickness=int(getattr(self, "mask_outline_thickness", 1)),
                downsample_factor=downsample,
                color_map=cell_colors,
                border_color_map=border_color_map_for_fov,
                mode_map=mode_map_for_fov,
                opacity_map=opacity_map_for_fov,
                show_borders=show_borders,
                border_alpha=border_alpha,
            )
            if np.any(painted != section_view[:rows, :cols]):
                section_view[:rows, :cols] = painted
                applied = True

        if applied:
            # Update combined so _update_map_mask_highlights builds on top of
            # the painted image rather than the raw rendered base.
            display.combined = overlay
            display.img_display.set_data(overlay)
            display.fig.canvas.draw_idle()

    def after_all_plugins_loaded(self):
        # loop through all the attributes of self.SidePlots, call the `after_all_plugins_loaded`` method
        for attr_name in dir(self.SidePlots):
            attr = getattr(self.SidePlots, attr_name)
            if isinstance(attr, PluginBase):
                if self._debug:
                    logger.debug(f"Calling after_all_plugins_loaded for {attr_name}")
                try:
                    attr.after_all_plugins_loaded()
                except Exception as exc:
                    logger.warning(f"[viewer] after_all_plugins_loaded failed for {attr_name}: {exc}")

        # The only hook both ``run_viewer()`` and ``load_cell_table()`` call
        # after ``display_ui()``, which makes it the one place where the data
        # mapping can be filled from a table that may have arrived after the
        # widgets were built (#142).  Guarded: a dataset that defeats discovery
        # must not stop the viewer from opening.
        try:
            self.refresh_data_mapping_options()
        except Exception:
            logger.debug("[viewer] Refreshing the data-mapping options failed.", exc_info=True)
        try:
            self.maybe_show_setup_dialog()
        except Exception:
            logger.debug("[viewer] The guided setup dialog could not be opened.", exc_info=True)


    def dynamically_load_plugins(self, allow_plugins: Optional[Iterable[str]] = None):
        plugin_dir = os.path.join(os.path.dirname(__file__), 'plugin')
        allowed = set(allow_plugins) if allow_plugins is not None else None
        for filename in os.listdir(plugin_dir):
            if filename.endswith('.py') and not filename.startswith('_'):
                if self._debug:
                    logger.debug(f"Loading plugin: {filename}")
                module_name = filename[:-3]
                if allowed is not None and module_name not in allowed:
                    continue
                module_path = f"ueler.viewer.plugin.{module_name}"
                module = importlib.import_module(module_path)

                for attr_name in dir(module):
                    plugin_candidate = getattr(module, attr_name)
                    if (
                        isinstance(plugin_candidate, type)
                        and issubclass(plugin_candidate, PluginBase)
                        and plugin_candidate is not PluginBase
                    ):
                        try:
                            instance = plugin_candidate(self, 6, 3)
                            self.SidePlots.__dict__[f"{module_name}_output"] = instance
                            if module_name == 'roi_manager_plugin':
                                self.roi_plugin = instance
                        except Exception as exc:
                            logger.warning(f"[viewer] Failed to load plugin {module_name}: {exc}")
                        

    def setup_event_connections(self):
        # Handle cache size changes
        self.ui_component.cache_size_input.observe(self.on_cache_size_change, names='value')

    def on_downsample_factor_changed(self, new_factor: int) -> None:
        try:
            factor = max(1, int(new_factor))
        except (TypeError, ValueError):
            factor = 1

        if factor == getattr(self, "current_downsample_factor", factor):
            self.current_downsample_factor = factor
            return

        self.current_downsample_factor = factor

        # Every pyramid wrapper follows the factor, whichever source opened it:
        # local OME-TIFF, a BIA OME-TIFF study or a Zarr store (data-source
        # mode runs as "bia"). A wrapper left at its opening factor serves a
        # smaller array than the renderer expects.
        for resource in self.image_cache.values():
            if isinstance(resource, OMEFovWrapper):
                resource.set_downsample_factor(factor)

    def _close_image_resource(self, resource) -> None:
        close_fn = getattr(resource, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                if self._debug:
                    logger.debug(f"[viewer] Failed to close image resource: {resource}")

    def on_cache_size_change(self, change):
        """Handle changes to the cache size input."""
        self.max_cache_size = self.ui_component.cache_size_input.value
        logger.info(f"Cache size set to {self.max_cache_size}.")

        # Trim caches if necessary
        while len(self.image_cache) > self.max_cache_size:
            removed_fov, resource = self.image_cache.popitem(last=False)
            self._close_image_resource(resource)
            self._drop_cached_channels(removed_fov)
            logger.info(f"Removed FOV '{removed_fov}' from image cache due to cache size limit.")

        while len(self.mask_cache) > self.max_cache_size:
            removed_fov, _ = self.mask_cache.popitem(last=False)
            self.edge_masks_cache.pop(removed_fov, None)
            self.label_masks_cache.pop(removed_fov, None)
            logger.info(f"Removed FOV '{removed_fov}' from mask cache due to cache size limit.")

        while len(self.annotation_cache) > self.max_cache_size:
            removed_fov, _ = self.annotation_cache.popitem(last=False)
            self.annotation_label_cache.pop(removed_fov, None)
            logger.info(f"Removed FOV '{removed_fov}' from annotation cache due to cache size limit.")

    def _ensure_channel_max_computed(self, fov_name, channel_name):
        if channel_name in self.channel_max_values:
            return

        fov_images = self.image_cache.get(fov_name)
        if isinstance(fov_images, OMEFovWrapper):
            arr = fov_images[channel_name]
            if arr is None:
                return
            try:
                ch_max = arr.max().compute()
            except Exception:
                ch_max = 0
            
            dtype = getattr(arr, "dtype", None)
            if dtype is not None and np.issubdtype(dtype, np.integer):
                dtype_limit = float(np.iinfo(dtype).max)
            elif dtype is not None and np.issubdtype(dtype, np.floating):
                dtype_limit = float(np.finfo(dtype).max)
            else:
                dtype_limit = float(ch_max) if ch_max is not None else 65535.0
            
            display_max = float(ch_max)
            merge_channel_max(channel_name, self.channel_max_values, display_max, dtype_limit)

    def _ome_tiff_path(self, fov_name):
        """The OME-TIFF file of *fov_name* in ``base_folder``, or ``None``."""
        for pattern in (
            f"{fov_name}.ome.tif*",
            f"{fov_name}.ome.tiff*",
            f"{fov_name}.tif",
            f"{fov_name}.tiff",
        ):
            matches = sorted(glob.glob(os.path.join(self.base_folder, pattern)))
            if matches:
                return matches[0]
        return None

    def load_fov(self, fov_name, requested_channels=None, frame_index=None):
        """Load images and masks for a FOV into the cache."""
        target_frame_index = self.frame_index_by_fov.get(
            fov_name,
            self.current_frame_index if frame_index is None else frame_index,
        )

        if self._fov_mode == "ome-tiff" and fov_name not in self.image_cache:
            path = self._ome_tiff_path(fov_name)
            if path is not None:
                wrapper = OMEFovWrapper(path, ds_factor=self.current_downsample_factor)
                wrapper.set_frame_index(target_frame_index)
                self.image_cache[fov_name] = wrapper
                self.frame_index_by_fov[fov_name] = wrapper.current_frame_index
                self.ome_fov_metadata[fov_name] = wrapper.metadata
                
                # We do NOT compute max for all channels here anymore to avoid memory spikes.
                # Instead, we compute it on demand in _ensure_channel_max_computed.
                
                self.image_cache.move_to_end(fov_name)

        # Remote (BIA) FOV population. Folder mode yields a {channel: None} dict
        # (filled lazily below); OME mode yields an OMEFovWrapper (streamed/cached).
        if self._fov_mode == "bia" and fov_name not in self.image_cache:
            obj = self._data_source.open_fov(fov_name, self.current_downsample_factor)
            self.image_cache[fov_name] = obj
            if isinstance(obj, OMEFovWrapper):
                obj.set_frame_index(target_frame_index)
                self.frame_index_by_fov[fov_name] = obj.current_frame_index
                self.ome_fov_metadata[fov_name] = obj.metadata
            self.image_cache.move_to_end(fov_name)

        # Load images if not in cache (local folder mode only)
        if fov_name not in self.image_cache:
            # Load channel structures
            channels = load_channel_struct_fov(fov_name, self.base_folder)
            if channels is None:
                # Never cache the None: every later lookup would subscript it.
                raise FileNotFoundError(
                    f"No image data found for FOV '{fov_name}' in {self.base_folder}."
                )
            # Add to cache
            self.image_cache[fov_name] = channels

        if isinstance(self.image_cache[fov_name], OMEFovWrapper):
            wrapper = self.image_cache[fov_name]
            wrapper.set_frame_index(target_frame_index)
            self.frame_index_by_fov[fov_name] = wrapper.current_frame_index
            self.ome_fov_metadata[fov_name] = wrapper.metadata

        # If the requested channels are not provided, take the first channel
        if requested_channels is None:
            channel_list = list(self.image_cache[fov_name].keys())
            requested_channels = (channel_list[0],)

        for ch in requested_channels:
            if isinstance(self.image_cache[fov_name], OMEFovWrapper):
                self._ensure_channel_max_computed(fov_name, ch)
            # for self.image_cache[fov_name][ch] is None, load the image
            elif self.image_cache[fov_name][ch] is None:
                # Load images for FOV (remote BIA source or local disk)
                if self._fov_mode == "bia":
                    self.image_cache[fov_name][ch] = self._data_source.load_channel(
                        fov_name, ch, self.channel_max_values,
                        compute_stats=not getattr(self, '_map_mode_active', False),
                    )
                else:
                    self.image_cache[fov_name][ch] = load_one_channel_fov(
                        fov_name, self.base_folder, self.channel_max_values, ch,
                        compute_stats=not getattr(self, '_map_mode_active', False),
                    )
                self._sync_channel_controls(ch)

        self.image_cache.move_to_end(fov_name)

        # Remove least recently used if cache exceeds max size
        while len(self.image_cache) > self.max_cache_size:
            removed_fov, resource = self.image_cache.popitem(last=False)
            self._close_image_resource(resource)
            self._drop_cached_channels(removed_fov)
            logger.info(f"Removed FOV '{removed_fov}' from image cache.")
            self._invalidate_map_tiles_for_fov(removed_fov)

        else:
            # Move the accessed FOV to the end to mark it as recently used
            self.image_cache.move_to_end(fov_name)

        # Load masks only if masks are available
        if self.masks_available:
            # Remote (BIA) masks are fetched into the flat local masks_folder so
            # the existing load_masks_for_fov path runs unchanged.
            if self._fov_mode == "bia" and fov_name not in self.mask_cache:
                self._data_source.prefetch_masks(fov_name)
            # In map mode, skip mask loading when no mask overlay is active
            if getattr(self, '_map_mode_active', False):
                _ui = getattr(self, 'ui_component', None)
                _mask_controls = getattr(_ui, 'mask_display_controls', {}) if _ui else {}
                if _mask_controls and not any(getattr(cb, 'value', False) for cb in _mask_controls.values()):
                    self.mask_cache.setdefault(fov_name, {})
                    self.label_masks_cache.setdefault(fov_name, {})
                    self.edge_masks_cache.setdefault(fov_name, {})
                    # Skip - no mask overlays active in map mode
                    pass
                else:
                    self._load_masks_into_cache(fov_name)
            else:
                self._load_masks_into_cache(fov_name)

            # Update global mask names set
            self.mask_names = sorted(self.mask_names_set)

        # Load annotations if available
        if self.annotations_available:
            self._load_annotations_into_cache(fov_name)

    def _pixel_annotation_dir(self) -> Optional[Path]:
        """UELer's own folder of pixel annotations, under the dataset's settings folder."""
        try:
            from ..pixel_clustering import pixel_annotation_dir

            return pixel_annotation_dir(self)
        except Exception:
            return None

    def _annotation_folders(self) -> List[str]:
        """Every existing annotation folder, in priority order: the dataset's, added ones, UELer's own."""
        candidates = [getattr(self, "annotations_folder", None)]
        candidates.extend(getattr(self, "_extra_annotation_folders", []) or [])
        candidates.append(self._pixel_annotation_dir())
        folders: List[str] = []
        for folder in candidates:
            if not folder:
                continue
            folder = os.path.abspath(str(folder))
            if folder not in folders and os.path.isdir(folder):
                folders.append(folder)
        return folders

    def _annotation_scope_fovs(self) -> List[str]:
        """FOVs whose pixel annotations **Annotation:** offers: the active map's tiles, else the FOV on screen.

        In map mode the FOV selector is disabled and keeps the FOV shown before,
        which need not be on the map at all.
        """
        if getattr(self, "_map_mode_active", False) and getattr(self, "_active_map_id", None):
            descriptor = (getattr(self, "_map_descriptors", None) or {}).get(self._active_map_id)
            tiles = [str(spec.name) for spec in getattr(descriptor, "fovs", ()) or ()]
            if tiles:
                return tiles
        selector = getattr(getattr(self, "ui_component", None), "image_selector", None)
        fov = getattr(selector, "value", None)
        return [str(fov)] if fov else []

    def _annotation_names_for(self, fovs: Sequence[str]) -> List[str]:
        """Annotation layers any of *fovs* has, sorted.

        Read from the cache; in map mode also from the file names in the
        annotation folders, since most tiles are not loaded until they are drawn.
        """
        names = set()
        for fov in fovs:
            names.update(self.annotation_cache.get(fov, {}).keys())
        if getattr(self, "_map_mode_active", False):
            wanted = set(fovs)
            for folder in self._annotation_folders():
                try:
                    names.update(self._annotation_names_in(folder, only=wanted))
                except OSError:
                    continue
        return sorted(names)

    def _refresh_annotations_for_scope(self) -> None:
        """Offer the annotation layers of the map just activated (or the FOV just returned to)."""
        if getattr(self, "annotations_available", False):
            self._refresh_annotation_selector()

    def _refresh_annotation_selector(self):
        """Offer the annotation layers of the FOV on screen (or the map's tiles) and enable the controls."""
        selector = getattr(self.ui_component, "annotation_selector", None)
        display_toggle = getattr(self.ui_component, "annotation_display_checkbox", None)
        available_annotation_names = self._annotation_names_for(self._annotation_scope_fovs())

        option_pairs = [(name, name) for name in available_annotation_names]

        note = getattr(self.ui_component, "annotation_location_note", None)
        if note is not None:
            text = "" if available_annotation_names else self._annotation_location_text()
            note.value = text
            note.layout.display = "" if text else "none"

        if selector is not None:
            selector.options = option_pairs
            if available_annotation_names:
                if self.active_annotation_name not in available_annotation_names:
                    self.active_annotation_name = available_annotation_names[0]
                selector.value = self.active_annotation_name
            else:
                selector.value = None
        if display_toggle is not None:
            has_options = bool(available_annotation_names)
            display_toggle.disabled = not has_options
            if not has_options:
                display_toggle.value = False
                self.annotation_display_enabled = False

        self._refresh_annotation_control_states()

    def _load_annotations_into_cache(self, fov_name):
        """Read *fov_name*'s pixel annotations from every annotation folder into the caches."""
        if fov_name not in self.annotation_cache:
            source = self._data_source
            if (
                self._fov_mode == "bia"
                and getattr(source, "has_annotations", False)
                and hasattr(source, "prefetch_annotations")
            ):
                source.prefetch_annotations(fov_name)
            annotation_dict = load_annotations_for_fov(
                fov_name,
                self._annotation_folders(),
                self.annotation_names_set,
            )
            self.annotation_cache[fov_name] = annotation_dict or {}
            self.annotation_label_cache[fov_name] = {}
            self.annotation_names_set.update(annotation_dict.keys())

            for annotation_name, annotation_array in annotation_dict.items():
                self.annotation_label_cache[fov_name][annotation_name] = {}
                for factor in self.downsample_factors:
                    ds = annotation_array[::factor, ::factor]
                    self.annotation_label_cache[fov_name][annotation_name][factor] = ds

                sample_values = _unique_annotation_values(annotation_array)
                if sample_values.size == 0:
                    sample_values = np.array([0], dtype=np.int32)
                unique_ids = sorted({int(v) for v in sample_values})

                existing_ids = self.annotation_class_ids.get(annotation_name, [])
                merged_ids = sorted(set(existing_ids) | set(unique_ids))
                self.annotation_class_ids[annotation_name] = merged_ids

                existing_palette = self.annotation_palettes.get(annotation_name, {})
                palette = apply_color_defaults(merged_ids, existing_palette)
                self.annotation_palettes[annotation_name] = dict(palette)

                existing_labels = self.annotation_class_labels.get(annotation_name)
                if existing_labels is None:
                    existing_labels = dict(self._class_names_from_files().get(annotation_name, {}))
                for class_id in merged_ids:
                    key = str(class_id)
                    if key not in existing_labels:
                        existing_labels[key] = str(class_id)
                self.annotation_class_labels[annotation_name] = existing_labels
            self.annotation_names = sorted(self.annotation_names_set)
        else:
            self.annotation_cache.move_to_end(fov_name)

        while len(self.annotation_cache) > self.max_cache_size:
            removed_fov, _ = self.annotation_cache.popitem(last=False)
            self.annotation_label_cache.pop(removed_fov, None)

    @update_status_bar
    def on_image_change(self, change):
        # Setting the channel selection and rebuilding the controls each ask
        # for a render; the batch makes the switch render once. It is flushed
        # before the selection highlights are re-applied below, which must
        # follow the render.
        with _batched_display_updates(self):
            self._load_selected_fov_and_controls()

        if self.initialized:
            self._reapply_selection_highlights()

        ax = self.image_display.ax

        toolbar = getattr(self.image_display.fig.canvas, "toolbar", None)
        nav_stack = getattr(toolbar, "_nav_stack", None) if toolbar is not None else None
        elements = getattr(nav_stack, "_elements", None) if nav_stack is not None else None

        if elements:
            nav_stack_element = elements[0]
            try:
                existing_view, existing_bboxes = nav_stack_element[ax]
            except KeyError:
                existing_view, existing_bboxes = ({}, ())
            existing_view = dict(existing_view)
            existing_view['xlim'] = ax.get_xlim()
            existing_view['ylim'] = ax.get_ylim()
            nav_stack_element[ax] = (existing_view, existing_bboxes)
        elif toolbar is not None and hasattr(toolbar, "push_current"):
            toolbar.push_current()

        # Refresh grid panes when a new FOV is loaded in grid mode
        if self._grid_display is not None and self.initialized:
            self._update_grid_display(self.current_downsample_factor)

        self.inform_plugins('on_fov_change')
        check_untabled = getattr(self, "check_untabled_labels", None)
        if callable(check_untabled):
            check_untabled()

    # ------------------------------------------------------------------
    # Mask labels with no cell-table row (see ueler/viewer/untabled_labels.py)
    # ------------------------------------------------------------------

    def _untabled_labels_notice(self):
        notice = getattr(self, "_untabled_notice", None)
        if notice is None:
            try:
                import ipywidgets as _widgets

                notice = UntabledLabelsNotice(_widgets, self._on_untabled_label_choice)
            except Exception:
                logger.debug("[masks] could not build the untabled-labels notice.", exc_info=True)
                return None
            self._untabled_notice = notice
        return notice

    def _table_labels_for_fov(self, fov_name):
        """Label values of the cell-table rows of *fov_name*, or ``None`` without a usable table."""
        table = getattr(self, "cell_table", None)
        fov_key = getattr(self, "fov_key", None)
        label_key = getattr(self, "label_key", None)
        if table is None or not fov_key or not label_key:
            return None
        try:
            if fov_key not in table.columns or label_key not in table.columns:
                return None
            rows = table.loc[table[fov_key].astype(str) == str(fov_name), label_key]
        except Exception:
            logger.debug("[masks] could not read the table labels of %s.", fov_name, exc_info=True)
            return None
        return rows.to_numpy()

    def _apply_untabled_label_choice(self, fov_name, masks_dict):
        """Hide the labels with no table row in the layers the user chose to hide them in."""
        decisions = getattr(self, "_untabled_decisions", {})
        hidden = [name for name, choice in decisions.items() if choice == UNTABLED_HIDE and name in masks_dict]
        if not hidden:
            return masks_dict
        labels = self._table_labels_for_fov(fov_name)
        if labels is None:
            return masks_dict
        masks_dict = dict(masks_dict)
        for name in hidden:
            if masks_dict[name] is not None:
                masks_dict[name] = keep_only_labels(masks_dict[name], labels)
        return masks_dict

    def check_untabled_labels(self):
        """Ask about the Mask key layer's labels that have no cell-table row, when it is shown.

        Only the layer named by the Mask key is checked, and only while its
        checkbox is ticked and the user has not answered for it yet.
        """
        notice = getattr(self, "_untabled_notice", None)
        if notice is None or not getattr(self, "masks_available", False):
            return
        mask_name = getattr(self, "mask_key", None)
        decision = getattr(self, "_untabled_decisions", {}).get(mask_name)
        controls = getattr(getattr(self, "ui_component", None), "mask_display_controls", {}) or {}
        checkbox = controls.get(mask_name)
        if checkbox is None or not checkbox.value:
            notice.clear()
            return
        if decision == UNTABLED_HIDE:
            notice.confirm_hidden(mask_name)
            return
        if decision == UNTABLED_KEEP:
            notice.clear()
            return
        try:
            fov_name = self.ui_component.image_selector.value
            labels = self._table_labels_for_fov(fov_name)
            mask = self.mask_cache.get(fov_name, {}).get(mask_name)
            if labels is None or mask is None:
                notice.clear()
                return
            if int(np.prod(getattr(mask, "shape", (0,)))) > UNTABLED_MAX_PIXELS:
                logger.info("[masks] %s in %s is too large to check for labels without a table row.", mask_name, fov_name)
                notice.clear()
                return
            untabled, total, largest = untabled_summary(mask, labels)
        except Exception:
            logger.debug("[masks] untabled-label check failed.", exc_info=True)
            notice.clear()
            return
        if untabled:
            notice.ask(mask_name, untabled, total, largest)
        else:
            notice.clear()

    def _on_untabled_label_choice(self, choice):
        notice = getattr(self, "_untabled_notice", None)
        mask_name = getattr(notice, "mask_name", None) or getattr(self, "mask_key", None)
        if not mask_name:
            return
        decisions = getattr(self, "_untabled_decisions", None)
        if decisions is None:
            decisions = self._untabled_decisions = {}
        previous = decisions.get(mask_name)
        # "show" undoes a hide and, like "keep", stops the question for this layer.
        decisions[mask_name] = UNTABLED_KEEP if choice == "show" else choice
        if (previous == UNTABLED_HIDE) != (decisions[mask_name] == UNTABLED_HIDE):
            # Reload every cached FOV's masks so the choice applies everywhere.
            self.mask_cache.clear()
            self.edge_masks_cache.clear()
            self.label_masks_cache.clear()
            fov_name = self.ui_component.image_selector.value
            if fov_name:
                self._load_masks_into_cache(fov_name)
            self.update_display(self.current_downsample_factor)
        self.check_untabled_labels()

    def _load_selected_fov_and_controls(self):
        """Load the FOV chosen in the selector and rebuild the controls for it."""
        previous_channels = self.ui_component.channel_selector.value  # Keep previous channel selections

        # Load the selected FOV
        self.load_fov(self.ui_component.image_selector.value)

        # Update image dimensions
        fov_name = self.ui_component.image_selector.value
        fov_images = self.image_cache[fov_name]
        if isinstance(fov_images, OMEFovWrapper):
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "[viewer] Using OME metadata for %s dimensions on image change; reported shape=%s",
                    fov_name,
                    fov_images.shape,
                )
            self.height, self.width = fov_images.shape
        else:
            try:
                first_channel_name, first_channel_image = next(iter(fov_images.items()))
            except StopIteration as exc:
                raise ValueError(f"No channel data found for FOV '{fov_name}'.") from exc
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "[viewer] Sampling channel %s for %s dimensions during image change; shape=%s",
                    first_channel_name,
                    fov_name,
                    getattr(first_channel_image, "shape", None),
                )
            self.height, self.width = first_channel_image.shape
        # In map mode the canvas viewport and image_display dimensions are
        # managed exclusively by _set_map_canvas_dimensions().  Overwriting
        # them here with single-FOV pixel dimensions (e.g. 1024×1024) places
        # the viewport inside the map's coordinate space at a region that has
        # no tiles, producing a black square view.  on_image_change is invoked
        # by load_cell_table → _refresh_viewer_state regardless of map mode.
        if not getattr(self, '_map_mode_active', False):
            self.image_display.height = self.height
            self.image_display.width = self.width

            # Update axis limits
            self.image_display.ax.set_xlim(0, self.width)
            self.image_display.ax.set_ylim(self.height, 0)
            # Render the new FOV at the factor for its whole view, and record
            # that view so the pre-draw hook does not render it again.
            adopt_current_view(self.image_display)

        # Update channel names
        new_channel_options = list(fov_images.keys())
        self.channel_names_set.update(new_channel_options)
        self.ui_component.channel_selector.allowed_tags = new_channel_options

        # Keep previous selections if they exist in the new image
        new_selection = tuple(ch for ch in previous_channels if ch in new_channel_options)
        if new_selection:
            self.ui_component.channel_selector.value = new_selection
        elif self.cell_table is not None or not self.initialized:
            # During initial startup (not yet initialized) always select the first
            # channel so update_display produces a visible image even in simple
            # viewer mode (no cell_table). Fixes #84.
            self.ui_component.channel_selector.value = (new_channel_options[0],) if new_channel_options else ()
        else:
            self.ui_component.channel_selector.value = ()

        # Remove controls for channels that no longer exist
        channels_to_remove = [ch for ch in self.ui_component.color_controls if ch not in new_channel_options]
        for ch in channels_to_remove:
            del self.ui_component.color_controls[ch]
            del self.ui_component.contrast_min_controls[ch]
            del self.ui_component.contrast_max_controls[ch]
            if ch in self.ui_component.channel_visibility_controls:
                del self.ui_component.channel_visibility_controls[ch]

        # Update mask controls only if masks are available
        if self.masks_available:
            if self.ui_component.image_selector.value in self.mask_cache:
                available_masks = self.mask_cache[self.ui_component.image_selector.value].keys()
            else:
                available_masks = []

            # Update mask display controls
            for mask_name in self.mask_names:
                if mask_name not in available_masks:
                    # Disable mask controls if mask not available in current FOV
                    if mask_name in self.ui_component.mask_display_controls:
                        self.ui_component.mask_display_controls[mask_name].disabled = True
                    if mask_name in self.ui_component.mask_color_controls:
                        self.ui_component.mask_color_controls[mask_name].disabled = True
                else:
                    if mask_name in self.ui_component.mask_display_controls:
                        self.ui_component.mask_display_controls[mask_name].disabled = False
                    if mask_name in self.ui_component.mask_color_controls:
                        self.ui_component.mask_color_controls[mask_name].disabled = False

        if self.annotations_available:
            self._refresh_annotation_selector()

        self.update_controls(None)

    def _reapply_selection_highlights(self):
        """Re-apply the cell-selection highlight to the newly active FOV (#119).

        The highlight is materialised per FOV: ``set_mask_ids`` resolves the
        selected cell-table rows into ``(fov, mask, mask_id)`` triples for the
        active FOV only, and ``update_patches`` draws just the triples that match
        it.  A FOV switch therefore leaves nothing to draw, and a selection made
        in a scatter plot or histogram looked like it had been thrown away.

        ``linked_selection_indices`` keeps that selection in its FOV-independent
        form (cell-table row indices), so it only has to be projected again onto
        the new FOV.  When no plot selection is in effect the previous behaviour
        is kept verbatim: drop the stale patches and recompute the histogram
        cutoff / linked heatmap cluster highlights, both of which already derived
        themselves from the active FOV and so survived a switch on their own.

        Called from ``on_image_change`` *after* ``update_controls``, because
        ``update_display`` overwrites the canvas data from ``self.combined`` and
        would wipe outlines drawn before it.
        """
        indices = getattr(self, "linked_selection_indices", None)
        if indices:
            from ueler.viewer.plugin import _chart_common

            _chart_common.sync_mask_highlights_from_selection(
                self, indices, mask_name=getattr(self, "linked_selection_mask", None)
            )
            if "_selection_hub" in self.__dict__:
                self.refresh_selection_bar()  # the per-FOV count changed
            return

        if not getattr(self, "SidePlots", None):
            return

        histogram_plugin = getattr(self.SidePlots, "histogram_output", None)
        heatmap_plugin = getattr(self.SidePlots, "heatmap_output", None)
        heatmap_checkbox = (
            getattr(getattr(heatmap_plugin, "ui_component", None), "main_viewer_checkbox", None)
            if heatmap_plugin is not None
            else None
        )
        heatmap_linked = bool(heatmap_checkbox and heatmap_checkbox.value)

        if not heatmap_linked:
            self.image_display.clear_patches()
            if self._grid_display is not None:
                self._grid_display.clear_patches()

        # Re-apply the histogram cutoff highlight for the new FOV. The
        # histogram plugin (issue #112) owns this; guard because it only
        # highlights when a cutoff/active channel is set.
        if histogram_plugin is not None and hasattr(histogram_plugin, "highlight_cells"):
            histogram_plugin.highlight_cells()

        if heatmap_linked and heatmap_plugin is not None:
            heatmap_plugin.highlight_cells()

        # A selection made in the image went with the FOV it was made in; one
        # from a plot stays and only its per-FOV count changes.
        hub = getattr(self, "selection_hub", None)
        if hub is not None:
            if not heatmap_linked and hub.current.source.startswith("image"):
                hub.clear(recipe={"reason": "FOV switch"})
            else:
                self._on_selection_hub_change(hub.current)

    @update_status_bar
    def on_channel_selection_change(self, change):
        self.update_controls(None)
        self.setup_widget_observers()
        if getattr(self, '_map_mode_active', False) and self._active_map_id:
            descriptor = self._map_descriptors.get(self._active_map_id)
            if descriptor is not None:
                tile_names = [spec.name for spec in descriptor.fovs]
                new_channels = list(change.get('new', ())) if isinstance(change, dict) else []
                self._batch_compute_channel_stats(tile_names, new_channels)
    
    def on_frame_format_change(self, change):
        """Advanced Settings → Frame format: applies from the next frame on."""
        value = change.get("new") if isinstance(change, dict) else getattr(change, "new", None)
        self.frame_format = value if value in available_frame_formats() else "png"

    def on_pixel_size_change(self, change):
        if self._suspend_pixel_size_observer:
            return

        new_value = change.get("new") if isinstance(change, dict) else None
        try:
            new_nm = float(new_value)
        except (TypeError, ValueError):
            self._restore_pixel_size_widget()
            return

        if new_nm <= 0:
            self._restore_pixel_size_widget()
            return

        if abs(new_nm - self.pixel_size_nm) < 1e-6:
            return

        self.pixel_size_nm = new_nm
        self.update_scale_bar()
        self._notify_plugins_pixel_size_changed(new_nm)
    
    def on_key_change(self, change):
        # dynamically assign the new values to x_key, y_key, label_key, and mask_key
        # based on the selected key
        owner = change['owner']
        key_name = owner.description

        if key_name == 'X key:':
            key_name = 'x_key'
        elif key_name == 'Y key:':
            key_name = 'y_key'
        elif key_name == 'Label key:':
            key_name = 'label_key'
        elif key_name == 'Mask key:':
            key_name = 'mask_key'
        elif key_name == 'Fov key:':
            key_name = 'fov_key'
        elif key_name == 'Batch key:':
            key_name = 'batch_key'

        new_key = change['new']
        setattr(self, key_name, new_key)
        logger.info(f"{key_name} set to '{new_key}'.")
        if key_name in ('mask_key', 'fov_key', 'label_key'):
            # The question about labels without a table row depends on all three.
            check_untabled = getattr(self, "check_untabled_labels", None)
            if callable(check_untabled):
                check_untabled()

    def _restore_pixel_size_widget(self) -> None:
        widget = getattr(self.ui_component, "pixel_size_inttext", None)
        if widget is None:
            return
        self._suspend_pixel_size_observer = True
        try:
            widget.value = int(round(max(self.pixel_size_nm, 1.0)))
        finally:
            self._suspend_pixel_size_observer = False

    def _notify_plugins_pixel_size_changed(self, pixel_nm: float) -> None:
        sideplots = getattr(self, "SidePlots", None)
        plugin = getattr(sideplots, "export_fovs_output", None) if sideplots is not None else None
        if plugin is None or not hasattr(plugin, "on_viewer_pixel_size_change"):
            return
        try:
            plugin.on_viewer_pixel_size_change(pixel_nm)
        except Exception:
            if self._debug:
                logger.debug("[viewer] Plugin notification for pixel size change failed")

    def get_pixel_size_nm(self) -> float:
        if self._map_mode_active and self._map_pixel_size_nm is not None:
            try:
                return max(1.0, float(self._map_pixel_size_nm))
            except (TypeError, ValueError):
                pass
        return max(1.0, float(getattr(self, "pixel_size_nm", 390.0)))

    def update_scale_bar(self) -> None:
        display = getattr(self, "image_display", None)
        if display is None or not hasattr(display, "update_scale_bar"):
            return

        pixel_nm = self.get_pixel_size_nm()
        combined = getattr(display, "combined", None)
        width = None
        if combined is not None and hasattr(combined, "shape"):
            try:
                width = int(combined.shape[1])
            except Exception:
                width = None
        if not width and hasattr(self, "width"):
            try:
                width = int(self.width)
            except Exception:
                width = None

        if not width or width <= 0:
            display.update_scale_bar(None)
            return

        downsample = max(1, int(getattr(self, "current_downsample_factor", 1)))
        fraction = float(getattr(self, "scale_bar_fraction", 0.1))
        try:
            effective_nm = effective_pixel_size_nm(pixel_nm, downsample)
            spec = compute_scale_bar_spec(
                image_width_px=width,
                pixel_size_nm=effective_nm,
                max_fraction=max(0.01, min(fraction, 0.5)),
            )
        except ValueError:
            spec = None

        display.update_scale_bar(
            spec,
            color="white",
            font_size=12.0,
            data_pixel_ratio=float(downsample),
        )


    def _get_channel_stats(self, channel):
        stats = self.channel_max_values.get(channel)
        if isinstance(stats, dict):
            display_max = stats.get("display_max")
            dtype_max = stats.get("dtype_max")
        else:
            display_max = stats
            dtype_max = None

        if not isinstance(display_max, (int, float)) or not np.isfinite(display_max) or display_max <= 0:
            display_max = None

        if dtype_max is None or not np.isfinite(dtype_max) or dtype_max <= 0:
            dtype_max = None

        if display_max is None:
            display_max = 65535.0

        if dtype_max is None:
            dtype_max = 65535.0

        display_max = min(display_max, dtype_max) if dtype_max else display_max

        return float(display_max), float(dtype_max)

    @staticmethod
    def _calculate_slider_step(max_value):
        if max_value <= 0:
            return 0.01
        if max_value <= 1.0:
            return max(max_value / 100.0, 0.001)
        return max(1.0, max_value / 1000.0)

    @staticmethod
    def _slider_readout_format(max_value):
        if max_value is None or not np.isfinite(max_value):
            return '0.2e'
        if max_value == 0:
            return '0.2e'
        threshold = 1.0
        if abs(max_value) < threshold:
            return '0.2e'
        if abs(max_value) >= 1e4:
            return '0.2e'
        return '0.2f'

    def _sync_channel_controls(self, channel):
        factor_max_value = 1.2
        if not hasattr(self, "ui_component") or self.ui_component is None:
            return

        if not hasattr(self.ui_component, "contrast_min_controls"):
            return

        max_value, _ = self._get_channel_stats(channel)
        max_value *= factor_max_value
        step_size = self._calculate_slider_step(max_value)
        readout_format = self._slider_readout_format(max_value)

        min_slider = self.ui_component.contrast_min_controls.get(channel)
        max_slider = self.ui_component.contrast_max_controls.get(channel)

        if min_slider is not None:
            min_slider.max = max_value
            min_slider.step = step_size
            min_slider.readout_format = readout_format
            if min_slider.value > max_value:
                min_slider.value = max_value

        if max_slider is not None:
            max_slider.max = max_value
            max_slider.step = step_size
            max_slider.readout_format = readout_format
            lower_bound = min_slider.value if min_slider is not None else 0.0
            if max_slider.value < lower_bound:
                max_slider.value = lower_bound
            elif max_slider.value > max_value:
                max_slider.value = max_value

    def _merge_channel_max(self, channel, display_max, dtype_max=None, sync=True):
        if channel is None or display_max is None:
            return

        try:
            display_value = float(display_max)
        except (TypeError, ValueError):
            return

        if not np.isfinite(display_value):
            return

        if dtype_max is None:
            prior = self.channel_max_values.get(channel)
            if isinstance(prior, dict):
                dtype_candidate = prior.get("dtype_max")
            elif prior is not None:
                try:
                    dtype_candidate = float(prior)
                except (TypeError, ValueError):
                    dtype_candidate = None
            else:
                dtype_candidate = None
        else:
            dtype_candidate = dtype_max

        try:
            dtype_value = float(dtype_candidate) if dtype_candidate is not None else display_value
        except (TypeError, ValueError):
            dtype_value = display_value

        if not np.isfinite(dtype_value):
            dtype_value = display_value

        dtype_value = max(dtype_value, display_value)

        if merge_channel_max(channel, self.channel_max_values, display_value, dtype_value) and sync:
            self._sync_channel_controls(channel)

    def _get_visible_channels(self, selected_channels: Sequence[str]) -> Tuple[str, ...]:
        if not selected_channels:
            return tuple()
        controls = getattr(self.ui_component, "channel_visibility_controls", None)
        if not isinstance(controls, dict):
            return tuple(selected_channels)
        visible = []
        for channel in selected_channels:
            checkbox = controls.get(channel)
            if checkbox is None:
                visible.append(channel)
                continue
            try:
                if bool(getattr(checkbox, "value", True)):
                    visible.append(channel)
            except Exception:
                visible.append(channel)
        return tuple(visible)

    def _get_channel_legend_entries(self, visible_channels: Sequence[str]) -> Tuple[Tuple[str, Tuple[float, float, float]], ...]:
        entries: List[Tuple[str, Tuple[float, float, float]]] = []
        if not visible_channels:
            return tuple(entries)

        controls = getattr(self.ui_component, "color_controls", {})
        for channel in visible_channels:
            dropdown = controls.get(channel)
            color_name = getattr(dropdown, "value", "White") if dropdown is not None else "White"
            try:
                color_value = self.predefined_colors.get(color_name, color_name)
                rgb = to_rgb(color_value)
            except Exception:
                rgb = (1.0, 1.0, 1.0)
            entries.append((str(channel), (float(rgb[0]), float(rgb[1]), float(rgb[2]))))
        return tuple(entries)

    @staticmethod
    def _build_channel_legend_html(entries: Sequence[Tuple[str, Tuple[float, float, float]]]) -> str:
        if not entries:
            return ""

        lines = []
        for name, rgb in entries:
            safe_name = html_lib.escape(str(name))
            r = int(max(0, min(255, round(rgb[0] * 255))))
            g = int(max(0, min(255, round(rgb[1] * 255))))
            b = int(max(0, min(255, round(rgb[2] * 255))))
            lines.append(
                f"<div style=\"color: rgb({r}, {g}, {b}); font-weight: 600; overflow-wrap: anywhere; word-break: break-word;\">{safe_name}</div>"
            )

        return (
            "<div style=\"background: rgba(255, 255, 255, 0.85); "
            "border: 1px solid #cccccc; border-radius: 4px; padding: 6px; "
            "font-size: 12px; line-height: 1.2; max-width: 100%; overflow: hidden; box-sizing: border-box;\">"
            + "".join(lines)
            + "</div>"
        )

    def _refresh_channel_legend(self, visible_channels: Optional[Sequence[str]] = None) -> None:
        if not hasattr(self, "ui_component"):
            return

        checkbox = getattr(self.ui_component, "show_channel_legend_checkbox", None)
        enabled = bool(getattr(checkbox, "value", False)) if checkbox is not None else False

        if visible_channels is None:
            selected = list(getattr(self.ui_component.channel_selector, "value", ()))
            visible_channels = self._get_visible_channels(selected)

        entries = self._get_channel_legend_entries(visible_channels)

        legend_box = getattr(self.ui_component, "channel_legend_box", None)
        if legend_box is not None:
            if enabled and entries:
                legend_box.value = self._build_channel_legend_html(entries)
                legend_box.layout.display = ""
            else:
                legend_box.value = ""
                legend_box.layout.display = "none"

        if hasattr(self, "image_display"):
            try:
                self.image_display.update_channel_legend(entries, enabled=enabled)
            except Exception:
                if self._debug:
                    logger.debug("[viewer] Failed to update channel legend overlay")

    def on_channel_legend_toggle(self, change) -> None:
        self._refresh_channel_legend()

    # ------------------------------------------------------------------
    # Channel grid view (Issue #76)
    # ------------------------------------------------------------------

    def on_grid_view_toggle(self, change) -> None:
        """Activate or deactivate the per-channel grid display mode."""
        from ueler.viewer.channel_grid_view import GridChannelDisplay

        if change.get("new"):
            # ---- Activating grid mode ----
            xlim = self.image_display.ax.get_xlim()
            ylim = self.image_display.ax.get_ylim()

            selected_channels = list(self.ui_component.channel_selector.value)
            visible_channels = list(self._get_visible_channels(selected_channels))

            self.grid_output.clear_output(wait=True)
            self._grid_display = GridChannelDisplay(self, visible_channels, xlim, ylim)
            with self.grid_output:
                plt.show()

            # Swap visibility
            self.image_output.layout.display = "none"
            self.grid_output.layout.display = ""

            # Render the initial panes
            self._update_grid_display(self.current_downsample_factor)
        else:
            # ---- Deactivating grid mode ----
            if self._grid_display is not None:
                # Sync the grid's viewport back into image_display.ax
                xlim, ylim = self._grid_display.get_viewport()
                self.image_display.ax.set_xlim(xlim)
                self.image_display.ax.set_ylim(ylim)
                self._grid_display = None

            self.grid_output.layout.display = "none"
            self.image_output.layout.display = ""

            # Refresh the composited view at the restored viewport
            self.update_display(self.current_downsample_factor)

    def _update_grid_display(self, downsample_factor: int = 8) -> None:
        """Re-render all channel panes for the current grid view.

        Called both from :meth:`update_display` (when grid mode is active) and
        from :meth:`on_grid_view_toggle` during activation.
        """
        if self._grid_display is None:
            return

        from ueler.viewer.channel_grid_view import GridChannelDisplay

        selected_channels = list(self.ui_component.channel_selector.value)
        visible_channels = list(self._get_visible_channels(selected_channels))

        selector = getattr(self.ui_component, "image_selector", None)
        fov_name = selector.value if selector is not None else None
        if not fov_name:
            return

        # Recreate the figure if the visible channel set has changed
        if list(self._grid_display.channels) != visible_channels:
            xlim, ylim = self._grid_display.get_viewport()
            self.grid_output.clear_output(wait=True)
            self._grid_display = GridChannelDisplay(self, visible_channels, xlim, ylim)
            with self.grid_output:
                plt.show()

        if not visible_channels:
            return

        # Compute viewport from image_display.ax (kept in sync by GridChannelDisplay._on_draw)
        xmin, xmax, ymin, ymax, xmin_ds, xmax_ds, ymin_ds, ymax_ds = get_axis_limits_with_padding(
            self, downsample_factor
        )
        region_xy = (xmin, xmax, ymin, ymax)
        region_ds = (xmin_ds, xmax_ds, ymin_ds, ymax_ds)

        # Populate full_resolution_label_masks so that mask-hit lookup and
        # edge-highlight rendering work identically in grid mode.
        if self.masks_available:
            self.full_resolution_label_masks = {}
            selected_masks = [
                mask_name
                for mask_name, cb in self.ui_component.mask_display_controls.items()
                if getattr(cb, "value", False)
            ]
            for mask_name in selected_masks:
                label_cache = self.label_masks_cache.get(fov_name, {})
                label_mask_dict = label_cache.get(mask_name)
                if label_mask_dict and 1 in label_mask_dict:
                    self.full_resolution_label_masks[mask_name] = label_mask_dict[1]

        arrays_by_channel: dict = {}
        for ch in visible_channels:
            arrays_by_channel[ch] = self._compose_fov_image(
                fov_name, (ch,), downsample_factor, region_xy, region_ds
            )

        self._grid_display.update_panes(arrays_by_channel, region_xy)

    def update_controls(self, change):
        """Create widgets dynamically based on selected channels and masks, and attach update callbacks.

        Reused sliders get a new range for the current FOV, which can move
        their values and fire their render observers; the batch turns those
        and the final render into a single render.
        """
        with _batched_display_updates(self):
            self._rebuild_controls()

    def _control_cache(self, name):
        """Return the ``ui_component`` dict *name*, creating it when missing."""
        cache = getattr(self.ui_component, name, None)
        if cache is None:
            cache = {}
            setattr(self.ui_component, name, cache)
        return cache

    def _rebuild_controls(self):
        # Every widget object created here is a new widget model the browser
        # has to build before it answers the canvas's draw request, so the
        # frame waits for them. Controls, their rows and their layouts are
        # therefore created once per channel or mask and reused afterwards:
        # adding a channel creates only that channel's widgets.
        channel_widgets = []
        color_options = tuple(self.predefined_colors.keys())
        channel_groups = self._control_cache("channel_group_controls")
        relayout_colors = getattr(self, "_channel_color_layout_options", None) != color_options
        self._channel_color_layout_options = color_options

        # Ensure max values are computed for selected channels
        fov_name = self.ui_component.image_selector.value
        for channel in self.ui_component.channel_selector.value:
            self._ensure_channel_max_computed(fov_name, channel)

        for channel in self.ui_component.channel_selector.value:
            max_value, _ = self._get_channel_stats(channel)
            step_size = self._calculate_slider_step(max_value)
            readout_format = self._slider_readout_format(max_value)

            # Reuse existing controls if they exist
            if channel in self.ui_component.color_controls:
                color_dropdown = self.ui_component.color_controls[channel]
                if relayout_colors:
                    # Its width follows the longest colour name.
                    color_dropdown.layout = _channel_color_dropdown_layout(color_options)
            else:
                color_dropdown = Dropdown(
                    options=list(color_options),
                    value="Red",
                    description="",
                    disabled=False,
                    layout=_channel_color_dropdown_layout(color_options),
                    style={'description_width': '0px'}
                )
                color_dropdown.observe(lambda change, ch=channel: self.update_display(self.current_downsample_factor), names='value')
                self.ui_component.color_controls[channel] = color_dropdown

            if channel in self.ui_component.channel_visibility_controls:
                visibility_checkbox = self.ui_component.channel_visibility_controls[channel]
            else:
                visibility_checkbox = Checkbox(
                    value=True,
                    description="",
                    disabled=False,
                    indent=False,
                    layout=_channel_visibility_checkbox_layout()
                )
                visibility_checkbox.observe(lambda change, ch=channel: self.update_display(self.current_downsample_factor), names='value')
                self.ui_component.channel_visibility_controls[channel] = visibility_checkbox

            if channel in self.ui_component.contrast_min_controls:
                contrast_min_slider = self.ui_component.contrast_min_controls[channel]
                contrast_min_slider.max = max_value
                contrast_min_slider.step = step_size
                contrast_min_slider.readout_format = readout_format
                contrast_min_slider.value = min(contrast_min_slider.value, max_value)
            else:
                contrast_min_slider = FloatSlider(
                    value=0.0,
                    min=0.0,
                    max=max_value,
                    step=step_size,
                    description='Min',
                    continuous_update=False,
                    readout_format=readout_format,
                    layout=_channel_slider_layout(),
                    style={'description_width': '42px'},
                )
                contrast_min_slider.observe(lambda change, ch=channel: self.update_display(self.current_downsample_factor), names='value')
                self.ui_component.contrast_min_controls[channel] = contrast_min_slider

            if channel in self.ui_component.contrast_max_controls:
                contrast_max_slider = self.ui_component.contrast_max_controls[channel]
                contrast_max_slider.max = max_value
                contrast_max_slider.step = step_size
                contrast_max_slider.readout_format = readout_format
                contrast_max_slider.value = max(min(contrast_max_slider.value, max_value), contrast_min_slider.value)
            else:
                contrast_max_slider = FloatSlider(
                    value=max_value,
                    min=0.0,
                    max=max_value,
                    step=step_size,
                    description='Max',
                    continuous_update=False,
                    readout_format=readout_format,
                    layout=_channel_slider_layout(),
                    style={'description_width': '42px'},
                )
                contrast_max_slider.observe(lambda change, ch=channel: self.update_display(self.current_downsample_factor), names='value')
                self.ui_component.contrast_max_controls[channel] = contrast_max_slider

            channel_group = channel_groups.get(channel)
            if not _channel_group_holds(channel_group, visibility_checkbox, color_dropdown, contrast_min_slider, contrast_max_slider):
                marker_name_label = HTML(
                    value=f"<div style='font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;'>{html_lib.escape(str(channel))}</div>",
                    layout=_channel_marker_label_layout(),
                )

                channel_header = HBox(
                    [visibility_checkbox, marker_name_label, color_dropdown],
                    layout=_channel_header_row_layout()
                )

                channel_group = VBox(
                    [channel_header, contrast_min_slider, contrast_max_slider],
                    layout=_channel_group_layout(),
                )
                channel_groups[channel] = channel_group
            channel_widgets.append(channel_group)

        if channel_widgets:
            self.ui_component.channel_controls_box.children = tuple(channel_widgets)
        else:
            self.ui_component.channel_controls_box.children = (
                self.ui_component.no_channels_label,
            )

        mask_widgets = []
        if self.masks_available:
            outline_slider = getattr(self.ui_component, "mask_outline_thickness_slider", None)
            if outline_slider is not None:
                outline_slider.disabled = not bool(self.mask_names)
                self._set_mask_outline_slider_value(self.mask_outline_thickness)
                mask_widgets.append(outline_slider)
            for mask_name in self.mask_names:
                # Checkbox to display/hide mask
                if mask_name in self.ui_component.mask_display_controls:
                    display_checkbox = self.ui_component.mask_display_controls[mask_name]
                else:
                    display_checkbox = Checkbox(
                        value=False,
                        description='',
                        disabled=False,
                        layout=Layout(width='auto'),
                        style={'description_width': 'auto'}
                    )
                    display_checkbox.observe(lambda change, mn=mask_name: self.update_display(self.current_downsample_factor), names='value')
                    display_checkbox.observe(lambda change, mn=mask_name: self.check_untabled_labels(), names='value')
                    self.ui_component.mask_display_controls[mask_name] = display_checkbox

                # Dropdown to select mask color
                if mask_name in self.ui_component.mask_color_controls:
                    mask_color_dropdown = self.ui_component.mask_color_controls[mask_name]
                else:
                    mask_color_dropdown = Dropdown(
                        options=list(self.predefined_colors.keys()),
                        value=self.default_mask_color,
                        description=f"Mask {mask_name}",
                        disabled=False,
                        layout=Layout(
                            width='calc(100% - 5px)',
                            max_width='calc(100% - 5px)',
                            min_width='0',
                            box_sizing='border-box',
                            flex='1 1 auto',
                        ),
                        style={'description_width': '150px'}
                    )
                    mask_color_dropdown.observe(lambda change, mn=mask_name: self.update_display(self.current_downsample_factor), names='value')
                    self.ui_component.mask_color_controls[mask_name] = mask_color_dropdown

                mask_rows = self._control_cache("mask_row_controls")
                mask_control = mask_rows.get(mask_name)
                if mask_control is not None and tuple(mask_control.children) == (mask_color_dropdown, display_checkbox):
                    mask_widgets.append(mask_control)
                    continue
                mask_control = HBox(
                    [mask_color_dropdown, display_checkbox],
                    layout=Layout(
                        display='flex',
                        align_items='flex-start',
                        justify_content='flex-start',
                        gap='10px',
                        min_height='30px',
                        overflow='hidden',
                        width='100%',
                        max_width='99%',
                        min_width='0',
                        box_sizing='border-box',
                    )
                )
                mask_rows[mask_name] = mask_control
                mask_widgets.append(mask_control)

        if mask_widgets:
            notice = self._untabled_labels_notice()
            if notice is not None:
                mask_widgets.append(notice.box)
            self.ui_component.mask_controls_box.children = tuple(mask_widgets)
        elif self.masks_available:
            self.ui_component.mask_controls_box.children = (
                self.ui_component.no_masks_label,
            )
        else:
            self.ui_component.mask_controls_box.children = tuple()

        # The Pixel annotations section is always shown: with no annotation
        # yet it explains how to add one, and offers the folder picker.
        add_box = getattr(self.ui_component, "annotation_add_box", None)
        annotation_widgets = []
        if self.annotations_available:
            annotation_widgets = [
                self.ui_component.annotation_controls_header,
                self.ui_component.annotation_display_checkbox,
                getattr(self.ui_component, "annotation_location_note", None),
                self.ui_component.annotation_selector,
                self.ui_component.annotation_alpha_slider,
                self.ui_component.annotation_label_mode,
                self.ui_component.annotation_edit_button,
                self.ui_component.annotation_palette_tab,
                self.ui_component.annotation_palette_feedback,
            ]
            annotation_widgets = [w for w in annotation_widgets if w is not None]
            if add_box is not None:
                annotation_widgets.append(add_box)
            self.ui_component.annotation_palette_tab.layout.display = ""
            self.ui_component.annotation_controls_box.children = tuple(annotation_widgets)
        else:
            self.ui_component.annotation_palette_tab.layout.display = "none"
            self.ui_component.annotation_controls_box.children = tuple(
                w for w in (self.ui_component.no_annotations_label, add_box) if w is not None
            )

        accordion = self.ui_component.control_sections
        previous_index = getattr(accordion, "selected_index", None)
        previous_title = None
        if (
            previous_index is not None
            and 0 <= previous_index < len(getattr(self, "_control_section_titles", []))
        ):
            previous_title = self._control_section_titles[previous_index]

        section_children = [self.ui_component.channel_section_panel]
        section_titles = ["Channels"]

        if self.masks_available:
            if not mask_widgets:
                self.ui_component.mask_controls_box.children = (
                    self.ui_component.no_masks_label,
                )
            section_children.append(self.ui_component.mask_controls_box)
            section_titles.append("Masks")

        section_children.append(self.ui_component.annotation_controls_box)
        section_titles.append("Pixel annotations")

        if not section_children:
            section_children = (
                VBox(
                    [self.ui_component.empty_controls_placeholder],
                    layout=Layout(width="100%", max_width='99%', min_width='0', box_sizing='border-box'),
                ),
            )
            section_titles = ["Controls"]

        accordion.children = tuple(section_children)
        for idx, title in enumerate(section_titles):
            accordion.set_title(idx, title)

        self._control_section_titles = list(section_titles)

        if section_children:
            if previous_title and previous_title in section_titles:
                accordion.selected_index = section_titles.index(previous_title)
            elif previous_index is not None and previous_index < len(section_children):
                accordion.selected_index = previous_index
            else:
                accordion.selected_index = 0
        else:
            accordion.selected_index = None

        self._refresh_annotation_control_states()

        self.update_display(self.current_downsample_factor)

    def _refresh_annotation_control_states(self):
        if not hasattr(self, "ui_component"):
            return

        selector = getattr(self.ui_component, "annotation_selector", None)
        display_checkbox = getattr(self.ui_component, "annotation_display_checkbox", None)
        overlay_mode_control = getattr(self.ui_component, "annotation_overlay_mode", None)
        alpha_slider = getattr(self.ui_component, "annotation_alpha_slider", None)
        label_mode_control = getattr(self.ui_component, "annotation_label_mode", None)
        edit_button = getattr(self.ui_component, "annotation_edit_button", None)

        if selector is None or display_checkbox is None:
            return

        raw_options = list(selector.options)
        option_values = []
        for item in raw_options:
            if isinstance(item, dict):
                label_candidate = item.get("label")
                value = item.get("value", label_candidate)
            elif isinstance(item, (tuple, list)):
                if not item:
                    continue
                if len(item) == 1:
                    value = item[0]
                else:
                    value = item[1]
            else:
                value = item
            if value is None:
                continue
            option_values.append(value)

        has_annotations = bool(option_values)
        current_selection = selector.value if has_annotations else None
        if current_selection not in option_values:
            current_selection = None

        if display_checkbox.value != self.annotation_display_enabled:
            display_checkbox.value = self.annotation_display_enabled if has_annotations else False

        display_checkbox.disabled = not has_annotations
        selector.disabled = not has_annotations

        if not has_annotations:
            self.annotation_display_enabled = False
            self.active_annotation_name = None
            self.annotation_palette_editor.hide()

        if has_annotations:
            preferred = self.active_annotation_name if self.active_annotation_name in option_values else option_values[0]
            if selector.value != preferred:
                selector.value = preferred
            current_selection = selector.value
            if current_selection is not None:
                self.active_annotation_name = current_selection
        else:
            current_selection = None

        if overlay_mode_control is not None:
            overlay_mode_control.disabled = not has_annotations
            if overlay_mode_control.value != self.annotation_overlay_mode:
                overlay_mode_control.value = self.annotation_overlay_mode

        if alpha_slider is not None:
            alpha_slider.disabled = not (self.annotation_display_enabled and current_selection is not None)
            if alpha_slider.value != self.annotation_overlay_alpha:
                alpha_slider.value = float(self.annotation_overlay_alpha)

        if label_mode_control is not None:
            label_mode_control.disabled = not has_annotations
            if label_mode_control.value != self.annotation_label_display_mode:
                label_mode_control.value = self.annotation_label_display_mode

        if edit_button is not None:
            edit_button.disabled = current_selection is None

    # ------------------------------------------------------------------
    # Annotation palette persistence
    # ------------------------------------------------------------------
    def _initialize_annotation_palette_manager(self) -> None:
        ui = getattr(self, "ui_component", None)
        if ui is None:
            return

        ui.annotation_palette_save_button.on_click(self.save_active_annotation_palette)
        ui.annotation_palette_load_button.on_click(self.load_annotation_palette_from_ui)
        add_button = getattr(ui, "annotation_add_button", None)
        if add_button is not None:
            add_button.on_click(self.add_pixel_annotations_from_ui)
        ui.annotation_palette_change_folder_button.on_click(self._on_annotation_palette_change_folder_clicked)
        ui.annotation_palette_manual_apply.on_click(self._apply_annotation_palette_manual_folder)
        ui.annotation_palette_manual_cancel.on_click(self._cancel_annotation_palette_manual_folder)
        ui.annotation_palette_apply_saved_button.on_click(self.apply_saved_annotation_palette)
        ui.annotation_palette_overwrite_button.on_click(self.overwrite_saved_annotation_palette)
        ui.annotation_palette_delete_button.on_click(self.delete_saved_annotation_palette)

        folder = self._determine_annotation_palette_folder()
        if folder is None:
            folder = Path.cwd()
            ui.annotation_palette_manual_box.layout.display = "block"
            self._log_annotation_palette(
                "Pixel annotation palette directory unavailable; enter a custom location.",
                error=True,
                clear=True,
            )
        else:
            ui.annotation_palette_manual_box.layout.display = "none"

        self.annotation_palette_folder = folder.resolve()
        ui.annotation_palette_folder_display.value = str(self.annotation_palette_folder)
        self._load_annotation_palette_registry(self.annotation_palette_folder)

    def _determine_annotation_palette_folder(self) -> Optional[Path]:
        settings_folder = getattr(self, "settings_folder", None)
        if not settings_folder:
            return None
        target = Path(settings_folder) / ANNOTATION_PALETTE_FOLDER_NAME
        try:
            target.mkdir(parents=True, exist_ok=True)
        except Exception:  # pragma: no cover - fallback for restricted environments
            return None
        return target

    def _load_annotation_palette_registry(self, folder: Path) -> None:
        folder = folder.expanduser().resolve()
        self.annotation_palette_folder = folder
        ui = self.ui_component
        ui.annotation_palette_folder_display.value = str(folder)
        try:
            records = load_palette_registry(folder, ANNOTATION_REGISTRY_FILENAME)
        except PaletteStoreError as err:
            self._log_annotation_palette(f"Failed to load palette registry: {err}", error=True, clear=True)
            records = {}
        self.annotation_palette_registry_records = records
        for record in self.annotation_palette_registry_records.values():
            record.setdefault("folder", str(folder))
        self._refresh_annotation_palette_dropdown()
        load_picker = getattr(ui, "annotation_palette_load_picker", None)
        if load_picker is not None:
            try:
                load_picker.reset(path=str(folder))
            except Exception:  # pragma: no cover - FileChooser may not expose reset
                pass

    def _refresh_annotation_palette_dropdown(self) -> None:
        dropdown = self.ui_component.annotation_palette_saved_sets_dropdown
        if not self.annotation_palette_registry_records:
            dropdown.options = [("No saved sets", "")]
            dropdown.value = ""
            return

        entries = []
        for name in sorted(self.annotation_palette_registry_records.keys()):
            record = self.annotation_palette_registry_records.get(name, {})
            annotation = (record.get("annotation") or "").strip()
            label = f"{name} ({annotation})" if annotation else name
            entries.append((label, name))
        dropdown.options = [("Select a set", "")] + entries
        dropdown.value = ""

    def _log_annotation_palette(self, message: str, *, error: bool = False, clear: bool = False) -> None:
        logger.warning(message) if error else logger.info(message)
        output = getattr(self.ui_component, "annotation_palette_feedback", None)
        if output is None:
            return
        with output:
            if clear:
                output.clear_output(wait=True)
            prefix = "⚠️ " if error else ""
            print(f"{prefix}{message}")

    def save_active_annotation_palette(self, _button) -> None:
        try:
            ui = self.ui_component
            name = ui.annotation_palette_name_input.value.strip()
            if not name:
                raise PaletteStoreError("Please provide a name for the palette.")
            if self.annotation_palette_folder is None:
                raise PaletteStoreError("Select a palette folder before saving.")
            annotation = (self.active_annotation_name or '').strip()
            if not annotation:
                raise PaletteStoreError("Select an annotation before saving a palette.")

            self._ensure_annotation_metadata(annotation)
            class_ids = list(self.annotation_class_ids.get(annotation, []))
            if not class_ids:
                raise PaletteStoreError(f"No classes detected for annotation '{annotation}'.")

            palette = apply_color_defaults(class_ids, self.annotation_palettes.get(annotation, {}))
            labels = dict(self.annotation_class_labels.get(annotation, {}))
            timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

            payload = {
                "name": name,
                "version": ANNOTATION_PALETTE_VERSION,
                "annotation": annotation,
                "class_ids": list(class_ids),
                "default_color": DEFAULT_COLOR,
                "colors": dict(palette),
                "labels": labels,
                "label_mode": self.annotation_label_display_mode,
                "saved_at": timestamp,
            }

            folder = self.annotation_palette_folder
            path = resolve_palette_path(
                folder,
                name,
                ANNOTATION_PALETTE_FILE_SUFFIX,
                default_slug="pixel-annotations",
            )
            write_palette_file(path, payload)
            self._update_annotation_palette_registry(folder, name, path, annotation, timestamp)
            self.active_annotation_palette_set_name = name
            self._log_annotation_palette(
                f"Saved palette '{name}' for annotation '{annotation}'.",
                clear=True,
            )
        except Exception as err:  # pylint: disable=broad-except
            self._log_annotation_palette(f"Failed to save palette: {err}", error=True, clear=True)

    def _update_annotation_palette_registry(
        self,
        folder: Path,
        name: str,
        path: Path,
        annotation: str,
        timestamp: str,
    ) -> None:
        try:
            records = load_palette_registry(folder, ANNOTATION_REGISTRY_FILENAME)
        except PaletteStoreError:
            records = {}
        records[name] = {
            "name": name,
            "path": str(path.resolve()),
            "annotation": annotation,
            "last_modified": timestamp,
            "folder": str(folder.resolve()),
        }
        save_palette_registry(folder, ANNOTATION_REGISTRY_FILENAME, records)
        if (
            self.annotation_palette_folder is not None
            and folder.resolve() == self.annotation_palette_folder.resolve()
        ):
            self.annotation_palette_registry_records = records
            self._refresh_annotation_palette_dropdown()

    def get_active_annotation_palette_set(self) -> str:
        return self.active_annotation_palette_set_name or ""

    def resolve_annotation_palette_snapshot(self, name: str) -> Optional[AnnotationOverlaySnapshot]:
        candidate = (name or "").strip()
        if not candidate:
            return None
        record = self.annotation_palette_registry_records.get(candidate)
        if record is None:
            return None
        path = Path(record.get("path", "")).expanduser()
        if not path.exists():
            return None
        try:
            payload = read_palette_file(path)
        except Exception:  # pragma: no cover - IO errors
            return None

        annotation = str(payload.get("annotation") or "").strip()
        if not annotation:
            return None

        class_ids_payload = payload.get("class_ids", [])
        try:
            class_ids = [int(value) for value in class_ids_payload]
        except Exception:  # pragma: no cover - invalid payload
            class_ids = []
        if not class_ids:
            return None

        colors_payload = payload.get("colors", {})
        if not isinstance(colors_payload, dict):
            colors_payload = {}
        normalized_colors = {
            str(key): normalize_hex_color(value) or DEFAULT_COLOR
            for key, value in colors_payload.items()
        }

        palette = apply_color_defaults(class_ids, normalized_colors)
        return AnnotationOverlaySnapshot(
            name=annotation,
            alpha=float(payload.get("alpha", self.annotation_overlay_alpha)),
            mode=str(payload.get("mode", self.annotation_overlay_mode) or "combined"),
            palette=dict(palette),
        )

    def apply_annotation_palette_set(self, name: str) -> bool:
        if not name:
            return False

        record = self.annotation_palette_registry_records.get(name)
        if record is None:
            return False

        path = Path(record.get("path", "")).expanduser()
        if not path.exists():
            return False

        try:
            self._load_annotation_palette(path)
        except Exception:  # pragma: no cover - delegated error reporting
            return False

        self.active_annotation_palette_set_name = name
        dropdown = getattr(self.ui_component, "annotation_palette_saved_sets_dropdown", None)
        if dropdown is not None:
            try:
                option_values = [value if isinstance(value, str) else value[1] for value in getattr(dropdown, "options", [])]
                if name in option_values:
                    dropdown.value = name
            except Exception:
                pass
        return True

    def get_mask_visibility_state(self) -> Dict[str, bool]:
        controls = getattr(self.ui_component, "mask_display_controls", {})
        if not isinstance(controls, dict):
            return {}
        state: Dict[str, bool] = {}
        for name, checkbox in controls.items():
            try:
                state[name] = bool(getattr(checkbox, "value", False))
            except Exception:  # pragma: no cover - widget access guard
                continue
        return state

    def apply_mask_visibility_state(self, state: Mapping[str, object]) -> bool:
        if not state:
            return False

        controls = getattr(self.ui_component, "mask_display_controls", {})
        if not isinstance(controls, dict) or not controls:
            return False

        matched_any = False
        updated = False
        for name, desired in state.items():
            checkbox = controls.get(name)
            if checkbox is None:
                continue
            matched_any = True
            desired_value = bool(desired)
            try:
                current_value = bool(getattr(checkbox, "value", False))
            except Exception:  # pragma: no cover - widget guard
                current_value = False
            if current_value != desired_value:
                checkbox.value = desired_value
                updated = True

        if updated:
            try:
                self.update_display(self.current_downsample_factor)
            except Exception:  # pragma: no cover - downstream update guard
                pass

        return matched_any or updated

    def _get_annotation_palette_load_path(self) -> Optional[Path]:
        picker = getattr(self.ui_component, "annotation_palette_load_picker", None)
        if picker is not None:
            selected = getattr(picker, "selected", None)
            if selected:
                return Path(selected).expanduser()
        path_input = getattr(self.ui_component, "annotation_palette_load_path_input", None)
        if path_input is not None:
            value = path_input.value.strip()
            if value:
                return Path(value).expanduser()
        return None

    def load_annotation_palette_from_ui(self, _button) -> None:
        try:
            path = self._get_annotation_palette_load_path()
            if path is None:
                raise PaletteStoreError("Select a palette file to load.")
            self._load_annotation_palette(path)
        except Exception as err:  # pylint: disable=broad-except
            self._log_annotation_palette(f"Failed to load palette: {err}", error=True, clear=True)

    def _load_annotation_palette(self, path: Path) -> None:
        if not path.exists():
            raise PaletteStoreError(f"Palette file '{path}' was not found.")

        payload = read_palette_file(path)
        annotation = str(payload.get("annotation") or "").strip()
        if not annotation:
            raise PaletteStoreError("Palette file does not specify an annotation name.")

        if annotation not in self.annotation_names_set:
            raise PaletteStoreError(
                f"Annotation '{annotation}' is not available in the current dataset."
            )

        class_ids_payload = payload.get("class_ids", [])
        class_ids: List[int] = []
        for item in class_ids_payload:
            try:
                class_ids.append(int(item))
            except (TypeError, ValueError) as err:
                raise PaletteStoreError("Palette file contains invalid class identifiers.") from err

        colors_payload = payload.get("colors", {})
        if not isinstance(colors_payload, dict):
            raise PaletteStoreError("Palette file stores colors in an unexpected format.")
        normalized_colors = {
            str(key): normalize_hex_color(value) or DEFAULT_COLOR
            for key, value in colors_payload.items()
        }

        if not class_ids:
            inferred_ids = []
            for key in normalized_colors.keys():
                try:
                    inferred_ids.append(int(key))
                except (TypeError, ValueError):
                    continue
            class_ids = sorted(set(inferred_ids))

        if not class_ids:
            raise PaletteStoreError("Palette file does not declare any class identifiers.")

        palette = apply_color_defaults(class_ids, normalized_colors)
        labels_payload = payload.get("labels", {})
        labels = {str(key): str(value) for key, value in labels_payload.items()} if isinstance(labels_payload, dict) else {}

        label_mode = payload.get("label_mode")
        if isinstance(label_mode, str) and label_mode in {"id", "label"}:
            self.annotation_label_display_mode = label_mode

        self.annotation_class_ids[annotation] = list(class_ids)
        self.annotation_palettes[annotation] = dict(palette)
        if labels:
            self.annotation_class_labels[annotation] = labels

        selector = self.ui_component.annotation_selector
        selector.value = annotation
        self.active_annotation_name = annotation

        self._refresh_annotation_control_states()
        if self.annotation_display_enabled:
            self.update_display(self.current_downsample_factor)

        palette_name = str(payload.get("name", path.stem))
        self.active_annotation_palette_set_name = palette_name

        self._log_annotation_palette(
            f"Loaded palette '{payload.get('name', path.stem)}' for annotation '{annotation}'.",
            clear=True,
        )

    def _get_selected_annotation_palette_record(self) -> Optional[Dict[str, str]]:
        dropdown = self.ui_component.annotation_palette_saved_sets_dropdown
        name = dropdown.value
        if not name:
            return None
        return self.annotation_palette_registry_records.get(name)

    def apply_saved_annotation_palette(self, _button) -> None:
        try:
            record = self._get_selected_annotation_palette_record()
            if record is None:
                raise PaletteStoreError("Select a saved palette to apply.")
            path = Path(record.get("path", "")).expanduser()
            if not path.exists():
                raise PaletteStoreError(f"Palette file '{path}' was not found.")
            self._load_annotation_palette(path)
            dropdown = self.ui_component.annotation_palette_saved_sets_dropdown
            selected_name = dropdown.value or ""
            if not selected_name:
                selected_name = record.get("annotation") or path.stem
            self.active_annotation_palette_set_name = selected_name
        except Exception as err:  # pylint: disable=broad-except
            self._log_annotation_palette(f"Failed to apply palette: {err}", error=True, clear=True)

    def overwrite_saved_annotation_palette(self, _button) -> None:
        try:
            record = self._get_selected_annotation_palette_record()
            if record is None:
                raise PaletteStoreError("Select a saved palette to overwrite.")
            annotation = (self.active_annotation_name or '').strip()
            if not annotation:
                raise PaletteStoreError("Select an annotation before overwriting a palette.")

            self._ensure_annotation_metadata(annotation)
            class_ids = list(self.annotation_class_ids.get(annotation, []))
            if not class_ids:
                raise PaletteStoreError(f"No classes detected for annotation '{annotation}'.")

            palette = apply_color_defaults(class_ids, self.annotation_palettes.get(annotation, {}))
            labels = dict(self.annotation_class_labels.get(annotation, {}))
            timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

            path = Path(record.get("path", "")).expanduser()
            if not str(path):
                raise PaletteStoreError("Saved palette path is missing.")

            payload = {
                "name": self.ui_component.annotation_palette_saved_sets_dropdown.value,
                "version": ANNOTATION_PALETTE_VERSION,
                "annotation": annotation,
                "class_ids": list(class_ids),
                "default_color": DEFAULT_COLOR,
                "colors": dict(palette),
                "labels": labels,
                "label_mode": self.annotation_label_display_mode,
                "saved_at": timestamp,
            }

            write_palette_file(path, payload)
            folder = Path(record.get("folder", path.parent)).expanduser()
            name = self.ui_component.annotation_palette_saved_sets_dropdown.value
            self._update_annotation_palette_registry(folder, name, path, annotation, timestamp)
            self._log_annotation_palette("Palette overwritten successfully.", clear=True)
        except Exception as err:  # pylint: disable=broad-except
            self._log_annotation_palette(f"Failed to overwrite palette: {err}", error=True, clear=True)

    def delete_saved_annotation_palette(self, _button) -> None:
        """Ask before deleting the selected saved annotation palette (#139 reply 1)."""
        record = self._get_selected_annotation_palette_record()
        if record is None:
            self._log_annotation_palette(
                "Select a saved palette to delete.", error=True, clear=True
            )
            return
        name = self.ui_component.annotation_palette_saved_sets_dropdown.value
        asked = self.confirm(
            f"The saved annotation palette <b>{escape_name(name)}</b> will be "
            "deleted from disk. This cannot be undone.",
            lambda: self._delete_saved_annotation_palette_confirmed(name, record),
            title="Delete annotation palette?",
            confirm_label="Delete",
        )
        if not asked:
            self._log_annotation_palette(
                "Cannot delete: no confirmation dialog is available in this environment.",
                error=True,
                clear=True,
            )

    def _delete_saved_annotation_palette_confirmed(self, name, record) -> None:
        """Delete the palette named when the dialog opened.

        ``name`` and ``record`` are captured at ask time, so a dropdown that moved
        while the dialog was up cannot redirect the deletion.
        """
        try:
            path = Path(record.get("path", "")).expanduser()
            if path.exists():
                path.unlink()

            folder = Path(record.get("folder", self.annotation_palette_folder or path.parent)).expanduser()
            records = load_palette_registry(folder, ANNOTATION_REGISTRY_FILENAME)
            records.pop(name, None)
            save_palette_registry(folder, ANNOTATION_REGISTRY_FILENAME, records)

            if (
                self.annotation_palette_folder is not None
                and folder.resolve() == self.annotation_palette_folder.resolve()
            ):
                self.annotation_palette_registry_records = records
                self._refresh_annotation_palette_dropdown()

            self._log_annotation_palette("Deleted saved palette.", clear=True)
        except Exception as err:  # pylint: disable=broad-except
            self._log_annotation_palette(f"Failed to delete palette: {err}", error=True, clear=True)

    def _on_annotation_palette_change_folder_clicked(self, _button) -> None:
        self.ui_component.annotation_palette_manual_box.layout.display = "block"

    def _apply_annotation_palette_manual_folder(self, _button) -> None:
        raw_value = self.ui_component.annotation_palette_manual_input.value.strip()
        if not raw_value:
            self._log_annotation_palette("Enter a folder path to use for palettes.", error=True, clear=True)
            return

        folder = Path(raw_value).expanduser()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except Exception as err:  # pylint: disable=broad-except
            self._log_annotation_palette(f"Could not use folder '{folder}': {err}", error=True, clear=True)
            return

        self.ui_component.annotation_palette_manual_input.value = ""
        self.ui_component.annotation_palette_manual_box.layout.display = "none"
        self._load_annotation_palette_registry(folder)
        self._log_annotation_palette(f"Using custom palette directory {folder}", clear=True)

    def _cancel_annotation_palette_manual_folder(self, _button) -> None:
        self.ui_component.annotation_palette_manual_input.value = ""
        self.ui_component.annotation_palette_manual_box.layout.display = "none"

    # ------------------------------------------------------------------
    # Adding pixel annotations while the viewer runs
    # ------------------------------------------------------------------
    def set_pixel_highlight(self, fov, array) -> None:
        """Draw *array* (boolean, full resolution) over FOV *fov*; ``(None, None)`` clears it.

        Used by the Heatmap plugin to show the pixels of the selected SOM node of
        a pixel clustering result. Only the single-FOV view draws it.
        """
        new = None if fov is None or array is None else (str(fov), np.asarray(array, dtype=bool))
        if new is None and self.pixel_highlight is None:
            return
        self.pixel_highlight = new
        try:
            self.update_display(self.current_downsample_factor)
        except Exception:  # pragma: no cover - a redraw failure must not break the caller
            logger.debug("pixel highlight redraw failed", exc_info=True)

    def resolve_last_clicked_pixel(self):
        """``(fov, x, y)`` in full-resolution pixels of the last click in the image, or None."""
        display = getattr(self, "image_display", None)
        click = getattr(display, "last_click_viewport", None)
        if click is None:
            return None
        x_px, y_px = click
        if self._map_mode_active and self._active_map_id:
            hit = self.resolve_map_pixel_to_fov(x_px, y_px, map_id=self._active_map_id)
            if hit is None:
                return None
            return hit.fov_name, int(math.floor(hit.local_x_px)), int(math.floor(hit.local_y_px))
        selector = getattr(self.ui_component, "image_selector", None)
        fov = selector.value if selector is not None else None
        if not fov:
            return None
        return fov, int(math.floor(x_px)), int(math.floor(y_px))

    def add_pixel_annotations(
        self,
        source,
        name: Optional[str] = None,
        *,
        class_names: Optional[Mapping[int, str]] = None,
        overwrite: bool = False,
        show: bool = True,
    ) -> List[str]:
        """Show pixel annotations (integer class images) without restarting the viewer.

        *source* is one of:

        - a folder of ``<fov>_<name>.tiff`` class images, read where it is;
        - a mapping ``{fov: 2-D integer array}``, with *name*; the arrays are written to
          UELer's own ``pixel_annotations/`` folder under the dataset's settings, so they
          are there again the next time the dataset is opened. A name already in use is
          refused unless *overwrite* is true;
        - a :class:`ueler.pixel_clustering.PixelClusterResult`, with its class names.

        *class_names* maps class numbers to names for the legend. With *show*, the
        (first) new layer is selected and drawn. Returns the names of the annotation
        layers the source holds.
        """
        from ..class_names import find_class_names_file, read_class_names
        from ..pixel_clustering import PixelClusterResult

        if isinstance(class_names, (str, os.PathLike)):
            class_names = read_class_names(class_names)
        labels = {int(k): str(v) for k, v in (class_names or {}).items()}
        replace_labels = False
        if isinstance(source, PixelClusterResult):
            if not labels:
                labels = dict(source.class_names)
            # The result owns its class names: after a regroup the old names
            # belong to other classes, so they are replaced, not merged.
            replace_labels = True
            if source.store is not None:
                self._register_annotation_folder(source.store.root)
                names = [source.store.name]
            else:
                names = [name or "pixel_clusters"]
                self._write_pixel_annotation_arrays(
                    {fov: source.class_image(fov) for fov in source.fovs}, names[0], overwrite
                )
        elif isinstance(source, Mapping):
            if not name:
                raise ValueError("pass name= when adding arrays")
            self._write_pixel_annotation_arrays(source, name, overwrite)
            names = [str(name)]
        else:
            folder = Path(source).expanduser()
            if not folder.is_dir():
                raise FileNotFoundError(f"'{folder}' is not a folder")
            names = self._annotation_names_in(folder)
            if not names:
                raise ValueError(
                    f"'{folder}' has no <fov>_<name>.tif(f) files for this dataset's FOVs"
                )
            self._register_annotation_folder(folder)
            if name is not None:
                if name not in names:
                    raise ValueError(f"'{folder}' has no annotation named '{name}'; it has {', '.join(names)}")
                names = [name] + [n for n in names if n != name]
            if not labels:
                # Pixie's pixel_masks/ (or cell_masks/): its mapping CSV names the classes.
                mapping = find_class_names_file(folder)
                if mapping is not None:
                    labels = read_class_names(mapping)
                    replace_labels = True

        if replace_labels:
            self.annotation_class_labels[names[0]] = {}
        if labels:
            current = self.annotation_class_labels.setdefault(names[0], {})
            current.update({str(k): v for k, v in labels.items()})
        self.annotations_available = True
        self._reload_annotations(select=names[0], show=show)
        return names

    def add_pixel_annotations_from_ui(self, _button=None) -> None:
        ui = self.ui_component
        feedback = getattr(ui, "annotation_add_feedback", None)
        path = None
        picker = getattr(ui, "annotation_add_picker", None)
        if picker is not None:
            path = getattr(picker, "selected_path", None) or getattr(picker, "selected", None)
        text = getattr(ui, "annotation_add_path_input", None)
        if not path and text is not None:
            path = text.value.strip()
        try:
            if not path:
                raise ValueError("Choose a folder first.")
            names = self.add_pixel_annotations(path)
        except Exception as err:  # pylint: disable=broad-except
            if feedback is not None:
                feedback.value = f"<span style='color:#b00020'>{html_lib.escape(str(err))}</span>"
            return
        if feedback is not None:
            feedback.value = f"Added: {html_lib.escape(', '.join(names))}"

    def _register_annotation_folder(self, folder) -> None:
        folder = os.path.abspath(str(folder))
        if folder not in self._annotation_folders():
            self._extra_annotation_folders.append(folder)
        self._file_class_names = None

    def _class_names_from_files(self) -> Dict[str, Dict[str, str]]:
        """``{annotation: {class: name}}`` from Pixie mapping CSVs beside the annotation folders.

        Read once per set of folders; a file that cannot be read is skipped with
        a log line, and the layer keeps its class numbers as names.
        """
        cached = getattr(self, "_file_class_names", None)
        if cached is not None:
            return cached
        from ..class_names import find_class_names_file, read_class_names

        found: Dict[str, Dict[str, str]] = {}
        for folder in self._annotation_folders():
            mapping = find_class_names_file(folder)
            if mapping is None:
                continue
            try:
                names = {str(k): v for k, v in read_class_names(mapping).items()}
            except (OSError, ValueError) as err:
                logger.warning("Class names in %s were not read: %s", mapping, err)
                continue
            for annotation in self._annotation_names_in(folder):
                found.setdefault(annotation, names)
        self._file_class_names = found
        return found

    def _annotation_files_in(self, folder) -> List[Tuple[str, str]]:
        """``(fov, annotation)`` of the ``<fov>_<annotation>.tif(f)`` files in *folder*, for this dataset's FOVs."""
        fovs = sorted((str(f) for f in getattr(self, "available_fovs", []) or []), key=len, reverse=True)
        found: List[Tuple[str, str]] = []
        for path in sorted(Path(folder).iterdir()):
            if path.suffix.lower() not in (".tif", ".tiff") or not path.is_file():
                continue
            # The longest matching FOV name wins, so "A_1_x" is FOV "A_1", not "A".
            fov = next((f for f in fovs if path.stem.startswith(f + "_")), None)
            if fov is not None and path.stem[len(fov) + 1:]:
                found.append((fov, path.stem[len(fov) + 1:]))
        return found

    def _annotation_names_in(self, folder, only: Optional[Collection[str]] = None) -> List[str]:
        """Annotation names in *folder*, from files named after this dataset's FOVs.

        With *only*, just the files of those FOVs count.
        """
        names: List[str] = []
        for fov, annotation in self._annotation_files_in(folder):
            if (only is None or fov in only) and annotation not in names:
                names.append(annotation)
        return names

    def _annotation_fovs_by_name(self) -> Dict[str, List[str]]:
        """``{annotation: [FOVs that have it]}`` over every annotation folder, from the file names."""
        found: Dict[str, List[str]] = {}
        for folder in self._annotation_folders():
            try:
                files = self._annotation_files_in(folder)
            except OSError:
                continue
            for fov, annotation in files:
                fovs = found.setdefault(annotation, [])
                if fov not in fovs:
                    fovs.append(fov)
        return {name: sorted(fovs) for name, fovs in sorted(found.items())}

    def _annotation_location_text(self) -> str:
        """Which FOVs have pixel annotations, when the FOV on screen (or the map) has none; else ``""``."""
        elsewhere = self._annotation_fovs_by_name()
        if not elsewhere:
            return ""
        here = "on this map" if getattr(self, "_map_mode_active", False) else "for this FOV"
        parts = []
        for name, fovs in list(elsewhere.items())[:3]:
            shown = ", ".join(fovs[:5]) + (f" and {len(fovs) - 5} more" if len(fovs) > 5 else "")
            parts.append(f"<b>{html_lib.escape(name)}</b> exists for {html_lib.escape(shown)}")
        if len(elsewhere) > 3:
            parts.append(f"{len(elsewhere) - 3} more layer(s)")
        return f"<i>No pixel annotation {here}.</i> " + "; ".join(parts) + ". Open one of those FOVs to show it."

    def _write_pixel_annotation_arrays(self, arrays: Mapping, name: str, overwrite: bool) -> None:
        from ..pixel_clustering import MODEL_FILE, ResultStore

        target = self._pixel_annotation_dir()
        if target is None:
            raise ValueError("this viewer has no dataset settings folder to store annotations in")
        store = ResultStore(target, name)  # validates the name
        if (store.folder / MODEL_FILE).exists():
            raise ValueError(
                f"'{name}' is a pixel clustering result; change it through that result "
                "(regroup, set_lut), or choose another name"
            )
        known = set(str(f) for f in (getattr(self, "available_fovs", []) or []))
        prepared = {}
        for fov, array in arrays.items():
            fov = str(fov)
            data = np.asarray(array)
            if data.ndim != 2:
                raise ValueError(f"FOV '{fov}': expected a 2-D class image, got shape {data.shape}")
            if not np.issubdtype(data.dtype, np.integer):
                if np.issubdtype(data.dtype, np.bool_):
                    data = data.astype(np.uint8)
                elif not np.all(np.isfinite(data)) or not np.all(np.mod(data, 1) == 0):
                    raise ValueError(f"FOV '{fov}': class numbers must be whole numbers")
            if data.size and data.min() < 0:
                raise ValueError(f"FOV '{fov}': class numbers cannot be negative")
            if known and fov not in known:
                raise ValueError(f"'{fov}' is not a FOV of this dataset")
            expected = self._fov_shape(fov)
            if expected is not None and tuple(data.shape) != expected:
                raise ValueError(f"FOV '{fov}': class image is {data.shape}, the FOV is {expected}")
            prepared[fov] = data.astype(np.uint16 if (not data.size or data.max() <= 65535) else np.uint32)
        if not prepared:
            raise ValueError("no arrays given")
        existing = [store.class_path(f) for f in prepared if store.class_path(f).exists()]
        if existing and not overwrite:
            raise FileExistsError(
                f"pixel annotation '{name}' already exists for {len(existing)} FOV(s); pass overwrite=True"
            )
        import tifffile

        target.mkdir(parents=True, exist_ok=True)
        for fov, data in prepared.items():
            tifffile.imwrite(store.class_path(fov), data, compression="zlib")

    def _fov_shape(self, fov: str) -> Optional[Tuple[int, int]]:
        """Full-resolution ``(height, width)`` of a cached FOV, or ``None`` when unknown."""
        cached = (getattr(self, "image_cache", {}) or {}).get(fov)
        if cached is None:
            return None
        if isinstance(cached, OMEFovWrapper):
            # Its channels come at the current downsample factor; .shape is level 0.
            shape = tuple(int(v) for v in cached.shape)
            return shape if len(shape) == 2 and all(shape) else None
        channels = cached if isinstance(cached, Mapping) else {}
        for array in channels.values():
            shape = getattr(array, "shape", None)
            if shape is not None and len(shape) == 2:
                return int(shape[0]), int(shape[1])
        return None

    def _reload_annotations(self, select: Optional[str] = None, show: bool = True) -> None:
        """Drop the annotation caches, reread the current FOV and rebuild the section.

        In map mode the map's tiles count, not the FOV selector's value, and the
        rendered tiles are dropped so a layer replaced under the same name is redrawn.
        """
        self.annotation_cache.clear()
        self.annotation_label_cache.clear()
        if select:
            # Class numbers are collected again; colours and names are kept.
            self.annotation_class_ids.pop(select, None)
        fov = getattr(getattr(self.ui_component, "image_selector", None), "value", None)
        if fov:
            self._load_annotations_into_cache(fov)
        if getattr(self, "_map_mode_active", False):
            self._invalidate_all_map_tiles()
        scope = self._annotation_scope_fovs()
        present = self._annotation_names_for(scope)
        if select and select in present:
            self.active_annotation_name = select
            if show:
                self.annotation_display_enabled = True
        elif select:
            logger.info(
                "Pixel annotation '%s' has no image for the FOV(s) on screen (%s).",
                select, ", ".join(scope[:5]) + (" …" if len(scope) > 5 else ""),
            )
        self._refresh_annotation_selector()
        self.update_controls(None)

    def on_annotation_toggle(self, change):
        self.annotation_display_enabled = bool(change.get("new"))
        self._refresh_annotation_control_states()
        self.update_display(self.current_downsample_factor)

    def on_annotation_selection_change(self, change):
        new_annotation = change.get("new") if isinstance(change, dict) else None
        if new_annotation == self.active_annotation_name:
            return
        self.active_annotation_name = new_annotation
        self._ensure_annotation_metadata(new_annotation)
        self._refresh_annotation_control_states()
        if self.annotation_display_enabled and new_annotation:
            self.update_display(self.current_downsample_factor)

    def on_annotation_overlay_mode_change(self, change):
        new_mode = change.get("new") if isinstance(change, dict) else None
        if not new_mode or new_mode == self.annotation_overlay_mode:
            return
        self.annotation_overlay_mode = new_mode
        if self.annotation_display_enabled or new_mode == "mask":
            self.update_display(self.current_downsample_factor)

    def on_annotation_alpha_change(self, change):
        new_alpha = change.get("new") if isinstance(change, dict) else None
        if new_alpha is None:
            return
        try:
            alpha_value = float(new_alpha)
        except (TypeError, ValueError):
            return
        if np.isfinite(alpha_value):
            self.annotation_overlay_alpha = np.clip(alpha_value, 0.0, 1.0)
            if self.annotation_display_enabled:
                self.update_display(self.current_downsample_factor)

    def on_annotation_label_mode_change(self, change):
        new_mode = change.get("new") if isinstance(change, dict) else None
        if new_mode in {"id", "label"}:
            self.annotation_label_display_mode = new_mode
            self._refresh_annotation_control_states()

    def on_edit_annotation_palette(self, _button):
        if not self.active_annotation_name:
            return
        self._ensure_annotation_metadata(self.active_annotation_name)
        class_ids = self.annotation_class_ids.get(self.active_annotation_name, [])
        palette = self.annotation_palettes.get(self.active_annotation_name, {})
        labels = self.annotation_class_labels.get(self.active_annotation_name, {})
        self.annotation_palette_editor.load(self.active_annotation_name, class_ids, palette, labels)

    def apply_annotation_palette_changes(self, annotation_name, palette_updates, label_updates):
        palette = self.annotation_palettes.setdefault(annotation_name, {})
        merge_palette_updates(palette, palette_updates)

        labels = self.annotation_class_labels.setdefault(annotation_name, {})
        for key, value in label_updates.items():
            labels[str(key)] = value

        self._refresh_annotation_control_states()
        if annotation_name == self.active_annotation_name and self.annotation_display_enabled:
            self.update_display(self.current_downsample_factor)

    def close_annotation_editor(self):
        self._refresh_annotation_control_states()

    def _ensure_annotation_metadata(self, annotation_name):
        if not annotation_name:
            return

        existing_ids = self.annotation_class_ids.get(annotation_name)
        if existing_ids:
            return

        annotation_array = None
        for fov in self._annotation_scope_fovs():
            annotation_array = self.annotation_cache.get(fov, {}).get(annotation_name)
            if annotation_array is not None:
                break
        if annotation_array is None:
            return

        sample_values = _unique_annotation_values(annotation_array)
        if sample_values.size == 0:
            sample_values = np.array([0], dtype=np.int32)

        merged_ids = sorted({int(v) for v in sample_values} or {0})
        palette = apply_color_defaults(merged_ids, self.annotation_palettes.get(annotation_name, {}))
        self.annotation_class_ids[annotation_name] = merged_ids
        self.annotation_palettes[annotation_name] = dict(palette)

        labels = self.annotation_class_labels.get(annotation_name, {})
        for class_id in merged_ids:
            key = str(class_id)
            labels.setdefault(key, key)
        self.annotation_class_labels[annotation_name] = labels

    # ------------------------------------------------------------------
    # ROI helpers for plugin integration
    # ------------------------------------------------------------------
    def get_active_fov(self) -> Optional[str]:
        """Return the active FOV name, or ``None`` when map mode is active."""
        if self._map_mode_active:
            return None
        selector = getattr(self.ui_component, "image_selector", None)
        if selector is None:
            return None
        return getattr(selector, "value", None) or None

    def capture_viewport_bounds(self):
        ax = getattr(self.image_display, "ax", None)
        if ax is None:
            return None

        x_limits = sorted(ax.get_xlim())
        y_limits = sorted(ax.get_ylim())
        width = x_limits[1] - x_limits[0]
        height = y_limits[1] - y_limits[0]
        if width <= 0 or height <= 0:
            return None

        return {
            "x": sum(x_limits) / 2.0,
            "y": sum(y_limits) / 2.0,
            "width": width,
            "height": height,
            "zoom": float(self.current_downsample_factor),
            "x_min": x_limits[0],
            "x_max": x_limits[1],
            "y_min": y_limits[0],
            "y_max": y_limits[1],
        }

    def _sync_grid_viewport(self) -> None:
        """Mirror the ``image_display`` viewport into the channel grid, if active.

        Programmatic navigation writes its target window into
        ``image_display.ax``, which is hidden while grid mode is active — the
        grid owns a separate figure.  This forwards the same limits to the grid
        so the panes actually move (Issue #134); it is a no-op otherwise.
        """
        grid = getattr(self, "_grid_display", None)
        if grid is None:
            return

        ax = getattr(self.image_display, "ax", None)
        if ax is None:
            return

        try:
            grid.set_viewport(ax.get_xlim(), ax.get_ylim())
        except Exception:
            if self._debug:
                logger.debug("[viewer] Failed to sync the grid viewport")

    def center_on_roi(self, record):
        target_fov = record.get("fov") or ""
        map_id = str(record.get("map_id") or "").strip()
        x_min = record.get("x_min", 0.0)
        x_max = record.get("x_max", self.width)
        y_min = record.get("y_min", 0.0)
        y_max = record.get("y_max", self.height)

        ax = getattr(self.image_display, "ax", None)
        if ax is None:
            return

        # If this is a map-mode ROI, ensure the correct map is active before centering.
        if not target_fov and map_id:
            needs_activation = not self._map_mode_active
            needs_switch = self._map_mode_active and self._active_map_id != map_id
            if needs_activation or needs_switch:
                try:
                    self._activate_map_mode(map_id)
                    self._refresh_map_controls()
                    self.update_display(self.current_downsample_factor)
                except Exception:
                    if self._debug:
                        logger.debug(f"[viewer] center_on_roi: failed to activate map {map_id!r}")

        if self._map_mode_active:
            if target_fov:
                # Translate FOV-local pixel corners to stitched-canvas coordinates.
                pos_tl = self.resolve_cell_map_position(target_fov, x_min, y_min)
                pos_br = self.resolve_cell_map_position(target_fov, x_max, y_max)
                if pos_tl is not None and pos_br is not None:
                    x_min = min(pos_tl.x_px, pos_br.x_px)
                    x_max = max(pos_tl.x_px, pos_br.x_px)
                    y_min = min(pos_tl.y_px, pos_br.y_px)
                    y_max = max(pos_tl.y_px, pos_br.y_px)
            # In map mode do not touch image_selector — the stitched canvas is the viewport.
        else:
            current_selector = getattr(self.ui_component, "image_selector", None)
            if target_fov and current_selector is not None and target_fov != current_selector.value:
                current_selector.value = target_fov

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_max, y_min)
        self._sync_grid_viewport()
        self.image_display.fig.canvas.draw_idle()
        self.update_display(self.current_downsample_factor)

    def focus_on_cell(
        self,
        fov_name: str,
        x_value: float,
        y_value: float,
        *,
        radius: float = 100.0,
    ) -> None:
        """Center the viewer on a cell, respecting stitched map offsets."""

        display = getattr(self, "image_display", None)
        if display is None:
            return

        map_id_for_focus = None
        map_switched = False
        target_map_id = self._map_id_for_fov(fov_name) if self._map_mode_enabled else None
        if self._map_mode_active and target_map_id:
            if self._active_map_id != target_map_id:
                try:
                    self._activate_map_mode(target_map_id)
                except Exception:
                    target_map_id = None
                else:
                    self._refresh_map_controls()
                    map_switched = True
            map_id_for_focus = target_map_id
        elif self._map_mode_active and self._active_map_id:
            map_id_for_focus = self._active_map_id

        if map_switched:
            try:
                self.update_display(self.current_downsample_factor)
            except Exception:
                if self._debug:
                    logger.debug("[viewer] Failed to refresh display after map switch")

        ax = getattr(display, "ax", None)
        if ax is None:
            return

        fig = getattr(display, "fig", None)
        canvas = getattr(fig, "canvas", None) if fig is not None else None
        toolbar = getattr(canvas, "toolbar", None) if canvas is not None else None
        nav_stack = getattr(toolbar, "_nav_stack", None) if toolbar is not None else None

        previous_view = None
        if nav_stack is not None:
            try:
                previous_view = nav_stack()
            except Exception:
                previous_view = None

        inverted_axes = False
        try:
            y_limits = ax.get_ylim()
            inverted_axes = y_limits[0] > y_limits[1]
        except Exception:
            inverted_axes = False

        radius = max(1.0, float(radius))

        if map_id_for_focus and self._map_mode_active:
            position = self.resolve_cell_map_position(
                fov_name,
                x_value,
                y_value,
                map_id=map_id_for_focus,
            )
            if position is not None:
                scale = max(1.0, float(position.pixel_scale))
                half = max(1.0, radius * scale)
                center_x = float(position.x_px)
                center_y = float(position.y_px)
                ax.set_xlim(center_x - half, center_x + half)
                if inverted_axes:
                    ax.set_ylim(center_y + half, center_y - half)
                else:
                    ax.set_ylim(center_y - half, center_y + half)
                self._sync_grid_viewport()
                if nav_stack is not None and previous_view is not None:
                    try:
                        nav_stack.push(previous_view)
                    except Exception:
                        pass
                if canvas is not None:
                    try:
                        canvas.draw_idle()
                    except Exception:
                        pass
                return

        image_selector = getattr(self.ui_component, "image_selector", None)
        if image_selector is not None and fov_name and image_selector.value != fov_name:
            image_selector.value = fov_name

        try:
            center_x = float(x_value)
            center_y = float(y_value)
        except (TypeError, ValueError):
            return

        half = radius
        ax.set_xlim(center_x - half, center_x + half)
        if inverted_axes:
            ax.set_ylim(center_y + half, center_y - half)
        else:
            ax.set_ylim(center_y - half, center_y + half)

        self._sync_grid_viewport()

        if nav_stack is not None and previous_view is not None:
            try:
                nav_stack.push(previous_view)
            except Exception:
                pass

        if canvas is not None:
            try:
                canvas.draw_idle()
            except Exception:
                pass

    def _drop_cached_channels(self, fov_name: str) -> None:
        cache = getattr(self, "channel_level_cache", None)
        if cache is not None:
            cache.drop_fov(fov_name)

    def _compose_fov_image(
        self,
        fov_name: str,
        selected_channels: Tuple[str, ...],
        downsample_factor: int,
        region_xy: Tuple[int, int, int, int],
        region_ds: Tuple[int, int, int, int],
    ) -> np.ndarray:
        skip_image_layer = bool(self.is_no_image_mode_enabled())
        if not selected_channels and not skip_image_layer:
            height = max(1, region_ds[3] - region_ds[2])
            width = max(1, region_ds[1] - region_ds[0])
            return np.zeros((height, width, 3), dtype=np.float32)

        if selected_channels:
            # Loading a channel for the first time can clamp its contrast
            # sliders, whose observers ask for a render. This render reads the
            # slider values below, after the load, so it already shows the
            # change; a second, nested render would only repeat it.
            with _batched_display_updates(self, render=False):
                self.load_fov(fov_name, selected_channels)
            fov_images = self.image_cache[fov_name]
        else:
            fov_images = self.image_cache.get(fov_name, {})

        controls = self.ui_component
        channel_settings = {}
        for ch in selected_channels:
            control = controls.color_controls.get(ch)
            color_key = control.value if control is not None else "Red"
            color_value = self.predefined_colors.get(color_key, color_key)
            color_rgb = to_rgb(color_value)
            min_control = controls.contrast_min_controls.get(ch)
            max_control = controls.contrast_max_controls.get(ch)
            channel_settings[ch] = ChannelRenderSettings(
                color=color_rgb,
                contrast_min=min_control.value if min_control is not None else 0.0,
                contrast_max=max_control.value if max_control is not None else 65535.0,
            )

        annotation_settings = None
        if (
            self.annotations_available
            and self.annotation_display_enabled
            and self.active_annotation_name is not None
        ):
            annotation_layers = self.annotation_label_cache.get(fov_name, {})
            annotation_entry = annotation_layers.get(self.active_annotation_name, {})
            annotation_ds = annotation_entry.get(downsample_factor)
            if annotation_ds is None and annotation_entry:
                base_array = annotation_entry.get(1)
                if base_array is not None:
                    annotation_ds = base_array[::downsample_factor, ::downsample_factor]
            if annotation_ds is not None:
                class_ids = self.annotation_class_ids.get(self.active_annotation_name)
                if not class_ids:
                    cache_source = self.annotation_cache.get(fov_name, {}).get(
                        self.active_annotation_name
                    )
                    if cache_source is not None:
                        class_ids = list(_unique_annotation_values(cache_source))
                palette = self.annotation_palettes.get(self.active_annotation_name, {})
                colormap = build_discrete_colormap(class_ids or [0], palette)
                annotation_settings = AnnotationRenderSettings(
                    array=annotation_ds,
                    colormap=colormap,
                    alpha=self.annotation_overlay_alpha,
                    mode=self.annotation_overlay_mode,
                )

        painter = self._get_mask_painter() if self._is_mask_painter_enabled() else None
        painter_color_map = None
        painter_border_color_map = None
        painter_mode_map = None
        painter_opacity_map = None
        painter_show_borders = True
        painter_border_alpha = 1.0
        if painter is not None:
            state_maps_helper = getattr(painter, "get_effective_state_maps_for_fov", None)
            if callable(state_maps_helper):
                (painter_color_map, painter_border_color_map,
                 painter_mode_map, painter_opacity_map) = state_maps_helper(fov_name)
            else:
                color_helper = getattr(painter, "get_effective_color_map_for_fov", None)
                if callable(color_helper):
                    painter_color_map = color_helper(fov_name)
                border_color_helper = getattr(painter, "get_effective_border_color_map_for_fov", None)
                if callable(border_color_helper):
                    painter_border_color_map = border_color_helper(fov_name)
                mode_helper = getattr(painter, "get_effective_mode_map_for_fov", None)
                if callable(mode_helper):
                    painter_mode_map = mode_helper(fov_name)
                elif hasattr(painter, "get_mode_map_for_fov"):
                    painter_mode_map = painter.get_mode_map_for_fov(fov_name)
                opacity_helper = getattr(painter, "get_effective_opacity_map_for_fov", None)
                if callable(opacity_helper):
                    painter_opacity_map = opacity_helper(fov_name)
            border_helper = getattr(painter, "get_show_borders", None)
            if callable(border_helper):
                painter_show_borders = bool(border_helper())
            border_alpha_helper = getattr(painter, "get_border_alpha", None)
            if callable(border_alpha_helper):
                painter_border_alpha = float(border_alpha_helper())
        painter_controls_primary_mask = bool(painter_color_map)

        mask_settings = []
        mask_regions = {}
        if self.masks_available:
            selected_masks = [
                mask_name
                for mask_name, cb in controls.mask_display_controls.items()
                if getattr(cb, "value", False)
            ]
            painter_mask_key = getattr(self, "mask_key", None)
            for mask_name in selected_masks:
                # When the painter is active it takes exclusive rendering control
                # of the primary mask key — skip it here so the painter's per-cell
                # coloring is the only contribution for that mask layer.
                if painter_controls_primary_mask and painter_mask_key and mask_name == painter_mask_key:
                    continue
                label_mask_ds = self._get_label_mask_at_factor(fov_name, mask_name, downsample_factor)
                if label_mask_ds is None:
                    continue
                try:
                    mask_array = label_mask_ds.compute()
                except AttributeError:
                    mask_array = np.asarray(label_mask_ds)
                if mask_array.size == 0:
                    continue
                color_control = controls.mask_color_controls.get(mask_name)
                color_key = color_control.value if color_control is not None else self.default_mask_color
                color_value = self.predefined_colors.get(color_key, color_key)
                mask_settings.append(
                    MaskRenderSettings(
                        array=mask_array,
                        color=to_rgb(color_value),
                        mode="outline",
                        outline_thickness=int(self.mask_outline_thickness),
                        downsample_factor=downsample_factor,
                    )
                )

            # Pre-populate lazy pyramid levels before collect_mask_regions accesses the dict
            for _mn in selected_masks:
                self._get_label_mask_at_factor(fov_name, _mn, downsample_factor)
            label_cache = self.label_masks_cache.get(fov_name, {})
            mask_regions = collect_mask_regions(
                label_cache,
                selected_masks,
                downsample_factor,
                region_ds,
            )

        pixel_highlight = getattr(self, "pixel_highlight", None)
        if pixel_highlight is not None and pixel_highlight[0] == fov_name:
            highlight_ds = np.asarray(pixel_highlight[1])[::downsample_factor, ::downsample_factor]
            mask_settings.append(
                MaskRenderSettings(
                    array=highlight_ds.astype(np.uint8, copy=False),
                    color=to_rgb(PIXEL_HIGHLIGHT_COLOR),
                    alpha=0.6,
                    mode="fill",
                    downsample_factor=downsample_factor,
                )
            )

        level_cache = getattr(self, "channel_level_cache", None)
        if level_cache is not None and not skip_image_layer and isinstance(fov_images, dict):
            # Decode the channels this render will read in parallel, rather
            # than one after another inside the compositing loop.
            try:
                level_cache.prefetch(
                    fov_name,
                    {ch: fov_images.get(ch) for ch in selected_channels},
                    region_xy,
                    downsample_factor,
                    _channel_thread_pool().map,
                )
            except Exception:
                logger.debug("channel prefetch failed for %s", fov_name, exc_info=True)

        combined = render_fov_to_array(
            fov_name,
            fov_images,
            selected_channels,
            channel_settings,
            downsample_factor=downsample_factor,
            region_xy=region_xy,
            region_ds=region_ds,
            annotation=annotation_settings,
            masks=mask_settings,
            skip_image_layer=skip_image_layer,
            channel_reader=_cached_channel_reader(getattr(self, "channel_level_cache", None), fov_name),
        )

        if painter_controls_primary_mask and mask_regions:
            excluded = (
                set(self.image_display.selected_cells)
                if hasattr(self.image_display, "selected_cells")
                else set()
            )
            combined = apply_registry_colors(
                combined,
                fov=fov_name,
                mask_regions=mask_regions,
                outline_thickness=int(self.mask_outline_thickness),
                downsample_factor=downsample_factor,
                exclude_ids=excluded,
                color_map=painter_color_map,
                border_color_map=painter_border_color_map,
                mode_map=painter_mode_map,
                opacity_map=painter_opacity_map,
                show_borders=painter_show_borders,
                border_alpha=painter_border_alpha,
            )

        return combined

    def render_image(self, selected_channels, downsample_factor, xym, xym_ds):
        """Render a composite image for the active viewer selection."""

        current_fov = self.ui_component.image_selector.value

        if xym is not None:
            xmin, xmax, ymin, ymax = (int(v) for v in xym)
        else:
            # As in _compose_fov_image: this render reads the settings after
            # the load, so render requests made by the load are dropped.
            with _batched_display_updates(self, render=False):
                self.load_fov(current_fov, tuple(selected_channels))
            fov_images = self.image_cache.get(current_fov, {})
            first_channel = next(iter(fov_images.values()), None)
            if first_channel is None:
                raise ValueError(f"FOV '{current_fov}' has no loaded channels")
            shape = getattr(first_channel, "shape", None)
            if not shape or len(shape) < 2:
                raise ValueError("Unable to determine image bounds for rendering")
            ymax, xmax = int(shape[0]), int(shape[1])
            xmin, ymin = 0, 0

        region_xy = (xmin, xmax, ymin, ymax)

        if xym_ds is not None:
            xmin_ds, xmax_ds, ymin_ds, ymax_ds = (int(v) for v in xym_ds)
        else:
            xmin_ds = xmin // downsample_factor
            xmax_ds = max(xmin_ds + 1, xmax // downsample_factor)
            ymin_ds = ymin // downsample_factor
            ymax_ds = max(ymin_ds + 1, ymax // downsample_factor)

        region_ds = (xmin_ds, xmax_ds, ymin_ds, ymax_ds)

        combined = self._compose_fov_image(
            current_fov,
            tuple(selected_channels),
            downsample_factor,
            region_xy,
            region_ds,
        )

        return combined

    def _render_fov_region(
        self,
        fov_name: str,
        selected_channels: Tuple[str, ...],
        downsample_factor: int,
        region_xy: Tuple[int, int, int, int],
        region_ds: Tuple[int, int, int, int],
    ) -> np.ndarray:
        try:
            result = self._compose_fov_image(
                fov_name,
                tuple(selected_channels),
                downsample_factor,
                region_xy,
                region_ds,
            )
        except FileNotFoundError as exc:
            # A map tile without image data renders as a blank region rather
            # than aborting the whole map view.
            self._record_map_mode_warning(str(exc))
            height = max(1, region_ds[3] - region_ds[2])
            width = max(1, region_ds[1] - region_ds[0])
            return np.zeros((height, width, 3), dtype=np.float32)
        # Lazily compute channel stats for this tile now that its data is loaded.
        self._update_stats_for_visited_tile(fov_name, tuple(selected_channels))
        return result

    # ------------------------------------------------------------------
    # Mask painter integration
    # ------------------------------------------------------------------
    def _is_mask_painter_enabled(self) -> bool:
        """Check if the mask painter plugin is enabled."""
        sideplots = getattr(self, "SidePlots", None)
        if sideplots is None:
            return False
        
        painter = getattr(sideplots, "mask_painter_output", None)
        if painter is None:
            return False
        
        ui = getattr(painter, "ui_component", None)
        if ui is None:
            return False
        
        checkbox = getattr(ui, "enabled_checkbox", None)
        if checkbox is None:
            return False
        
        return bool(getattr(checkbox, "value", False))

    def _get_mask_painter(self):
        """Return the MaskPainterDisplay plugin instance, or None."""
        sideplots = getattr(self, "SidePlots", None)
        if sideplots is None:
            return None
        return getattr(sideplots, "mask_painter_output", None)

    # ------------------------------------------------------------------
    # Export overlay helpers
    # ------------------------------------------------------------------
    def capture_overlay_snapshot(
        self,
        *,
        include_annotations: bool = True,
        include_masks: bool = True,
    ) -> OverlaySnapshot:
        """Capture the viewer's current overlay configuration for exports."""

        use_annotations = bool(include_annotations and self.annotations_available and self.annotation_display_enabled)
        annotation_snapshot: Optional[AnnotationOverlaySnapshot] = None

        if use_annotations and self.active_annotation_name:
            name = self.active_annotation_name
            palette = dict(self.annotation_palettes.get(name, {}))
            annotation_snapshot = AnnotationOverlaySnapshot(
                name=name,
                alpha=float(self.annotation_overlay_alpha),
                mode=str(self.annotation_overlay_mode),
                palette=palette,
            )

        mask_snapshots: list[MaskOverlaySnapshot] = []
        painter_snapshot: Optional[MaskPainterSnapshot] = None
        use_masks = bool(include_masks and self.masks_available)
        if use_masks:
            painter = self._get_mask_painter() if self._is_mask_painter_enabled() else None
            if painter is not None:
                capture_painter = getattr(painter, "capture_snapshot", None)
                if callable(capture_painter):
                    try:
                        painter_snapshot = capture_painter()
                    except Exception:
                        painter_snapshot = None
            mask_controls = getattr(self.ui_component, "mask_display_controls", {})
            color_controls = getattr(self.ui_component, "mask_color_controls", {})
            for mask_name, checkbox in mask_controls.items():
                if not checkbox.value:
                    continue
                color_widget = color_controls.get(mask_name)
                color_key = color_widget.value if color_widget is not None else None
                if isinstance(color_key, str):
                    colour_value = self.predefined_colors.get(color_key, color_key)
                else:
                    colour_value = self.predefined_colors.get(str(color_key), "#FFFFFF")
                mask_snapshots.append(
                    MaskOverlaySnapshot(
                        name=mask_name,
                        color=to_rgb(colour_value),
                        alpha=1.0,
                        mode="outline",
                        outline_thickness=int(self.mask_outline_thickness),
                    )
                )

        return OverlaySnapshot(
            include_annotations=use_annotations,
            include_masks=use_masks,
            skip_image_layer=bool(self.is_no_image_mode_enabled()),
            annotation=annotation_snapshot,
            masks=tuple(mask_snapshots),
            mask_painter=painter_snapshot,
        )

    def resolve_mask_painter_snapshot_for_fov(
        self,
        snapshot: Optional[MaskPainterSnapshot],
        fov_name: str,
    ) -> tuple[Dict[int, str], Dict[int, str], Dict[int, str], Dict[int, float], bool, float]:
        if snapshot is None or self.cell_table is None:
            return {}, {}, {}, {}, True, 1.0

        from ueler.viewer.plugin.mask_painter import build_painter_state_maps_for_fov

        continuous = None
        if str(getattr(snapshot, "color_mode", "categorical")) == "continuous":
            continuous = {
                "column": getattr(snapshot, "continuous_column", ""),
                "colormap": getattr(snapshot, "colormap", "viridis"),
                "vmin": getattr(snapshot, "vmin", 0.0),
                "vmax": getattr(snapshot, "vmax", 1.0),
                "arcsinh": getattr(snapshot, "arcsinh", False),
                "cofactor": getattr(snapshot, "arcsinh_cofactor", 5.0),
                "opacity": getattr(snapshot, "continuous_opacity", 100),
                "fill": getattr(snapshot, "continuous_fill", True),
            }

        color_map, border_color_map, mode_map, opacity_map = build_painter_state_maps_for_fov(
            cell_table=self.cell_table,
            fov_key=self.fov_key,
            label_key=self.label_key,
            fov=fov_name,
            identifier=snapshot.identifier,
            active_classes=snapshot.active_classes,
            class_colors=snapshot.class_colors,
            class_visible=snapshot.class_visible,
            class_fill=snapshot.class_fill,
            class_opacity=snapshot.class_opacity,
            default_color=snapshot.default_color,
            global_fill=getattr(snapshot, "global_fill", False),
            global_fill_opacity=snapshot.global_fill_opacity,
            border_color_mode=getattr(snapshot, "border_color_mode", "mask_type_color"),
            border_custom_color=getattr(snapshot, "border_custom_color", "#FFFFFF"),
            mask_type_color=getattr(snapshot, "mask_type_color", snapshot.default_color),
            continuous=continuous,
        )
        show_borders = bool(getattr(snapshot, "show_borders", True))
        border_alpha = max(0.0, min(1.0, float(getattr(snapshot, "border_opacity", 100)) / 100.0))
        return color_map, border_color_map, mode_map, opacity_map, show_borders, border_alpha

    def apply_overlay_snapshot_to_array(
        self,
        array: np.ndarray,
        *,
        fov_name: str,
        downsample_factor: int,
        snapshot: Optional[OverlaySnapshot],
        region_ds: Optional[tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        painter_snapshot = getattr(snapshot, "mask_painter", None)
        if snapshot is None or painter_snapshot is None:
            return array

        mask_name = str(getattr(painter_snapshot, "mask_name", "") or getattr(self, "mask_key", "") or "")
        if not mask_name:
            return array

        label_mask_ds = self._get_label_mask_at_factor(fov_name, mask_name, downsample_factor)
        if label_mask_ds is None:
            raw_mask = self.mask_cache.get(fov_name, {}).get(mask_name)
            if raw_mask is not None:
                label_mask_ds = raw_mask[::downsample_factor, ::downsample_factor]
        if label_mask_ds is None:
            return array

        try:
            mask_array = label_mask_ds.compute()
        except AttributeError:
            mask_array = np.asarray(label_mask_ds)
        if mask_array.size == 0:
            return array

        if region_ds is not None:
            xmin_ds, xmax_ds, ymin_ds, ymax_ds = region_ds
            mask_region = mask_array[ymin_ds:ymax_ds, xmin_ds:xmax_ds]
        else:
            mask_region = mask_array
        if mask_region.size == 0:
            return array

        (
            color_map,
            border_color_map,
            mode_map,
            opacity_map,
            show_borders,
            border_alpha,
        ) = self.resolve_mask_painter_snapshot_for_fov(painter_snapshot, fov_name)
        if not color_map:
            return array

        return apply_registry_colors(
            array,
            fov=fov_name,
            mask_regions={mask_name: mask_region},
            outline_thickness=int(getattr(painter_snapshot, "outline_thickness", getattr(self, "mask_outline_thickness", 1))),
            downsample_factor=downsample_factor,
            color_map=color_map,
            border_color_map=border_color_map,
            mode_map=mode_map,
            opacity_map=opacity_map,
            show_borders=show_borders,
            border_alpha=border_alpha,
        )

    def apply_overlay_snapshot_to_map_array(
        self,
        array: np.ndarray,
        *,
        layer,
        xmin_um: float,
        xmax_um: float,
        ymin_um: float,
        ymax_um: float,
        downsample_factor: int,
        snapshot: Optional[OverlaySnapshot],
    ) -> np.ndarray:
        painter_snapshot = getattr(snapshot, "mask_painter", None)
        if snapshot is None or painter_snapshot is None or array.size == 0:
            return array

        mask_name = str(getattr(painter_snapshot, "mask_name", "") or getattr(self, "mask_key", "") or "")
        if not mask_name:
            return array

        visible_tiles = layer._collect_visible_tiles(xmin_um, xmax_um, ymin_um, ymax_um)
        if not visible_tiles:
            return array

        pixel_size_global = float(layer.base_pixel_size_um()) * max(1, int(downsample_factor))
        overlay = np.array(array, copy=True)
        applied = False

        for tile, intersection in visible_tiles:
            region = layer._compute_tile_region(tile, intersection, downsample_factor)
            if region is None:
                continue
            region_xy, _region_ds = region

            mask_array = self._get_mask_array(str(tile.name), mask_name)
            if mask_array is None or mask_array.size == 0:
                continue

            x_min_px, x_max_px, y_min_px, y_max_px = (int(value) for value in region_xy)
            if x_min_px >= x_max_px or y_min_px >= y_max_px:
                continue

            mask_region = mask_array[y_min_px:y_max_px, x_min_px:x_max_px]
            if mask_region.size == 0:
                continue
            mask_region_ds = mask_region[::downsample_factor, ::downsample_factor]
            if mask_region_ds.size == 0:
                continue

            ix_min, _, iy_min, _ = intersection
            x_start = int(math.floor((ix_min - xmin_um) / pixel_size_global))
            y_start = int(math.floor((iy_min - ymin_um) / pixel_size_global))
            x_end = x_start + mask_region_ds.shape[1]
            y_end = y_start + mask_region_ds.shape[0]

            dest_x0 = max(0, x_start)
            dest_y0 = max(0, y_start)
            dest_x1 = min(overlay.shape[1], x_end)
            dest_y1 = min(overlay.shape[0], y_end)
            if dest_x0 >= dest_x1 or dest_y0 >= dest_y1:
                continue

            section_view = overlay[dest_y0:dest_y1, dest_x0:dest_x1]
            rows = min(section_view.shape[0], mask_region_ds.shape[0])
            cols = min(section_view.shape[1], mask_region_ds.shape[1])
            if rows <= 0 or cols <= 0:
                continue

            (
                color_map,
                border_color_map,
                mode_map,
                opacity_map,
                show_borders,
                border_alpha,
            ) = self.resolve_mask_painter_snapshot_for_fov(painter_snapshot, str(tile.name))
            if not color_map:
                continue

            painted = apply_registry_colors(
                section_view[:rows, :cols],
                fov=str(tile.name),
                mask_regions={mask_name: mask_region_ds[:rows, :cols]},
                outline_thickness=int(getattr(painter_snapshot, "outline_thickness", getattr(self, "mask_outline_thickness", 1))),
                downsample_factor=downsample_factor,
                color_map=color_map,
                border_color_map=border_color_map,
                mode_map=mode_map,
                opacity_map=opacity_map,
                show_borders=show_borders,
                border_alpha=border_alpha,
            )
            if np.any(painted != section_view[:rows, :cols]):
                section_view[:rows, :cols] = painted
                applied = True

        return overlay if applied else array

    def build_overlay_settings_from_snapshot(
        self,
        fov_name: str,
        downsample_factor: int,
        snapshot: OverlaySnapshot,
    ) -> tuple[Optional[AnnotationRenderSettings], tuple[MaskRenderSettings, ...]]:
        """Reconstruct render settings for overlays based on a captured snapshot."""

        annotation_settings: Optional[AnnotationRenderSettings] = None
        mask_settings: list[MaskRenderSettings] = []

        if snapshot.include_annotations and snapshot.annotation:
            name = snapshot.annotation.name
            annotation_ds = None
            label_cache = self.annotation_label_cache.get(fov_name, {}).get(name)
            if label_cache:
                annotation_ds = label_cache.get(downsample_factor)
            if annotation_ds is None:
                raw_annotation = self.annotation_cache.get(fov_name, {}).get(name)
                if raw_annotation is not None:
                    annotation_ds = raw_annotation[::downsample_factor, ::downsample_factor]

            if annotation_ds is not None:
                try:
                    annotation_array = annotation_ds.compute()
                except AttributeError:
                    annotation_array = np.asarray(annotation_ds)

                class_ids = _unique_annotation_values(annotation_array)
                if class_ids.size == 0:
                    class_ids = np.array([0], dtype=np.int32)
                colormap = build_discrete_colormap(class_ids, snapshot.annotation.palette)
                annotation_settings = AnnotationRenderSettings(
                    array=annotation_array,
                    colormap=colormap,
                    alpha=float(snapshot.annotation.alpha),
                    mode=str(snapshot.annotation.mode),
                )

        if snapshot.include_masks and snapshot.masks:
            for mask_snapshot in snapshot.masks:
                mask_ds = self._get_label_mask_at_factor(fov_name, mask_snapshot.name, downsample_factor)
                if mask_ds is None:
                    raw_mask = self.mask_cache.get(fov_name, {}).get(mask_snapshot.name)
                    if raw_mask is not None:
                        mask_ds = raw_mask[::downsample_factor, ::downsample_factor]
                if mask_ds is None:
                    continue

                try:
                    mask_array = mask_ds.compute()
                except AttributeError:
                    mask_array = np.asarray(mask_ds)

                if mask_array.size == 0:
                    continue

                mask_settings.append(
                    MaskRenderSettings(
                        array=mask_array,
                        color=mask_snapshot.color,
                        alpha=float(mask_snapshot.alpha),
                        mode=str(mask_snapshot.mode),
                        outline_thickness=int(getattr(mask_snapshot, "outline_thickness", 1)),
                        downsample_factor=downsample_factor,
                    )
                )

        return annotation_settings, tuple(mask_settings)

    def update_display(self, downsample_factor=8):
        """Update the display with the current downsample factor and visible area."""
        if getattr(self, '_suspend_display_updates', False):
            return
        if getattr(self, '_display_batch_depth', 0) > 0:
            self._pending_display_factor = downsample_factor
            return
        # Route to grid display when channel grid mode is active
        if self._grid_display is not None:
            self._update_grid_display(downsample_factor)
            return

        # Get visible region coordinates
        xmin, xmax, ymin, ymax, xmin_ds, xmax_ds, ymin_ds, ymax_ds = get_axis_limits_with_padding(self, downsample_factor)

        # Wrap the limits in tuples
        xym = (xmin, xmax, ymin, ymax)
        xym_r = (xmin, xmax, ymax, ymin)
        xym_ds = (xmin_ds, xmax_ds, ymin_ds, ymax_ds)
        try:
            self._last_viewport_px = (float(xmin), float(xmax), float(ymin), float(ymax), int(downsample_factor))
        except Exception:
            self._last_viewport_px = None
        
        # Get selected channels
        selected_channels = list(self.ui_component.channel_selector.value)
        visible_channels = list(self._get_visible_channels(selected_channels))
        channel_tuple = tuple(visible_channels)

        self._refresh_channel_legend(visible_channels)

        if not visible_channels:
            if not self.is_no_image_mode_enabled():
                # If no channels selected, display black image sized to the current viewport
                viewport_height = max(1, int(xym_ds[3] - xym_ds[2]))
                viewport_width = max(1, int(xym_ds[1] - xym_ds[0]))
                blank = np.zeros((viewport_height, viewport_width, 3), dtype=np.float32)
                self.image_display.img_display.set_data(blank)
                self.image_display.img_display.set_extent(xym_r)
                self.image_display.combined = blank
                if self._widget_displayed:
                    self.image_display.fig.canvas.draw_idle()
                return

        visible_fovs: Tuple[str, ...] = ()
        # The selection highlight is painted *into* the pixel array rather than
        # drawn as an artist, so it has to be re-applied after the freshly
        # rendered array is installed below — otherwise ``set_data(combined)``
        # silently erases it on every zoom/pan (#119 follow-up).
        repaint_selection = False
        if self._map_mode_active and self._active_map_id:
            combined, visible_fovs = self._render_map_view(
                channel_tuple,
                downsample_factor,
                (int(xym[0]), int(xym[1]), int(xym[2]), int(xym[3])),
            )
            self.current_label_masks = {}
            self.full_resolution_label_masks = {}
        else:
            combined = self.render_image(
                visible_channels,
                downsample_factor,
                xym,
                xym_ds,
            )
            selector = getattr(self.ui_component, "image_selector", None)
            current_fov = selector.value if selector is not None else None
            if current_fov:
                visible_fovs = (str(current_fov),)
            if self.masks_available:
                self.current_label_masks = {}
                self.full_resolution_label_masks = {}
                selected_masks = [
                    mask_name
                    for mask_name, cb in self.ui_component.mask_display_controls.items()
                    if getattr(cb, "value", False)
                ]
                for mask_name in selected_masks:
                    current_fov_name = self.ui_component.image_selector.value
                    label_mask_full = self._get_label_mask_at_factor(current_fov_name, mask_name, 1)
                    if label_mask_full is not None:
                        self.full_resolution_label_masks[mask_name] = label_mask_full
                    label_mask_ds = self._get_label_mask_at_factor(current_fov_name, mask_name, downsample_factor)
                    if label_mask_ds is None:
                        continue
                    self.current_label_masks[mask_name] = label_mask_ds[ymin_ds:ymax_ds, xmin_ds:xmax_ds]

                repaint_selection = hasattr(self.image_display, "update_patches")

        # Update the displayed image
        self.image_display.img_display.set_data(combined)
        self.image_display.combined = combined
        self.image_display.img_display.set_extent(xym_r)
        # Re-outline the selected cells on top of the array that is now on
        # screen.  ``combined`` above is the clean render, so the outlines are
        # never baked into ``image_display.combined`` and cannot accumulate.
        if repaint_selection:
            self.image_display.update_patches()
        if self._widget_displayed:
            self.image_display.fig.canvas.draw_idle()

        self._visible_map_fovs = visible_fovs

        self.inform_plugins('on_mv_update_display')
        self.update_scale_bar()
        if self._map_mode_active and self._active_map_id:
            try:
                self._apply_map_painter_overlay()
            except Exception:
                if self._debug:
                    logger.debug("[viewer] Failed to apply map painter overlay")
            try:
                self._update_map_mask_highlights()
            except Exception:
                if self._debug:
                    logger.debug("[viewer] Failed to refresh map mask highlights")

    # ------------------------------------------------------------------
    # Mask outline controls
    # ------------------------------------------------------------------
    def _set_mask_outline_slider_value(self, thickness: int) -> None:
        slider = getattr(self.ui_component, "mask_outline_thickness_slider", None)
        if slider is None:
            return
        try:
            thickness = max(1, int(thickness))
        except (TypeError, ValueError):
            thickness = 1
        if int(slider.value) == thickness:
            return
        self._suspend_mask_outline_sync = True
        try:
            slider.value = thickness
        finally:
            self._suspend_mask_outline_sync = False

    def _on_mask_outline_slider_change(self, change) -> None:
        if self._suspend_mask_outline_sync:
            return
        try:
            thickness = max(1, int(change.get("new", 1)))
        except (TypeError, ValueError):
            thickness = 1
        if thickness == int(getattr(self, "mask_outline_thickness", 1)):
            return
        self.mask_outline_thickness = thickness
        if getattr(self, "initialized", False):
            try:
                self.update_display(self.current_downsample_factor)
            except Exception:
                if self._debug:
                    logger.debug("[viewer] Failed to refresh display after mask outline update")
        self._notify_plugins_mask_outline_changed(thickness)

    def _notify_plugins_mask_outline_changed(self, thickness: int) -> None:
        sideplots = getattr(self, "SidePlots", None)
        if sideplots is None:
            return
        
        # Notify export plugin
        plugin = getattr(sideplots, "export_fovs_output", None)
        if hasattr(plugin, "on_viewer_mask_outline_change"):
            try:
                plugin.on_viewer_mask_outline_change(thickness)
            except Exception:
                if self._debug:
                    logger.debug("[viewer] Plugin notification for mask outline change failed")
        
        # Notify cell gallery plugin
        cell_gallery_plugin = getattr(sideplots, "cell_gallery_output", None)
        if hasattr(cell_gallery_plugin, "on_viewer_mask_outline_change"):
            try:
                cell_gallery_plugin.on_viewer_mask_outline_change(thickness)
            except Exception:
                if self._debug:
                    logger.debug("[viewer] Cell gallery notification for mask outline change failed")

    def on_plugin_mask_outline_change(self, thickness: int) -> None:
        try:
            thickness = max(1, int(thickness))
        except (TypeError, ValueError):
            thickness = 1
        if thickness == int(getattr(self, "mask_outline_thickness", 1)):
            return
        self.mask_outline_thickness = thickness
        self._set_mask_outline_slider_value(thickness)
        if getattr(self, "initialized", False):
            try:
                self.update_display(self.current_downsample_factor)
            except Exception:
                if self._debug:
                    logger.debug("[viewer] Failed to refresh display after plugin mask outline change")
        self._notify_plugins_mask_outline_changed(thickness)
        
    
    # ------------------------------------------------------------------
    # Data mapping (#142)
    # ------------------------------------------------------------------

    def available_mask_suffixes(self, *, limit=3):
        """Mask suffixes this dataset offers, for the ``Mask key:`` dropdown.

        Unions two sources because neither is complete on its own.
        ``mask_names_set`` holds every suffix seen so far, but it is filled as a
        side effect of reading the TIFFs one FOV at a time, so at startup it
        reflects the single FOV already loaded -- or none.
        :func:`~ueler.data_loader.discover_mask_suffixes` re-derives the list
        from the filenames without opening an image, which is what makes the
        dropdown complete before the user has browsed anywhere.
        """
        suffixes = {str(name) for name in getattr(self, "mask_names_set", ()) or () if name}
        folder = getattr(self, "masks_folder", None)
        if folder:
            try:
                suffixes.update(
                    discover_mask_suffixes(
                        folder, getattr(self, "available_fovs", ()) or (), limit=limit
                    )
                )
            except Exception:
                logger.debug("[data mapping] mask suffix discovery failed.", exc_info=True)
        return sorted(suffixes)

    def refresh_data_mapping_options(self):
        """Rebuild the Data-mapping dropdowns from the data that is loaded (#142).

        Safe to call repeatedly and at any point in the lifecycle: a source that
        offers nothing leaves its widget untouched, so an images-only session
        keeps the shipped defaults and a cell table arriving later fills only
        the four column dropdowns.  See ``ueler/viewer/data_mapping.py`` for why
        replacing the options cannot change an answer that is still valid.
        """
        ui_component = getattr(self, "ui_component", None)
        if ui_component is None:
            return
        try:
            schema = self.cell_table_schema
        except Exception:
            logger.debug("[data mapping] cell-table schema unavailable.", exc_info=True)
            schema = {}
        if schema:
            for field in CELL_TABLE_FIELDS:
                apply_options(
                    getattr(ui_component, field.attribute, None),
                    column_options(schema, numeric_only=field.numeric_only),
                    preferred=field.preferred,
                )
        apply_options(
            getattr(ui_component, MASK_FIELD.attribute, None),
            self.available_mask_suffixes(),
            preferred=MASK_FIELD.preferred,
            default=MASK_FIELD.preferred[0],
        )
        if schema:
            apply_batch_key_options(getattr(ui_component, "batch_key", None), schema)
            refresh_markers = getattr(self, "_refresh_batch_markers", None)
            if callable(refresh_markers):
                refresh_markers(schema)
        # ``on_key_change`` already mirrored every value the calls above
        # changed, but not the ones they left alone; this is the cheap way to
        # guarantee the viewer attributes match the widgets either way.
        self.update_keys()

    def _refresh_batch_markers(self, schema=None) -> None:
        """Offer the numeric columns under **Markers:**; preselect the image channels.

        A choice already made is kept as far as the new options allow; the
        mapping keys and the corrected ``_combat`` columns are not offered.
        """
        from ..batch_correction import DEFAULT_SUFFIX

        select = getattr(getattr(self, "ui_component", None), "batch_markers_select", None)
        if select is None:
            return
        if schema is None:
            try:
                schema = self.cell_table_schema
            except Exception:
                schema = {}
        keys = [getattr(self, name, None) for name in ("x_key", "y_key", "label_key", "fov_key", "batch_key")]
        options = [name for name in marker_options(schema, exclude=keys) if not name.endswith(DEFAULT_SUFFIX)]
        if not options or list(select.options) == options:
            return
        kept = [name for name in (select.value or ()) if name in options]
        try:
            select.options = options
            select.value = tuple(kept or default_markers(options, getattr(self, "channel_names_set", ()) or ()))
        except Exception:
            logger.debug("[batch correction] could not refresh the marker list.", exc_info=True)

    def correct_batches_from_ui(self, _button=None) -> Optional[List[str]]:
        """**Correct batches**: ComBat on the chosen markers, grouped by **Batch key:**.

        Problems are reported in the section's status line, not raised.
        """
        from ..batch_correction import correct_batches

        ui = self.ui_component
        status = getattr(ui, "batch_status", None)

        def say(message: str, error: bool = False) -> None:
            if status is not None:
                colour = "#b00020" if error else "inherit"
                status.value = f"<span style='color:{colour}'>{message}</span>"

        batch = str(getattr(getattr(ui, "batch_key", None), "value", "") or "").strip()
        markers = [str(m) for m in (getattr(getattr(ui, "batch_markers_select", None), "value", ()) or ())]
        cofactor = None
        if getattr(getattr(ui, "batch_arcsinh_checkbox", None), "value", False):
            cofactor = float(getattr(getattr(ui, "batch_cofactor_input", None), "value", 5.0) or 0.0)
        overwrite = bool(getattr(getattr(ui, "batch_overwrite_checkbox", None), "value", False))
        try:
            if getattr(self, "cell_table", None) is None:
                raise ValueError("load a cell table first")
            if not batch:
                raise ValueError("choose the column that says which batch a cell came from under Batch key")
            if not markers:
                raise ValueError("choose at least one marker")
            if cofactor is not None and cofactor <= 0:
                raise ValueError("the arcsinh cofactor must be above 0")
            names = correct_batches(self, markers, batch, arcsinh_cofactor=cofactor, overwrite=overwrite)
        except ValueError as exc:
            say(f"Not corrected: {html_lib.escape(str(exc))}.", error=True)
            return None
        n_batches = int(self.cell_table[batch].nunique(dropna=True))
        shown = ", ".join(html_lib.escape(n) for n in names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
        scale = f" on the arcsinh scale (cofactor {cofactor:g})" if cofactor is not None else ""
        say(
            f"Added {len(names)} corrected column(s) over {n_batches} batches{scale}: {shown}. "
            "They are in every plugin's column lists; compare them with the raw ones."
        )
        return names

    # ------------------------------------------------------------------
    # Guided setup (#142)
    # ------------------------------------------------------------------

    def maybe_show_setup_dialog(self):
        """Open the first-run setup wizard if this dataset still needs it.

        ``False`` when there is nothing to ask -- every applicable step already
        answered for this dataset, no dialog mounted, or the widget tree not on
        screen yet (opening a modal into a tree that has not been displayed
        would show it on the *next* render, over whatever is there then).
        """
        return _open_setup_dialog(self, ask_all=False)

    def rerun_setup_dialog(self, _button=None):
        """**Run setup again** (Advanced Settings → Data mapping): every step that applies, answered or not.

        For a setting met only later, such as the batch key: the dialog shows
        the same live fields as the panel. ``False`` when it cannot open (not
        on screen yet, or already open).
        """
        return _open_setup_dialog(self, ask_all=True)

    def update_keys(self, *args):
        # Update key attributes based on the loaded widget values.
        if hasattr(self.ui_component, 'x_key'):
            self.x_key = self.ui_component.x_key.value
        if hasattr(self.ui_component, 'y_key'):
            self.y_key = self.ui_component.y_key.value
        if hasattr(self.ui_component, 'label_key'):
            self.label_key = self.ui_component.label_key.value
        if hasattr(self.ui_component, 'mask_key'):
            self.mask_key = self.ui_component.mask_key.value
        if hasattr(self.ui_component, 'fov_key'):
            self.fov_key = self.ui_component.fov_key.value
        if hasattr(self.ui_component, 'batch_key'):
            self.batch_key = str(self.ui_component.batch_key.value or "")
        # A key the user retargets -- in the dropdown or in the setup dialog
        # (#142) -- may name a column a lazy table has not read yet; without
        # this the viewer would locate no cells at all (#141).  A no-op for an
        # eager table.
        self.ensure_columns([self.x_key, self.y_key, self.label_key, self.fov_key])


    def inform_plugins(self, method_name):
        '''
        Inform all plugins about the method call.

        loop through all the attributes of self.SidePlots, call the `method_name` method
        '''
        # Every cell-table write path (FlowSOM, heatmap save, cell-table editor)
        # funnels through this broadcast, so it is the single place to mirror new
        # or edited columns back into the user's AnnData (#123). Guarded on its
        # own: the plugin loop below swallows AttributeError, which must not hide
        # a sync failure.
        if method_name == 'on_cell_table_change' and getattr(self, 'cell_table_adata', None) is not None:
            try:
                self.sync_cell_table_to_adata()
            except Exception:
                logger.warning("Failed to sync the cell table back to AnnData.", exc_info=True)

        # Check if the SidePlots attribute exists
        if not hasattr(self, 'SidePlots'):
            return
        for attr_name in dir(self.SidePlots):
            attr = getattr(self.SidePlots, attr_name)
            if isinstance(attr, PluginBase):
                try :
                    getattr(attr, method_name)()
                except AttributeError:
                    if self._debug:
                        logger.debug(f"Skipping {attr_name}")


    def save_marker_set(self, button):
        set_name = self.ui_component.marker_set_name_input.value.strip()
        if not set_name:
            logger.warning("Please enter a valid marker set name.")
            self.refresh_marker_set_panel("Type a name under <b>Set Name:</b> first.", warning=True)
            return
        if set_name in self.marker_sets:
            logger.warning(f"A marker set named '{set_name}' already exists.")
            self.refresh_marker_set_panel(
                f"A marker set named <b>{escape_name(set_name)}</b> already exists. Choose another name, "
                "or choose the set under <b>Marker Set:</b> and click <b>Update Marker Set</b>.", warning=True)
            return

        # Capture current settings
        selected_channels = list(_dedupe_channel_sequence(self.ui_component.channel_selector.value))
        if not selected_channels:
            logger.warning("No channels selected to save.")
            self.refresh_marker_set_panel("No channels selected: choose channels under <b>Channels:</b> first.", warning=True)
            return

        channel_settings = {}
        for ch in selected_channels:
            channel_settings[ch] = {
                'color': self.ui_component.color_controls[ch].value,
                'contrast_min': self.ui_component.contrast_min_controls[ch].value,
                'contrast_max': self.ui_component.contrast_max_controls[ch].value
            }

        # Save the marker set
        self.marker_sets[set_name] = {
            'selected_channels': selected_channels,
            'channel_settings': channel_settings
        }
        # Update the marker set dropdown; the new set stays chosen, so Update
        # and Delete act on it without picking it again.
        self.update_marker_set_dropdown(select=set_name)
        logger.info(f"Marker set '{set_name}' saved.")
        # clear the marker_set_name_input value
        self.ui_component.marker_set_name_input.value = ""
        self.refresh_marker_set_panel(
            f"Saved <b>{escape_name(set_name)}</b> with {_channel_count(selected_channels)}.")

    def update_marker_set(self, button):
        set_name = self.ui_component.marker_set_dropdown.value
        if not set_name:
            logger.warning("No marker set selected to update.")
            self.refresh_marker_set_panel("Choose a marker set under <b>Marker Set:</b> first.", warning=True)
            return

        # Capture current settings
        selected_channels = list(_dedupe_channel_sequence(self.ui_component.channel_selector.value))
        if not selected_channels:
            logger.warning("No channels selected to save.")
            self.refresh_marker_set_panel("No channels selected: choose channels under <b>Channels:</b> first.", warning=True)
            return

        channel_settings = {}
        for ch in selected_channels:
            channel_settings[ch] = {
                'color': self.ui_component.color_controls[ch].value,
                'contrast_min': self.ui_component.contrast_min_controls[ch].value,
                'contrast_max': self.ui_component.contrast_max_controls[ch].value
            }

        # Update the marker set
        self.marker_sets[set_name] = {
            'selected_channels': selected_channels,
            'channel_settings': channel_settings
        }
        logger.info(f"Marker set '{set_name}' updated.")
        self.update_marker_set_dropdown(select=set_name)
        self.refresh_marker_set_panel(
            f"Updated <b>{escape_name(set_name)}</b> with {_channel_count(selected_channels)}.")

    def confirm(self, message, on_confirm, **kwargs):
        """Ask the shared modal a yes/no question (#139).

        This is the one place that reaches for the dialog, so plugins do not each
        repeat the lookup and its fallback -- :meth:`PluginBase.confirm
        <ueler.viewer.plugin.plugin_base.PluginBase.confirm>` delegates here.

        Returns ``True`` when the question reached the user and ``False`` only
        when there is no dialog to ask with, which is what tells a caller whose
        action is irreversible to refuse rather than proceed. An ``ask`` that is
        declined because a dialog is already open still counts as ``True``: a
        question is on screen and its scrim covers the button that was clicked,
        so there is nothing to report and nothing to fall back to.
        """
        return confirm_via(self.ui_component, message, on_confirm, **kwargs)

    def delete_marker_set(self, button):
        """Ask before deleting the selected marker set (#139).

        The old guard was a separate 'Confirm Deletion' checkbox, which made the
        button look broken until the user found it. Now the click opens a modal
        naming the set; :meth:`_delete_marker_set_confirmed` does the work when
        the user answers.
        """
        set_name = self.ui_component.marker_set_dropdown.value
        if not set_name:
            logger.warning("No marker set selected to delete.")
            self.refresh_marker_set_panel("Choose a marker set under <b>Marker Set:</b> first.", warning=True)
            return

        name = escape_name(set_name)
        asked = self.confirm(
            f"The marker set <b>{name}</b> and the channels, colours and contrast "
            "ranges saved in it will be removed. This cannot be undone.",
            lambda: self._delete_marker_set_confirmed(set_name),
            title="Delete marker set?",
            confirm_label="Delete",
        )
        if not asked:
            # No front end to ask with -- the ipywidgets fallback shim in
            # ui_components builds widgets that cannot render a modal. Marker
            # sets live only in this process, so nothing leaves the session and
            # a dead Delete button would be worse than an unconfirmed one. The
            # plugin actions that unlink files make the opposite choice and
            # refuse, because there the loss outlives the session (#139 reply 1).
            self._delete_marker_set_confirmed(set_name)

    def _delete_marker_set_confirmed(self, set_name):
        """Delete ``set_name`` outright, with no confirmation.

        ``set_name`` is captured when the dialog opens, so the set the user was
        shown is the set that goes -- even if the dropdown moved on in the
        meantime. It may also have been deleted by some other path while the
        dialog was up, hence the membership check.
        """
        if set_name not in self.marker_sets:
            logger.warning(f"Marker set '{set_name}' no longer exists.")
            return

        del self.marker_sets[set_name]
        # Update the marker set dropdown
        self.update_marker_set_dropdown()
        logger.info(f"Marker set '{set_name}' deleted.")
        self.refresh_marker_set_panel(f"Deleted <b>{escape_name(set_name)}</b>.")

    def _apply_marker_set(self, set_name: str, *, silent: bool = False) -> bool:
        if not set_name:
            if not silent:
                logger.warning("Please provide a valid marker set name.")
            return False

        marker_set = self.marker_sets.get(set_name)
        if marker_set is None:
            if not silent:
                logger.warning(f"Marker set '{set_name}' not found.")
            return False

        selected_channels = _dedupe_channel_sequence(marker_set.get('selected_channels', ()))
        if not selected_channels:
            if not silent:
                logger.info(f"Marker set '{set_name}' has no channels saved.")
            return False

        channel_settings = marker_set.get('channel_settings', {}) or {}

        for ch in selected_channels:
            settings = channel_settings.get(ch, {}) if isinstance(channel_settings, dict) else {}
            saved_max = settings.get('contrast_max') if isinstance(settings, dict) else None
            if saved_max is not None:
                self._merge_channel_max(ch, saved_max, sync=False)

        selector = getattr(self.ui_component, 'channel_selector', None)
        if selector is None:
            if not silent:
                logger.warning("Channel selector widget unavailable; cannot load marker set.")
            return False

        existing_channels = _dedupe_channel_sequence(getattr(selector, 'value', ()))
        if existing_channels != selected_channels:
            selector.value = selected_channels
        else:
            self.update_controls(None)

        color_controls = getattr(self.ui_component, 'color_controls', {}) or {}
        min_controls = getattr(self.ui_component, 'contrast_min_controls', {}) or {}
        max_controls = getattr(self.ui_component, 'contrast_max_controls', {}) or {}

        for ch in selected_channels:
            settings = channel_settings.get(ch, {}) if isinstance(channel_settings, dict) else {}

            self._sync_channel_controls(ch)

            color_control = color_controls.get(ch)
            min_control = min_controls.get(ch)
            max_control = max_controls.get(ch)

            if color_control is not None and isinstance(settings, dict) and 'color' in settings:
                color_control.value = settings['color']
            if min_control is not None and isinstance(settings, dict) and 'contrast_min' in settings:
                min_control.value = settings['contrast_min']
            if max_control is not None and isinstance(settings, dict) and 'contrast_max' in settings:
                max_control.value = settings['contrast_max']

            if isinstance(settings, dict) and 'contrast_max' in settings:
                self._merge_channel_max(ch, settings['contrast_max'])

        try:
            self.update_display(self.current_downsample_factor)
        except Exception:  # pragma: no cover - rendering safeguards
            if not silent:
                logger.warning("Marker set applied, but display refresh failed.")

        self.active_marker_set_name = set_name
        if not silent:
            logger.info(f"Marker set '{set_name}' loaded.")
        return True

    def load_marker_set(self, button):
        set_name = self.ui_component.marker_set_dropdown.value
        if not set_name:
            logger.warning("No marker set selected to load.")
            self.refresh_marker_set_panel("Choose a marker set under <b>Marker Set:</b> first.", warning=True)
            return
        if self._apply_marker_set(set_name, silent=False):
            self.refresh_marker_set_panel(f"Loaded <b>{escape_name(set_name)}</b>.")
        else:
            self.refresh_marker_set_panel(
                f"<b>{escape_name(set_name)}</b> could not be loaded; it has no channels saved.", warning=True)

    def apply_marker_set_by_name(self, set_name: str) -> bool:
        return self._apply_marker_set(set_name, silent=True)

    def update_marker_set_dropdown(self, select=None):
        """Refill the Marker Set dropdown; *select* names the set to leave chosen."""
        dropdown = self.ui_component.marker_set_dropdown
        names = sorted(self.marker_sets.keys()) if self.marker_sets else []
        dropdown.options = names
        dropdown.value = select if select in names else None
        self.refresh_marker_set_panel()
        self.inform_plugins('on_marker_sets_changed')

    # ------------------------------------------------------------------
    # Marker Sets panel: hint line and button states
    # ------------------------------------------------------------------
    def refresh_marker_set_panel(self, message: str = "", *, warning: bool = False) -> None:
        """Show *message* (HTML) under the marker set pickers, or the panel's state.

        With no saved sets the dropdown is empty, so the hint says how to make
        one; Load, Update and Delete stay disabled until a set is chosen. The
        buttons' outcomes are shown here as well as logged, so a click that
        does nothing (no name, a duplicate name, no channels) says why.
        """
        ui = getattr(self, "ui_component", None)
        dropdown = getattr(ui, "marker_set_dropdown", None)
        if dropdown is None:
            return
        names = list(getattr(dropdown, "options", None) or ())
        chosen = getattr(dropdown, "value", None) in names
        dropdown.disabled = not names
        for name in ("load_marker_set_button", "update_marker_set_button", "delete_marker_set_button"):
            button = getattr(ui, name, None)
            if button is not None:
                button.disabled = not chosen
        if not message:
            if not names:
                message = ("No marker sets saved yet. Choose channels, colours and contrast, "
                           "type a name under <b>Set Name:</b> and click <b>Save Marker Set</b>.")
            elif not chosen:
                count = len(names)
                message = (f"{count} marker set{'s' if count != 1 else ''} saved. "
                           "Choose one under <b>Marker Set:</b> to load, update or delete it.")
        hint = getattr(ui, "marker_set_hint", None)
        if hint is not None:
            color = ("var(--jp-warn-color0, #b45309)" if warning
                     else "var(--jp-ui-font-color2, #616161)")
            hint.value = (f'<div style="color: {color}; font-size: 12px; line-height: 1.3;">{message}</div>'
                          if message else "")

    def _on_marker_set_choice(self, change) -> None:
        self.refresh_marker_set_panel()

    def display(self):
        """Display the main UI."""
        # Initialize the mask ID annotation
        self.mask_id_annotation = self.image_display.ax.annotate(
            "",
            xy=(0, 0),
            xycoords="data",
            textcoords="offset points",
            xytext=(10, 10),
            fontsize=12,
            color='yellow',
            bbox=dict(boxstyle="round,pad=0.3", fc="black", ec="yellow", lw=1),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
            visible=False
        )

        # Map mode: synchronously flush tiles into the canvas buffer BEFORE
        # display_ui() sends the widget to the browser.  The backstop
        # update_display() at the end uses draw_idle() (deferred), so without
        # this flush the browser receives the stale 1×1 black placeholder that
        # was set by _set_map_canvas_dimensions() during __init__.
        if getattr(self, '_map_mode_active', False):
            self.update_display(self.current_downsample_factor)
            try:
                self.image_display.fig.canvas.draw()
            except Exception:
                pass

        # Display the main UI
        display_ui(self)

        # Map mode: re-sync the toolbar home view now that the toolbar is
        # fully wired.  ipympl may reinitialise its nav stack on first widget
        # show, overwriting the home entry that was patched during __init__
        # before the toolbar existed.  Pressing Home without this fix zooms to
        # a stale single-FOV region (small black square) instead of the full
        # map extent.
        if getattr(self, '_map_mode_active', False):
            try:
                self._sync_navigation_home_view()
            except Exception:
                pass

        self.after_all_plugins_loaded()
        # Backstop render: the full widget tree is now visible; ensure the
        # image canvas reflects the current state (fixes #84).
        self.update_display(self.current_downsample_factor)

    def refresh_bottom_panel(self, ordering=None):
        debug_enabled = getattr(self, '_debug', False)
        if debug_enabled:
            logger.debug("Refreshing bottom panel...")
        update_wide_plugin_panel(self, ordering)

    def save_widget_states(self, file_path):
        """Save the current state of all widgets to a JSON file."""
        ALLOWED_WIDGETS = {'marker_set_dropdown'}
        state = {}

        # Iterate over attributes of self.ui_component
        ui_attrs = vars(self.ui_component)
        for attr_name, attr_value in ui_attrs.items():
            if attr_name in UICOMPNENTS_SKIP and attr_name not in ALLOWED_WIDGETS:
                continue
            if isinstance(attr_value, Widget):
                # Save the value of the widget if it has a 'value' attribute
                if hasattr(attr_value, 'value'):
                    state[attr_name] = attr_value.value
                else:
                    # Skip widgets without a 'value' attribute
                    pass
            elif isinstance(attr_value, dict):
                # Assume it's a dictionary of widgets
                state[attr_name] = {}
                for key, widget in attr_value.items():
                    if isinstance(widget, Widget):
                        if hasattr(widget, 'value'):
                            state[attr_name][key] = widget.value
                        else:
                            # Skip widgets without a 'value' attribute
                            pass
                    else:
                        # Handle non-widget items if any
                        state[attr_name][key] = widget
            else:
                # Handle other attribute types if necessary
                pass

        # Save additional viewer attributes
        state['marker_sets'] = self.marker_sets
        
        no_image_checkbox = getattr(self.ui_component, "no_image_checkbox", None)
        if no_image_checkbox is not None:
            no_image_checkbox.disabled = not self.masks_available
            if no_image_checkbox.disabled and bool(getattr(no_image_checkbox, "value", False)):
                no_image_checkbox.value = False
        if self.masks_available:
            state['mask_names'] = self.mask_names

        state['control_sections_selected_index'] = getattr(
            self.ui_component.control_sections, 'selected_index', None
        )

        # Save the state to a JSON file
        with open(file_path, 'w') as f:
            json.dump(state, f, indent=4)
        
        if self._debug:
            logger.debug(f"Widget states saved to {file_path}")

    def _restore_state_entry(self, attr_name, value):
        """Apply one entry of ``widget_states.json``.  Called inside a guard."""
        # Skip attributes that are in the UICOMPNENTS_SKIP list
        if attr_name in UICOMPNENTS_SKIP:
            return
        # Check if the ui_component has an attribute with the name attr_name
        elif hasattr(self.ui_component, attr_name):
            # Get the attribute from the ui_component
            attr = getattr(self.ui_component, attr_name)
            # Check if the attribute is an instance of Widget
            if isinstance(attr, Widget):
                # If the widget has a 'value' attribute, set it to the saved value
                if hasattr(attr, 'value'):
                    if self._debug:
                        logger.debug(f"[INIT DEBUG] restoring widget '{attr_name}' = {value!r}")
                    # A value this widget refuses must cost the setting, not
                    # the session: ``restore_widget_value`` substitutes the
                    # nearest acceptable one and warns.  See
                    # ueler/viewer/widget_restore.py.
                    restore_widget_value(attr, value, label=attr_name, log=logger)
                    if self._debug:
                        logger.debug(f"[INIT DEBUG] widget '{attr_name}' restored ok")
                else:
                    # Skip widgets without a 'value' attribute
                    pass
            # Check if the attribute is a dictionary
            elif isinstance(attr, dict):
                # Per-channel colour and contrast widgets, keyed by channel
                # name.  Same rule as above, one entry at a time, so a
                # channel that has gone from the dataset costs its own row
                # and nothing else.
                restore_widget_values(
                    {key: widget for key, widget in attr.items() if isinstance(widget, Widget)},
                    value,
                    label=attr_name,
                    log=logger,
                )
            else:
                # Handle other attribute types if necessary
                pass
        # Special handling for 'marker_sets' attribute
        elif attr_name == 'marker_sets':
            if isinstance(value, dict):
                self.marker_sets = value
            else:
                logger.warning(
                    "[settings] saved 'marker_sets' is %s, not a mapping; ignored.",
                    type(value).__name__,
                )
        # Special handling for 'mask_names' attribute
        elif attr_name == 'mask_names':
            if isinstance(value, (list, tuple)):
                self.mask_names = list(value)
            else:
                logger.warning(
                    "[settings] saved 'mask_names' is %s, not a list; ignored.",
                    type(value).__name__,
                )

    def load_widget_states(self, file_path):
        """Load the state of all widgets from a JSON file."""
        # When the json file does not exist, do nothing
        if not os.path.exists(file_path):
            if self._debug:
                logger.debug("[INIT DEBUG] load_widget_states: no saved state file, skipping")
            return

        if self._debug:
            logger.debug(f"[INIT DEBUG] load_widget_states: reading {file_path}")
        # A session killed mid-write leaves this file truncated, and it is
        # editable by hand.  Neither is a reason to refuse to open the viewer:
        # an unreadable file means "no saved settings", loudly.
        try:
            with open(file_path, 'r') as f:
                state = json.load(f)
        except Exception:
            logger.warning(
                "[settings] %s could not be read and was ignored; the viewer opens "
                "with default settings. Delete the file to stop this recurring.",
                file_path, exc_info=True,
            )
            return
        if not isinstance(state, dict):
            logger.warning(
                "[settings] %s does not contain a settings object (found %s); ignored.",
                file_path, type(state).__name__,
            )
            return
        if self._debug:
            logger.debug(f"[INIT DEBUG] load_widget_states: {len(state)} keys to restore")

        selected_section_index = state.get('control_sections_selected_index')

        # Iterate over the saved state and restore widget values
        for attr_name, value in state.items():
            if attr_name == 'control_sections_selected_index':
                continue
            # One unusable entry must cost that entry only.  The restore runs
            # inside ``__init__``, so anything escaping this loop is the
            # difference between a wrong setting and no viewer at all.
            try:
                self._restore_state_entry(attr_name, value)
            except Exception:
                logger.warning(
                    "[settings] the saved value for %r could not be applied and was "
                    "skipped; the rest of the settings were restored normally.",
                    attr_name, exc_info=True,
                )

        # Rebuilding the UI from the values just restored.  Each step is
        # guarded on its own: these are driven by saved state, so a stale entry
        # that survived the per-entry guard above surfaces here instead, and it
        # must still cost the step rather than the session.
        for step_name, step in (
            ("update_marker_set_dropdown", self.update_marker_set_dropdown),
            ("update_controls", lambda: self.update_controls(None)),
            ("update_display", lambda: self.update_display(self.current_downsample_factor)),
            ("update_keys", lambda: self.update_keys(None)),
        ):
            if self._debug:
                logger.debug("[INIT DEBUG] load_widget_states: calling %s", step_name)
            try:
                step()
            except Exception:
                logger.warning(
                    "[settings] %s failed while applying the saved settings; the viewer "
                    "opens without that part of them.", step_name, exc_info=True,
                )

        accordion = getattr(self.ui_component, 'control_sections', None)
        if accordion is not None:
            if selected_section_index is None:
                accordion.selected_index = None
            elif (
                isinstance(selected_section_index, int)
                and 0 <= selected_section_index < len(accordion.children)
            ):
                accordion.selected_index = selected_section_index

        if self._debug:
            logger.debug(f"Widget states loaded from {file_path}")
        if self._debug:
            logger.debug("[INIT DEBUG] load_widget_states: calling inform_plugins")
        for message in ('on_marker_sets_changed', 'refresh_roi_table'):
            try:
                self.inform_plugins(message)
            except Exception:
                logger.warning(
                    "[settings] notifying the plugins of %r failed; the viewer opens "
                    "regardless.", message, exc_info=True,
                )
        if self._debug:
            logger.debug("[INIT DEBUG] load_widget_states: DONE")
    
    def load_status_images(self):
        self._status_image["processing"] = load_asset_bytes("loading.gif")
        self._status_image["ready"] = load_asset_bytes("ready.png")

    @property
    def data_source(self):
        """The remote data source backing this viewer, or ``None`` for local data.

        Read-only view of the object passed as ``data_source=`` (issue #110), so
        callers such as :func:`ueler.runner.load_bia_cell_table` can reach the
        study's cell table (#140) without touching a private attribute.
        """
        return self._data_source

    # ------------------------------------------------------------------
    # Cell-table schema and lazy columns (#141)
    # ------------------------------------------------------------------
    @property
    def cell_table_source(self):
        """The store the cell table is read from, or ``None`` for a plain frame."""
        # ``getattr`` rather than the attribute: several tests build a viewer that
        # deliberately skips ``__init__`` to avoid the image-folder scan, and the
        # cell-table surface has to keep working for them.
        return getattr(self, "_cell_table_source", None)

    @property
    def cell_table_schema(self):
        """Ordered ``{column: dtype}`` for every column the cell table *has*.

        This — not ``cell_table.columns`` — is what a dropdown should be built
        from.  With a lazy source (a Parquet file) the frame holds only the spine
        plus whatever has been materialised, so enumerating the frame would offer
        the user a list that shrinks to whatever happens to be loaded.  The
        dtypes come along because most enumeration sites filter on them
        (``is_numeric_dtype``, ``select_dtypes``), and a dtype must not cost a
        read either.

        Deliberately **not** named ``cell_table_columns``: that attribute already
        holds the AnnData obs/var/obsm provenance (#123).

        Columns the plugins added in memory (FlowSOM clusters, heatmap
        meta-clusters, cell-table edits) are included, after the file's own, so
        the schema always describes the table the user can actually see.
        """
        frame = self.cell_table
        if frame is None:
            return OrderedDict()
        schema = OrderedDict()
        source = self.cell_table_source
        if source is not None:
            try:
                schema.update(source.schema)
            except Exception:
                logger.debug("[cell table] source schema unavailable.", exc_info=True)
        # The frame wins on dtype for anything it holds, and contributes any
        # column the source does not know about.
        for name, dtype in frame.dtypes.items():
            schema[str(name)] = dtype
        return schema

    @property
    def unmaterialised_columns(self):
        """Columns that exist in the source but are not in the frame yet."""
        frame = self.cell_table
        source = self.cell_table_source
        if frame is None or source is None or not getattr(source, "is_lazy", False):
            return []
        return [name for name in source.schema if name not in frame.columns]

    def ensure_columns(self, names):
        """Materialise *names* into :attr:`cell_table` and return the frame.

        The single entry point for laziness.  Idempotent, cached (a column is read
        once and stays), and a no-op when the table is not lazy — which is why
        call sites can invoke it unconditionally before touching a column they
        only know the name of.

        Rows are never involved: a column arrives complete and in file order, so
        it aligns with the spine positionally and the frame's index is untouched.
        """
        frame = self.cell_table
        if frame is None:
            return None
        source = self.cell_table_source
        if source is None or not getattr(source, "is_lazy", False):
            return frame
        if isinstance(names, str):
            names = [names]
        schema = source.schema
        missing = []
        for name in names or ():
            name = str(name) if name is not None else ""
            if name and name not in frame.columns and name in schema and name not in missing:
                missing.append(name)
        if not missing:
            return frame

        logger.debug("[cell table] materialising %d column(s): %s", len(missing), missing)
        data = source.read_columns(missing)
        if len(data) != len(frame):
            raise ValueError(
                f"The cell-table source returned {len(data)} rows for columns {missing} "
                f"but the table has {len(frame)}; the source and the frame are out of step."
            )
        for name in missing:
            values = data[name]
            values.index = frame.index
            frame[name] = values
        return frame

    @update_status_bar
    def ensure_all_columns(self):
        """Materialise every column — for the whole-table consumers.

        ``get_cell_table_adata``, the checkpoint store and the batch export all
        need the complete table.  On a remote source this is a real wait (~90 MB
        for ``S-BIAD2557``), so the status bar shows the spinner for its duration
        rather than the UI appearing to hang.
        """
        pending = self.unmaterialised_columns
        if not pending:
            return self.cell_table
        logger.info("[cell table] materialising all %d remaining column(s).", len(pending))
        return self.ensure_columns(pending)

    def set_parquet_cell_table(self, source, *, storage_options=None, spine=None):
        """Attach a Parquet cell table column-lazily (#141).

        *source* is a local path, a URL fsspec can open, or an already-built
        :class:`~ueler.cell_table_source.CellTableSource`.  Only *spine* (by
        default the viewer's FOV/label/coordinate keys, whichever the file has) is
        read now; everything else arrives through :meth:`ensure_columns`.
        """
        if isinstance(source, cell_table_source.CellTableSource):
            table_source = source
        else:
            table_source = cell_table_source.open_parquet_source(
                source, storage_options=storage_options
            )

        if spine is None:
            # The viewer's current keys *and* the conventional names: a user
            # may retarget ``label_key`` to a column the spine would otherwise
            # not have read, and paying for a couple of extra integer columns
            # now beats a stall on the first click.
            spine = list(cell_table_source.DEFAULT_SPINE) + [
                self.fov_key, self.label_key, self.x_key, self.y_key
            ]
        columns = table_source.spine_columns(spine)
        frame = table_source.read_columns(columns)
        logger.info(
            "[cell table] Parquet table attached lazily: %d rows, %d of %d columns "
            "materialised (%s).",
            table_source.n_rows,
            len(frame.columns),
            len(table_source.schema),
            ", ".join(str(col) for col in frame.columns) or "none",
        )
        self.set_cell_table(frame, source=table_source)

    def load_cell_table_from_path(self, file_path, *, layer=None, obsm_keys=None):
        """Load the cell table from a CSV, Parquet or ``.h5ad`` file.

        CSV columns whose float values are all integral are converted to the
        nullable ``Int64`` dtype (floats are how ``read_csv`` represents an integer
        column containing NAs).  An ``.h5ad`` file is read with ``anndata`` and
        handed to :meth:`set_cell_table`, which keeps the AnnData object and
        derives the DataFrame view from it (#123).

        A ``.parquet`` file is opened **column-lazily** (#141): only the spine is
        read up front and every other column arrives on first use through
        :meth:`ensure_columns`.
        """
        if cell_table_source.is_parquet_path(file_path):
            if layer is not None or obsm_keys is not None:
                raise ValueError(
                    "layer/obsm_keys are only supported for an AnnData cell table"
                )
            self.set_parquet_cell_table(file_path)
            return

        if str(file_path).lower().endswith(".h5ad"):
            import anndata

            adata = anndata.read_h5ad(file_path)
            self.set_cell_table(adata, layer=layer, obsm_keys=obsm_keys)
            return

        df = pd.read_csv(file_path)

        for col in df.columns:
            # Check if column is numeric and float type (NA causes float type)
            if pd.api.types.is_float_dtype(df[col]):
                # Convert non-null values to int and compare to the original values
                if df[col].dropna().apply(float.is_integer).all():
                    # Use nullable integer dtype so NAs are preserved
                    df[col] = df[col].astype("Int64")

        self.set_cell_table(df)

    def set_cell_table(self, cell_table, *, layer=None, obsm_keys=None, source=None):
        """Attach a cell table, given either a DataFrame or an AnnData object.

        For an AnnData input the object is kept on ``self.cell_table_adata`` and
        ``self.cell_table`` becomes the DataFrame view built by
        :func:`ueler.cell_table.flatten_anndata` — ``obs`` columns, one column per
        ``var_names`` entry, narrow ``obsm`` arrays, and ``obs_names``.  ``layer``
        selects an entry of ``adata.layers`` instead of ``X``; ``obsm_keys`` opts
        wide ``obsm`` entries in.  Both arguments only apply to AnnData input.

        *source* attaches a :class:`~ueler.cell_table_source.CellTableSource` that
        *cell_table* is a partial view of (#141); it is set by
        :meth:`set_parquet_cell_table` and is ``None`` everywhere else, which
        leaves every existing caller with the eager behaviour it had.
        """
        previous = getattr(self, "_cell_table_source", None)
        if previous is not None and previous is not source:
            # Replacing the table releases the handle the old source held open.
            try:
                previous.close()
            except Exception:
                logger.debug("[cell table] closing the previous source failed.", exc_info=True)
        self._cell_table_source = source

        if cell_table_utils.is_anndata(cell_table):
            frame, provenance = cell_table_utils.flatten_anndata(
                cell_table, layer=layer, obsm_keys=obsm_keys
            )
            self.cell_table_adata = cell_table
            self.cell_table_columns = provenance
            self.cell_table = frame
            logger.debug(
                "[cell table] AnnData input: %d rows, %d obs / %d marker / %d obsm columns.",
                len(frame),
                len(provenance["obs"]),
                len(provenance["var"]),
                len(provenance["obsm"]),
            )
            self._index_fov_rows()
            return

        if layer is not None or obsm_keys is not None:
            raise ValueError(
                "layer/obsm_keys are only supported for an AnnData cell table"
            )
        self.cell_table_adata = None
        self.cell_table_columns = None
        if (
            getattr(self, "_debug", False)
            and source is not None
            and getattr(source, "is_lazy", False)
            and cell_table is not None
        ):
            # In debug mode a membership test for a column that exists but has not
            # been materialised says so in the log instead of quietly answering
            # "no" and letting the plugin draw nothing (#141).
            cell_table = cell_table_source.guarded_frame(cell_table, source.schema)
        self.cell_table = cell_table
        self._index_fov_rows()

    def _index_fov_rows(self) -> None:
        """Find each FOV's rows now, while the table loads, not on the first click or lasso.

        Turning a selection into table rows looks up one FOV's rows (see
        ``_chart_common.fov_row_positions``); the index behind it takes one pass
        over the FOV column (about 20 ms per million rows). Built lazily anyway
        if this fails or the FOV key changes later.
        """
        if self.cell_table is None or getattr(self, "fov_key", None) not in self.cell_table.columns:
            return
        try:
            from ueler.viewer.plugin import _chart_common

            _chart_common.fov_row_positions(self, "")
        except Exception:
            logger.debug("[cell table] indexing rows by FOV failed.", exc_info=True)

    def sync_cell_table_to_adata(self):
        """Push plugin-added/edited columns back into ``cell_table_adata.obs``.

        No-op unless the table came from an AnnData object.  Called from
        :meth:`inform_plugins` on the ``on_cell_table_change`` broadcast, which is
        the choke point every write path already goes through.
        """
        adata = getattr(self, "cell_table_adata", None)
        if adata is None or self.cell_table is None:
            return []
        # A whole-table consumer: obs must not lose the columns that happen not to
        # be materialised (#141).  A no-op unless the table is lazy.
        self.ensure_all_columns()
        return cell_table_utils.sync_cell_table_to_obs(
            adata, self.cell_table, getattr(self, "cell_table_columns", None)
        )

    def get_cell_table_adata(self):
        """Return the cell table as an AnnData object, up to date with the UI.

        For an AnnData input this is the very object the user passed in, with any
        columns added by the plugins (FlowSOM clusters, heatmap meta-clusters,
        cell-table edits) synced into ``obs`` — ready for ``write_h5ad(...)``.  For
        a DataFrame/CSV table an AnnData is built on demand, using the numeric
        columns that are not viewer key columns as ``X``.
        """
        if self.cell_table is None:
            return None
        if self.cell_table_adata is not None:
            self.sync_cell_table_to_adata()
            return self.cell_table_adata
        # ``X`` is built from "every numeric column that is not a viewer key", so a
        # lazy table has to be complete first or the AnnData silently loses the
        # markers nobody has plotted yet (#141).
        self.ensure_all_columns()
        system_keys = [
            key
            for key in (self.fov_key, self.label_key, self.x_key, self.y_key, self.mask_key)
            if key
        ]
        return cell_table_utils.dataframe_to_anndata(
            self.cell_table, None, system_keys=system_keys
        )

    def marker2display(self):
        """
        Generate a dictionary mapping selected markers to their RGB color vectors.

        Returns:
            dict: A dictionary where keys are marker names and values are RGB tuples.
        """
        marker_to_color = {}
        for marker in self.ui_component.channel_selector.value:
            color_value = self.ui_component.color_controls[marker].value  # Can be hex code or color name
            try:
                # Convert color to RGB tuple (values between 0 and 1)
                color_rgb = to_rgb(color_value)
                marker_to_color[marker] = color_rgb
            except ValueError as e:
                logger.warning(f"Invalid color value for marker '{marker}': {color_value}")
                # Handle the error as needed (e.g., default to black or raise an exception)
                marker_to_color[marker] = (0, 0, 0)  # Default to black
        return marker_to_color
    
    def get_color_range(self):
        """
        Generate a dictionary mapping selected markers to their color ranges.

        Returns:
            dict: A dictionary where keys are marker names and values are ranges [min max].
        """
        color_ranges = {}
        for marker in self.ui_component.channel_selector.value:
            color_range = [self.ui_component.contrast_min_controls[marker].value,
                            self.ui_component.contrast_max_controls[marker].value]
            color_ranges[marker] = color_range
        return color_ranges
    
    def on_widget_value_change(self, change):
        """Callback function to handle widget value changes."""
        if self.initialized:
            os.makedirs(str(self.settings_folder), exist_ok=True)
            widget_states_path = os.path.join(str(self.settings_folder), 'widget_states.json')
            self.save_widget_states(widget_states_path)
    
    def on_save_marker_set_click(self, button):
        return self.on_widget_value_change(button)

    def _on_control_sections_change(self, change):
        self.on_widget_value_change(change)

    def setup_widget_observers(self):
        """Set up observers on all widgets in ui_component."""

        def observe_widget(widget):
            if isinstance(widget, Widget):
                if hasattr(widget, 'observe') and hasattr(widget, 'value'):
                    widget.observe(self.on_widget_value_change, names='value')
                # If the widget is a container, recurse into its children
                if hasattr(widget, 'children'):
                    for child in widget.children:
                        observe_widget(child)

        ui_attrs = vars(self.ui_component)
        for attr_name, attr_value in ui_attrs.items():
            if attr_name in UICOMPNENTS_SKIP:
                continue
            observe_widget(attr_value)

        if hasattr(self.ui_component, "control_sections") and hasattr(self.ui_component.control_sections, "observe"):
            self.ui_component.control_sections.observe(self._on_control_sections_change, names="selected_index")

        # Add observer for save_marker_set_button
        self.ui_component.save_marker_set_button.on_click(self.on_save_marker_set_click)

    def setup_attr_observers(self):
        def _setup(container):
            for attr in vars(container).values():
                if hasattr(attr, 'setup_observe'):
                    attr.setup_observe()

        _setup(self.SidePlots)
        _setup(self.BottomPlots)

    def export_fovs_batch(self, marker_set_name, output_dir=None, fovs=None, surfix=None,
                          file_format='png', downsample_factor=None, dpi=300,
                          figure_size=None, show_progress=True):
        """
        Export multiple FOVs using a specified marker set.

        Parameters
        ----------
        marker_set_name : str
            Name of the marker set to use for visualisation.
        output_dir : str, optional
            Directory to save the exported images. If ``None``, creates a
            subdirectory in the base folder.
        fovs : list, optional
            List of FOV names to export. If ``None``, exports all available FOVs.
        file_format : str, optional
            File format for the exported images (``'png'``, ``'jpg'``, ``'tif'``,
            ``'pdf'``). Default is ``'png'``.
        downsample_factor : int, optional
            Downsample factor to use. If ``None``, uses the current downsample
            factor from the viewer.
        dpi : int, optional
            Resolution for the exported images. Default is 300.
        figure_size : tuple, optional
            Size of the figure in inches (width, height). If ``None``, uses the
            current figure size.
        show_progress : bool, optional
            Whether to log progress information. Default is ``True``.

        Returns
        -------
        dict
            Dictionary mapping FOV names to export status (``True`` for
            success, error message string for failure).
        """

        if marker_set_name not in self.marker_sets:
            raise ValueError(f"Marker set '{marker_set_name}' not found.")

        if output_dir is None:
            output_dir = os.path.join(self.base_folder, f"exported_{marker_set_name}")
        os.makedirs(output_dir, exist_ok=True)

        if fovs is None:
            fovs = list(self.available_fovs)
        elif isinstance(fovs, str):
            fovs = [fovs]
        else:
            fovs = list(fovs)

        requested_downsample = (
            int(downsample_factor)
            if downsample_factor is not None
            else int(self.current_downsample_factor)
        )
        if requested_downsample < 1:
            requested_downsample = 1

        current_state = {
            "fov": self.ui_component.image_selector.value,
            "channels": self.ui_component.channel_selector.value,
            "downsample_factor": self.current_downsample_factor,
            "channel_settings": {},
            "mask_settings": {},
        }

        for ch in current_state["channels"]:
            if ch in self.ui_component.color_controls:
                current_state["channel_settings"][ch] = {
                    "color": self.ui_component.color_controls[ch].value,
                    "contrast_min": self.ui_component.contrast_min_controls[ch].value,
                    "contrast_max": self.ui_component.contrast_max_controls[ch].value,
                }

        if self.masks_available:
            for mask_name in self.mask_names:
                if mask_name in self.ui_component.mask_display_controls:
                    current_state["mask_settings"][mask_name] = {
                        "visible": self.ui_component.mask_display_controls[mask_name].value,
                        "color": (
                            self.ui_component.mask_color_controls[mask_name].value
                            if mask_name in self.ui_component.mask_color_controls
                            else None
                        ),
                    }

        original_figsize = self.image_display.fig.get_size_inches()

        marker_set = self.marker_sets[marker_set_name]
        selected_channels = tuple(marker_set["selected_channels"])
        channel_settings = marker_set["channel_settings"]

        self.ui_component.channel_selector.value = selected_channels
        self.update_controls(None)

        for ch in selected_channels:
            if ch in self.ui_component.color_controls and ch in channel_settings:
                self.ui_component.color_controls[ch].value = channel_settings[ch]["color"]
                self.ui_component.contrast_min_controls[ch].value = channel_settings[ch]["contrast_min"]
                self.ui_component.contrast_max_controls[ch].value = channel_settings[ch]["contrast_max"]

        if figure_size is not None:
            self.image_display.fig.set_size_inches(figure_size)

        overrides = {
            "downsample_factor": requested_downsample,
            "dpi": dpi,
            "figure_size": figure_size,
            "surfix": surfix,
        }

        def progress_callback(status):
            if not show_progress:
                return
            logger.info(
                "Export progress %d/%d (succeeded=%d, failed=%d)",
                status.completed,
                status.total,
                status.succeeded,
                status.failed,
            )

        job_items = []

        for fov in fovs:
            if surfix is not None:
                output_path = os.path.join(output_dir, f"{fov}_{surfix}.{file_format}")
            else:
                output_path = os.path.join(output_dir, f"{fov}.{file_format}")

            metadata = {
                "fov": fov,
                "marker_set": marker_set_name,
                "mode": "full_fov",
                "file_format": file_format,
            }

            def make_worker(fov_name=fov, output_path_str=output_path):
                def worker():
                    self.load_fov(fov_name, selected_channels)
                    fov_images = self.image_cache[fov_name]

                    missing = [ch for ch in selected_channels if fov_images.get(ch) is None]
                    available_channels = [ch for ch in selected_channels if fov_images.get(ch) is not None]
                    if missing and available_channels:
                        # Log and continue with the subset of available channels instead of failing the whole FOV.
                        logger.warning(
                            "FOV '%s': missing channels %s — exporting with available channels %s",
                            fov_name,
                            ", ".join(missing),
                            ", ".join(available_channels),
                        )
                    if not available_channels:
                        raise ValueError("No valid channels found in this FOV")

                    first_channel = next((fov_images[ch] for ch in available_channels), None)
                    if first_channel is None:
                        raise ValueError("No valid channels found in this FOV")

                    height, width = first_channel.shape
                    self.ui_component.image_selector.value = fov_name

                    xmin, xmax = 0, width
                    ymin, ymax = 0, height

                    width_cap = max(1, width // 2)
                    height_cap = max(1, height // 2)
                    max_downsample = max(1, min(width_cap, height_cap))
                    local_downsample = max(1, min(requested_downsample, max_downsample))

                    xmin_ds = xmin // local_downsample
                    xmax_ds = xmin_ds + max(1, (xmax - xmin) // local_downsample)
                    ymin_ds = ymin // local_downsample
                    ymax_ds = ymin_ds + max(1, (ymax - ymin) // local_downsample)

                    xym = (xmin, xmax, ymin, ymax)
                    xym_ds = (xmin_ds, xmax_ds, ymin_ds, ymax_ds)

                    combined = self.render_image(selected_channels, local_downsample, xym, xym_ds)
                    img_array = np.asarray(combined, dtype=np.float32)
                    img_array = np.clip(img_array, 0.0, 1.0)
                    img_array = (img_array * 255).astype(np.uint8)

                    if img_array.shape[0] < 2 or img_array.shape[1] < 2:
                        raise ValueError(f"Image too small: {img_array.shape}")

                    imsave(output_path_str, img_array)
                    if not os.path.exists(output_path_str):
                        raise IOError(f"Export wrote no file to '{output_path_str}'")
                    return {"output_path": output_path_str}

                return worker

            job_items.append(
                JobItem(
                    item_id=fov,
                    execute=make_worker(),
                    output_path=output_path,
                    metadata=metadata,
                )
            )

        job = Job(
            mode="full_fov",
            items=job_items,
            marker_set=marker_set_name,
            output_dir=output_dir,
            file_format=file_format,
            overrides=overrides,
            progress_callback=progress_callback if show_progress else None,
        )

        status = None
        try:
            status = job.start()
        finally:
            self.image_display.fig.set_size_inches(original_figsize)
            self.ui_component.image_selector.value = current_state["fov"]
            self.ui_component.channel_selector.value = current_state["channels"]
            self.update_controls(None)

            for ch, settings in current_state["channel_settings"].items():
                if ch in self.ui_component.color_controls:
                    self.ui_component.color_controls[ch].value = settings["color"]
                    self.ui_component.contrast_min_controls[ch].value = settings["contrast_min"]
                    self.ui_component.contrast_max_controls[ch].value = settings["contrast_max"]

            if self.masks_available:
                for mask_name, settings in current_state["mask_settings"].items():
                    if mask_name in self.ui_component.mask_display_controls:
                        self.ui_component.mask_display_controls[mask_name].value = settings["visible"]
                    if (
                        mask_name in self.ui_component.mask_color_controls
                        and settings["color"] is not None
                    ):
                        self.ui_component.mask_color_controls[mask_name].value = settings["color"]

            self.update_display(current_state["downsample_factor"])

        if status is None:
            status = job.status()

        failures = [item_id for item_id, result in status.results.items() if not result.ok]
        if show_progress:
            if failures:
                logger.info(
                    "Export complete with failures (%d/%d succeeded). Failures: %s",
                    status.succeeded,
                    status.total,
                    ", ".join(failures),
                )
            else:
                logger.info(
                    "Export complete: %d/%d items written to %s",
                    status.succeeded,
                    status.total,
                    output_dir,
                )

        legacy_results = {}
        for item_id, result in status.results.items():
            legacy_results[item_id] = True if result.ok else (result.error or "Export failed")

        return legacy_results