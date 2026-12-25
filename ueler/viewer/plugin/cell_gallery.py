"""Cell gallery plugin implementation for the packaged namespace.

The Gallery shows cutouts of the cells it is given (the current selection, a
cell set, a heatmap cluster). It is also where a cell set is edited, because
that is where its cells are visible; the Cell sets plugin keeps the sets and the
Gallery only asks it and calls it:

* **A header** names what is shown and counts it: "Cart: cool CD8 · showing 24
  of 310 · ★ 5". For a set, the Gallery draws from the set's cells as they are
  now, so cells added to a cart since it was selected are included.
* **On each tile**, ☆/★ stars or unstars the cell in the set shown (with a plain
  selection, in the active cart, adding the cell to it), and ✕ takes it out of
  the set shown. A snapshot shows its stars but offers neither.
* **★ only** limits the Gallery to the starred cells.
* **Refresh** re-renders the cells shown; **Draw new cells** draws another
  sample when there are more cells than fit, preferring cells not shown yet.
* **+ Cart** adds the shown cells to the active cart; **Save shown as set** keeps
  exactly the cells on screen, as a sub-group of the set shown, recording how
  the sample was drawn.
"""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from ipywidgets import HTML, Button, Checkbox, ColorPicker, HBox, IntSlider, IntText, Layout, Text, ToggleButton, VBox
from matplotlib.colors import to_rgb
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ueler.rendering import (
    AnnotationRenderSettings,
    ChannelRenderSettings,
    MaskRenderSettings,
    OverlaySnapshot,
    get_cell_color,
    render_crop_to_array,
)
from ueler.viewer.decorators import update_status_bar
from ueler.viewer.observable import Observable
from ueler.viewer.selection_style import style_of

from .plugin_base import PluginBase
from .tile_gallery_widget import TileGalleryWidget, array_to_data_uri, parse_action, parse_clicked_id

_logger = logging.getLogger(__name__)


GRID_COLUMNS = 5
GRID_SPACING = 5
DEFAULT_CUTOUT_SIZE = 150
MIN_CUTOUT_SIZE = 50
MAX_CUTOUT_SIZE = 500
CUTOUT_STEP = 50
DEFAULT_MAX_DISPLAYED_CELLS = 20
MAX_DOWNSAMPLE_FACTOR = 8
DEFAULT_MASK_OUTLINE_THICKNESS = 1
MAX_MASK_OUTLINE_THICKNESS = 8
HOVER_DELAY_MS = 300
# Fill for the part of a cutout that falls outside the FOV. Tiles are displayed at a fixed
# grid width, so an edge cell's short crop would otherwise be rescaled and break size
# comparisons across the gallery (issue #128). White reads as "no data" against the black
# composite background.
GALLERY_PAD_COLOR = (1.0, 1.0, 1.0)


class CellGalleryDisplay(PluginBase):
    def __init__(self, main_viewer, width, height):
        super().__init__(main_viewer, width, height)
        self.SidePlots_id = "cell_gallery_output"
        self.displayed_name = "Gallery"
        self.main_viewer = main_viewer
        self.width = width
        self.height = height

        self.data = Data()
        self._skip_next_fov_refresh = False
        self._last_crop_width = DEFAULT_CUTOUT_SIZE

        # Track last rendered state to avoid unnecessary regeneration
        self._last_rendered_cells: Optional[tuple] = None

        self.ui_component = UiComponent()

        self.ui_component.cutout_size_slider = IntSlider(
            value=DEFAULT_CUTOUT_SIZE,
            min=MIN_CUTOUT_SIZE,
            max=MAX_CUTOUT_SIZE,
            step=CUTOUT_STEP,
            description="Cutout Size (px):",
            continuous_update=False,
        )

        self.ui_component.max_displayed_cells_inttext = IntText(
            value=DEFAULT_MAX_DISPLAYED_CELLS,
            description="Max Displayed Cells:",
            style={"description_width": "auto"},
        )

        self.ui_component.downsample_slider = IntSlider(
            value=1,
            min=1,
            max=MAX_DOWNSAMPLE_FACTOR,
            step=1,
            description="Downsample",
            continuous_update=False,
        )

        thickness_default = int(
            getattr(main_viewer, "mask_outline_thickness", DEFAULT_MASK_OUTLINE_THICKNESS)
        )
        thickness_default = max(1, min(thickness_default, MAX_MASK_OUTLINE_THICKNESS))

        self.ui_component.mask_outline_thickness_slider = IntSlider(
            value=thickness_default,
            min=1,
            max=MAX_MASK_OUTLINE_THICKNESS,
            step=1,
            description="Outline px",
            continuous_update=False,
        )

        # The centred cell's outline starts in the global selection colour and
        # follows it until the user picks another colour here.
        self.ui_component.mask_outline_picker = ColorPicker(
            value=style_of(main_viewer).color,
            description="Mask colour",
            tooltip="Outline of the centred cell. Follows the selection colour (Advanced Settings) until changed here.",
            style={"description_width": "auto"},
        )

        self.ui_component.use_uniform_color_checkbox = Checkbox(
            value=False,
            description="Use uniform color",
            tooltip="When enabled, all masks use the same color. When disabled, painted mask colors from mask painter are shown.",
            style={"description_width": "auto"},
        )

        # Clickable thumbnail grid (anywidget) — replaces the Matplotlib figure.
        # The widget owns its own internal vertical scroll via max_height.
        self.gallery = TileGalleryWidget(columns=GRID_COLUMNS, max_height="400px")
        self.gallery.observe(self._on_gallery_clicked, names="clicked")
        self.gallery.observe(self._on_gallery_action, names="action")

        # What is shown and how it was drawn (see the module doc).
        self._source: Optional[dict] = None
        self._shown: List = []
        self._seen: set = set()
        self._draw = 0
        self._pool_size = 0
        self._build_set_controls()

        self.ui_component.refresh_button = Button(
            description="Refresh",
            disabled=False,
            button_style="",
            tooltip="Refresh the gallery",
            icon="refresh",
        )
        self.ui_component.refresh_button.on_click(self.refresh_gallery)

        self.initiate_ui()

        self.data.selected_cells.add_observer(self.on_selected_indices_change)

    def initiate_ui(self):
        controls = VBox(
            [
                HBox(
                    [
                        self.ui_component.cutout_size_slider,
                        self.ui_component.downsample_slider,
                        self.ui_component.refresh_button,
                    ]
                ),
                HBox([self.ui_component.max_displayed_cells_inttext]),
                HBox(
                    [
                        self.ui_component.mask_outline_picker,
                        self.ui_component.mask_outline_thickness_slider,
                    ]
                ),
                HBox([self.ui_component.use_uniform_color_checkbox]),
            ]
        )
        sc = self.set_controls
        set_row = VBox(
            [
                sc.header,
                HBox(
                    [sc.stars_only, sc.draw_button, sc.cart_button, sc.save_name, sc.save_button],
                    layout=Layout(gap="4px", flex_flow="row wrap", align_items="center"),
                ),
                sc.status,
            ],
            layout=Layout(margin="4px 0 0 0"),
        )
        self.ui = VBox([controls, set_row, VBox([self.gallery])])

    def _build_set_controls(self) -> None:
        """The header and set buttons; kept out of ``ui_component`` so they are not saved as settings."""
        auto = Layout(width="auto")
        sc = self.set_controls = SimpleNamespace()
        sc.header = HTML(value="")
        sc.status = HTML(value="")
        sc.stars_only = ToggleButton(value=False, description="★ only", disabled=True, layout=auto,
                                     tooltip="Show only the starred cells")
        sc.stars_only.observe(lambda change: self._on_stars_only(change["new"]), names="value")
        sc.draw_button = Button(description="Draw new cells", icon="random", disabled=True, layout=auto,
                                tooltip="Show another sample of the cells, preferring cells not shown yet (Refresh keeps the cells shown)")
        sc.draw_button.on_click(lambda _b: self.draw_new_cells())
        sc.cart_button = Button(description="+ Cart", disabled=True, layout=Layout(width="auto", display="none"),
                                tooltip="Add the shown cells to the active cart")
        sc.cart_button.on_click(lambda _b: self.add_shown_to_cart())
        sc.save_name = Text(value="", placeholder="Name (optional)", layout=Layout(width="140px"))
        sc.save_button = Button(description="Save shown as set", icon="save", disabled=True, layout=auto,
                                tooltip="Keep exactly the cells on screen as a cell set (a sub-group of the set shown)")
        sc.save_button.on_click(lambda _b: self.save_shown_as_set())

    def _collect_ui_values(self) -> _UiValues:
        crop_width = int(self.ui_component.cutout_size_slider.value)

        try:
            max_cells = float(self.ui_component.max_displayed_cells_inttext.value)
        except (TypeError, ValueError):
            max_cells = np.inf
        if max_cells <= 0:
            max_cells = np.inf

        downsample_factor = max(1, int(self.ui_component.downsample_slider.value))
        highlight_colour = self.ui_component.mask_outline_picker.value
        outline_thickness = int(self.ui_component.mask_outline_thickness_slider.value)
        use_uniform_color = bool(self.ui_component.use_uniform_color_checkbox.value)

        return _UiValues(
            crop_width=crop_width,
            max_cells=max_cells,
            downsample_factor=downsample_factor,
            highlight_colour=highlight_colour,
            outline_thickness=outline_thickness,
            use_uniform_color=use_uniform_color,
        )

    def _show_empty_message(self, message: str = "No cells selected."):
        self.gallery.tiles = []
        self.data.displayed_cells = []
        _logger.info(message)

    def _draw_gallery(
        self,
        images: Sequence[np.ndarray],
        displayed_indices: Sequence[int],
    ):
        """Encode each rendered tile to a PNG data-URI and push to the grid widget.

        Tile ``id`` is the ``df`` row index (as a string); the tooltip label mirrors
        the ``"<fov>: <mask id>"`` text previously shown by the Matplotlib hover.
        """
        df = self.main_viewer.cell_table
        fov_key = self.main_viewer.fov_key
        label_key = self.main_viewer.label_key

        tiles: List[dict] = []
        for tile, cell_index in zip(images, displayed_indices):
            try:
                fov = df.iloc[cell_index][fov_key]
                label = df.iloc[cell_index][label_key]
                tile_label = f"{fov}: {label}"
            except Exception:  # pragma: no cover - defensive metadata lookup
                tile_label = str(cell_index)
            tiles.append(
                {
                    "id": str(cell_index),
                    "src": array_to_data_uri(tile),
                    "label": tile_label,
                }
            )

        self.gallery.columns = GRID_COLUMNS
        self.gallery.tiles = tiles

    def _show_warning(self, message: str) -> None:
        """Log a warning when the display count exceeds the recommended limit."""
        _logger.warning(message)

    @update_status_bar
    def plot_gellery(self):  # noqa: N802 - preserve legacy method name
        """Render the cells shown; keep the same cells unless they no longer fit the source.

        The cells are drawn from the source (see the module doc) by
        :func:`_limit_selection`; a later render (Refresh, a colour change) shows
        the same cells, and only :meth:`draw_new_cells` or a new selection draws again.
        """
        selected_indices = list(self.data.selected_cells.value or [])
        ui_values = self._collect_ui_values()

        # Check for performance warning
        if ui_values.max_cells > 100:
            self._show_warning(
                "Performance may degrade above 100 cells. "
                "Consider reducing display count for better responsiveness."
            )

        source = self._resolve_source(selected_indices) if selected_indices else None
        self._source = source
        pool = self._pool(selected_indices, source)
        self._pool_size = len(pool)
        pool_set = set(pool)
        wanted = len(pool) if np.isinf(ui_values.max_cells) else min(len(pool), max(1, int(ui_values.max_cells)))
        shown = [row for row in self._shown if row in pool_set]
        if len(shown) != wanted:
            shown = _limit_selection(pool, ui_values.max_cells, draw=self._draw, exclude=self._seen if self._draw else ())

        overlay_snapshot = self._capture_overlay_snapshot()

        images, _, displayed_indices = create_gallery_tiles(
            self.main_viewer.cell_table,
            shown,
            viewer=self.main_viewer,
            crop_width=ui_values.crop_width,
            max_displayed_cells=np.inf,
            overlay_snapshot=overlay_snapshot,
            downsample_factor=ui_values.downsample_factor,
            label_key=self.main_viewer.label_key,
            highlight_outline_color=ui_values.highlight_colour,
            mask_outline_thickness=ui_values.outline_thickness,
            use_uniform_color=ui_values.use_uniform_color,
        )

        if not displayed_indices:
            self._shown = []
            self._show_empty_message("No starred cells." if self.set_controls.stars_only.value else "No cells selected.")
            self._last_rendered_cells = None
            self._update_set_controls()
            return

        self.data.displayed_cells = displayed_indices
        self._shown = list(displayed_indices)
        self._seen.update(displayed_indices)
        self._last_crop_width = ui_values.crop_width
        self._draw_gallery(images, displayed_indices)
        self._update_set_controls()

        # Track what we just rendered to avoid unnecessary regeneration
        self._last_rendered_cells = tuple(sorted(selected_indices))

    # ------------------------------------------------------------------
    # The source, and editing the cell set shown
    # ------------------------------------------------------------------
    def _cell_sets(self):
        from .cell_sets import CellSetsPlugin

        plugin = getattr(getattr(self.main_viewer, "SidePlots", None), "cell_sets_output", None)
        return plugin if isinstance(plugin, CellSetsPlugin) and plugin.store is not None else None

    def _resolve_source(self, selected) -> Optional[dict]:
        """Ask the Cell sets plugin what is shown; ``None`` without it."""
        plugin = self._cell_sets()
        if plugin is None:
            return None
        hub = getattr(self.main_viewer, "selection_hub", None)
        current = getattr(hub, "current", None)
        indices = getattr(current, "indices", None)
        selection = current if indices and set(indices) == set(selected) else None
        try:
            return plugin.gallery_source(selection)
        except Exception:  # an unreadable set must not blank the Gallery
            _logger.warning("Could not tell which cell set the Gallery shows", exc_info=True)
            return None

    def _pool(self, selected, source) -> List:
        """The rows the Gallery draws from: the set's cells now, or the cells it was given."""
        rows = selected if not source or source.get("rows") is None else source["rows"]
        if source and self.set_controls.stars_only.value and source.get("kind") != "stars":
            starred = source.get("starred") or set()
            rows = [row for row in rows if row in starred]
        return sorted(rows, key=str)

    def _update_set_controls(self) -> None:
        sc = self.set_controls
        source = self._source
        shown = len(self._shown)
        starred = (source or {}).get("starred") or set()
        if source is None and not shown:
            sc.header.value = ""
        else:
            parts = [source["label"]] if source else []
            parts.append(f"showing {shown:,} of {self._pool_size:,}")
            if source and source.get("star_set") and source.get("kind") != "stars":
                parts.append(f"★ {len(starred):,}" + (" (★ only)" if sc.stars_only.value else ""))
            sc.header.value = f"<span style='font-size: 12px;'>{' · '.join(parts)}</span>"
        controls = []
        if source and source.get("can_star"):
            controls.append("star")
        if source and source.get("remove_set"):
            controls.append("remove")
        if list(self.gallery.controls) != controls:
            self.gallery.controls = controls
        self.gallery.badges = {str(row): ["star"] for row in self._shown if row in starred}
        sc.stars_only.disabled = not (source and source.get("kind") != "stars" and (starred or sc.stars_only.value))
        sc.draw_button.disabled = self._pool_size <= shown
        has_cart = bool(source and source.get("cart"))
        sc.cart_button.layout.display = "inline-flex" if has_cart else "none"
        sc.cart_button.disabled = not (has_cart and shown)
        sc.save_button.disabled = not (shown and self._cell_sets() is not None)

    def _say(self, text: str, ok: bool = True) -> None:
        color = "var(--jp-success-color1, #2e7d32)" if ok else "var(--jp-warn-color0, #b45309)"
        self.set_controls.status.value = f"<span style='color: {color}; font-size: 12px;'>{text}</span>" if text else ""

    def on_cell_sets_change(self) -> None:
        """A cell set changed: update the header and stars, and drop tiles that left the set."""
        selected = list(self.data.selected_cells.value or [])
        if not selected and not self._shown:
            return
        self._source = self._resolve_source(selected) if selected else None
        pool = self._pool(selected, self._source)
        self._pool_size = len(pool)
        pool_set = set(pool)
        kept = [row for row in self._shown if row in pool_set]
        if len(kept) != len(self._shown):
            keep_ids = {str(row) for row in kept}
            self.gallery.tiles = [tile for tile in self.gallery.tiles if tile.get("id") in keep_ids]
            self._shown = kept
            self.data.displayed_cells = kept
        self._update_set_controls()

    def _row_for_tile(self, tile_id: str):
        return next((row for row in self._shown if str(row) == tile_id), None)

    def _on_gallery_action(self, change) -> None:
        raw = change.get("new") if isinstance(change, dict) else getattr(change, "new", "")
        action, tile_id = parse_action(raw)
        row = self._row_for_tile(tile_id)
        plugin = self._cell_sets()
        source = self._source
        if row is None or plugin is None or source is None:
            return
        if action == "star" and source.get("can_star"):
            starred = row in (source.get("starred") or set())
            plugin.star_rows(source["star_set"], [row], unstar=starred)
        elif action == "remove" and source.get("remove_set"):
            plugin.remove_rows(source["remove_set"], [row])

    def _on_stars_only(self, _value) -> None:
        if getattr(self, "_quiet", False):
            return
        self._shown = []
        self._seen = set()
        self._draw = 0
        self.plot_gellery()

    def draw_new_cells(self) -> None:
        """Show another sample of the source, preferring cells not shown yet."""
        self._draw += 1
        self._shown = []
        self.plot_gellery()

    def add_shown_to_cart(self) -> Optional[int]:
        plugin = self._cell_sets()
        if plugin is None or not self._shown:
            return None
        added = plugin.add_rows_to_cart(self._shown)
        if added is not None:
            self._say(f"Added {added:,} of the {len(self._shown):,} shown cells to the cart.")
        return added

    def save_shown_as_set(self):
        """Save exactly the cells on screen; a sub-group of the set shown, if any."""
        plugin = self._cell_sets()
        if plugin is None or not self._shown:
            return None
        source = self._source or {}
        pool = self._pool(list(self.data.selected_cells.value or []), self._source)
        sample = {
            "source_set": source.get("set_id"),
            "size": len(self._shown),
            "of": self._pool_size,
            "draw": self._draw,
            "seed": _sample_seed(pool, self._draw),
            "stars_only": bool(self.set_controls.stars_only.value),
        }
        meta, error = plugin.save_rows(
            self.set_controls.save_name.value,
            self._shown,
            container=source.get("container"),
            sample=sample,
            default_name="Gallery sample",
        )
        if meta is None:
            self._say(error or "Not saved.", ok=False)
            return None
        self.set_controls.save_name.value = ""
        self._say(f"Saved the {meta['count']:,} shown cells as <b>{html.escape(meta['name'])}</b>.")
        return meta

    def _on_gallery_clicked(self, change) -> None:
        raw = change.get("new") if isinstance(change, dict) else getattr(change, "new", "")
        cell_id = parse_clicked_id(raw)
        if not cell_id:
            return
        try:
            cell_index = int(cell_id)
        except (TypeError, ValueError):
            return

        df = self.main_viewer.cell_table
        fov_key = self.main_viewer.fov_key
        x_key = self.main_viewer.x_key
        y_key = self.main_viewer.y_key
        try:
            x = df.iloc[cell_index][x_key]
            y = df.iloc[cell_index][y_key]
            fov = df.iloc[cell_index][fov_key]
        except Exception:  # pragma: no cover - defensive lookup
            return

        image_selector = getattr(self.main_viewer.ui_component, "image_selector", None)
        prior_fov = getattr(image_selector, "value", None) if image_selector is not None else None
        should_skip_refresh = image_selector is not None and prior_fov != fov
        self._skip_next_fov_refresh = should_skip_refresh

        try:
            self.main_viewer.focus_on_cell(fov, x, y, radius=self._last_crop_width / 2)
        finally:
            if not should_skip_refresh:
                self._skip_next_fov_refresh = False

    def _capture_overlay_snapshot(self) -> Optional[OverlaySnapshot]:
        capture = getattr(self.main_viewer, "capture_overlay_snapshot", None)
        if callable(capture):
            try:
                return capture()
            except Exception as exc:  # pragma: no cover - non-critical
                _logger.warning("Failed to capture overlay snapshot: %s", exc)
        return None

    def on_selection_style_change(self, previous_color=None) -> None:
        """Follow a new selection colour, unless the outline colour was changed here."""
        picker = self.ui_component.mask_outline_picker
        new = style_of(self.main_viewer).color
        current = str(getattr(picker, "value", "") or "").lower()
        if previous_color is None or current != str(previous_color).lower() or current == new:
            return
        picker.value = new
        if self._shown:
            self.refresh_gallery()

    def refresh_gallery(self, _button=None):
        """Re-render the cells shown (Draw new cells draws others)."""
        self.plot_gellery()

    def on_selected_indices_change(self, _selected_indices):
        # New cells: a new sample, all cells, nothing seen yet.
        self._shown = []
        self._seen = set()
        self._draw = 0
        self._say("")
        self._quiet = True
        try:
            self.set_controls.stars_only.value = False
        finally:
            self._quiet = False
        self.plot_gellery()

    def set_selected_cells(self, row_indices):
        self.data.selected_cells.value = list(row_indices)

    def on_fov_change(self) -> None:  # type: ignore[override]
        """Handle FOV changes in the main viewer.
        
        Only regenerate the gallery if it's necessary. FOV changes alone don't
        require regeneration since the gallery can display cells from any FOV.
        """
        side_plots = getattr(self.main_viewer, "SidePlots", None)
        chart_plugin = getattr(side_plots, "chart_output", None) if side_plots else None
        if chart_plugin is not None and hasattr(chart_plugin, "single_point_click_state"):
            state = getattr(chart_plugin, "single_point_click_state", 0)
            chart_plugin.single_point_click_state = 0
            if state == 1:
                return

        if self._skip_next_fov_refresh:
            self._skip_next_fov_refresh = False
            return

        # Check if regeneration is needed
        selected = getattr(self.data.selected_cells, "value", None)
        if not selected:
            return
            
        # Only regenerate if the selected cells have changed
        # (FOV change alone doesn't affect the gallery content)
        current_selection = tuple(sorted(selected))
        if current_selection == self._last_rendered_cells:
            return
        
        self.plot_gellery()

    def on_viewer_mask_outline_change(self, thickness: int) -> None:
        """Handle mask outline thickness changes from the main viewer.
        
        This callback is invoked when the main viewer's mask outline thickness
        slider is adjusted, ensuring the cell gallery stays synchronized.
        """
        try:
            thickness = max(1, min(thickness, MAX_MASK_OUTLINE_THICKNESS))
        except (TypeError, ValueError):
            thickness = DEFAULT_MASK_OUTLINE_THICKNESS
        
        # Update the cell gallery's thickness slider to match
        if self.ui_component.mask_outline_thickness_slider is not None:
            self.ui_component.mask_outline_thickness_slider.value = thickness
        
        # Invalidate cache since visual appearance will change
        self._last_rendered_cells = None
        
        # Refresh the gallery if there are selected cells
        selected = getattr(self.data.selected_cells, "value", None)
        if selected:
            self.plot_gellery()

    def on_mask_painter_change(self) -> None:
        """Handle mask painter color application changes.
        
        This callback is invoked when the mask painter applies new colors to masks,
        ensuring the cell gallery reflects the updated mask colors immediately.
        """
        # Invalidate cache since colors have changed
        self._last_rendered_cells = None
        
        # Refresh the gallery if there are selected cells
        selected = getattr(self.data.selected_cells, "value", None)
        if selected:
            self.plot_gellery()

    def on_no_image_toggle(self) -> None:
        self._last_rendered_cells = None
        selected = getattr(self.data.selected_cells, "value", None)
        if selected:
            self.plot_gellery()


class UiComponent:
    def __init__(self):
        """Placeholder container for UI widget references."""
        self.cutout_size_slider: IntSlider | None = None
        self.max_displayed_cells_inttext: IntText | None = None
        self.downsample_slider: IntSlider | None = None
        self.mask_outline_picker: ColorPicker | None = None
        self.mask_outline_thickness_slider: IntSlider | None = None
        self.use_uniform_color_checkbox: Checkbox | None = None
        self.refresh_button: Button | None = None


class Data:
    def __init__(self):
        """Hold mutable state shared across gallery callbacks."""

        self.selected_cells = Observable([])
        self.displayed_cells: List[int] = []
        self.n = 0
        self.m = 0
        self.tile_width = 0
        self.tile_height = 0
        self.fig = None
        self.ax = None


@dataclass
class _RenderContext:
    viewer: any
    selected_channels: Tuple[str, ...]
    channel_settings: Mapping[str, ChannelRenderSettings]
    crop_width: int
    downsample_factor: int
    overlay_snapshot: Optional[OverlaySnapshot]
    overlay_cache: Dict[
        Tuple[str, int],
        Tuple[Optional[AnnotationRenderSettings], Tuple[MaskRenderSettings, ...]],
    ]
    label_key: str
    highlight_rgb: Tuple[float, float, float]
    outline_thickness: int
    neighbor_outline_thickness: int  # Thickness for non-centered cells
    use_uniform_color: bool
    mask_name: Optional[str]
    fov_key: str
    x_key: str
    y_key: str
    # Arrays decoded for one FOV during this render (see ``_fov_scratch``).
    fov_arrays: Dict[str, object] = field(default_factory=dict)


@dataclass
class _UiValues:
    crop_width: int
    max_cells: float
    downsample_factor: int
    highlight_colour: str
    outline_thickness: int
    use_uniform_color: bool


def _fov_scratch(context: "_RenderContext", fov) -> Dict:
    """Arrays decoded for *fov* during this render, shared by its tiles.

    In folder mode a mask or channel is a lazy array over a compressed TIFF,
    and reading any crop of it decodes the whole file; without sharing, every
    tile decoded its FOV's mask and channels again (120 tiles of an 8192² FOV:
    about 40 s). Only one FOV is held at a time, so a gallery drawing from many
    FOVs keeps at most one FOV's arrays in memory.
    """
    arrays = context.fov_arrays
    if arrays.get("fov") != fov:
        arrays.clear()
        arrays["fov"] = fov
        arrays["data"] = {}
    return arrays["data"]


def _gallery_channel_reader(context: "_RenderContext", fov):
    """Engine ``channel_reader`` for the tiles of *fov*.

    Reads through the viewer's decoded channel cache when it can serve the
    region (as the main view does); a channel too large for that cache is
    decoded once per render and FOV (``_fov_scratch``) and cropped from memory.
    Arrays already in memory return ``None``: the engine slices them directly.
    """
    cache = getattr(context.viewer, "channel_level_cache", None)
    scratch = _fov_scratch(context, fov)

    def reader(channel, source, region_xy, factor):
        if not hasattr(source, "compute"):
            return None
        if cache is not None:
            region = cache.read_region(fov, channel, source, region_xy, factor)
            if region is not None:
                return region
        key = ("channel", channel)
        entry = scratch.get(key)
        if entry is None or entry[0] is not source:
            entry = (source, np.asarray(source.compute()))
            scratch[key] = entry
        xmin, xmax, ymin, ymax = (int(v) for v in region_xy)
        return entry[1][ymin:ymax:factor, xmin:xmax:factor]

    return reader


def _resolve_mask_array(viewer, fov_name: str, mask_name: Optional[str]) -> Optional[np.ndarray]:
    if viewer is None or not mask_name:
        return None

    mask_cache = getattr(viewer, "mask_cache", {})
    masks_for_fov = mask_cache.get(fov_name)
    if not masks_for_fov:
        return None

    mask_array = masks_for_fov.get(mask_name)
    if mask_array is None:
        return None

    try:
        return mask_array.compute()
    except AttributeError:
        return np.asarray(mask_array)


def _sample_seed(indices, draw: int = 0) -> int:
    """The random seed for drawing from *indices*: fixed for one set of cells, new per draw."""
    try:
        base = int(abs(int(np.asarray(list(indices), dtype=np.int64).sum())))
    except (TypeError, ValueError):
        base = abs(hash(tuple(sorted(map(str, indices)))))
    return (base + 7919 * int(draw)) % (2**32)


def _limit_selection(indices, max_displayed: float, draw: int = 0, exclude=()) -> List[int]:
    """Limit selection to max_displayed cells, randomly sampling if needed.

    The seed comes from the cells themselves (:func:`_sample_seed`), so the same
    cells always give the same sample. *draw* (Draw new cells) changes the seed;
    cells in *exclude* (already shown) are taken only when the others are too
    few, and once every cell has been shown the draw starts again from all.
    """
    if isinstance(indices, set):
        indices = list(indices)

    if max_displayed is None or np.isinf(max_displayed) or len(indices) <= max_displayed:
        return list(indices)

    _logger.info("%d cells selected, more than the %s the Gallery shows; drawing a sample.", len(indices), max_displayed)
    safe_indices = np.asarray(indices, dtype=int)
    rng = np.random.default_rng(seed=_sample_seed(safe_indices, draw))

    sample_size = max(1, int(max_displayed))
    excluded = set(exclude or ())
    fresh = np.asarray([i for i in safe_indices if int(i) not in excluded], dtype=int) if excluded else safe_indices
    if not len(fresh):  # every cell has been shown: start again
        fresh = safe_indices
    if len(fresh) >= sample_size:
        sampled = rng.choice(fresh, size=sample_size, replace=False)
    else:
        rest = np.asarray([i for i in safe_indices if int(i) in excluded], dtype=int)
        sampled = np.concatenate([fresh, rng.choice(rest, size=sample_size - len(fresh), replace=False)])
    return sorted(int(i) for i in sampled.tolist())


def _create_error_placeholder(crop_width: int, message: str = "Error loading mask") -> np.ndarray:
    """Generate a visual error indicator when mask data cannot be loaded.
    
    Args:
        crop_width: Tile size in pixels
        message: Error description (for future text overlay)
    
    Returns:
        RGB tile array with red-tinted background indicating error
    """
    # Red-tinted background to indicate error
    tile = np.full((crop_width, crop_width, 3), [0.8, 0.2, 0.2], dtype=np.float32)
    return tile


def _build_channel_settings(
    marker_to_display: Mapping[str, Tuple[float, float, float]],
    color_range: Mapping[str, Sequence[float]],
) -> Dict[str, ChannelRenderSettings]:
    settings: Dict[str, ChannelRenderSettings] = {}
    for channel, colour in marker_to_display.items():
        range_entry = color_range.get(channel)
        if range_entry is None or len(range_entry) < 2:
            raise KeyError(f"Channel '{channel}' missing contrast range settings.")
        colour_rgb = tuple(np.clip(np.asarray(colour, dtype=float), 0.0, 1.0).tolist())
        settings[channel] = ChannelRenderSettings(
            color=colour_rgb,
            contrast_min=float(range_entry[0]),
            contrast_max=float(range_entry[1]),
        )
    return settings


def _resolve_overlay_settings(
    viewer,
    fov_name: str,
    downsample_factor: int,
    snapshot: Optional[OverlaySnapshot],
    cache: Dict[Tuple[str, int], Tuple[Optional[AnnotationRenderSettings], Tuple[MaskRenderSettings, ...]]],
) -> Tuple[Optional[AnnotationRenderSettings], Tuple[MaskRenderSettings, ...]]:
    if snapshot is None:
        return None, ()

    cache_key = (fov_name, downsample_factor)
    if cache_key not in cache:
        cache[cache_key] = viewer.build_overlay_settings_from_snapshot(
            fov_name,
            downsample_factor,
            snapshot,
        )
    return cache[cache_key]


def _compose_canvas(images: Sequence[np.ndarray], columns: int, spacing: int) -> Tuple[np.ndarray, int, int]:
    if not images:
        return np.zeros((0, 0, 3), dtype=np.float32), 0, 0

    heights = [img.shape[0] for img in images]
    widths = [img.shape[1] for img in images]
    channels = [img.shape[2] if img.ndim == 3 else 1 for img in images]

    if len(set(channels)) != 1:
        raise ValueError("All images must have the same number of channels to compose a gallery.")

    max_height = max(heights)
    max_width = max(widths)
    num_channels = channels[0]

    rows = (len(images) + columns - 1) // columns
    canvas_height = rows * max_height + max(rows - 1, 0) * spacing
    canvas_width = columns * max_width + max(columns - 1, 0) * spacing

    canvas = np.zeros((canvas_height, canvas_width, num_channels), dtype=np.float32)

    for index, img in enumerate(images):
        if img.ndim == 2:
            img_to_place = img[:, :, np.newaxis]
        else:
            img_to_place = img

        img_height, img_width = img_to_place.shape[:2]

        row = index // columns
        col = index % columns

        slot_row = row * (max_height + spacing)
        slot_col = col * (max_width + spacing)

        # Center the tile within its slot when the rendered size is smaller than the grid slot.
        row_offset = slot_row + max((max_height - img_height) // 2, 0)
        col_offset = slot_col + max((max_width - img_width) // 2, 0)

        if img_to_place.shape[2] != num_channels:
            raise ValueError("Gallery tiles must share the same channel depth.")

        canvas[
            row_offset : row_offset + img_height,
            col_offset : col_offset + img_width,
            : img_to_place.shape[2],
        ] = img_to_place

    return canvas, rows, columns


def _extract_mask_id(record, label_key: str):
    if hasattr(record, "get"):
        mask_id = record.get(label_key)
    else:
        mask_id = record[label_key]

    if mask_id is None or (isinstance(mask_id, float) and np.isnan(mask_id)):
        return None
    return mask_id


def _render_tile_for_index(df, index: int, context: _RenderContext):
    try:
        record = df.iloc[index]
        fov = record[context.fov_key]
        center_xy = (float(record[context.x_key]), float(record[context.y_key]))
        mask_id = _extract_mask_id(record, context.label_key)

        viewer = context.viewer
        viewer.load_fov(fov, context.selected_channels)
        channel_arrays = viewer.image_cache[fov]

        annotation_settings, mask_settings = _resolve_overlay_settings(
            viewer,
            fov,
            context.downsample_factor,
            context.overlay_snapshot,
            context.overlay_cache,
        )

        # Start with empty mask list - we'll build it based on painted colors or uniform mode
        masks = []
        
        # Get the full mask array to check for all cells in the crop region
        # This is needed for both uniform and painted color modes
        mask_array = None
        if context.mask_name:
            scratch = _fov_scratch(context, fov)
            key = ("mask", str(context.mask_name))
            if key not in scratch:
                scratch[key] = _resolve_mask_array(viewer, fov, context.mask_name)
            mask_array = scratch[key]
        
        if context.use_uniform_color:
            # UNIFORM COLOR MODE: All cells use the same color from mask control panel
            # Centered cell uses gallery highlight color; neighbors use viewer's global mask color
            
            if mask_array is not None:
                # Calculate crop region bounds
                half_size = max(1, int(context.crop_width) // 2)
                center_x = int(round(center_xy[0]))
                center_y = int(round(center_xy[1]))
                
                # Ensure we stay within mask array bounds
                y_min = max(0, center_y - half_size)
                y_max = min(mask_array.shape[0], center_y + half_size)
                x_min = max(0, center_x - half_size)
                x_max = min(mask_array.shape[1], center_x + half_size)
                
                # Get unique cell IDs in the crop region
                crop_region = mask_array[y_min:y_max, x_min:x_max]
                unique_ids = np.unique(crop_region)
                unique_ids = unique_ids[unique_ids != 0]  # Exclude background
                
                # Extract mask color from viewer's mask control panel
                # This color is used for all neighboring cells in uniform mode
                viewer_mask_color = None
                if mask_settings:
                    # Get the color from the first mask setting (the mask overlay color)
                    viewer_mask_color = mask_settings[0].color
                
                # IMPORTANT: Two-pass rendering for proper z-order
                # Pass 1: Add neighbors first so they render underneath
                # Pass 2: Add centered cell last so it renders on top
                # This ensures the centered cell's outline is always visible, even when cells overlap
                centered_cell_mask = None
                
                # First pass: Add all neighboring cells
                for cell_id in unique_ids:
                    if int(cell_id) == mask_id:
                        # Save centered cell for later - render it last (ensures proper z-order)
                        # Uses gallery highlight color and gallery-specific thickness
                        centered_cell_mask = (cell_id, context.highlight_rgb, context.outline_thickness)
                    else:
                        # Neighbors: Use viewer's global mask color and neighbor thickness
                        # neighbor_outline_thickness defaults to viewer's global mask thickness setting
                        cell_color = viewer_mask_color
                        
                        if cell_color is not None:
                            masks.append(
                                MaskRenderSettings(
                                    array=mask_array == cell_id,
                                    color=cell_color,
                                    mode="outline",
                                    outline_thickness=context.neighbor_outline_thickness,
                                    downsample_factor=context.downsample_factor,
                                )
                            )
                
                # Second pass: Add centered cell LAST so it renders on top
                if centered_cell_mask is not None:
                    cell_id, cell_color, thickness = centered_cell_mask
                    masks.append(
                        MaskRenderSettings(
                            array=mask_array == cell_id,
                            color=cell_color,
                            mode="outline",
                            outline_thickness=thickness,
                            downsample_factor=context.downsample_factor,
                        )
                    )
        else:
            # PAINTED COLOR MODE: Each cell uses its individual painted color from ROI manager
            # If no painted colors exist, falls back to viewer's mask overlay settings
            # Maintains same two-pass z-order logic as uniform mode
            if mask_array is not None:
                painter_snapshot = getattr(context.overlay_snapshot, "mask_painter", None)
                painter_color_map = {}
                painter_border_color_map = {}
                painter_mode_map = {}
                painter_opacity_map = {}
                show_borders = True
                border_alpha = 1.0
                if painter_snapshot is not None:
                    resolver = getattr(viewer, "resolve_mask_painter_snapshot_for_fov", None)
                    if callable(resolver):
                        (
                            painter_color_map,
                            painter_border_color_map,
                            painter_mode_map,
                            painter_opacity_map,
                            show_borders,
                            border_alpha,
                        ) = resolver(painter_snapshot, fov)

                def _append_cell_mask(cell_id: int, cell_color, thickness: int) -> None:
                    # Fill and border are independent switches (issue #132); the tile mirrors the
                    # main viewer, where a cell with both off is simply not painted.
                    cell_mode = painter_mode_map.get(int(cell_id), "outline")
                    cell_alpha = float(painter_opacity_map.get(int(cell_id), 0.0))
                    border_color = painter_border_color_map.get(int(cell_id), cell_color)
                    mask_region = mask_array == cell_id
                    if cell_mode == "fill" and cell_alpha > 0.0:
                        masks.append(
                            MaskRenderSettings(
                                array=mask_region,
                                color=cell_color,
                                mode="fill",
                                alpha=cell_alpha,
                                outline_thickness=thickness,
                                downsample_factor=context.downsample_factor,
                            )
                        )
                    if not show_borders or border_alpha <= 0.0:
                        return

                    masks.append(
                        MaskRenderSettings(
                            array=mask_region,
                            color=to_rgb(border_color) if isinstance(border_color, str) else border_color,
                            mode="outline",
                            alpha=border_alpha,
                            outline_thickness=thickness,
                            downsample_factor=context.downsample_factor,
                        )
                    )

                # Calculate crop region bounds
                half_size = max(1, int(context.crop_width) // 2)
                center_x = int(round(center_xy[0]))
                center_y = int(round(center_xy[1]))
                
                # Ensure we stay within mask array bounds
                y_min = max(0, center_y - half_size)
                y_max = min(mask_array.shape[0], center_y + half_size)
                x_min = max(0, center_x - half_size)
                x_max = min(mask_array.shape[1], center_x + half_size)
                
                # Get unique cell IDs in the crop region
                crop_region = mask_array[y_min:y_max, x_min:x_max]
                unique_ids = np.unique(crop_region)
                unique_ids = unique_ids[unique_ids != 0]  # Exclude background
                
                # IMPORTANT: Two-pass rendering for proper z-order (same as uniform mode)
                # Pass 1: Add neighbors first so they render underneath
                # Pass 2: Add centered cell last so it renders on top
                centered_cell_data = None
                cells_with_colors = 0
                
                # First pass: Add all neighboring cells with painted colors
                for cell_id in unique_ids:
                    painted_color = painter_color_map.get(int(cell_id)) or get_cell_color(fov, int(cell_id))
                    
                    if painted_color:
                        # This cell has a user-painted color - convert to RGB tuple
                        try:
                            cell_color = to_rgb(painted_color)
                            
                            if int(cell_id) == mask_id:
                                # Save centered cell for later - uses gallery-specific thickness
                                centered_cell_data = (cell_id, cell_color, context.outline_thickness)
                            else:
                                # Add neighbor immediately - uses neighbor thickness (from global setting)
                                _append_cell_mask(int(cell_id), cell_color, context.neighbor_outline_thickness)
                                cells_with_colors += 1
                        except (ValueError, TypeError):
                            # Skip cells with invalid colors
                            pass
                
                # Second pass: Add centered cell LAST so it renders on top
                if centered_cell_data is not None:
                    cell_id, cell_color, thickness = centered_cell_data
                    _append_cell_mask(int(cell_id), cell_color, thickness)
                    cells_with_colors += 1
                
                # If no cells have painted colors, fall back to viewer overlays
                if cells_with_colors == 0:
                    masks = list(mask_settings)

        tile = render_crop_to_array(
            fov,
            channel_arrays,
            context.selected_channels,
            context.channel_settings,
            center_xy=center_xy,
            size_px=context.crop_width,
            downsample_factor=context.downsample_factor,
            annotation=annotation_settings,
            masks=tuple(masks),
            skip_image_layer=bool(getattr(context.overlay_snapshot, "skip_image_layer", False)),
            pad_to_size=True,
            pad_color=GALLERY_PAD_COLOR,
            channel_reader=_gallery_channel_reader(context, fov),
        )
        return np.clip(tile, 0.0, 1.0)
    
    except Exception as e:
        # If any error occurs during tile rendering, return error placeholder
        _logger.error("Failed to render tile for index=%s: %s", index, e, exc_info=True)
        return _create_error_placeholder(context.crop_width, str(e))


def create_gallery_tiles(
    df,
    selected_indices,
    *,
    viewer,
    crop_width: int = 100,
    max_displayed_cells: float = np.inf,
    overlay_snapshot: Optional[OverlaySnapshot] = None,
    downsample_factor: int = 1,
    label_key: str = "label",
    highlight_outline_color: Union[str, Tuple[float, float, float]] = "#FFFFFF",
    mask_outline_thickness: int = 1,
    neighbor_outline_thickness: Optional[int] = None,
    use_uniform_color: bool = False,
) -> Tuple[List[np.ndarray], Dict, List[int]]:
    """Render the selected cells to a list of per-tile RGB arrays.

    Returns ``(images, color_range, displayed_indices)`` where ``images[i]``
    corresponds to ``displayed_indices[i]`` (a row index into ``df``). This is the
    front-end agnostic core used by both the tile-grid widget and the legacy
    ``create_gallery`` canvas composer.
    """
    indices = _limit_selection(selected_indices, max_displayed_cells)

    if not indices:
        return [], {}, []

    if viewer is None:
        raise ValueError("viewer must be provided to render gallery tiles.")

    marker_to_display = viewer.marker2display()
    color_range = dict(viewer.get_color_range())
    if not marker_to_display:
        return [], color_range, []

    channel_settings = _build_channel_settings(marker_to_display, color_range)
    selected_channels = tuple(channel_settings.keys())

    highlight_rgb = to_rgb(highlight_outline_color)
    outline_thickness = max(1, int(mask_outline_thickness))
    # Use global mask thickness for neighbors if not specified
    if neighbor_outline_thickness is None:
        neighbor_outline_thickness = getattr(viewer, "mask_outline_thickness", 1)
    neighbor_outline_thickness = max(1, int(neighbor_outline_thickness))
    mask_name = getattr(viewer, "mask_key", None)

    fov_key = getattr(viewer, "fov_key", "fov")
    x_key = getattr(viewer, "x_key", "X")
    y_key = getattr(viewer, "y_key", "Y")

    overlay_cache: Dict[
        Tuple[str, int],
        Tuple[Optional[AnnotationRenderSettings], Tuple[MaskRenderSettings, ...]],
    ] = {}
    context = _RenderContext(
        viewer=viewer,
        selected_channels=selected_channels,
        channel_settings=channel_settings,
        crop_width=crop_width,
        downsample_factor=downsample_factor,
        overlay_snapshot=overlay_snapshot,
        overlay_cache=overlay_cache,
        label_key=label_key,
        highlight_rgb=highlight_rgb,
        outline_thickness=outline_thickness,
        neighbor_outline_thickness=neighbor_outline_thickness,
        use_uniform_color=use_uniform_color,
        mask_name=mask_name,
        fov_key=fov_key,
        x_key=x_key,
        y_key=y_key,
    )
    images: List[np.ndarray] = []
    displayed_indices: List[int] = []

    for idx in indices:
        tile = _render_tile_for_index(df, idx, context)
        if tile is None:
            continue
        images.append(tile)
        displayed_indices.append(idx)

    return images, color_range, displayed_indices


def create_gallery(
    df,
    selected_indices,
    *,
    viewer,
    crop_width: int = 100,
    max_displayed_cells: float = np.inf,
    overlay_snapshot: Optional[OverlaySnapshot] = None,
    downsample_factor: int = 1,
    label_key: str = "label",
    highlight_outline_color: Union[str, Tuple[float, float, float]] = "#FFFFFF",
    mask_outline_thickness: int = 1,
    neighbor_outline_thickness: Optional[int] = None,
    use_uniform_color: bool = False,
):
    """Backwards-compatible wrapper composing per-tile arrays into one canvas."""
    images, color_range, displayed_indices = create_gallery_tiles(
        df,
        selected_indices,
        viewer=viewer,
        crop_width=crop_width,
        max_displayed_cells=max_displayed_cells,
        overlay_snapshot=overlay_snapshot,
        downsample_factor=downsample_factor,
        label_key=label_key,
        highlight_outline_color=highlight_outline_color,
        mask_outline_thickness=mask_outline_thickness,
        neighbor_outline_thickness=neighbor_outline_thickness,
        use_uniform_color=use_uniform_color,
    )

    if not images:
        empty = np.zeros((crop_width, crop_width, 3), dtype=np.float32)
        return empty, 0, GRID_COLUMNS, color_range, []

    canvas, rows, cols = _compose_canvas(images, GRID_COLUMNS, GRID_SPACING)
    return canvas, rows, cols, color_range, displayed_indices


__all__ = [
    "CellGalleryDisplay",
    "UiComponent",
    "create_gallery",
    "create_gallery_tiles",
    "Data",
]
