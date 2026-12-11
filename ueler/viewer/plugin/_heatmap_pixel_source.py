"""Pixel clustering results as a source of rows for the Heatmap plugin.

The heatmap groups rows into meta-clusters by cutting a dendrogram. For the cell
table its rows are the clusters of a cell-table column; for a pixel clustering
result (:mod:`ueler.pixel_clustering`) they are the SOM nodes, and the
meta-clusters become the pixel classes. This module holds what differs:

- :class:`PixelProfileSource` turns a saved result into the heatmap's table
  (node mean profiles, z-scored per channel and capped, as ``metacluster``
  does), gives the first cut, which reproduces the result's classes, and writes
  the heatmap's groups, names and colours back to the result;
- :class:`PixelSourceLayer` is the heatmap mixin that switches source, links a
  selected node to the pixels it covers in the viewer, traces a clicked pixel
  to its node, and saves.

Nothing here reads images: the node profiles and counts are in ``model.json``,
and the node images are read only for the FOV on screen.
"""

from __future__ import annotations

import html
import logging
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

#: The heatmap's row axis label for pixel sources.
NODE_AXIS_LABEL = "SOM node"
_UNASSIGNED = -1


def _default_name(meta_id) -> str:
    return f"Meta-cluster {meta_id}"


def _is_default_colour(colour) -> bool:
    """True for the viewer's grey for a class with no colour of its own."""
    from ueler.viewer.color_palettes import DEFAULT_COLOR

    return str(colour).strip().lower() == DEFAULT_COLOR.lower()


class PixelProfileSource:
    """One saved pixel clustering result, seen as heatmap rows (its SOM nodes)."""

    def __init__(self, result, name: str):
        self.result = result
        self.name = str(name)

    @classmethod
    def open(cls, viewer, name: str) -> "PixelProfileSource":
        from ueler.pixel_clustering import PixelClusterResult, pixel_annotation_dir

        return cls(PixelClusterResult.load(pixel_annotation_dir(viewer), name), name)

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------
    @property
    def nodes(self) -> np.ndarray:
        """Node ids with pixels (1-based); empty nodes have no row and stay class 0."""
        counts = np.asarray(self.result.node_counts)
        return np.flatnonzero(counts[1:] > 0) + 1

    def frame(self) -> pd.DataFrame:
        """Node mean profiles, z-scored per channel across nodes and capped, as ``metacluster``."""
        nodes = self.nodes
        sums = np.asarray(self.result.node_sums, dtype=np.float64)
        counts = np.asarray(self.result.node_counts, dtype=np.float64)
        profiles = sums[nodes] / counts[nodes, None]
        std = profiles.std(axis=0)
        std[std == 0] = 1.0
        cap = float(self.result.cap)
        scaled = np.clip((profiles - profiles.mean(axis=0)) / std, -cap, cap)
        return pd.DataFrame(
            scaled,
            index=pd.Index(nodes.tolist(), name=NODE_AXIS_LABEL),
            columns=list(self.result.params.channel_names),
        )

    def counts(self) -> pd.Series:
        nodes = self.nodes
        return pd.Series(np.asarray(self.result.node_counts)[nodes], index=nodes.tolist())

    def saved_classes(self) -> pd.Series:
        """The result's class of each row's node (1..k)."""
        nodes = self.nodes
        return pd.Series(np.asarray(self.result.lut)[nodes].astype(int), index=nodes.tolist())

    @staticmethod
    def cut_for(linkage_matrix: np.ndarray, n_classes: int) -> float:
        """A dendrogram height that cuts the tree into *n_classes* groups."""
        heights = np.sort(np.asarray(linkage_matrix)[:, 2])
        n_rows = heights.size + 1
        k = int(min(max(1, n_classes), n_rows))
        if k >= n_rows:
            return float(heights[0]) / 2.0 if heights.size else 0.0
        if k == 1:
            return float(heights[-1]) * 1.01 + 1e-9
        # After n_rows - k merges, k groups remain; cut between that merge and the next.
        below, above = heights[n_rows - k - 1], heights[n_rows - k]
        return float((below + above) / 2.0)

    # ------------------------------------------------------------------
    # Writing back
    # ------------------------------------------------------------------
    def save(
        self,
        assignment: Mapping[int, object],
        names: Mapping[object, str],
        colours: Mapping[object, str],
    ) -> Tuple[Dict[int, str], Dict[int, str]]:
        """Write the heatmap's groups to the result; returns ``(class names, class colours)``.

        *assignment* maps each node to its meta-cluster; ``-1`` (Unassigned) gives
        class 0, no class. Classes are numbered by pixel count, largest first, as
        ``metacluster`` numbers them. A meta-cluster's name is kept only when it
        was set by the user, so the legend shows numbers otherwise.
        """
        counts = np.asarray(self.result.node_counts)
        totals: Dict[object, int] = {}
        for node, meta in assignment.items():
            if meta is None or meta == _UNASSIGNED or (isinstance(meta, float) and np.isnan(meta)):
                continue
            totals[meta] = totals.get(meta, 0) + int(counts[int(node)])
        order = sorted(totals, key=lambda m: (-totals[m], str(m)))
        number = {meta: i + 1 for i, meta in enumerate(order)}
        lut = np.zeros_like(np.asarray(self.result.lut))
        for node, meta in assignment.items():
            lut[int(node)] = number.get(meta, 0)
        class_names = {
            number[meta]: str(names[meta])
            for meta in order
            if meta in names and str(names[meta]).strip() and str(names[meta]) != _default_name(meta)
        }
        class_colours = {number[meta]: str(colours[meta]) for meta in order if meta in colours}
        self.result.set_lut(lut, class_names)
        return class_names, class_colours


class PixelSourceLayer:
    """Heatmap mixin: the pixel clustering source (see the module docstring)."""

    pixel_source: Optional[PixelProfileSource] = None
    _unsaved: bool = False

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------
    def _has_cell_table(self) -> bool:
        return getattr(self.main_viewer, "cell_table", None) is not None

    def _pixel_result_names(self) -> List[str]:
        from ueler.pixel_clustering import list_results, pixel_annotation_dir

        try:
            return list_results(pixel_annotation_dir(self.main_viewer))
        except (ValueError, OSError):
            return []

    def refresh_sources(self) -> None:
        """Offer the cell table (when loaded) and every saved pixel clustering result."""
        dropdown = self.ui_component.source_dropdown
        options = [("Cell table", "")] if self._has_cell_table() else []
        options += [(f"Pixel clusters: {name}", name) for name in self._pixel_result_names()]
        current = dropdown.value
        dropdown.options = options
        values = [value for _, value in options]
        if current in values:
            dropdown.value = current
        elif self.pixel_source is not None and self.pixel_source.name in values:
            dropdown.value = self.pixel_source.name
        else:
            dropdown.value = values[0] if values else None
        self._show_source_state()

    def _current_source_key(self) -> str:
        return self.pixel_source.name if self.pixel_source is not None else ""

    def open_selected_source(self, _button=None) -> None:
        value = self.ui_component.source_dropdown.value
        self.select_source("" if value is None else value)

    def open_pixel_result(self, name: str) -> bool:
        """Show the pixel clustering result *name* (asks first if there are unsaved edits)."""
        self.refresh_sources()
        self.ui_component.source_dropdown.value = str(name)
        return self.select_source(str(name))

    def select_source(self, key: str) -> bool:
        """Switch to *key* ("" = cell table, else a pixel result name). False if not switched now."""
        if key == "" and not self._has_cell_table():
            self._say_source("There is no cell table in this dataset.", error=True)
            return False
        if self._unsaved:
            from ueler.viewer.confirm_dialog import escape_name

            current = (
                "the cell table" if self.pixel_source is None
                else f"pixel clusters '{escape_name(self.pixel_source.name)}'"
            )
            asked = self.confirm(
                f"The heatmap of {current} has changes that are not saved. Switch anyway and discard them?",
                lambda: self._switch_source(key),
                title="Discard unsaved heatmap changes?",
                confirm_label="Discard and switch",
            )
            if not asked:
                self._say_source("Not switched: save or discard the current changes first.", error=True)
            return False
        # Opening the result already shown rereads it: a run may have replaced it.
        self._switch_source(key)
        return True

    def _reset_heatmap_state(self) -> None:
        from ueler.viewer.plugin.heatmap import Data

        previous = getattr(getattr(self, "data", None), "g", None)
        figure = getattr(previous, "fig", None)
        if figure is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(figure)
            except Exception:  # pragma: no cover - closing is best effort
                pass
        self.data = Data()
        self.data.current_clusters["index"].add_observer(self.update_ui_components)
        self.heatmap_data = None
        self.dendrogram = None
        self.heatmap_current_selection = None
        self._cluster_assignment_cache = {}
        self._initialize_meta_cluster_registry()
        self._unsaved = False
        self._set_pixel_highlight(None)

    def _switch_source(self, key: str) -> None:
        self._reset_heatmap_state()
        if key == "":
            self.pixel_source = None
            self._apply_source_visibility()
            self._show_source_state()
            return
        try:
            self.pixel_source = PixelProfileSource.open(self.main_viewer, key)
        except Exception as exc:  # noqa: BLE001 - a damaged result must not break the heatmap
            self.pixel_source = None
            self._apply_source_visibility()
            self._say_source(f"Could not open pixel clusters '{key}': {exc}", error=True)
            return
        self.ui_component.cluster_method_dropdown.value = "average"
        self.ui_component.distance_metric_dropdown.value = "euclidean"
        self._apply_source_visibility()
        self._show_in_footer()
        self.plot_heatmap()
        self._adopt_saved_classes()
        self._unsaved = False
        self._show_source_state()

    def _adopt_saved_classes(self) -> None:
        """Start from the result's saved classes, names and colours."""
        data = getattr(self, "heatmap_data", None)
        if data is None or "meta_cluster" not in data.columns:
            return
        source = self.pixel_source
        saved = source.saved_classes().reindex(data.index).fillna(0).astype(int)
        cut = data["meta_cluster"]
        meta_of_class: Dict[int, object] = {}
        same = not (saved == 0).any()
        if same:
            for class_id in sorted(set(saved.tolist())):
                values = set(cut[saved == class_id].tolist())
                if len(values) != 1 or (saved[cut == next(iter(values))] != class_id).any():
                    same = False
                    break
                meta_of_class[class_id] = next(iter(values))
        if not same:
            # The saved classes are not a plain cut of this tree (a node was moved
            # by hand, or one was left without a class): show them as the revised
            # assignment, which is what Save writes.
            meta_of_class = {}
            taken = set()
            for class_id in sorted(set(saved.tolist()) - {0}):
                common = cut[saved == class_id].value_counts().index.tolist()
                meta = next((m for m in common if m not in taken), None)
                if meta is None:
                    meta = self._next_available_meta_cluster_id()
                taken.add(meta)
                meta_of_class[class_id] = meta
            data["meta_cluster_revised"] = [meta_of_class.get(int(c), _UNASSIGNED) for c in saved.tolist()]
            for meta in meta_of_class.values():
                self._ensure_meta_cluster_entry(meta)
            self._ensure_meta_cluster_entry(_UNASSIGNED)
        palettes = getattr(self.main_viewer, "annotation_palettes", None)
        palette = dict((palettes or {}).get(source.name, {}) or {})
        filled = False
        for class_id, meta in meta_of_class.items():
            name = source.result.class_names.get(class_id)
            if name:
                self.data.meta_cluster_names[meta] = name
            colour = palette.get(str(class_id))
            if colour and not _is_default_colour(colour):
                self.data.meta_cluster_colors[meta] = colour
            elif meta in self.data.meta_cluster_colors:
                # The viewer draws a class it has no colour for in the default grey;
                # give it the heatmap's colour, so both show the same classes alike.
                palette[str(class_id)] = self._as_hex_color(self.data.meta_cluster_colors[meta])
                filled = True
        if filled and isinstance(palettes, dict):
            palettes[source.name] = palette
            if getattr(self.main_viewer, "annotation_display_enabled", False):
                redraw = getattr(self.main_viewer, "update_display", None)
                if callable(redraw):
                    redraw(self.main_viewer.current_downsample_factor)
        self._refresh_meta_cluster_controls()
        self.display_row_colors_as_patches()

    def _apply_source_visibility(self) -> None:
        """Hide what only applies to cells while a pixel result is shown."""
        ui = self.ui_component
        pixel = self.pixel_source is not None
        cell_only = [
            ui.high_level_cluster_dropdown, ui.subset_on_dropdown, ui.subset_selector,
            ui.zscore_across_markers_checkbox, ui.chart_checkbox, ui.histogram_checkbox,
            ui.cell_gallery_checkbox, ui.current_fov_checkbox, ui.follow_mv_checkbox,
            ui.column_name_text, ui.overwrite_checkbox, ui.trace_metacluster_button,
        ]
        for widget in cell_only:
            widget.layout.display = "none" if pixel else ""
        box = getattr(self, "_channel_controls", None)
        if box is not None:
            box.layout.display = "none" if pixel else ""
        ui.save_to_cell_table_button.description = "Save to pixel result" if pixel else "Save to Cell Table"
        ui.trace_cluster_button.tooltip = (
            "Select the SOM node of the pixel last clicked in the viewer" if pixel
            else "Trace the cluster of the selected cell"
        )

    def _show_source_state(self) -> None:
        if self.pixel_source is None:
            text = "Showing the cell table." if self._has_cell_table() else (
                "No cell table: choose pixel clusters and click Open (run Pixel clustering first)."
            )
        else:
            result = self.pixel_source.result
            text = (
                f"Showing pixel clusters '{self.pixel_source.name}': {len(self.pixel_source.nodes)} SOM nodes, "
                f"{result.n_classes} classes, {len(result.fovs)} FOV(s). Save writes the classes, names and colours back."
            )
        self._say_source(text)

    def _say_source(self, message: str, error: bool = False) -> None:
        label = getattr(self.ui_component, "source_status", None)
        colour = "#b00020" if error else "inherit"
        if label is not None:
            label.value = f"<small style='color:{colour}'>{html.escape(message)}</small>"
        if error:
            _logger.warning("[heatmap] %s", message)
        else:
            _logger.debug("[heatmap] %s", message)

    def _show_in_footer(self) -> None:
        viewer = self.main_viewer
        tab = getattr(viewer, "wide_plugin_tab", None)
        if tab is None:
            return
        try:
            from ueler.viewer.ui_components import collect_wide_plugin_entries

            entries = sorted(collect_wide_plugin_entries(viewer), key=lambda e: e["title"].lower())
            for index, entry in enumerate(entries):
                if entry["plugin"] is self:
                    tab.selected_index = index
                    break
        except Exception:  # pragma: no cover - the footer is a convenience
            _logger.debug("[heatmap] could not select the footer tab", exc_info=True)

    # ------------------------------------------------------------------
    # Hooks used by the data and display layers
    # ------------------------------------------------------------------
    def _heatmap_markers(self) -> List[str]:
        if self.pixel_source is not None:
            return list(self.pixel_source.result.params.channel_names)
        return super()._heatmap_markers()

    def _row_counts(self, cluster_leaves, cluster_column, subset_on) -> pd.Series:
        if self.pixel_source is not None:
            return self.pixel_source.counts().reindex(cluster_leaves).fillna(0)
        return super()._row_counts(cluster_leaves, cluster_column, subset_on)

    # ------------------------------------------------------------------
    # Saving to the result
    # ------------------------------------------------------------------
    def save_pixel_result(self) -> None:
        data = getattr(self, "heatmap_data", None)
        if data is None or "meta_cluster" not in data.columns:
            self._say_source("Nothing to save: the heatmap is not drawn.", error=True)
            return
        column = "meta_cluster_revised" if "meta_cluster_revised" in data.columns else "meta_cluster"
        assignment = {int(node): self._normalize_meta_cluster_id(meta) for node, meta in data[column].items()}
        names = dict(getattr(self.data, "meta_cluster_names", {}) or {})
        colours = {k: self._as_hex_color(v) for k, v in (getattr(self.data, "meta_cluster_colors", {}) or {}).items()}
        source = self.pixel_source
        class_names, class_colours = source.save(assignment, names, colours)
        viewer = self.main_viewer
        palettes = getattr(viewer, "annotation_palettes", None)
        if isinstance(palettes, dict):
            palettes[source.name] = {str(k): v for k, v in class_colours.items()}
        add = getattr(viewer, "add_pixel_annotations", None)
        if callable(add):
            add(source.result)
        self._unsaved = False
        self._say_source(
            f"Saved {source.result.n_classes} classes ({len(class_names)} named) to pixel clusters '{source.name}'."
        )

    # ------------------------------------------------------------------
    # Pixels in the viewer
    # ------------------------------------------------------------------
    def _set_pixel_highlight(self, highlight) -> None:
        setter = getattr(self.main_viewer, "set_pixel_highlight", None)
        if not callable(setter):
            return
        if highlight:
            setter(*highlight)
        else:
            setter(None, None)

    def highlight_pixels(self) -> None:
        """Highlight, in the FOV on screen, the pixels of the selected SOM node."""
        node = self._current_cluster_label()
        if node is None:
            _logger.warning("No SOM node selected.")
            return
        fov = getattr(self.main_viewer.ui_component.image_selector, "value", None)
        result = self.pixel_source.result
        if fov not in result.fovs:
            self._say_source(f"FOV '{fov}' is not part of pixel clusters '{self.pixel_source.name}'.", error=True)
            return
        node_image = result.node_image(fov)
        self._set_pixel_highlight((fov, np.asarray(node_image) == int(node)))
        self._say_source(f"Highlighted the pixels of SOM node {node} in FOV {fov}.")

    def trace_pixel(self) -> None:
        """Select the SOM node of the pixel last clicked in the viewer."""
        resolve = getattr(self.main_viewer, "resolve_last_clicked_pixel", None)
        hit = resolve() if callable(resolve) else None
        if hit is None:
            self._say_source("Click a pixel in the viewer first.", error=True)
            return
        fov, x, y = hit
        result = self.pixel_source.result
        if fov not in result.fovs:
            self._say_source(f"FOV '{fov}' is not part of pixel clusters '{self.pixel_source.name}'.", error=True)
            return
        node_image = result.node_image(fov)
        if not (0 <= y < node_image.shape[0] and 0 <= x < node_image.shape[1]):
            return
        node = int(node_image[y, x])
        if node == 0:
            self._say_source("That pixel was dropped before clustering (too little signal), so it has no node.")
            return
        position = self._cluster_position_from_label(node)
        order = list(self._cluster_order_positions())
        if position is None or position not in order:
            self._say_source(f"SOM node {node} is not in the heatmap.", error=True)
            return
        index = order.index(position)
        row, col = (0, index) if self.adapter.is_wide() else (index, 0)
        self.heatmap_current_selection = (row, col)
        self.highlight_a_heatmap_grid(row, col)
        self._say_source(f"The clicked pixel belongs to SOM node {node}.")
        if self.ui_component.main_viewer_checkbox.value:
            self.highlight_pixels()


__all__ = ["NODE_AXIS_LABEL", "PixelProfileSource", "PixelSourceLayer"]
