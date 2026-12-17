# Heatmap & Cell Annotation

> Source: [`dev_note/topic_heatmap_flowsom_cell_annotation.md`](https://github.com/HartmannLab/UELer/blob/main/dev_note/topic_heatmap_flowsom_cell_annotation.md)

---

## Context

These notes document the heatmap plugin evolution, meta-cluster management, and the planned cell annotation workflow that coordinates heatmap and FlowSOM checkpoints.

---

## Key Decisions

- A **dedicated meta-cluster registry** provides rename/add/remove controls separate from the dendrogram view.
- Meta-cluster colors always use registry mappings, even beyond dendrogram cutoffs.
- **Z-score normalization** across markers is supported, with mode-aware colormap rendering.
- **Single-point scatter interactions** are guarded to avoid collapsing the linked cell gallery.

---

## Heatmap Plugin

The heatmap displays a **cluster × marker** matrix, not a cell × marker one: `DataLayer` groups the
cell table by the chosen class column and reduces each group to a median per marker
(`df.groupby(cluster_column)[marker_columns].median()`), then z-scores the result. One row is one
cluster, however many cells it contains — which is what makes the plugin usable on a million-cell
table.

Key features:

- Interactive row (cluster) selection linked to the scatter plot and cell gallery.
- FlowSOM meta-cluster assignment with a dedicated management tab.
- Z-score normalization toggled per-session, across markers or across classes.
- **Permanently allocated to the wide-footer panel** (`footer_only = True`, #121). The plugin is
  skipped when the side accordion is assembled and always renders in the wide orientation; the earlier
  footer/side placement toggle and the separate horizontal-layout toggle are both gone. The adapter is
  constructed as `HeatmapModeAdapter(mode="wide")` and never switched.
- Remembers a user-resized figure size across a tree re-cut.
- Fills the footer width the same way the main image fills its row: `fit_heatmap_to_footer` sets the figure width from the viewer width that the full-screen toggle measures in the browser (`host_width`, or the viewport while enlarged), less `FOOTER_CHROME_PX`, keeps the height, and lays the figure out again. ipympl does not resize a figure to fit its widget, so a CSS `width: 100%` on the canvas is not enough. A rebuild at a remembered size keeps that size until the footer next changes width.

The plugin class composes five bases — `PixelSourceLayer`, `DataLayer`, `InteractionLayer`, `DisplayLayer`, `PluginBase` — which is why the implementation is spread across `heatmap.py`, `heatmap_layers.py` and `_heatmap_pixel_source.py`.

### Pixel clustering source

`PixelSourceLayer` (`ueler/viewer/plugin/_heatmap_pixel_source.py`) lets the heatmap show a saved pixel clustering result instead of the cell table. `self.pixel_source` is `None` for the cell table, else a `PixelProfileSource`. The data and display layers ask it through a few hooks rather than branching everywhere: `prepare_heatmap_data` takes `pixel_source.frame()` (node means z-scored per channel and capped, as `metacluster` computes them, index named `SOM node`); `generate_dendrogram` starts at `pixel_source.cut_for(Z, n_classes)`, a height between the merges that leave *k* groups, so the first cut reproduces the saved classes; `_heatmap_markers` and `_row_counts` supply the columns and the pixel count per node. `save_to_cell_table`, `update_linked` and `trace_cluster` hand over to `save_pixel_result`, `highlight_pixels` and `trace_pixel`.

- **Switching** goes through `select_source`; with `_unsaved` set (any assignment, rename, add/remove, dendrogram click) it asks through `PluginBase.confirm` and switches only from the dialog's confirm callback, because the dialog has no cancel callback to restore a dropdown. That is why switching is a **Source:** dropdown plus an **Open** button, not a dropdown observer.
- **Restoring** (`_adopt_saved_classes`): when the saved classes are a cut of the tree, each class maps to its meta-cluster; otherwise (a node moved or unassigned by hand) they become `meta_cluster_revised`. Names come from the result, colours from `viewer.annotation_palettes[name]`; classes still in the viewer's default grey take the heatmap's colour instead, so the image and the heatmap agree.
- **Saving** (`PixelProfileSource.save`) renumbers classes by pixel total, largest first, keeps only names the user changed, and calls `result.set_lut`, which rewrites the class images; the viewer then reloads the annotation.
- **Linking** uses two viewer hooks: `set_pixel_highlight(fov, mask)` draws a yellow fill (a `MaskRenderSettings` appended in `render_image`, single-FOV view only), and `resolve_last_clicked_pixel()` returns the FOV and full-resolution pixel of the last image click (`ImageDisplay.last_click_viewport`).
- Without a cell table, `display_ui` loads the heatmap too (allow-list in `ui_components.py`); the cell-only widgets are hidden while a pixel source is shown.

---

## Meta-Cluster Management

Meta-clusters are stored in a registry with:

- Unique ID and display name.
- Color assignment (used in heatmap rows, scatter plot points, and gallery borders).
- Assignment dropdown for changing a cell's cluster.

Color mappings are applied at render time and extend beyond the visible dendrogram cutoff.

---

## Cell Annotation Workflow

Shipped as `CellAnnotationPlugin` (`ueler/viewer/plugin/cell_annotation.py`), displayed as **Cell
Annotation**. The design that was planned here is the design that landed:

- **AnnData checkpoint format.** `CheckpointStore` (`ueler/viewer/checkpoint_store.py`) writes each
  checkpoint as an `.h5ad` under `<dataset_root>/.UELer/dataset_<sha1>/checkpoints/`, with an
  atomically-rewritten `manifest.json` beside it. The dataset hash scopes the history to one dataset,
  so several under a shared base folder do not collide.
- **DAG-style lineage.** Each record carries a `parent_id` (empty string when absent) and an `op` —
  `initial`, `subset`, `recluster` or `finalize` — which is what lets the browser render the history as
  a tree rather than a list.
- **Checkpoint browser UI.** `CheckpointTreeWidget`, an anywidget tree renderer with an ipywidgets
  fallback for environments without anywidget.
- **Coupled to the Heatmap and FlowSOM plugins.** A checkpoint captures the heatmap state (z-scored
  medians, meta-cluster palette, UI settings) *and* the FlowSOM parameters, so loading one restores
  both at once.

Unlike the Heatmap it links to, this plugin lives in the side accordion, not the footer.

---

## Related Issues

- [#48](https://github.com/HartmannLab/UELer/issues/48)
- [#73](https://github.com/HartmannLab/UELer/issues/73)
- [#74](https://github.com/HartmannLab/UELer/issues/74)
