"""Version adapters for the benchmark: one function per user action.

The benchmark runs the same scenarios on the working tree and on older commits
(``compare.py`` extracts the old ``ueler/`` with ``git archive``). Everything that
differs between versions is kept here, so the scenarios in ``cells.py`` read the
same for every version. Each function does what a user does, through the entry
point the viewer itself uses for it (the lasso tool's callback, the gallery's
selection setter, a mask checkbox), not through internals that change between
releases.

A version that cannot do something raises :class:`NotAvailable`; the scenario
reports *n/a (not in this version)* instead of failing the run.

Checked against the baseline 3c80506 (0.5.2-alpha1) and the working tree: both
have every entry point below under the same name.
"""

from __future__ import annotations


class NotAvailable(Exception):
    """The running UELer version has no way to do this action."""


def _need(obj, name, what):
    value = getattr(obj, name, None)
    if value is None:
        raise NotAvailable(f"{what}: no {type(obj).__name__}.{name}")
    return value


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------
def fov_column(viewer) -> str:
    """Name of the cell table's FOV column (the Data mapping's FOV key; ``viewer.fov_key`` in both versions)."""
    return getattr(viewer, "fov_key", None) or "fov"


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
def load_table(viewer, path) -> None:
    """Attach a cell table file (CSV, Parquet or h5ad) to a running viewer."""
    import ueler

    load = getattr(ueler, "load_cell_table", None)
    if load is None:
        from ueler import runner

        load = getattr(runner, "load_cell_table", None)
    if load is None:
        raise NotAvailable("load_cell_table")
    load(viewer, cell_table_path=str(path), auto_display=False)


def show_viewer(viewer) -> int:
    """Build the viewer's UI as a notebook would show it; return how many plugins loaded.

    Both versions load the plugins that work on cells (gallery, chart,
    heatmap, …) inside ``display_ui``, and only when a cell table is attached,
    so this is the step a user waits on after opening a dataset with a table.
    The real ``display_ui`` runs; only its final IPython ``display`` call, which
    would send the widget tree to a front end, is switched off.
    """
    from ueler.viewer import ui_components

    display_ui = _need(ui_components, "display_ui", "UI")
    update_panel = getattr(ui_components, "update_wide_plugin_panel", None)
    shown = getattr(ui_components, "display", None)
    ui_components.display = lambda *args, **kwargs: None
    try:
        display_ui(viewer)
        if callable(update_panel):
            update_panel(viewer)
    finally:
        if shown is not None:
            ui_components.display = shown
    post = getattr(viewer, "after_all_plugins_loaded", None)
    if callable(post):
        post()
    side = getattr(viewer, "SidePlots", None)
    return sum(1 for name in vars(side or object()) if name.endswith("_output"))


def table_rows(viewer) -> int:
    table = getattr(viewer, "cell_table", None)
    return 0 if table is None else len(table)


def mask_checkboxes(viewer) -> dict:
    """``{mask name: checkbox}`` of the mask layers, as in the Masks panel."""
    ui = viewer.ui_component
    return dict(getattr(ui, "mask_display_controls", {}) or {})


def lasso(viewer, verts) -> int:
    """Complete a lasso loop through *verts* (image pixels, ``(x, y)``); return the selection size.

    The same call matplotlib's ``LassoSelector`` makes when the user lets go.
    The selector itself is not created: its drawing is not what is measured.
    """
    disp = viewer.image_display
    callback = _need(disp, "_on_lasso_selected", "lasso")
    disp._lasso_active = True
    callback([tuple(v) for v in verts])
    return len(_need(disp, "selected_masks_label", "lasso"))


def clear_selection(viewer) -> None:
    disp = viewer.image_display
    labels = getattr(disp, "selected_masks_label", None)
    if labels is None:
        raise NotAvailable("selection")
    labels.clear()
    disp.update_patches()
    viewer.inform_plugins("on_selection_change")


def gallery(viewer, rows, max_cells) -> int:
    """Show *rows* (cell table index labels) in the Cell Gallery, at most *max_cells* tiles.

    Returns how many renders the gallery did. ``set_selected_cells`` is how
    the chart, heatmap and histogram send a selection to the gallery; if the
    version only stores the selection, the render is started the way its
    Refresh does (``plot_gellery``, the method's historical name).
    """
    side = getattr(viewer, "SidePlots", None)
    plugin = getattr(side, "cell_gallery_output", None)
    if plugin is None:
        raise NotAvailable("Cell Gallery plugin")
    limit = getattr(plugin.ui_component, "max_displayed_cells_inttext", None)
    if limit is not None:
        limit.value = int(max_cells)
    render = _need(plugin, "plot_gellery", "gallery render")
    calls = {"n": 0}

    def counting(*args, **kwargs):
        calls["n"] += 1
        return render(*args, **kwargs)

    plugin.plot_gellery = counting
    try:
        _need(plugin, "set_selected_cells", "gallery")(list(rows))
        if calls["n"] == 0:
            counting()
    finally:
        plugin.plot_gellery = render
    return calls["n"]


def write_back(viewer, path) -> None:
    """Write the cell table, with everything the plugins added, to an h5ad file."""
    adata = _need(viewer, "get_cell_table_adata", "AnnData write-back")()
    if adata is None:
        raise NotAvailable("AnnData write-back: no cell table")
    adata.write_h5ad(str(path))
