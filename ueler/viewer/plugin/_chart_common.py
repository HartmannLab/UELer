"""Shared helpers for the Scatter-plot and Histogram plugins (issue #112).

This module is intentionally prefixed with ``_`` so the plugin auto-loader in
``main_viewer.dynamically_load_plugins`` (which skips files starting with ``_``)
does not treat it as a plugin.  It holds the data-preparation, subset-control,
link-checkbox, and viewer-highlight logic that was previously private to the
combined ``ChartDisplay`` and is now reused by both plugins so their behaviour
stays consistent.
"""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Set, Union

import numpy as np
import pandas as pd

import ipywidgets as _ipywidgets

from ueler.cell_table import categorical_columns, ensure_table_columns, table_schema
from ueler.viewer.plugin.channel_picker_widget import build_channel_picker

Button = getattr(_ipywidgets, "Button")
Checkbox = getattr(_ipywidgets, "Checkbox")
Dropdown = getattr(_ipywidgets, "Dropdown")
HBox = getattr(_ipywidgets, "HBox")
Layout = getattr(_ipywidgets, "Layout")
SelectMultiple = getattr(_ipywidgets, "SelectMultiple")
VBox = getattr(_ipywidgets, "VBox")

_logger = logging.getLogger(__name__)

# Placeholder option for the marker-set dropdown; its value is ``None`` so that
# "no set chosen" is unambiguous.
_NO_MARKER_SET = "— none —"


def prepare_dataframe(
    viewer,
    *,
    subset_on,
    subset_values: Sequence,
    impose_fov: bool,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Return the cell table filtered by the subset/current-FOV controls.

    Mirrors the previous ``ChartDisplay._prepare_dataframe`` so both the
    scatter and histogram plugins filter identically.
    """
    # Materialise before copying: every column this function filters or drops NAs
    # on has to be in the frame, and a lazy table only holds the spine until asked
    # (#141).  A no-op for an eager table.
    ensure_table_columns(
        viewer, [subset_on, viewer.fov_key, *(columns or ())]
    )
    cell_table = viewer.cell_table.copy()
    subset_values = list(subset_values) if subset_values else []
    if subset_on and subset_values:
        if subset_on not in cell_table.columns:
            raise KeyError(f"Subset column '{subset_on}' not found in cell table.")
        cell_table = cell_table[cell_table[subset_on].isin(subset_values)]
    if impose_fov:
        current_fov = viewer.ui_component.image_selector.value
        cell_table = cell_table[cell_table[viewer.fov_key] == current_fov]
    columns = [col for col in columns if col in cell_table.columns]
    if columns:
        cell_table = cell_table.dropna(subset=columns)
    return cell_table


def build_subset_controls(viewer):
    """Create the ``(subset_on_dropdown, subset_selector, impose_fov_checkbox)`` widgets."""
    # ``category``/``string`` columns are what an ``.h5ad`` round-trip produces for
    # string obs columns (#123); without ``categorical_columns`` they would be
    # missing from the subset options even though they are exactly the columns
    # users want to subset on.
    # Built from the schema rather than the frame (#141): with a lazy table the
    # frame holds the spine only, and a subset dropdown offering four columns out
    # of fifty is worse than useless.  The dtypes come from the schema too, so
    # populating the dropdown still reads no data.
    schema = table_schema(viewer)
    grouping = set(categorical_columns(schema))
    subset_columns = [
        col
        for col, dtype in schema.items()
        if pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_object_dtype(dtype)
        or col in grouping
    ]
    subset_on_dropdown = Dropdown(
        options=subset_columns,
        description="Subset on:",
        style={"description_width": "auto"},
        layout=Layout(width="100%"),
    )
    subset_selector = SelectMultiple(
        options=[],
        description="Subset:",
        style={"description_width": "auto"},
        layout=Layout(width="100%"),
    )
    impose_fov_checkbox = Checkbox(
        value=False,
        description="Current FOV",
        style={"description_width": "auto"},
        layout=Layout(width="140px"),
    )
    return subset_on_dropdown, subset_selector, impose_fov_checkbox


def build_link_checkboxes():
    """Create the ``(mv_linked_checkbox, cell_gallery_linked_checkbox)`` widgets."""
    mv_linked_checkbox = Checkbox(
        value=False,
        description="Main viewer",
        style={"description_width": "auto"},
    )
    cell_gallery_linked_checkbox = Checkbox(
        value=False,
        description="Cell gallery",
        style={"description_width": "auto"},
    )
    return mv_linked_checkbox, cell_gallery_linked_checkbox


def build_follow_selection_checkbox():
    """Create the ``Follow main viewer`` checkbox shared by the plots (#135).

    The counterpart of ``mv_linked_checkbox``: that one pushes *this* plot's
    selection into the image, this one pulls the image's own selection (click,
    ctrl-click, lasso) into this plot.  "Follow" rather than "Receive selection"
    because it is continuous — the one-shot version of the same thing is the
    **Trace** button sitting a tab away.
    """
    return Checkbox(
        value=False,
        description="Follow main viewer",
        tooltip="Highlight the cells selected in the main viewer in this plot",
        style={"description_width": "auto"},
    )


def subset_options_for(viewer, selected_column) -> list:
    """Return the sorted unique values of ``selected_column`` (for the subset selector)."""
    if not selected_column or selected_column not in table_schema(viewer):
        return []
    ensure_table_columns(viewer, [selected_column])
    unique_values = viewer.cell_table[selected_column].dropna().unique().tolist()
    return sorted(unique_values)


def sync_mask_highlights_from_selection(
    viewer, indices: Set[Union[int, str]], *, mask_name: Optional[str] = None
) -> None:
    """Translate a set of cell-table row indices into mask highlights in the viewer.

    Works in both single-FOV and map mode.  Extracted verbatim from the previous
    ``ChartDisplay._sync_mask_highlights_from_selection``.

    In single-FOV mode the projection is lossy on purpose — only cells in the
    active FOV can be outlined — so *indices* is also recorded on the viewer as
    ``linked_selection_indices``.  That FOV-independent record is what
    ``ImageMaskViewer._reapply_selection_highlights`` re-projects after a FOV
    switch (#119).  It is written *after* ``set_mask_ids``, which clears it, so
    the cutoff/cluster ``highlight_cells`` methods that call ``set_mask_ids``
    directly take the highlight over cleanly (last writer wins).

    *mask_name* outlines on another mask layer than ``mask_key`` (a cell set
    made on the nucleus layer); it is remembered with the indices so a FOV
    switch keeps the layer.
    """
    try:
        image_display = getattr(viewer, "image_display", None)
        if image_display is None:
            return
        mask_key = mask_name or getattr(viewer, "mask_key", None)
        if not mask_key:
            return

        if not indices:
            image_display.set_mask_ids(mask_name=mask_key, mask_ids=[])
            return

        cell_table = viewer.cell_table
        fov_col = viewer.fov_key
        lbl_col = viewer.label_key

        valid_indices = [idx for idx in indices if idx in cell_table.index]
        if not valid_indices:
            return

        active_fov = viewer.get_active_fov()
        if active_fov:
            # Single-FOV mode: highlight only cells in the active FOV.
            rows = cell_table.loc[valid_indices, [fov_col, lbl_col]]
            mask_ids = (
                rows.loc[rows[fov_col] == active_fov, lbl_col].astype(int).tolist()
            )
            image_display.set_mask_ids(mask_name=mask_key, mask_ids=mask_ids)
        else:
            # Map mode: pass explicit (fov, mask_id) pairs so each selection is
            # correctly routed to its tile viewport.
            rows = cell_table.loc[valid_indices, [fov_col, lbl_col]]
            fov_mask_pairs = list(
                zip(rows[fov_col].astype(str), rows[lbl_col].astype(int))
            )
            image_display.set_mask_ids(
                mask_name=mask_key, mask_ids=[], fov_mask_pairs=fov_mask_pairs
            )

        # Remember the selection in the form that survives a FOV change (#119).
        viewer.linked_selection_indices = set(valid_indices)
        viewer.linked_selection_mask = mask_name
    except Exception:
        if getattr(viewer, "_debug", False):
            import traceback

            traceback.print_exc()


_EMPTY_POSITIONS = np.empty(0, dtype=np.intp)


def fov_row_positions(viewer, fov) -> np.ndarray:
    """Return the row positions (for ``iloc``) of the cell-table rows of *fov*.

    A selection is translated to table rows after every click and lasso; doing
    that with a pass over the whole FOV column cost ~70 ms at 1 M rows and grew
    with the table, however few cells were selected. The positions of every
    FOV are found in one pass and kept on the viewer, so a lookup then touches
    only that FOV's rows.

    The cache is rebuilt when the table object is replaced, its length changes,
    the FOV column is assigned anew or another column becomes the FOV key; and
    when the rows it holds for *fov* no longer all belong to it, which is
    checked on that FOV's rows only. A row whose FOV value is edited in place
    into another FOV is the one change not seen until a rebuild; UELer itself
    never edits FOV values in place (it adds or drops annotation columns, or
    replaces the table). FOVs are compared as strings, as the selection
    triples record them.
    """
    cell_table = getattr(viewer, "cell_table", None)
    fov_col = getattr(viewer, "fov_key", None)
    if cell_table is None or fov_col not in getattr(cell_table, "columns", ()):
        return _EMPTY_POSITIONS
    fov = str(fov)
    column = cell_table[fov_col]
    key = (len(cell_table), fov_col, _column_fingerprint(column))

    cached = getattr(viewer, "_fov_row_positions_cache", None)
    if cached is not None and cached[0] == key and cached[2]() is cell_table:
        positions = cached[1].get(fov)
        if positions is not None and (cell_table[fov_col].iloc[positions].astype(str) == fov).all():
            return positions
        # Unknown FOV, or its rows changed: rebuild once (a FOV with no rows pays the full pass).

    positions_by_fov = _positions_by_value(column)
    try:
        # A weak reference: the cache must not keep a replaced table alive.
        viewer._fov_row_positions_cache = (key, positions_by_fov, weakref.ref(cell_table))
    except Exception:  # a viewer that takes no attributes, or a table without weakrefs: no cache
        pass
    return positions_by_fov.get(fov, _EMPTY_POSITIONS)


def _positions_by_value(column) -> dict:
    """Map ``str(value)`` to the row positions holding it, in one pass over *column*.

    ``factorize`` plus one stable sort is about twice as fast as grouping on
    the column converted to strings. Values that print alike (``3`` and
    ``"3"``) share one entry; missing values are left out.
    """
    codes, uniques = pd.factorize(column, sort=False)
    present = codes >= 0
    rows = np.flatnonzero(present).astype(np.intp, copy=False)
    codes = codes[present]
    order = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes, minlength=len(uniques)))[:-1]
    result: dict = {}
    for value, positions in zip(uniques, np.split(rows[order], bounds)):
        key = str(value)
        result[key] = np.sort(np.concatenate([result[key], positions])) if key in result else positions
    return result


def _column_fingerprint(column) -> int:
    """Identify the array behind *column*: it changes when the column is assigned anew."""
    if isinstance(column.dtype, np.dtype):  # NumPy-backed: the data pointer of its block
        return column.to_numpy().__array_interface__["data"][0]
    return id(column.array)  # an extension array (categorical, Arrow string, …) is one object


def viewer_selection_indices(viewer) -> Set[Union[int, str]]:
    """Return the cell-table row indices of the cells selected *in the image* (#135).

    The inverse of :func:`sync_mask_highlights_from_selection`: it translates
    ``image_display.selected_masks_label`` — the ``(fov, mask, mask_id)`` triples a
    click, ctrl-click or lasso produces — back into the FOV-independent row-index
    form every plot plugin speaks.  Map-mode selections spanning several FOVs
    resolve correctly because the match is done per FOV.

    Matching is on ``(fov, label)`` only, the same pair the cell-table editor uses:
    the triple records the mask the pixel was hit in, while the cell table keys on
    the label id alone.  Label ids are offered as both ``int`` and ``str`` so a
    string-typed label column still matches.

    Never raises — ``inform_plugins`` swallows ``AttributeError``, so a hook that
    threw one would fail invisibly.  Anything missing yields an empty set.
    """
    try:
        image_display = getattr(viewer, "image_display", None)
        selections = getattr(image_display, "selected_masks_label", None) or ()
        cell_table = getattr(viewer, "cell_table", None)
        if not len(selections) or cell_table is None:
            return set()

        fov_col = getattr(viewer, "fov_key", None)
        lbl_col = getattr(viewer, "label_key", None)
        columns = getattr(cell_table, "columns", ())
        if fov_col not in columns or lbl_col not in columns:
            return set()

        by_fov: dict = {}
        for selection in selections:
            fov = getattr(selection, "fov", None)
            mask_id = getattr(selection, "mask_id", None)
            if fov is None or mask_id is None:
                continue
            by_fov.setdefault(str(fov), set()).add(int(mask_id))

        indices: Set[Union[int, str]] = set()
        for fov, mask_ids in by_fov.items():
            positions = fov_row_positions(viewer, fov)
            if not len(positions):
                continue
            wanted = set(mask_ids) | {str(mask_id) for mask_id in mask_ids}
            labels = cell_table[lbl_col].iloc[positions]
            rows = cell_table.index[positions[labels.isin(wanted).to_numpy()]]
            indices.update(rows.tolist())
        return normalize_indices(indices)
    except Exception:
        _logger.debug("Could not read the main viewer's cell selection.", exc_info=True)
        return set()


def publish_selection(
    viewer, indices, source: str, *, image: bool = False, gallery: bool = False, recipe=None
) -> None:
    """Report a selection the user made in a plot to the viewer's selection hub.

    *image* and *gallery* say whether the plot's link boxes already forwarded it
    there, so the selection bar can mark those targets as done. An empty
    *indices* clears the hub only if the current selection came from *source*.
    *recipe* says how the selection was made, for the session log.
    """
    hub = getattr(viewer, "selection_hub", None)
    if hub is None:
        return
    indices = set(indices)
    if not indices:
        hub.clear(source)
        return
    delivered = {name for name, done in (("image", image), ("gallery", gallery)) if done}
    hub.publish(indices, source, delivered, recipe)


def show_selection_message(viewer, text: str, *, warning: bool = False) -> None:
    """Show *text* in the selection bar above the image, if there is one."""
    bar = getattr(getattr(viewer, "ui_component", None), "selection_bar", None)
    if bar is not None:
        bar.set_message(text, warning=warning)


def normalize_indices(indices: Iterable[Union[int, str]]) -> Set[Union[int, str]]:
    """Coerce numpy integers to plain ints while leaving other ids untouched."""
    return {int(idx) if isinstance(idx, np.integer) else idx for idx in indices}


# ----------------------------------------------------------------------------
# Shared channel selector (issue #113)
# ----------------------------------------------------------------------------
def marker_first(viewer, columns: Sequence[str]) -> List[str]:
    """Reorder *columns* so AnnData marker columns come first (#123).

    For an AnnData-backed cell table the expression columns (``var_names``) are
    the ones users actually plot, but they sort after the ``obs`` metadata by
    construction, which buries them under ``label``/``area``/``X``/``Y`` in the
    picker's scrollable list.  Membership is untouched — this is ordering only —
    and it is a no-op for a plain DataFrame table.
    """
    provenance = getattr(viewer, "cell_table_columns", None)
    if not provenance:
        return list(columns)
    markers = set(provenance.get("var", ()))
    if not markers:
        return list(columns)
    return [col for col in columns if col in markers] + [
        col for col in columns if col not in markers
    ]


def numeric_columns(viewer) -> List[str]:
    """Return the numeric columns of the cell table — the plottable channels.

    Used by both the histogram and scatter plugins so their channel pickers
    offer an identical set of options.
    """
    return marker_first(
        viewer,
        [
            col
            for col, dtype in table_schema(viewer).items()
            if pd.api.types.is_numeric_dtype(dtype)
        ],
    )


@dataclass
class ChannelSelector:
    """Bundle of widgets making up a left-panel-consistent channel picker.

    * ``tags`` – the channel widget: a ``ChannelPickerWidget`` (same UX as the
      left-panel channel selector) whose ``.value`` is an ordered list of selected
      channels and whose ``.allowed_tags`` holds the available ones (#125).
    * ``marker_set_dropdown`` – lists pre-defined marker-set names for *loading*
      (a placeholder maps to ``None``); defining new sets stays in the left panel.
    * ``load_button`` – loads the chosen set's channels into ``tags``.
    * ``box`` – a composed ``VBox`` for direct placement in a plugin layout.
    * ``available`` – the numeric columns; used to filter loaded marker sets
      (and keeps behaviour testable independently of the widget layer).
    """

    tags: object
    marker_set_dropdown: object
    load_button: object
    box: object
    available: List[str] = field(default_factory=list)


def build_channel_selector(
    viewer, *, description: str = "Channels:", height: str = "120px"
) -> ChannelSelector:
    """Create a channel picker consistent with the left-panel channel selector.

    Mirrors ``ui_components.uicomponents.channel_selector`` (a
    ``ChannelPickerWidget``) and adds a marker-set *loading* control.  It
    intentionally does **not** offer save/update/delete — defining marker sets
    remains the left panel's job.

    The picker is the searchable, always-scrollable widget introduced for #125:
    long marker/feature lists are fully browsable instead of being cut off by the
    browser's native ``<datalist>`` popup.  ``height`` is kept for call-site
    compatibility only — the picker sizes its own scrollable option list.
    """
    cols = numeric_columns(viewer)
    tags = build_channel_picker(
        allowed_tags=cols,
        value=[],
        description=description,
        placeholder="Type to filter markers...",
        layout=Layout(width="100%"),
    )
    marker_set_dropdown = Dropdown(
        options=[(_NO_MARKER_SET, None)],
        value=None,
        description="Marker set:",
        style={"description_width": "auto"},
        layout=Layout(width="100%"),
    )
    load_button = Button(
        description="Load set",
        icon="download",
        tooltip="Load the channels of the selected marker set into this plot",
        layout=Layout(width="120px"),
    )
    box = VBox(
        children=[
            tags,
            HBox(
                children=[marker_set_dropdown, load_button],
                layout=Layout(gap="8px", align_items="center"),
            ),
        ],
        layout=Layout(width="100%", gap="6px"),
    )
    return ChannelSelector(
        tags=tags,
        marker_set_dropdown=marker_set_dropdown,
        load_button=load_button,
        box=box,
        available=cols,
    )


def refresh_marker_set_options(selector: ChannelSelector, viewer) -> None:
    """Repopulate the marker-set dropdown from ``viewer.marker_sets``.

    Keeps the current selection if it is still a valid set, otherwise resets to
    the ``None`` placeholder.
    """
    names = sorted(getattr(viewer, "marker_sets", {}).keys())
    current = selector.marker_set_dropdown.value
    selector.marker_set_dropdown.options = [(_NO_MARKER_SET, None)] + [
        (name, name) for name in names
    ]
    selector.marker_set_dropdown.value = current if current in names else None


def apply_marker_set_to_selector(selector: ChannelSelector, viewer) -> None:
    """Load the selected marker set's channels into ``selector.tags`` (local).

    Reads ``viewer.marker_sets[name]['selected_channels']`` directly and filters
    to channels present in ``selector.available``.  It deliberately does **not**
    call ``viewer.apply_marker_set_by_name`` — that would repaint the *main image
    viewer*; here we only populate this plugin's own channel picker.
    """
    name = selector.marker_set_dropdown.value
    if not name:
        return
    data = getattr(viewer, "marker_sets", {}).get(name) or {}
    channels = [
        col for col in data.get("selected_channels", []) if col in selector.available
    ]
    # Order-preserving de-duplication.
    selector.tags.value = list(dict.fromkeys(channels))


__all__ = [
    "prepare_dataframe",
    "build_subset_controls",
    "build_link_checkboxes",
    "build_follow_selection_checkbox",
    "subset_options_for",
    "sync_mask_highlights_from_selection",
    "viewer_selection_indices",
    "fov_row_positions",
    "normalize_indices",
    "numeric_columns",
    "ChannelSelector",
    "build_channel_selector",
    "refresh_marker_set_options",
    "apply_marker_set_to_selector",
]
