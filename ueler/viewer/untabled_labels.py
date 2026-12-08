"""Labels of the cell-table mask that have no row in the cell table.

A segmentation often labels regions that are not cells: the background as a
label of its own rather than 0, or large tissue-free areas. The cell table
leaves them out, but the mask still draws them, and a click on one selects a
"cell" the table knows nothing about.

The viewer does not remove them on its own, because showing every label is
also legitimate (a mask can be loaded for display only). Instead, when the
mask that the **Mask key:** names is shown and the FOV has such labels, a
notice under the mask controls says how many and how large, and lets the user
hide them (set to 0 when the mask is loaded, in every FOV) or keep them.

Only the Mask key layer is checked: other mask layers are not linked to the
table, so a label without a row there means nothing.
"""

from __future__ import annotations

import html
import logging
from typing import Any, Callable, Iterable, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: Above this many pixels the full-resolution mask is not read just to count labels.
MAX_CHECK_PIXELS = 64_000_000

HIDE = "hide"
KEEP = "keep"


def untabled_summary(mask: Any, table_labels: Iterable[Any]) -> Tuple[int, int, float]:
    """Return ``(untabled, total, largest_fraction)`` for one FOV's mask.

    *untabled* counts the non-zero labels of *mask* missing from *table_labels*;
    *total* counts all non-zero labels; *largest_fraction* is the share of the
    image covered by the largest untabled label (0 when there is none).
    """
    array = np.asarray(mask)
    ids, counts = np.unique(array, return_counts=True)
    nonzero = ids != 0
    ids, counts = ids[nonzero], counts[nonzero]
    known = _label_array(table_labels)
    missing = ~np.isin(ids, known)
    untabled = int(missing.sum())
    largest = float(counts[missing].max()) / float(array.size) if untabled else 0.0
    return untabled, int(ids.size), largest


def keep_only_labels(mask: Any, table_labels: Iterable[Any]) -> Any:
    """*mask* with every label not in *table_labels* set to 0.

    A Dask mask stays lazy (filtered block by block); anything else becomes a
    NumPy array.
    """
    known = _label_array(table_labels)

    def _filter(block):
        block = np.asarray(block)
        return np.where(np.isin(block, known), block, 0).astype(block.dtype, copy=False)

    if hasattr(mask, "map_blocks"):
        return mask.map_blocks(_filter, dtype=mask.dtype)
    return _filter(mask)


def _label_array(values: Iterable[Any]) -> np.ndarray:
    array = np.asarray(list(values) if not hasattr(values, "__array__") else values)
    if array.size == 0:
        return np.zeros(0, dtype=np.int64)
    numeric = np.asarray(
        [v for v in array.ravel() if _is_number(v)],
        dtype=float,
    )
    numeric = numeric[np.isfinite(numeric)]
    return np.unique(numeric.astype(np.int64))


def _is_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def notice_text(mask_name: str, untabled: int, total: int, largest: float) -> str:
    """The notice shown while the user has not decided for *mask_name*."""
    largest_pct = f"{largest * 100:.0f}%" if largest >= 0.01 else "under 1%"
    return (
        f"<b>Mask {html.escape(mask_name)}:</b> {untabled} of {total} labels in this FOV "
        f"have no row in the cell table. The largest covers {largest_pct} of the image"
        + (" (often the background)" if largest >= 0.1 else "")
        + ". Hide them, or keep them for display?"
    )


def hidden_text(mask_name: str) -> str:
    return (
        f"<b>Mask {html.escape(mask_name)}:</b> labels with no row in the cell table are "
        "hidden in every FOV."
    )


class UntabledLabelsNotice:
    """The notice widget: a message and the buttons that answer it.

    *on_choice* is called with ``"hide"``, ``"keep"`` or ``"show"`` (undo a hide).
    """

    def __init__(self, widgets: Any, on_choice: Callable[[str], None]):
        self._on_choice = on_choice
        self.mask_name: Optional[str] = None
        self.text = widgets.HTML(value="", layout=widgets.Layout(width="100%"))
        self.hide_button = widgets.Button(
            description="Hide them",
            tooltip="Set the labels that have no cell-table row to 0, in every FOV",
            layout=widgets.Layout(width="auto"),
        )
        self.keep_button = widgets.Button(
            description="Keep",
            tooltip="Show every label and stop asking for this mask",
            layout=widgets.Layout(width="auto"),
        )
        self.show_button = widgets.Button(
            description="Show them",
            tooltip="Show the labels that have no cell-table row again",
            layout=widgets.Layout(width="auto"),
        )
        self.hide_button.on_click(lambda _b: self._on_choice(HIDE))
        self.keep_button.on_click(lambda _b: self._on_choice(KEEP))
        self.show_button.on_click(lambda _b: self._on_choice("show"))
        self.buttons = widgets.HBox([self.hide_button, self.keep_button, self.show_button])
        self.box = widgets.VBox(
            [self.text, self.buttons],
            layout=widgets.Layout(display="none", width="100%", padding="4px 0"),
        )

    @property
    def visible(self) -> bool:
        return self.box.layout.display != "none"

    def ask(self, mask_name: str, untabled: int, total: int, largest: float) -> None:
        self.mask_name = mask_name
        self.text.value = notice_text(mask_name, untabled, total, largest)
        self._show(hide=True, keep=True, show=False)

    def confirm_hidden(self, mask_name: str) -> None:
        self.mask_name = mask_name
        self.text.value = hidden_text(mask_name)
        self._show(hide=False, keep=False, show=True)

    def clear(self) -> None:
        self.mask_name = None
        self.text.value = ""
        self.box.layout.display = "none"

    def _show(self, *, hide: bool, keep: bool, show: bool) -> None:
        self.hide_button.layout.display = "" if hide else "none"
        self.keep_button.layout.display = "" if keep else "none"
        self.show_button.layout.display = "" if show else "none"
        self.box.layout.display = ""
