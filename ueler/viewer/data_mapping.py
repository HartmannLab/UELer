"""Populating the Data-mapping dropdowns from the loaded data (#142).

The five key widgets -- ``X key:``, ``Y key:``, ``Label key:``, ``Mask key:``
and ``Fov key:`` -- used to be free text pre-filled with one lab's column names.
Typing a key from memory is the main way a dataset fails to show anything, and a
typo is indistinguishable from a wrong dataset: both render an empty overlay
with nothing in the log.  They are ``Dropdown`` widgets now, offering the
columns the cell table actually has and the mask suffixes actually on disk.

The widget is a ``Combobox``: the discovered names are a **suggestion list,
not a constraint**.  That distinction is the correction to the first version,
which used a ``Dropdown`` and so made the field exactly as good as the options
it happened to be given.  Discovery can legitimately come up short -- an
unreadable masks folder, a scan that hit its time budget, a column no heuristic
would guess -- and a closed dropdown in that state offers one wrong value and no
way to type the right one.  That is a worse failure than the free text it
replaced: bad at discovery, but never able to strand anyone.
:func:`build_key_widget` is where that choice lives.

Everything else in this module exists to make *replacing the options* safe.  A
widget whose options constrain its value rejects anything outside them, so the
naive assignment is a ``TraitError`` -- or, worse, a silent retarget of a key the
user chose -- in three ordinary situations: restoring ``widget_states.json``,
loading a second cell table over a first, and an images-only session that has no
columns to offer at all.  :func:`apply_options` is the single rule that covers
all three, and :func:`ensure_option` is the same invariant for the restore path,
which assigns a value without knowing where it came from.  Both still matter
under a ``Combobox``: the constraint is gone, but "do not change an answer the
user already gave" is not about the constraint.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

logger = logging.getLogger(__name__)

__all__ = [
    "KeyField",
    "build_key_widget",
    "KEY_FIELDS",
    "CELL_TABLE_FIELDS",
    "MASK_FIELD",
    "BATCH_KEY",
    "apply_batch_key_options",
    "marker_options",
    "default_markers",
    "column_options",
    "apply_options",
    "ensure_option",
]


class KeyField(NamedTuple):
    """One Data-mapping dropdown, and how to fill it.

    *preferred* is consulted only when the widget's current value names
    something the data does not have -- see :func:`apply_options`.  The order is
    the order of preference, and the first entry is the widget's own shipped
    default, so a dataset that follows the original convention is unaffected.
    """

    #: Attribute on ``viewer.ui_component``, and on the viewer itself.
    attribute: str
    #: The widget's ``description``; ``on_key_change`` dispatches on this.
    description: str
    #: Column-name aliases to fall back to, best first.
    preferred: tuple
    #: Restrict the options to numeric columns where any are numeric.
    numeric_only: bool = False


#: The four keys that name columns of the cell table.
CELL_TABLE_FIELDS = (
    KeyField(
        "x_key",
        "X key:",
        ("centroid-1", "x", "X", "centroid_x", "x_centroid", "cell_x", "centroid-x"),
        numeric_only=True,
    ),
    KeyField(
        "y_key",
        "Y key:",
        ("centroid-0", "y", "Y", "centroid_y", "y_centroid", "cell_y", "centroid-y"),
        numeric_only=True,
    ),
    KeyField(
        "label_key",
        "Label key:",
        ("label", "cell_label", "cellLabel", "cell_id", "CellID", "mask_label"),
    ),
    KeyField(
        "fov_key",
        "Fov key:",
        ("fov", "fov_name", "FOV", "sample", "sample_id", "image", "point"),
    ),
)

#: The one key that names a mask layer rather than a column.
MASK_FIELD = KeyField("mask_key", "Mask key:", ("whole_cell", "cell", "nuclear", "nucleus"))

KEY_FIELDS = CELL_TABLE_FIELDS + (MASK_FIELD,)

#: The optional sixth key: the cell-table column that says which batch (slide,
#: run, patient) a cell came from, used by **Correct batches (ComBat)**. Not a
#: :class:`KeyField`, because it is never pre-filled: a guessed coordinate column
#: shows nothing and is noticed, but a guessed batch column would quietly remove
#: real differences between groups. Empty means "one batch".
BATCH_KEY = "batch_key"


def build_key_widget(widget_cls, field: KeyField, **kwargs):
    """Construct one Data-mapping key widget.

    Here rather than in ``ui_components`` so the two properties that make it
    safe are stated once and can be tested without building the whole UI:

    * ``ensure_option=False`` -- the options are suggestions, so the field stays
      typeable when discovery offers nothing useful;
    * ``continuous_update=False`` -- ``on_key_change`` reaches ``ensure_columns``
      and a half-typed column name is never one.

    *widget_cls* is passed in because ``ui_components`` resolves its widget
    classes through a helper that tolerates a stripped widget stack.
    """
    default = field.preferred[0]
    options = dict(
        options=[default],
        value=default,
        description=field.description,
        ensure_option=False,
        continuous_update=False,
        disabled=False,
    )
    options.update(kwargs)
    return widget_cls(**options)


def _is_numeric(dtype: Any) -> bool:
    """``True`` for a dtype a coordinate could plausibly be stored in.

    Imported lazily and guarded: this module is imported by ``ui_components``,
    which several tests exercise against a stripped widget stack, and a dropdown
    that offers every column is a far better failure than an import error.
    """
    try:
        from pandas.api.types import is_numeric_dtype
    except Exception:  # pragma: no cover - pandas is a hard dependency
        return True
    try:
        return bool(is_numeric_dtype(dtype))
    except Exception:
        return False


def column_options(schema: Mapping[str, Any], *, numeric_only: bool = False) -> list:
    """Column names from *schema*, in schema order.

    *numeric_only* drops the non-numeric columns, but only when that leaves
    something to offer: a schema whose dtypes are all ``object`` (a CSV read
    with mixed values, say) would otherwise hand ``X key:`` an empty list and
    lose the user the only control that could fix it.
    """
    names = [str(name) for name in (schema or {})]
    if not numeric_only:
        return names
    numeric = [str(name) for name, dtype in (schema or {}).items() if _is_numeric(dtype)]
    return numeric or names


def apply_batch_key_options(widget, schema: Mapping[str, Any]) -> None:
    """Offer the cell table's columns to **Batch key:** without choosing one.

    The value is left as it is, including empty and a column the table no
    longer has (the ``Combobox`` does not constrain it), so a restored key is
    never swapped for another.
    """
    if widget is None:
        return
    names = column_options(schema)
    if not names:
        return
    try:
        widget.options = names
    except Exception:
        logger.debug("[data mapping] could not set the batch key options.", exc_info=True)


def marker_options(schema: Mapping[str, Any], exclude: Iterable = ()) -> list:
    """Numeric columns that could be corrected, without the mapping keys in *exclude*."""
    skip = {str(name) for name in exclude if name}
    numeric = [str(name) for name, dtype in (schema or {}).items() if _is_numeric(dtype)]
    return [name for name in numeric if name not in skip]


def default_markers(options: Sequence[str], channels: Iterable) -> list:
    """The *options* named like an image channel: the usual markers to correct."""
    wanted = {str(c) for c in channels or ()}
    return [name for name in options if name in wanted]


def _option_values(widget) -> list:
    """The plain values of *widget*'s options, tolerating ``(label, value)`` pairs."""
    values = []
    for option in getattr(widget, "options", ()) or ():
        if isinstance(option, (tuple, list)) and len(option) == 2:
            values.append(option[1])
        else:
            values.append(option)
    return values


def ensure_option(widget, value) -> bool:
    """Make *value* assignable to *widget*; ``True`` if the options grew.

    A dropdown restored from ``widget_states.json`` may hold a key that the
    current dataset no longer has a column for.  Dropping it silently would
    retarget the viewer to a different column without saying so, and letting the
    ``TraitError`` through would abort the whole widget-state restore over one
    stale string, so the stale value is re-admitted as an option of its own.
    """
    if widget is None or value is None:
        return False
    options = _option_values(widget)
    if not options or value in options:
        return False
    try:
        widget.options = list(options) + [value]
    except Exception:
        logger.debug("[data mapping] could not extend options of %r.", widget, exc_info=True)
        return False
    return True


def apply_options(
    widget, options: Sequence, *, preferred: Iterable = (), default: Any = None
) -> bool:
    """Replace *widget*'s options without changing a valid answer.

    Returns ``True`` when the widget's value ended up different from the one it
    started with.  The rule, in order:

    * an empty *options* leaves the widget completely alone -- an images-only
      session has no columns to offer and must keep working;
    * a current value the data has stays selected;
    * otherwise the first *preferred* alias the data does have is selected.
      This is the pre-fill: a table using ``x``/``y`` rather than
      ``centroid-1``/``centroid-0`` is mapped correctly on arrival.  It can only
      fire when the current value names something that does not exist, which is
      to say when the viewer is already showing nothing;
    * otherwise, when the current value is still the shipped *default*, the
      first option is selected.  The default is not an answer anybody gave, so
      replacing it guesses over nobody.  Only the ``Mask key:`` passes it: any
      mask layer that exists beats one that does not, whereas "the first
      column" is an arbitrary pick for a coordinate.  Without it a study whose
      only mask is ``cleaned_mask`` kept ``whole_cell``, and the gallery, the
      mask painter and the linked highlights found no mask at all;
    * otherwise the current value is kept, as an option of its own, so an
      unrecognised key is never silently swapped for a plausible-looking one.
    """
    if widget is None:
        return False
    names = []
    for option in options or ():
        text = str(option)
        if text and text not in names:
            names.append(text)
    if not names:
        return False

    current = getattr(widget, "value", None)
    current = str(current) if current not in (None, "") else ""

    if current and current not in names:
        chosen = next((str(alias) for alias in preferred if str(alias) in names), "")
        if not chosen and default is not None and current == str(default):
            chosen = names[0]
        if not chosen:
            # Keep the unrecognised key visible and selectable rather than
            # replacing it with a guess the user never made.
            names = names + [current]
            chosen = current
    else:
        chosen = current or names[0]

    try:
        widget.options = names
        widget.value = chosen
    except Exception:
        logger.debug("[data mapping] could not apply options to %r.", widget, exc_info=True)
        return False
    return chosen != current
