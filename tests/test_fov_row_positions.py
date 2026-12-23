"""The per-FOV row lookup behind the image selection → table rows translation.

``viewer_selection_indices`` and ``ImageMaskViewer.cells_in_shown_fov`` run after
every click and lasso. They used to scan the whole FOV column each time, a cost
that grew with the table however few cells were selected; they now look up the
rows of one FOV through ``_chart_common.fov_row_positions``, which finds every
FOV's rows in one pass and keeps them on the viewer. These tests pin down that
the cached answer stays right when the table changes under it.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

import numpy as np
import pandas as pd

from ueler.viewer.image_display import MaskSelection
from ueler.viewer.main_viewer import ImageMaskViewer
from ueler.viewer.plugin import _chart_common


def _table():
    return pd.DataFrame(
        {
            "fov": ["fov1", "fov2", "fov1", "fov2", "fov1"],
            "label": [1, 1, 2, 2, 3],
        },
        index=[10, 11, 12, 13, 14],
    )


def _viewer(table=None, shown="fov1"):
    return SimpleNamespace(
        cell_table=_table() if table is None else table,
        fov_key="fov",
        label_key="label",
        image_display=SimpleNamespace(selected_masks_label=set()),
        ui_component=SimpleNamespace(image_selector=SimpleNamespace(value=shown)),
    )


def _select(viewer, *pairs):
    viewer.image_display.selected_masks_label = {
        MaskSelection(fov=fov, mask="cells", mask_id=mask_id) for fov, mask_id in pairs
    }


class FovRowPositionsTests(unittest.TestCase):
    def test_positions_per_fov(self):
        viewer = _viewer()
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov1"), [0, 2, 4])
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov2"), [1, 3])
        self.assertEqual(len(_chart_common.fov_row_positions(viewer, "nope")), 0)

    def test_one_pass_serves_later_lookups(self):
        viewer = _viewer()
        _chart_common.fov_row_positions(viewer, "fov1")
        with mock.patch.object(pd, "factorize", side_effect=AssertionError("rebuilt")):
            np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov2"), [1, 3])
            np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov1"), [0, 2, 4])

    def test_numeric_fov_column_matches_string_fov(self):
        table = pd.DataFrame({"fov": [3, 4, 3], "label": [1, 1, 2]})
        np.testing.assert_array_equal(_chart_common.fov_row_positions(_viewer(table), "3"), [0, 2])

    def test_values_that_print_alike_missing_and_categorical(self):
        mixed = pd.DataFrame({"fov": [3, "3", None, 4, 3], "label": range(5)})
        viewer = _viewer(mixed)
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "3"), [0, 1, 4])
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, 4), [3])
        cats = pd.DataFrame(
            {"fov": pd.Categorical(["b", "a", "b"], categories=["a", "b", "unused"]), "label": [1, 2, 3]}
        )
        viewer = _viewer(cats)
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "b"), [0, 2])
        self.assertEqual(len(_chart_common.fov_row_positions(viewer, "unused")), 0)
        empty = pd.DataFrame({"fov": pd.Series([], dtype=object), "label": []})
        self.assertEqual(len(_chart_common.fov_row_positions(_viewer(empty), "a")), 0)

    def test_set_cell_table_builds_the_index(self):
        viewer = ImageMaskViewer.__new__(ImageMaskViewer)
        viewer.fov_key = "fov"
        viewer.set_cell_table(_table())
        with mock.patch.object(pd, "factorize", side_effect=AssertionError("built on first use")):
            np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov2"), [1, 3])

    def test_rebuilt_after_rows_are_added(self):
        viewer = _viewer()
        _chart_common.fov_row_positions(viewer, "fov1")
        viewer.cell_table = pd.concat(
            [viewer.cell_table, pd.DataFrame({"fov": ["fov1"], "label": [9]}, index=[15])]
        )
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov1"), [0, 2, 4, 5])

    def test_rebuilt_after_a_fov_is_edited_in_place(self):
        viewer = _viewer()
        _chart_common.fov_row_positions(viewer, "fov1")
        viewer.cell_table.loc[12, "fov"] = "fov3"  # same object, same length
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov1"), [0, 4])
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov3"), [2])

    def test_rebuilt_after_the_fov_column_is_assigned_anew(self):
        viewer = _viewer()
        _chart_common.fov_row_positions(viewer, "fov2")
        viewer.cell_table["fov"] = ["fov1", "fov2", "fov2", "fov2", "fov1"]
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov2"), [1, 2, 3])

    def test_cache_survives_an_added_annotation_column(self):
        viewer = _viewer()
        _chart_common.fov_row_positions(viewer, "fov1")
        viewer.cell_table["cluster"] = ["A", "B", "A", "B", "A"]
        with mock.patch.object(pd, "factorize", side_effect=AssertionError("rebuilt")):
            np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov2"), [1, 3])

    def test_cache_does_not_keep_a_replaced_table_alive(self):
        import gc
        import weakref

        viewer = _viewer()
        _chart_common.fov_row_positions(viewer, "fov1")
        old = weakref.ref(viewer.cell_table)
        viewer.cell_table = _table()
        gc.collect()
        self.assertIsNone(old())

    def test_rebuilt_for_a_new_table(self):
        viewer = _viewer()
        _chart_common.fov_row_positions(viewer, "fov1")
        viewer.cell_table = pd.DataFrame({"fov": ["fov2", "fov1"], "label": [1, 1]})
        np.testing.assert_array_equal(_chart_common.fov_row_positions(viewer, "fov1"), [1])

    def test_no_table_or_no_fov_column(self):
        self.assertEqual(len(_chart_common.fov_row_positions(SimpleNamespace(cell_table=None), "a")), 0)
        viewer = _viewer()
        viewer.fov_key = "missing"
        self.assertEqual(len(_chart_common.fov_row_positions(viewer, "fov1")), 0)


class SelectionTranslationTests(unittest.TestCase):
    def test_selection_to_rows(self):
        viewer = _viewer()
        _select(viewer, ("fov1", 2), ("fov2", 1))
        self.assertEqual(_chart_common.viewer_selection_indices(viewer), {12, 11})
        _select(viewer, ("fov1", "3"))  # a label offered as text still matches
        self.assertEqual(_chart_common.viewer_selection_indices(viewer), {14})

    def test_selection_after_the_fov_column_is_assigned_anew(self):
        viewer = _viewer()
        _select(viewer, ("fov2", 2))
        self.assertEqual(_chart_common.viewer_selection_indices(viewer), {13})
        viewer.cell_table["fov"] = ["fov1", "fov2", "fov2", "fov2", "fov1"]
        _select(viewer, ("fov2", 2))
        self.assertEqual(_chart_common.viewer_selection_indices(viewer), {12, 13})

    def test_cells_in_shown_fov(self):
        viewer = _viewer(shown="fov1")
        count = ImageMaskViewer.cells_in_shown_fov
        self.assertEqual(count(viewer, {10, 11, 14}), 2)
        viewer.ui_component.image_selector.value = "fov2"
        self.assertEqual(count(viewer, {10, 11, 14}), 1)

    def test_cells_in_shown_fov_unknown(self):
        viewer = _viewer()
        viewer._map_mode_active = True
        self.assertIsNone(ImageMaskViewer.cells_in_shown_fov(viewer, {10}))
        viewer = _viewer()
        viewer.cell_table = None
        self.assertIsNone(ImageMaskViewer.cells_in_shown_fov(viewer, {10}))
        viewer = _viewer()
        viewer.fov_key = "missing"
        self.assertIsNone(ImageMaskViewer.cells_in_shown_fov(viewer, {10}))


if __name__ == "__main__":
    unittest.main()
