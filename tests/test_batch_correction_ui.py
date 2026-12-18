"""Batch correction set up in Data mapping: the Batch key, the Correct batches section, the setup step."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import ipywidgets as widgets
import numpy as np
import pandas as pd

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

from tests.test_batch_correction import _batched
from ueler.viewer.data_mapping import apply_batch_key_options, default_markers, marker_options
from ueler.viewer.main_viewer import ImageMaskViewer
from ueler.viewer.setup_dialog import build_setup_steps


def _schema(table):
    return {name: table[name].dtype for name in table.columns}


class BatchKeyOptionsTests(unittest.TestCase):
    def test_the_columns_are_offered_but_none_is_chosen(self):
        widget = widgets.Combobox(options=[], value="", ensure_option=False)
        apply_batch_key_options(widget, {"CD3": np.dtype(float), "slide": np.dtype(object)})
        self.assertEqual(list(widget.options), ["CD3", "slide"])
        self.assertEqual(widget.value, "")

    def test_a_restored_key_is_kept_even_if_the_table_lacks_it(self):
        widget = widgets.Combobox(options=[], value="run", ensure_option=False)
        apply_batch_key_options(widget, {"slide": np.dtype(object)})
        self.assertEqual(widget.value, "run")
        apply_batch_key_options(widget, {})  # nothing loaded: left alone
        self.assertEqual(list(widget.options), ["slide"])

    def test_markers_are_numeric_columns_and_channels_are_preselected(self):
        schema = {"CD3": np.dtype(float), "label": np.dtype(int), "x": np.dtype(float), "slide": np.dtype(object), "area": np.dtype(float)}
        options = marker_options(schema, exclude=["label", "x", None])
        self.assertEqual(options, ["CD3", "area"])
        self.assertEqual(default_markers(options, {"CD3", "DNA"}), ["CD3"])


def _viewer(table, *, channels=("CD3", "CD20")):
    viewer = ImageMaskViewer.__new__(ImageMaskViewer)
    viewer.cell_table = table
    viewer.ensure_columns = lambda _names: viewer.cell_table
    viewer.notified = []
    viewer.inform_plugins = viewer.notified.append
    viewer.channel_names_set = set(channels)
    viewer.x_key, viewer.y_key, viewer.label_key, viewer.fov_key, viewer.batch_key = "x", "y", "label", "fov", ""
    viewer.ui_component = SimpleNamespace(
        batch_key=widgets.Combobox(options=[], value="", ensure_option=False),
        batch_markers_select=widgets.SelectMultiple(options=[], value=()),
        batch_arcsinh_checkbox=widgets.Checkbox(value=False),
        batch_cofactor_input=widgets.FloatText(value=5.0),
        batch_overwrite_checkbox=widgets.Checkbox(value=False),
        batch_status=widgets.HTML(value=""),
    )
    return viewer


class CorrectFromDataMappingTests(unittest.TestCase):
    def setUp(self):
        values, batches = _batched(markers=3)
        self.table = pd.DataFrame(values, columns=["CD3", "CD20", "area"])
        self.table["slide"] = batches
        self.table["x"] = 1.0
        self.table["label"] = np.arange(len(self.table))
        self.table["fov"] = "fov1"
        self.viewer = _viewer(self.table)
        ui = self.viewer.ui_component
        apply_batch_key_options(ui.batch_key, _schema(self.table))
        self.viewer._refresh_batch_markers(_schema(self.table))

    def test_the_channels_are_preselected_and_the_keys_left_out(self):
        select = self.viewer.ui_component.batch_markers_select
        self.assertEqual(list(select.options), ["CD3", "CD20", "area"])
        self.assertEqual(select.value, ("CD3", "CD20"))

    def test_correct_writes_combat_columns_and_reports(self):
        ui = self.viewer.ui_component
        ui.batch_key.value = "slide"
        names = self.viewer.correct_batches_from_ui()
        self.assertEqual(names, ["CD3_combat", "CD20_combat"])
        self.assertIn("CD3_combat", self.viewer.cell_table.columns)
        self.assertIn("Added 2 corrected column(s) over 3 batches", ui.batch_status.value)
        self.assertEqual(self.viewer.notified, ["on_cell_table_change"])
        # The corrected columns are not offered for correcting again.
        self.viewer._refresh_batch_markers(_schema(self.viewer.cell_table))
        self.assertNotIn("CD3_combat", ui.batch_markers_select.options)

    def test_arcsinh_and_replace_are_passed_on(self):
        ui = self.viewer.ui_component
        ui.batch_key.value = "slide"
        self.viewer.correct_batches_from_ui()
        self.assertIsNone(self.viewer.correct_batches_from_ui())
        self.assertIn("already in the cell table", ui.batch_status.value)
        ui.batch_overwrite_checkbox.value = True
        ui.batch_arcsinh_checkbox.value = True
        self.viewer.correct_batches_from_ui()
        self.assertIn("arcsinh scale (cofactor 5)", ui.batch_status.value)

    def test_problems_are_reported_not_raised(self):
        ui = self.viewer.ui_component
        self.assertIsNone(self.viewer.correct_batches_from_ui())
        self.assertIn("Batch key", ui.batch_status.value)
        ui.batch_key.value = "slide"
        ui.batch_markers_select.value = ()
        self.viewer.correct_batches_from_ui()
        self.assertIn("at least one marker", ui.batch_status.value)
        ui.batch_markers_select.value = ("CD3",)
        ui.batch_arcsinh_checkbox.value = True
        ui.batch_cofactor_input.value = 0
        self.viewer.correct_batches_from_ui()
        self.assertIn("cofactor", ui.batch_status.value)
        ui.batch_arcsinh_checkbox.value = False
        ui.batch_key.value = "fov"
        self.viewer.correct_batches_from_ui()
        self.assertIn("two batches", ui.batch_status.value)
        self.assertNotIn("CD3_combat", self.viewer.cell_table.columns)

    def test_the_key_change_handler_and_update_keys_know_the_batch_key(self):
        widget = widgets.Combobox(options=[], value="", description="Batch key:", ensure_option=False)
        self.viewer.on_key_change({"owner": widget, "new": "slide"})
        self.assertEqual(self.viewer.batch_key, "slide")


class SetupStepTests(unittest.TestCase):
    def _viewer(self, cell_table):
        ui = SimpleNamespace(
            batch_key=widgets.Combobox(options=[], value="", ensure_option=False),
            batch_correction_box=widgets.VBox(),
        )
        return SimpleNamespace(ui_component=ui, masks_available=False, cell_table=cell_table)

    def test_a_cell_table_adds_the_optional_batches_step(self):
        viewer = self._viewer(object())
        steps = build_setup_steps(viewer)
        self.assertEqual([s.key for s in steps], ["batches"])
        self.assertEqual(steps[0].widgets, (viewer.ui_component.batch_key, viewer.ui_component.batch_correction_box))
        self.assertEqual(build_setup_steps(viewer, seen=("batches",)), [])
        self.assertEqual(build_setup_steps(self._viewer(None)), [])


if __name__ == "__main__":
    unittest.main()
