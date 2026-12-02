"""Marker Sets panel: the hint line, the button states and what each button reports."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from ueler.constants import UICOMPNENTS_SKIP
from ueler.viewer.main_viewer import ImageMaskViewer


def _control(value):
    return SimpleNamespace(value=value)


def _make_viewer(marker_sets=None, channels=("CD3", "CD8")):
    ui = SimpleNamespace(
        marker_set_dropdown=SimpleNamespace(options=[], value=None, disabled=False),
        marker_set_name_input=SimpleNamespace(value=""),
        marker_set_hint=SimpleNamespace(value=""),
        channel_selector=SimpleNamespace(value=tuple(channels)),
        color_controls={ch: _control("red") for ch in channels},
        contrast_min_controls={ch: _control(0) for ch in channels},
        contrast_max_controls={ch: _control(100) for ch in channels},
        load_marker_set_button=SimpleNamespace(disabled=False),
        update_marker_set_button=SimpleNamespace(disabled=False),
        delete_marker_set_button=SimpleNamespace(disabled=False),
    )
    viewer = SimpleNamespace(
        ui_component=ui,
        marker_sets=dict(marker_sets or {}),
        inform_plugins=MagicMock(),
        _apply_marker_set=MagicMock(return_value=True),
    )
    for name in ("update_marker_set_dropdown", "refresh_marker_set_panel", "save_marker_set",
                 "update_marker_set", "load_marker_set", "_delete_marker_set_confirmed"):
        method = getattr(ImageMaskViewer, name)
        setattr(viewer, name, method.__get__(viewer))
    viewer.update_marker_set_dropdown()
    return viewer


class MarkerSetPanelTests(unittest.TestCase):
    def _buttons_disabled(self, viewer):
        ui = viewer.ui_component
        return [ui.load_marker_set_button.disabled, ui.update_marker_set_button.disabled,
                ui.delete_marker_set_button.disabled]

    def test_empty_state_says_how_to_make_a_set(self):
        viewer = _make_viewer()
        hint = viewer.ui_component.marker_set_hint.value
        self.assertIn("No marker sets saved yet", hint)
        self.assertIn("Save Marker Set", hint)
        self.assertTrue(viewer.ui_component.marker_set_dropdown.disabled)
        self.assertEqual(self._buttons_disabled(viewer), [True, True, True])

    def test_sets_saved_but_none_chosen(self):
        viewer = _make_viewer({"a": {}, "b": {}})
        self.assertIn("2 marker sets saved", viewer.ui_component.marker_set_hint.value)
        self.assertFalse(viewer.ui_component.marker_set_dropdown.disabled)
        self.assertEqual(self._buttons_disabled(viewer), [True, True, True])

    def test_choosing_a_set_enables_its_buttons(self):
        viewer = _make_viewer({"a": {}})
        viewer.ui_component.marker_set_dropdown.value = "a"
        ImageMaskViewer._on_marker_set_choice(viewer, {"new": "a"})
        self.assertEqual(self._buttons_disabled(viewer), [False, False, False])
        self.assertEqual(viewer.ui_component.marker_set_hint.value, "")

    def test_save_without_a_name_says_so(self):
        viewer = _make_viewer()
        viewer.save_marker_set(None)
        self.assertEqual(viewer.marker_sets, {})
        self.assertIn("Type a name", viewer.ui_component.marker_set_hint.value)

    def test_save_with_a_taken_name_says_so(self):
        viewer = _make_viewer({"T cells": {}})
        viewer.ui_component.marker_set_name_input.value = "T cells"
        viewer.save_marker_set(None)
        self.assertIn("already exists", viewer.ui_component.marker_set_hint.value)
        self.assertEqual(viewer.marker_sets, {"T cells": {}})

    def test_save_without_channels_says_so(self):
        viewer = _make_viewer(channels=())
        viewer.ui_component.marker_set_name_input.value = "empty"
        viewer.save_marker_set(None)
        self.assertEqual(viewer.marker_sets, {})
        self.assertIn("No channels selected", viewer.ui_component.marker_set_hint.value)

    def test_save_keeps_the_new_set_chosen(self):
        viewer = _make_viewer({"a": {}})
        viewer.ui_component.marker_set_name_input.value = "T <cells>"
        viewer.save_marker_set(None)
        ui = viewer.ui_component
        self.assertEqual(ui.marker_set_dropdown.value, "T <cells>")
        self.assertEqual(ui.marker_set_name_input.value, "")
        self.assertIn("Saved <b>T &lt;cells&gt;</b> with 2 channels", ui.marker_set_hint.value)
        self.assertEqual(self._buttons_disabled(viewer), [False, False, False])
        self.assertEqual(viewer.marker_sets["T <cells>"]["selected_channels"], ["CD3", "CD8"])

    def test_update_keeps_the_set_chosen(self):
        viewer = _make_viewer({"a": {}})
        viewer.ui_component.marker_set_dropdown.value = "a"
        viewer.update_marker_set(None)
        self.assertEqual(viewer.ui_component.marker_set_dropdown.value, "a")
        self.assertIn("Updated <b>a</b> with 2 channels", viewer.ui_component.marker_set_hint.value)

    def test_load_reports_success_and_failure(self):
        viewer = _make_viewer({"a": {}})
        viewer.ui_component.marker_set_dropdown.value = "a"
        viewer.load_marker_set(None)
        self.assertIn("Loaded <b>a</b>", viewer.ui_component.marker_set_hint.value)
        viewer._apply_marker_set.return_value = False
        viewer.load_marker_set(None)
        self.assertIn("could not be loaded", viewer.ui_component.marker_set_hint.value)

    def test_deleting_the_last_set_reports_it(self):
        viewer = _make_viewer({"a": {}})
        viewer._delete_marker_set_confirmed("a")
        self.assertEqual(viewer.marker_sets, {})
        self.assertIn("Deleted <b>a</b>", viewer.ui_component.marker_set_hint.value)
        self.assertTrue(viewer.ui_component.marker_set_dropdown.disabled)

    def test_hint_text_is_not_saved_with_the_settings(self):
        self.assertIn("marker_set_hint", UICOMPNENTS_SKIP)


if __name__ == "__main__":
    unittest.main()
