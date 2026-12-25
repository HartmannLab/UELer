"""Adding a channel creates only that channel's widgets.

Every widget object created in ``ImageMaskViewer._rebuild_controls`` is a new
widget model that the browser builds before it answers the canvas's draw
request, so the frame waits for it. The control rows, their layouts and styles
are built once per channel or mask and reused on later rebuilds.
"""

from __future__ import annotations

import unittest

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

from tests.test_issue126_chip_reorder import ChannelControlOrderTestCase


def _viewer(channels):
    return ChannelControlOrderTestCase._viewer(channels)


def _rows(viewer):
    return list(viewer.ui_component.channel_controls_box.children)


class ChannelRowReuseTests(unittest.TestCase):
    def test_adding_a_channel_keeps_the_existing_rows(self):
        viewer = _viewer(["CD45", "CD3"])
        viewer.update_controls(None)
        before = _rows(viewer)

        viewer.ui_component.channel_selector.value = ("CD45", "CD3", "CD4")
        viewer.update_controls(None)
        after = _rows(viewer)

        self.assertEqual(len(after), 3)
        self.assertIs(after[0], before[0])
        self.assertIs(after[1], before[1])
        self.assertNotIn(after[2], before)

    def test_reused_controls_keep_their_layout_and_style_objects(self):
        viewer = _viewer(["CD45", "CD3"])
        viewer.update_controls(None)
        ui = viewer.ui_component
        slider = ui.contrast_min_controls["CD45"]
        checkbox = ui.channel_visibility_controls["CD45"]
        dropdown = ui.color_controls["CD45"]
        kept = (slider.layout, slider.style, checkbox.layout, dropdown.layout, dropdown.style)

        ui.channel_selector.value = ("CD45", "CD3", "CD4")
        viewer.update_controls(None)

        now = (slider.layout, slider.style, checkbox.layout, dropdown.layout, dropdown.style)
        for old, new in zip(kept, now):
            self.assertIs(new, old)

    def test_a_channel_shown_again_gets_its_row_back(self):
        viewer = _viewer(["CD45", "CD3"])
        viewer.update_controls(None)
        row_cd3 = _rows(viewer)[1]

        viewer.ui_component.channel_selector.value = ("CD45",)
        viewer.update_controls(None)
        self.assertEqual(len(_rows(viewer)), 1)

        viewer.ui_component.channel_selector.value = ("CD45", "CD3")
        viewer.update_controls(None)
        self.assertIs(_rows(viewer)[1], row_cd3)

    def test_slider_ranges_still_follow_the_channel_statistics(self):
        viewer = _viewer(["CD45"])
        viewer.update_controls(None)
        viewer._get_channel_stats = lambda channel: (50.0, 0.0)

        viewer.update_controls(None)

        self.assertEqual(viewer.ui_component.contrast_max_controls["CD45"].max, 50.0)
        self.assertLessEqual(viewer.ui_component.contrast_max_controls["CD45"].value, 50.0)

    def test_colour_dropdowns_are_resized_only_when_the_colour_list_changes(self):
        viewer = _viewer(["CD45"])
        viewer.update_controls(None)
        dropdown = viewer.ui_component.color_controls["CD45"]
        layout = dropdown.layout

        viewer.update_controls(None)
        self.assertIs(dropdown.layout, layout)

        viewer.predefined_colors = dict(viewer.predefined_colors, DarkTurquoise="#00CED1")
        viewer.update_controls(None)
        self.assertIsNot(dropdown.layout, layout)

    def test_a_row_no_longer_holding_its_controls_is_rebuilt(self):
        viewer = _viewer(["CD45"])
        viewer.update_controls(None)
        old_row = _rows(viewer)[0]
        # A control replaced from outside: the cached row must not show the old one.
        viewer.ui_component.contrast_min_controls.pop("CD45")

        viewer.update_controls(None)

        new_row = _rows(viewer)[0]
        self.assertIsNot(new_row, old_row)
        self.assertIs(new_row.children[1], viewer.ui_component.contrast_min_controls["CD45"])


class MaskRowReuseTests(unittest.TestCase):
    @staticmethod
    def _viewer_with_masks(masks):
        viewer = _viewer(["CD45"])
        viewer.masks_available = True
        viewer.mask_names = list(masks)
        viewer.mask_outline_thickness = 1
        viewer.check_untabled_labels = lambda: None
        viewer._untabled_labels_notice = lambda: None
        ui = viewer.ui_component
        ui.mask_display_controls = {}
        ui.mask_color_controls = {}
        ui.no_masks_label = None
        return viewer

    def test_mask_rows_are_built_once(self):
        viewer = self._viewer_with_masks(["cells", "nuclei"])
        viewer.update_controls(None)
        before = list(viewer.ui_component.mask_controls_box.children)
        dropdown = viewer.ui_component.mask_color_controls["cells"]
        layout = dropdown.layout

        viewer.ui_component.channel_selector.value = ("CD45", "CD3")
        viewer.update_controls(None)

        after = list(viewer.ui_component.mask_controls_box.children)
        self.assertEqual(len(after), 2)
        for old, new in zip(before, after):
            self.assertIs(new, old)
        self.assertIs(dropdown.layout, layout)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
