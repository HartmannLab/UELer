"""Mask labels with no cell-table row: the count, the filter, the notice and the viewer hooks."""

from __future__ import annotations

import unittest
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pandas as pd

import tests  # noqa: F401  (installs the test bootstrap)
from ueler.viewer.untabled_labels import (
    HIDE,
    KEEP,
    UntabledLabelsNotice,
    keep_only_labels,
    notice_text,
    untabled_summary,
)


def _mask():
    mask = np.ones((10, 10), dtype=np.int32)  # label 1: the background, 77 px once the rest is drawn
    mask[0:2, 0:2] = 0
    mask[2:4, 2:4] = 5
    mask[5:8, 5:8] = 7
    mask[8:10, 0:3] = 9  # no table row either, 6 px
    return mask


class _Widget(SimpleNamespace):
    def __init__(self, **kwargs):
        layout = kwargs.pop("layout", None) or SimpleNamespace(display="")
        super().__init__(layout=layout, value=kwargs.get("value", ""), _clicks=[], **{
            k: v for k, v in kwargs.items() if k != "value"
        })

    def on_click(self, callback):
        self._clicks.append(callback)

    def click(self):
        for callback in self._clicks:
            callback(self)


_FAKE_WIDGETS = SimpleNamespace(
    HTML=_Widget,
    Button=_Widget,
    Layout=lambda **kw: SimpleNamespace(**{"display": "", **kw}),
    HBox=lambda children, **kw: _Widget(children=children, **kw),
    VBox=lambda children, **kw: _Widget(children=children, **kw),
)


class SummaryAndFilterTests(unittest.TestCase):
    def test_summary_counts_labels_without_rows(self):
        untabled, total, largest = untabled_summary(_mask(), [5, 7])
        self.assertEqual((untabled, total), (2, 4))
        self.assertAlmostEqual(largest, 77 / 100)

    def test_summary_accepts_float_and_string_labels(self):
        self.assertEqual(untabled_summary(_mask(), pd.Series([5.0, "7", None, "x"]))[:2], (2, 4))

    def test_nothing_untabled(self):
        self.assertEqual(untabled_summary(_mask(), [1, 5, 7, 9]), (0, 4, 0.0))

    def test_keep_only_labels_numpy_and_dask(self):
        import dask.array as da

        mask = _mask()
        expected = np.where(np.isin(mask, [5, 7]), mask, 0)
        np.testing.assert_array_equal(keep_only_labels(mask, [5, 7]), expected)
        lazy = keep_only_labels(da.from_array(mask, chunks=4), [5, 7])
        if hasattr(lazy, "compute"):
            lazy = lazy.compute()
        np.testing.assert_array_equal(np.asarray(lazy), expected)

    def test_notice_text_names_the_background_case(self):
        self.assertIn("often the background", notice_text("cells", 3, 10, 0.5))
        self.assertNotIn("background", notice_text("cells", 3, 10, 0.02))
        self.assertIn("under 1%", notice_text("a<b", 1, 10, 0.001))
        self.assertIn("a&lt;b", notice_text("a<b", 1, 10, 0.001))


class NoticeWidgetTests(unittest.TestCase):
    def test_states_and_buttons(self):
        choices = []
        notice = UntabledLabelsNotice(_FAKE_WIDGETS, choices.append)
        self.assertFalse(notice.visible)
        notice.ask("cells", 2, 4, 0.6)
        self.assertTrue(notice.visible)
        self.assertEqual(notice.mask_name, "cells")
        self.assertEqual(notice.show_button.layout.display, "none")
        notice.hide_button.click()
        notice.keep_button.click()
        notice.show_button.click()
        self.assertEqual(choices, [HIDE, KEEP, "show"])
        notice.confirm_hidden("cells")
        self.assertEqual(notice.hide_button.layout.display, "none")
        self.assertEqual(notice.show_button.layout.display, "")
        notice.clear()
        self.assertFalse(notice.visible)


class ViewerHookTests(unittest.TestCase):
    def _viewer(self, *, shown=True, decisions=None):
        from ueler.viewer.main_viewer import ImageMaskViewer as V

        viewer = SimpleNamespace(
            masks_available=True,
            mask_key="cells",
            fov_key="fov",
            label_key="label",
            cell_table=pd.DataFrame({"fov": ["A", "A", "B"], "label": [5, 7, 1]}),
            mask_cache=OrderedDict(A={"cells": _mask(), "nuclei": _mask()}),
            edge_masks_cache={},
            label_masks_cache={},
            current_downsample_factor=1,
            _untabled_decisions=dict(decisions or {}),
            ui_component=SimpleNamespace(
                image_selector=SimpleNamespace(value="A"),
                mask_display_controls={"cells": SimpleNamespace(value=shown)},
            ),
            rendered=[],
        )
        viewer._untabled_notice = UntabledLabelsNotice(_FAKE_WIDGETS, lambda c: V._on_untabled_label_choice(viewer, c))
        for name in ("_table_labels_for_fov", "_apply_untabled_label_choice", "check_untabled_labels"):
            setattr(viewer, name, getattr(V, name).__get__(viewer))
        viewer.update_display = lambda factor: viewer.rendered.append(factor)

        def load(fov):
            viewer.mask_cache[fov] = viewer._apply_untabled_label_choice(fov, {"cells": _mask(), "nuclei": _mask()})

        viewer._load_masks_into_cache = load
        return viewer

    def test_asks_only_while_the_mask_key_layer_is_shown(self):
        viewer = self._viewer()
        viewer.check_untabled_labels()
        self.assertTrue(viewer._untabled_notice.visible)
        self.assertIn("2 of 4 labels", viewer._untabled_notice.text.value)

        hidden = self._viewer(shown=False)
        hidden.check_untabled_labels()
        self.assertFalse(hidden._untabled_notice.visible)

        other_key = self._viewer()
        other_key.mask_key = "nuclei"  # ticked box belongs to "cells"
        other_key.check_untabled_labels()
        self.assertFalse(other_key._untabled_notice.visible)

    def test_no_table_no_question(self):
        viewer = self._viewer()
        viewer.cell_table = None
        viewer.check_untabled_labels()
        self.assertFalse(viewer._untabled_notice.visible)

    def test_hide_filters_only_the_chosen_layer_and_show_restores(self):
        viewer = self._viewer()
        viewer.check_untabled_labels()
        viewer._untabled_notice.hide_button.click()
        self.assertEqual(viewer._untabled_decisions, {"cells": HIDE})
        self.assertEqual(set(np.unique(viewer.mask_cache["A"]["cells"])), {0, 5, 7})
        self.assertEqual(set(np.unique(viewer.mask_cache["A"]["nuclei"])), {0, 1, 5, 7, 9})
        self.assertEqual(viewer.rendered, [1])
        self.assertIn("hidden in every FOV", viewer._untabled_notice.text.value)

        viewer._untabled_notice.show_button.click()
        self.assertEqual(viewer._untabled_decisions, {"cells": KEEP})
        self.assertEqual(set(np.unique(viewer.mask_cache["A"]["cells"])), {0, 1, 5, 7, 9})
        self.assertFalse(viewer._untabled_notice.visible)

    def test_changing_a_linking_key_checks_again(self):
        from ueler.viewer.main_viewer import ImageMaskViewer as V

        calls = []
        viewer = SimpleNamespace(check_untabled_labels=lambda: calls.append(1))
        for description in ("Mask key:", "Fov key:", "Label key:", "X key:"):
            V.on_key_change(viewer, {"owner": SimpleNamespace(description=description), "new": "v"})
        self.assertEqual(len(calls), 3)

    def test_keep_stops_asking(self):
        viewer = self._viewer()
        viewer.check_untabled_labels()
        viewer._untabled_notice.keep_button.click()
        self.assertFalse(viewer._untabled_notice.visible)
        self.assertEqual(viewer.rendered, [])  # nothing to reload
        viewer.check_untabled_labels()
        self.assertFalse(viewer._untabled_notice.visible)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
