"""Pixel annotations in map mode: the map's tiles decide what **Annotation:** offers.

In map mode the FOV selector is disabled and keeps the FOV shown before, which
need not be on the map. A layer that only the map's tiles have (a pixel
clustering run on them, or one saved in an earlier session) must still be
offered, selected and drawn.
"""

from __future__ import annotations

import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests.test_pixel_annotations_runtime import _class_image, _viewer
from tests.test_pixel_clustering import _TIFFFILE, _with_tifffile
from ueler import pixel_clustering as pc
from ueler.viewer.plugin.pixel_clustering import PixelClusteringPlugin


def _map_viewer(base: Path, tiles=("FOV2",), on_screen="FOV1"):
    viewer = _viewer(base)
    # The real selector refresh, with widget stand-ins.
    del viewer._refresh_annotation_selector
    viewer._refresh_annotation_control_states = lambda: None
    viewer.ui_component = SimpleNamespace(
        image_selector=SimpleNamespace(value=on_screen),
        annotation_selector=SimpleNamespace(options=[], value=None),
        annotation_display_checkbox=SimpleNamespace(value=False, disabled=True),
        annotation_location_note=SimpleNamespace(value="", layout=SimpleNamespace(display="none")),
    )
    viewer._map_mode_active = True
    viewer._active_map_id = "slide"
    viewer._map_descriptors = {"slide": SimpleNamespace(fovs=[SimpleNamespace(name=t) for t in tiles])}
    viewer._map_tile_cache = OrderedDict({("tile", "slide", tiles[0]): np.zeros((2, 2, 3))})
    return viewer


def _offered(viewer):
    return [value for _label, value in viewer.ui_component.annotation_selector.options]


@unittest.skipUnless(_TIFFFILE is not None, "needs tifffile")
class MapModeAnnotationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "dataset"
        self.base.mkdir()
        tifffile = _with_tifffile()
        tifffile.__enter__()
        self.addCleanup(tifffile.__exit__, None, None, None)
        imread = mock.patch("ueler.data_loader._ensure_imread", return_value=_TIFFFILE.imread)
        imread.start()
        self.addCleanup(imread.stop)

    def test_a_layer_only_the_maps_tiles_have_is_offered_and_shown(self):
        viewer = _map_viewer(self.base)

        viewer.add_pixel_annotations({"FOV2": _class_image(1)}, name="clusters")

        self.assertEqual(_offered(viewer), ["clusters"])
        self.assertEqual(viewer.ui_component.annotation_selector.value, "clusters")
        self.assertFalse(viewer.ui_component.annotation_display_checkbox.disabled)
        self.assertEqual(viewer.active_annotation_name, "clusters")
        self.assertTrue(viewer.annotation_display_enabled)
        # Tiles drawn before are dropped, so a layer replaced under the same name is redrawn.
        self.assertEqual(len(viewer._map_tile_cache), 0)

    def test_a_saved_layer_is_offered_when_a_map_is_activated(self):
        # Written in an earlier session (or on another computer) for a map tile only.
        earlier = _viewer(self.base)
        earlier.add_pixel_annotations({"FOV2": _class_image(2)}, name="saved", show=False)

        viewer = _map_viewer(self.base)
        viewer.annotations_available = True
        self.assertEqual(viewer.annotation_cache, {})  # no tile loaded yet
        viewer._refresh_annotations_for_scope()

        self.assertEqual(_offered(viewer), ["saved"])
        self.assertFalse(viewer.ui_component.annotation_display_checkbox.disabled)

    def test_outside_map_mode_the_fov_on_screen_still_decides(self):
        viewer = _map_viewer(self.base)
        viewer._map_mode_active = False

        viewer.add_pixel_annotations({"FOV2": _class_image(1)}, name="clusters")

        self.assertEqual(_offered(viewer), [])
        self.assertTrue(viewer.ui_component.annotation_display_checkbox.disabled)
        self.assertFalse(viewer.annotation_display_enabled)

    def test_a_fov_without_the_layer_says_which_fovs_have_it(self):
        viewer = _map_viewer(self.base)
        viewer._map_mode_active = False
        viewer.add_pixel_annotations({"FOV2": _class_image(1)}, name="clusters")

        note = viewer.ui_component.annotation_location_note
        self.assertEqual(note.layout.display, "")
        self.assertIn("for this FOV", note.value)
        self.assertIn("<b>clusters</b> exists for FOV2", note.value)

        viewer.ui_component.image_selector.value = "FOV2"
        viewer._load_annotations_into_cache("FOV2")
        viewer._refresh_annotation_selector()
        self.assertEqual(note.layout.display, "none")
        self.assertEqual(note.value, "")

    def test_a_map_without_the_layer_says_which_fovs_have_it(self):
        viewer = _map_viewer(self.base, tiles=("FOV1_b",))
        viewer.add_pixel_annotations({"FOV2": _class_image(1), "FOV1": _class_image(2)}, name="clusters")

        note = viewer.ui_component.annotation_location_note
        self.assertIn("on this map", note.value)
        self.assertIn("exists for FOV1, FOV2", note.value)
        self.assertTrue(viewer.ui_component.annotation_display_checkbox.disabled)

    def test_no_note_when_the_dataset_has_no_annotations(self):
        viewer = _map_viewer(self.base)
        viewer._map_mode_active = False
        viewer._refresh_annotation_selector()
        self.assertEqual(viewer.ui_component.annotation_location_note.layout.display, "none")

    def test_tile_names_follow_the_longest_fov_name(self):
        viewer = _map_viewer(self.base, tiles=("FOV1",))
        folder = pc.pixel_annotation_dir(viewer)
        folder.mkdir(parents=True)
        # FOV "FOV1_b", layer "x": not FOV1's layer "b_x".
        _TIFFFILE.imwrite(folder / "FOV1_b_x.tiff", _class_image())
        self.assertEqual(viewer._annotation_names_in(folder, only={"FOV1"}), [])
        self.assertEqual(viewer._annotation_names_in(folder, only={"FOV1_b"}), ["x"])


class OffScreenNoteTests(unittest.TestCase):
    def _plugin(self, scope, map_mode):
        plugin = PixelClusteringPlugin.__new__(PixelClusteringPlugin)
        plugin.main_viewer = SimpleNamespace(_annotation_scope_fovs=lambda: list(scope), _map_mode_active=map_mode)
        return plugin

    def test_a_run_on_fovs_not_on_the_map_says_so(self):
        note = self._plugin(["T1", "T2"], True)._off_screen_note(["FOV9"])
        self.assertIn("on this map", note)
        self.assertEqual(self._plugin(["T1", "T2"], True)._off_screen_note(["T2", "FOV9"]), "")
        self.assertIn("on screen", self._plugin(["FOV1"], False)._off_screen_note(["FOV2"]))
        self.assertEqual(self._plugin([], False)._off_screen_note(["FOV2"]), "")


if __name__ == "__main__":
    unittest.main()
