"""The pixel clustering panel: inputs, the background run, cancel, regroup and class names.

A stand-in SOM and in-memory images keep these fast; one test runs inside an
asyncio loop to check that the work happens on a worker thread and the widgets
are updated back on the loop's thread.
"""

from __future__ import annotations

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests.test_pixel_clustering import _TIFFFILE, _fake_pyflowsom, _three_regions, _with_tifffile
from ueler import pixel_clustering as pc
from ueler.viewer.plugin.pixel_clustering import PixelClusteringPlugin


def _viewer(base: Path):
    shown = []
    viewer = SimpleNamespace(
        base_folder=str(base),
        settings_root=None,
        ui_component=SimpleNamespace(
            image_selector=SimpleNamespace(options=["fovA", "fovB"], value="fovA"),
            channel_selector=SimpleNamespace(allowed_tags=["A", "B", "C"]),
        ),
        shown=shown,
        add_pixel_annotations=lambda result: shown.append((result.store.name, result.n_classes, dict(result.class_names))),
    )
    return viewer


@unittest.skipUnless(_TIFFFILE is not None, "needs tifffile")
class PanelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tifffile = _with_tifffile()
        tifffile.__enter__()
        self.addCleanup(tifffile.__exit__, None, None, None)
        som = _fake_pyflowsom()
        som.start()
        self.addCleanup(som.stop)
        self.images = {"fovA": _three_regions(), "fovB": _three_regions(90, 150, seed=1)}
        self.threads = []

        self.masks = {}
        self.opened_with = []

        def opener_factory(viewer, params):
            self.opened_with.append(params)
            position = {"A": 0, "B": 1, "C": 2}

            def opener(fov):
                self.threads.append(threading.current_thread())
                arrays = [self.images[fov][position[name]] for name in params.inputs]
                if params.nuclear_mask:
                    arrays.append(self.masks[fov])
                return arrays, lambda: None

            return opener

        patch = mock.patch.object(pc, "viewer_opener", opener_factory)
        patch.start()
        self.addCleanup(patch.stop)
        self.viewer = _viewer(Path(self.tmp.name))
        self.panel = PixelClusteringPlugin(self.viewer, 6, 3)
        self.panel.channel_picker.value = ("A", "B", "C")
        self.panel.xdim.value = 4
        self.panel.ydim.value = 4
        self.panel.tile_size.value = 64
        self.panel.n_classes.value = 3

    def root(self) -> Path:
        return pc.pixel_annotation_dir(self.viewer)

    def test_starts_with_the_fov_on_screen_and_the_viewers_channels(self):
        self.assertEqual(self.panel.fov_select.value, ("fovA",))
        self.assertEqual(list(self.panel.channel_picker.allowed_tags), ["A", "B", "C"])
        self.assertEqual(list(self.panel.result_dropdown.options), [])
        self.assertFalse(self.panel.run_button.disabled)
        self.assertTrue(self.panel.cancel_button.disabled)

    def test_a_run_saves_shows_and_lists_the_result(self):
        self.panel.all_fovs.value = True
        self.panel.run()
        self.assertIn("Done", self.panel.status.value)
        self.assertEqual(pc.list_results(self.root()), ["pixel_clusters"])
        self.assertEqual(self.viewer.shown, [("pixel_clusters", 3, {})])
        self.assertEqual(self.panel.result_dropdown.value, "pixel_clusters")
        self.assertEqual(self.panel.progress_bar.value, self.panel.progress_bar.max)
        self.assertEqual(len(self.panel.names_box.children), 3)
        self.assertEqual(sorted(self.panel.result.fovs), ["fovA", "fovB"])
        self.assertFalse(self.panel.run_button.disabled)

    def test_bad_inputs_are_refused_before_anything_runs(self):
        self.panel.channel_picker.value = ("A",)
        self.panel.run()
        self.assertIn("at least two channels", self.panel.status.value)
        self.panel.channel_picker.value = ("A", "B")
        self.panel.fov_select.value = ()
        self.panel.run()
        self.assertIn("at least one FOV", self.panel.status.value)
        self.panel.fov_select.value = ("fovA",)
        self.panel.name_input.value = "bad name"
        self.panel.run()
        self.assertIn("Not started", self.panel.status.value)
        self.assertEqual(self.threads, [])
        self.assertEqual(self.viewer.shown, [])

    def test_an_existing_name_needs_replace(self):
        self.panel.run()
        self.panel.run()
        self.assertIn("exists", self.panel.status.value)
        self.assertEqual(len(self.viewer.shown), 1)
        self.panel.overwrite.value = True
        self.panel.run()
        self.assertIn("Done", self.panel.status.value)
        self.assertEqual(len(self.viewer.shown), 2)

    def test_a_name_used_by_another_annotation_folder_is_refused(self):
        other = Path(self.tmp.name) / "annotations"
        other.mkdir()
        self.viewer._annotation_folders = lambda: [str(other), str(self.root())]
        self.viewer._annotation_names_in = lambda folder: ["tissue"] if Path(folder) == other else []
        self.panel.name_input.value = "tissue"
        self.panel.run()
        self.assertIn("another folder", self.panel.status.value)
        self.assertEqual(self.threads, [])

    def test_cancel_stops_the_run_and_keeps_nothing(self):
        original = self.panel._show_progress

        def press_cancel(*args):
            original(*args)
            self.panel.cancel()

        self.panel._show_progress = press_cancel
        self.panel.run()
        self.assertIn("Cancelled", self.panel.status.value)
        self.assertEqual(pc.list_results(self.root()), [])
        self.assertFalse((self.root() / "pixel_clusters").exists())
        self.assertEqual(self.viewer.shown, [])
        self.assertFalse(self.panel.run_button.disabled)

    def test_a_cancelled_replacement_keeps_the_earlier_result(self):
        self.panel.run()
        self.panel.overwrite.value = True
        self.panel.n_classes.value = 2
        original = self.panel._show_progress
        self.panel._show_progress = lambda *args: (original(*args), self.panel.cancel())
        self.panel.run()
        self.assertIn("Cancelled", self.panel.status.value)
        self.assertEqual(pc.list_results(self.root()), ["pixel_clusters"])
        self.assertEqual(pc.PixelClusterResult.load(self.root(), "pixel_clusters").n_classes, 3)

    def test_a_failing_run_is_reported(self):
        self.images["fovA"] = self.images["fovA"][:2]  # two channels where three are asked for
        self.panel.run()
        self.assertIn("Failed", self.panel.status.value)
        self.assertEqual(pc.list_results(self.root()), [])

    def test_the_run_happens_on_a_worker_thread(self):
        finished_on = []
        original = self.panel._run_finished

        def record(result, error):
            finished_on.append(threading.current_thread())
            original(result, error)

        self.panel._run_finished = record

        async def main():
            self.panel.run()
            self.assertTrue(self.panel.run_button.disabled)  # returns at once
            for _ in range(2000):
                if not self.panel._running:
                    break
                await asyncio.sleep(0.005)

        asyncio.run(main())
        self.assertIn("Done", self.panel.status.value)
        self.assertTrue(self.threads)
        self.assertTrue(all(t is not threading.main_thread() for t in self.threads))
        self.assertEqual(finished_on, [threading.main_thread()])

    def test_regroup_and_class_names(self):
        self.panel.all_fovs.value = True
        self.panel.run()
        self.panel._name_inputs[1].value = "left"
        self.panel._name_inputs[2].value = " "
        self.panel.apply_names()
        self.assertEqual(pc.PixelClusterResult.load(self.root(), "pixel_clusters").class_names, {1: "left"})
        self.assertEqual(self.viewer.shown[-1][2], {1: "left"})

        self.panel.regroup_classes.value = 2
        self.panel.regroup()
        self.assertIn("Regrouped into 2", self.panel.status.value)
        self.assertEqual(len(self.panel.names_box.children), 2)
        loaded = pc.PixelClusterResult.load(self.root(), "pixel_clusters")
        self.assertEqual((loaded.n_classes, loaded.class_names), (2, {}))
        self.assertEqual(self.viewer.shown[-1], ("pixel_clusters", 2, {}))

    def test_channel_options_become_recipes(self):
        self.panel.all_fovs.value = True
        self.panel._sync_channel_rows()
        self.assertEqual(len(self.panel.channel_rows_box.children), 3)
        _label, smooth, nuclei = self.panel._channel_rows["A"]
        smooth.value = 2.0
        _label, _smooth, nuclei_c = self.panel._channel_rows["C"]
        nuclei_c.value = "exclude"
        self.panel._sync_nuclei_box()
        self.assertEqual(self.panel.nuclei_box.layout.display, "")
        self.panel.nuclei_from.value = ("channel", "B")
        self.panel.nuclei_threshold.value = "0.4"
        self.panel.run()
        self.assertIn("Done", self.panel.status.value)
        params = self.opened_with[-1]
        self.assertEqual(params.channel_names, ("A (σ 2)", "B", "C (nuclei excluded)"))
        self.assertEqual((params.nuclei.channel, params.nuclei.threshold), ("B", 0.4))
        self.assertEqual(self.panel.progress_bar.max, 4 * 2 + 1)  # nuclei, statistics, sample, assign; train
        self.assertEqual(self.panel.progress_bar.value, self.panel.progress_bar.max)
        self.assertEqual(self.panel.result.params, params)

    def test_options_kept_when_channels_change_and_bad_inputs_refused(self):
        self.panel._sync_channel_rows()
        self.panel._channel_rows["A"][1].value = 3.0
        self.panel.channel_picker.value = ("A", "B")
        self.panel._sync_channel_rows()
        self.assertEqual(list(self.panel._channel_rows), ["A", "B"])
        self.assertEqual(self.panel._channel_rows["A"][1].value, 3.0)
        self.panel._channel_rows["B"][2].value = "include"
        self.panel.nuclei_from.value = ("channel", "C")
        self.panel.nuclei_threshold.value = "high"
        self.panel.run()
        self.assertIn("not a number", self.panel.status.value)
        self.assertEqual(self.threads, [])

    def test_a_mask_can_supply_the_nuclei(self):
        self.viewer.mask_names_set = {"nuclear"}
        self.masks = {fov: (image[1] > 3).astype(np.int32) for fov, image in self.images.items()}
        self.panel._sync_channel_rows()
        self.panel._channel_rows["C"][2].value = "include"
        self.panel._sync_nuclei_box()
        self.assertEqual(self.panel.nuclei_from.options[0], ("mask: nuclear", ("mask", "nuclear")))
        self.panel.nuclei_from.value = ("mask", "nuclear")
        self.panel.run()
        self.assertIn("Done", self.panel.status.value)
        self.assertEqual(self.opened_with[-1].nuclear_mask, "nuclear")

    def test_saved_results_are_offered_when_the_panel_opens(self):
        self.panel.run()
        panel = PixelClusteringPlugin(self.viewer, 6, 3)
        self.assertEqual(panel.result_dropdown.value, "pixel_clusters")
        self.assertEqual(panel.result.n_classes, 3)
        self.assertEqual(len(panel.names_box.children), 3)


class NoDatasetTests(unittest.TestCase):
    def test_a_viewer_without_a_dataset_folder_still_builds_the_panel(self):
        viewer = _viewer(Path("."))
        viewer.base_folder = None
        panel = PixelClusteringPlugin(viewer, 6, 3)
        self.assertEqual(list(panel.result_dropdown.options), [])
        panel.channel_picker.value = ("A", "B")
        panel.run()
        self.assertIn("no dataset folder", panel.status.value)


class LoadingTests(unittest.TestCase):
    def test_the_panel_loads_without_a_cell_table(self):
        from ueler.viewer import ui_components

        class Stop(Exception):
            pass

        asked = []

        def load(allow_plugins=None):
            asked.append(allow_plugins)
            raise Stop()

        viewer = SimpleNamespace(cell_table=None, dynamically_load_plugins=load)
        with self.assertRaises(Stop):
            ui_components.display_ui(viewer)
        self.assertIn("pixel_clustering", asked[0])


if __name__ == "__main__":
    unittest.main()
