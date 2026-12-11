"""The Heatmap plugin showing a pixel clustering result: rows, the first cut, saving, switching, linking.

A small result is made with the stand-in SOM from ``test_pixel_clustering``.
The heatmap's drawing (seaborn) is replaced by a stand-in that does what
``generate_heatmap`` does to the data: cut the tree and fill ``meta_cluster``.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

from tests.test_pixel_clustering import HAVE_SCIPY, _TIFFFILE, _fake_pyflowsom, _opener, _three_regions, _with_tifffile
from ueler import pixel_clustering as pc
from ueler.viewer.plugin._heatmap_pixel_source import NODE_AXIS_LABEL, PixelProfileSource


def _partition(labels):
    """The groups of a labelling, independent of the label values."""
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, set()).add(index)
    return sorted(sorted(group) for group in groups.values())


@unittest.skipUnless(_TIFFFILE is not None and HAVE_SCIPY, "needs tifffile and scipy")
class _WithResult(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tifffile = _with_tifffile()
        tifffile.__enter__()
        self.addCleanup(tifffile.__exit__, None, None, None)
        self.viewer = SimpleNamespace(
            base_folder=self.tmp.name,
            settings_root=None,
            cell_table=None,
            marker_sets={},
            annotation_palettes={},
            ui_component=SimpleNamespace(
                channel_selector=SimpleNamespace(value=()),
                image_selector=SimpleNamespace(value="fovA"),
            ),
        )
        self.root = pc.pixel_annotation_dir(self.viewer)
        self.images = {"fovA": _three_regions(), "fovB": _three_regions(90, 150, seed=1)}
        params = pc.PixelClusterParams(channels=["A", "B", "C"], tile_size=64, xdim=4, ydim=4)
        with _fake_pyflowsom():
            self.result = pc.cluster_pixels(
                list(self.images), _opener(self.images), params, n_classes=3, out_dir=self.root, name="tissue"
            )


class SourceTests(_WithResult):
    def test_rows_are_the_used_nodes_scaled_as_metacluster_does(self):
        source = PixelProfileSource.open(self.viewer, "tissue")
        frame = source.frame()
        self.assertEqual(frame.index.name, NODE_AXIS_LABEL)
        self.assertEqual(list(frame.columns), ["A", "B", "C"])
        used = np.flatnonzero(self.result.node_counts[1:] > 0) + 1
        self.assertEqual(list(frame.index), used.tolist())
        self.assertLessEqual(float(np.abs(frame.values).max()), self.result.cap)
        self.assertEqual(int(source.counts().sum()), int(self.result.node_counts[1:].sum()))

    def test_the_first_cut_gives_the_saved_classes(self):
        from scipy.cluster.hierarchy import cut_tree, linkage

        source = PixelProfileSource.open(self.viewer, "tissue")
        frame = source.frame()
        tree = linkage(frame.values, method="average", metric="euclidean")
        cut = cut_tree(tree, height=source.cut_for(tree, self.result.n_classes)).flatten()
        self.assertEqual(_partition(cut), _partition(source.saved_classes().tolist()))

    def test_cut_for_every_number_of_groups(self):
        from scipy.cluster.hierarchy import cut_tree, linkage

        values = np.array([[0.0], [0.1], [1.0], [1.2], [5.0]])
        tree = linkage(values, method="average", metric="euclidean")
        for k in range(1, 6):
            labels = cut_tree(tree, height=PixelProfileSource.cut_for(tree, k)).flatten()
            self.assertEqual(len(set(labels)), k)

    def test_save_numbers_classes_by_size_and_keeps_only_given_names(self):
        source = PixelProfileSource.open(self.viewer, "tissue")
        nodes = source.nodes.tolist()
        # Two groups: the first node alone, everything else together; one node unassigned.
        assignment = {node: 7 for node in nodes}
        assignment[nodes[0]] = 4
        assignment[nodes[-1]] = -1
        names, colours = source.save(assignment, {7: "stroma", 4: "Meta-cluster 4"}, {7: "#00ff00", 4: "#ff0000"})
        loaded = pc.PixelClusterResult.load(self.root, "tissue")
        self.assertEqual(loaded.n_classes, 2)
        self.assertEqual(int(loaded.lut[nodes[-1]]), 0)
        big = int(loaded.lut[nodes[1]])
        self.assertEqual(big, 1 if self.result.node_counts[nodes[1:-1]].sum() >= self.result.node_counts[nodes[0]] else 2)
        self.assertEqual(loaded.class_names, {big: "stroma"})
        self.assertEqual(names, {big: "stroma"})
        self.assertEqual(colours[big], "#00ff00")
        classes = _TIFFFILE.imread(self.root / "fovA_tissue.tiff")
        node_image = loaded.node_image("fovA")
        self.assertTrue(np.array_equal(classes, loaded.lut[node_image]))


class _FakeConfirm:
    def __init__(self):
        self.asked = []

    def __call__(self, message, on_confirm, **kwargs):
        self.asked.append((message, on_confirm, kwargs))
        return True


class HeatmapTests(_WithResult):
    def setUp(self):
        super().setUp()
        from scipy.cluster.hierarchy import cut_tree

        from ueler.viewer.plugin.heatmap import HeatmapDisplay

        self.highlights = []
        self.shown = []
        self.viewer.set_pixel_highlight = lambda fov, array: self.highlights.append((fov, None if array is None else np.asarray(array)))
        self.viewer.add_pixel_annotations = lambda result: self.shown.append((result.store.name, result.n_classes))
        self.viewer.resolve_last_clicked_pixel = lambda: self.click
        self.click = None
        heatmap = HeatmapDisplay(self.viewer, 400, 400)
        self.grid = []
        heatmap.highlight_a_heatmap_grid = lambda row, col: self.grid.append((row, col))
        heatmap.display_row_colors_as_patches = lambda: None
        heatmap.confirm = _FakeConfirm()

        def plot_heatmap(*_args):
            heatmap.prepare_heatmap_data()
            heatmap.dendrogram = heatmap.generate_dendrogram()
            labels = cut_tree(heatmap.dendrogram, height=heatmap.data.dendrogram_cut).flatten()
            heatmap.heatmap_data["meta_cluster"] = labels
            heatmap._sync_meta_cluster_registry(np.unique(labels), {})

        heatmap.plot_heatmap = plot_heatmap
        self.heatmap = heatmap

    def test_without_a_cell_table_the_saved_results_are_offered(self):
        options = list(self.heatmap.ui_component.source_dropdown.options)
        self.assertEqual(options, [("Pixel clusters: tissue", "tissue")])
        self.assertFalse(self.heatmap.select_source(""))
        self.assertIn("no cell table", self.heatmap.ui_component.source_status.value)

    def test_opening_a_result_shows_its_nodes_and_classes(self):
        self.assertTrue(self.heatmap.open_pixel_result("tissue"))
        data = self.heatmap.heatmap_data
        self.assertEqual(data.index.name, NODE_AXIS_LABEL)
        self.assertEqual(len(set(data["meta_cluster"])), self.result.n_classes)
        self.assertNotIn("meta_cluster_revised", data.columns)
        self.assertEqual(self.heatmap._heatmap_markers(), ["A", "B", "C"])
        self.assertEqual(self.heatmap.ui_component.save_to_cell_table_button.description, "Save to pixel result")
        self.assertEqual(self.heatmap.ui_component.high_level_cluster_dropdown.layout.display, "none")
        self.assertIn("tissue", self.heatmap.ui_component.source_status.value)

    def test_save_writes_names_colours_and_shows_the_result(self):
        self.heatmap.open_pixel_result("tissue")
        data = self.heatmap.heatmap_data
        largest = data["meta_cluster"][data.index == data.index[0]].iloc[0]
        self.heatmap.data.meta_cluster_names[largest] = "tumour"
        self.heatmap.data.meta_cluster_colors[largest] = "#123456"
        self.heatmap._unsaved = True
        self.heatmap.save_to_cell_table()
        self.assertFalse(self.heatmap._unsaved)
        loaded = pc.PixelClusterResult.load(self.root, "tissue")
        class_id = int(loaded.lut[int(data.index[0])])
        self.assertEqual(loaded.class_names, {class_id: "tumour"})
        self.assertEqual(self.viewer.annotation_palettes["tissue"][str(class_id)], "#123456")
        self.assertEqual(self.shown, [("tissue", self.result.n_classes)])
        # The partition is unchanged, so saving did not regroup the pixels.
        self.assertEqual(_partition(loaded.lut[data.index.to_numpy()].tolist()), _partition(data["meta_cluster"].tolist()))

    def test_reopening_restores_saved_names_and_colours(self):
        self.heatmap.open_pixel_result("tissue")
        first = self.heatmap.heatmap_data["meta_cluster"].iloc[0]
        self.heatmap.data.meta_cluster_names[first] = "tumour"
        self.heatmap.data.meta_cluster_colors[first] = "#123456"
        self.heatmap.save_pixel_result()
        self.heatmap.open_pixel_result("tissue")
        first = self.heatmap.heatmap_data["meta_cluster"].iloc[0]
        self.assertEqual(self.heatmap.data.meta_cluster_names[first], "tumour")
        self.assertEqual(self.heatmap.data.meta_cluster_colors[first], "#123456")

    def test_grey_classes_in_the_viewer_take_the_heatmaps_colours(self):
        self.viewer.annotation_palettes["tissue"] = {"0": "#A0A0A0", "1": "#A0A0A0", "2": "#00ff00", "3": "#A0A0A0"}
        self.heatmap.open_pixel_result("tissue")
        data = self.heatmap.heatmap_data
        lut = self.result.lut
        meta_of = {int(lut[int(node)]): meta for node, meta in data["meta_cluster"].items()}
        palette = self.viewer.annotation_palettes["tissue"]
        self.assertEqual(palette["2"], "#00ff00")
        self.assertEqual(self.heatmap.data.meta_cluster_colors[meta_of[2]], "#00ff00")
        for class_id in (1, 3):
            self.assertNotEqual(palette[str(class_id)].lower(), "#a0a0a0")
            self.assertEqual(palette[str(class_id)], self.heatmap._as_hex_color(self.heatmap.data.meta_cluster_colors[meta_of[class_id]]))

    def test_a_moved_node_is_restored_as_a_revised_assignment(self):
        source = PixelProfileSource.open(self.viewer, "tissue")
        nodes = source.nodes.tolist()
        lut = np.array(self.result.lut)
        lut[nodes[0]] = 0  # left without a class: not a cut of the tree
        self.result.set_lut(lut, {})
        self.heatmap.open_pixel_result("tissue")
        revised = self.heatmap.heatmap_data["meta_cluster_revised"]
        self.assertEqual(revised.loc[nodes[0]], -1)
        self.assertEqual(_partition(revised.tolist()), _partition(lut[nodes].tolist()))

    def test_switching_with_unsaved_changes_asks_first(self):
        self.heatmap.open_pixel_result("tissue")
        self.heatmap._mark_unsaved()
        self.assertFalse(self.heatmap.open_pixel_result("tissue"))
        self.assertEqual(len(self.heatmap.confirm.asked), 1)
        message, on_confirm, kwargs = self.heatmap.confirm.asked[0]
        self.assertIn("not saved", message)
        self.assertEqual(kwargs["confirm_label"], "Discard and switch")
        self.assertTrue(self.heatmap._unsaved)
        on_confirm()
        self.assertFalse(self.heatmap._unsaved)
        self.assertIsNotNone(self.heatmap.heatmap_data)

    def test_a_selected_node_highlights_its_pixels(self):
        self.heatmap.open_pixel_result("tissue")
        self.heatmap.heatmap_current_selection = (0, 0)
        node = self.heatmap._current_cluster_label()
        self.heatmap.highlight_pixels()
        fov, mask = self.highlights[-1]
        self.assertEqual(fov, "fovA")
        self.assertTrue(np.array_equal(mask, self.result.node_image("fovA") == node))

    def test_trace_selects_the_node_of_the_clicked_pixel(self):
        self.heatmap.open_pixel_result("tissue")
        node_image = self.result.node_image("fovA")
        y, x = np.argwhere(node_image > 0)[0]
        self.click = ("fovA", int(x), int(y))
        self.heatmap.trace_cluster()
        self.assertTrue(self.grid)
        self.assertEqual(self.heatmap._current_cluster_label(), int(node_image[y, x]))
        self.click = ("fovA", 0, 0)  # an empty row: dropped before clustering
        self.heatmap.trace_cluster()
        self.assertIn("no node", self.heatmap.ui_component.source_status.value)


class CheckpointTests(unittest.TestCase):
    def test_a_checkpoint_is_not_written_while_a_pixel_result_is_shown(self):
        from ueler.viewer.plugin.cell_annotation import CellAnnotationPlugin

        plugin = CellAnnotationPlugin.__new__(CellAnnotationPlugin)
        statuses = []
        plugin._store = object()
        plugin._heatmap_plugin = SimpleNamespace(
            pixel_source=SimpleNamespace(name="tissue"),
            export_heatmap_state=lambda: self.fail("must not export"),
        )
        plugin._set_status = lambda message, error=False: statuses.append((message, error))
        self.assertIsNone(plugin.save_checkpoint())
        self.assertIn("pixel clusters 'tissue'", statuses[-1][0])


if __name__ == "__main__":
    unittest.main()
