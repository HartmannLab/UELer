"""Class names for pixel annotations from a mapping CSV, Pixie's included.

Pixie (ark-analysis) writes ``pixel_masks/<fov>_pixel_mask.tiff`` whose pixel
values are ``cluster_id`` (1..N), and adds that column to
``pixel_meta_cluster_mapping.csv`` one folder up; the names are in
``pixel_meta_cluster_rename``.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.test_pixel_annotations_runtime import _viewer
from tests.test_pixel_clustering import _TIFFFILE, _with_tifffile
from ueler.class_names import find_class_names_file, read_class_names

#: One row per SOM cluster, as Pixie writes it after the masks; meta cluster 4
#: was deleted in the GUI, so cluster_id 3 is meta cluster 5.
PIXIE_MAPPING = """pixel_som_cluster,pixel_meta_cluster,pixel_meta_cluster_rename,cluster_id
1,1,CD45_high,1
2,1,CD45_high,1
3,2,ECAD,2
4,5,Vimentin,3
5,5,Vimentin,3
"""


class ReadClassNamesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _csv(self, text, name="mapping.csv"):
        path = self.tmp / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_pixie_names_are_keyed_by_the_mask_value(self):
        names = read_class_names(self._csv(PIXIE_MAPPING))
        self.assertEqual(names, {1: "CD45_high", 2: "ECAD", 3: "Vimentin"})

    def test_pixie_without_a_rename_uses_the_meta_cluster(self):
        text = "pixel_som_cluster,pixel_meta_cluster,cluster_id\n1,7,1\n2,9,2\n"
        self.assertEqual(read_class_names(self._csv(text)), {1: "7", 2: "9"})

    def test_cell_clustering_mappings_are_read_the_same_way(self):
        text = "cell_som_cluster,cell_meta_cluster,cell_meta_cluster_rename,cluster_id\n1,1,T cell,1\n2,2,B cell,2\n"
        self.assertEqual(read_class_names(self._csv(text)), {1: "T cell", 2: "B cell"})

    def test_a_pixie_mapping_before_the_masks_is_refused(self):
        text = "pixel_som_cluster,pixel_meta_cluster,pixel_meta_cluster_rename\n1,1,CD45_high\n"
        with self.assertRaisesRegex(ValueError, "cluster_id"):
            read_class_names(self._csv(text))

    def test_a_plain_csv_is_number_then_name(self):
        self.assertEqual(read_class_names(self._csv("class,name\n1,tumour\n2,stroma\n")), {1: "tumour", 2: "stroma"})
        self.assertEqual(read_class_names(self._csv("1,tumour\n2.0,stroma\n,blank\nx,bad\n3,\n")), {1: "tumour", 2: "stroma"})

    def test_a_one_column_file_is_refused(self):
        with self.assertRaises(ValueError):
            read_class_names(self._csv("name\ntumour\n"))

    def test_the_mapping_is_found_beside_or_inside_a_masks_folder(self):
        masks = self.tmp / "pixel_masks"
        masks.mkdir()
        self.assertIsNone(find_class_names_file(masks))
        beside = self._csv(PIXIE_MAPPING, "pixel_meta_cluster_mapping.csv")
        self.assertEqual(find_class_names_file(masks), beside)
        inside = masks / "pixel_meta_cluster_mapping.csv"
        inside.write_text(PIXIE_MAPPING, encoding="utf-8")
        self.assertEqual(find_class_names_file(masks), inside)
        other = self.tmp / "tissue"
        other.mkdir()
        self.assertIsNone(find_class_names_file(other))


@unittest.skipUnless(_TIFFFILE is not None, "needs tifffile")
class PixieFolderInViewerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.base = self.tmp / "dataset"
        self.base.mkdir()
        tifffile = _with_tifffile()
        tifffile.__enter__()
        self.addCleanup(tifffile.__exit__, None, None, None)
        imread = mock.patch("ueler.data_loader._ensure_imread", return_value=_TIFFFILE.imread)
        imread.start()
        self.addCleanup(imread.stop)
        output = self.tmp / "pixie" / "run_pixel_output_dir"
        self.masks = output / "pixel_masks"
        self.masks.mkdir(parents=True)
        image = np.array([[0, 1, 2], [3, 3, 1]], dtype=np.int16)
        for fov in ("FOV1", "FOV2"):
            _TIFFFILE.imwrite(self.masks / f"{fov}_pixel_mask.tiff", image)
        (output / "pixel_meta_cluster_mapping.csv").write_text(PIXIE_MAPPING, encoding="utf-8")

    def test_adding_pixel_masks_brings_pixies_names(self):
        viewer = _viewer(self.base)
        self.assertEqual(viewer.add_pixel_annotations(str(self.masks)), ["pixel_mask"])
        labels = viewer.annotation_class_labels["pixel_mask"]
        self.assertEqual((labels["1"], labels["2"], labels["3"]), ("CD45_high", "ECAD", "Vimentin"))
        self.assertEqual(labels["0"], "0")

    def test_pixel_masks_given_at_startup_are_named_too(self):
        viewer = _viewer(self.base, annotations_folder=str(self.masks))
        viewer._load_annotations_into_cache("FOV1")
        self.assertEqual(viewer.annotation_class_labels["pixel_mask"]["3"], "Vimentin")

    def test_names_passed_in_win_and_a_path_is_read(self):
        viewer = _viewer(self.base)
        own = self.tmp / "names.csv"
        own.write_text("1,immune\n", encoding="utf-8")
        viewer.add_pixel_annotations(str(self.masks), class_names=str(own))
        labels = viewer.annotation_class_labels["pixel_mask"]
        self.assertEqual(labels["1"], "immune")
        self.assertEqual(labels["2"], "2")


if __name__ == "__main__":
    unittest.main()
