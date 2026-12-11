"""Pixel annotations added while the viewer runs: ``ImageMaskViewer.add_pixel_annotations``.

The viewers are built with ``__new__`` and only the attributes these methods use,
as in ``test_annotation_palettes``; the class images are real TIFF files.
"""

from __future__ import annotations

import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import tests.test_annotation_palettes as palette_tests
from tests.test_pixel_clustering import _TIFFFILE, _with_tifffile
from ueler import pixel_clustering as pc
from ueler.data_loader import load_annotations_for_fov
from ueler.viewer.main_viewer import ImageMaskViewer

SHAPE = (6, 8)


def _class_image(seed=0, classes=3):
    return np.random.default_rng(seed).integers(0, classes + 1, SHAPE).astype(np.uint16)


def _viewer(base: Path, annotations_folder=None):
    viewer = ImageMaskViewer.__new__(ImageMaskViewer)
    viewer.base_folder = str(base)
    viewer.settings_root = None
    viewer.annotations_folder = annotations_folder
    viewer._extra_annotation_folders = []
    viewer.annotations_available = bool(viewer._annotation_folders())
    viewer.available_fovs = ["FOV1", "FOV1_b", "FOV2"]
    viewer.image_cache = {"FOV1": {"DNA": np.zeros(SHAPE, dtype=np.float32)}}
    viewer.annotation_cache = OrderedDict()
    viewer.annotation_label_cache = {}
    viewer.annotation_names_set = set()
    viewer.annotation_class_ids = {}
    viewer.annotation_palettes = {}
    viewer.annotation_class_labels = {}
    viewer.downsample_factors = [1, 2]
    viewer.max_cache_size = 10
    viewer._fov_mode = "folder"
    viewer._data_source = None
    viewer.active_annotation_name = None
    viewer.annotation_display_enabled = False
    viewer.ui_component = SimpleNamespace(image_selector=SimpleNamespace(value="FOV1"))
    viewer.rebuilt = 0
    viewer._refresh_annotation_selector = lambda: None
    viewer.update_controls = lambda *_args: setattr(viewer, "rebuilt", viewer.rebuilt + 1)
    return viewer


@unittest.skipUnless(_TIFFFILE is not None, "needs tifffile")
class AddPixelAnnotationsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.base = self.tmp / "dataset"
        self.base.mkdir()
        tifffile = _with_tifffile()
        tifffile.__enter__()
        self.addCleanup(tifffile.__exit__, None, None, None)
        # data_loader reads through dask_image, which the test bootstrap stubs.
        imread = mock.patch("ueler.data_loader._ensure_imread", return_value=_TIFFFILE.imread)
        imread.start()
        self.addCleanup(imread.stop)

    def _folder(self, name, files):
        folder = self.tmp / name
        folder.mkdir()
        for filename, image in files.items():
            _TIFFFILE.imwrite(folder / filename, image)
        return folder

    def test_a_viewer_without_annotations_gets_a_folder_and_shows_it(self):
        viewer = _viewer(self.base)
        self.assertFalse(viewer.annotations_available)
        image = _class_image()
        folder = self._folder("external", {"FOV1_tissue.tiff": image, "FOV2_tissue.tif": image, "notes.tiff": image})

        names = viewer.add_pixel_annotations(str(folder))

        self.assertEqual(names, ["tissue"])
        self.assertTrue(viewer.annotations_available)
        self.assertIn(str(folder.resolve()), [str(Path(f).resolve()) for f in viewer._annotation_folders()])
        np.testing.assert_array_equal(np.asarray(viewer.annotation_cache["FOV1"]["tissue"]), image)
        self.assertEqual(viewer.active_annotation_name, "tissue")
        self.assertTrue(viewer.annotation_display_enabled)
        self.assertEqual(viewer.annotation_class_ids["tissue"], sorted(np.unique(image).tolist()))
        self.assertEqual(viewer.rebuilt, 1)

    def test_folder_names_follow_the_longest_fov_name(self):
        viewer = _viewer(self.base)
        folder = self._folder("external", {"FOV1_b_regions.tiff": _class_image()})
        self.assertEqual(viewer.add_pixel_annotations(folder, show=False), ["regions"])
        self.assertFalse(viewer.annotation_display_enabled)

    def test_a_folder_without_matching_files_is_refused(self):
        viewer = _viewer(self.base)
        folder = self._folder("other", {"elsewhere_tissue.tiff": _class_image()})
        with self.assertRaises(ValueError):
            viewer.add_pixel_annotations(folder)
        with self.assertRaises(FileNotFoundError):
            viewer.add_pixel_annotations(self.tmp / "missing")
        self.assertFalse(viewer.annotations_available)

    def test_arrays_are_stored_with_the_dataset_and_named(self):
        viewer = _viewer(self.base)
        image = _class_image(1)

        names = viewer.add_pixel_annotations({"FOV1": image}, name="drawn", class_names={1: "tumour", 2: "stroma"})

        self.assertEqual(names, ["drawn"])
        stored = pc.pixel_annotation_dir(viewer) / "FOV1_drawn.tiff"
        np.testing.assert_array_equal(_TIFFFILE.imread(stored), image)
        self.assertEqual(viewer.annotation_class_labels["drawn"]["1"], "tumour")
        self.assertEqual(viewer.annotation_class_labels["drawn"]["2"], "stroma")
        self.assertEqual(viewer.active_annotation_name, "drawn")

        # A viewer opened later on the same dataset finds them without being told.
        later = _viewer(self.base)
        self.assertTrue(later.annotations_available)
        later._load_annotations_into_cache("FOV1")
        self.assertIn("drawn", later.annotation_cache["FOV1"])

    def test_an_existing_name_is_refused_unless_overwritten(self):
        viewer = _viewer(self.base)
        viewer.add_pixel_annotations({"FOV1": _class_image(1)}, name="drawn")
        with self.assertRaises(FileExistsError):
            viewer.add_pixel_annotations({"FOV1": _class_image(2)}, name="drawn")
        replacement = _class_image(2, classes=5)
        viewer.add_pixel_annotations({"FOV1": replacement}, name="drawn", overwrite=True)
        np.testing.assert_array_equal(np.asarray(viewer.annotation_cache["FOV1"]["drawn"]), replacement)
        self.assertEqual(viewer.annotation_class_ids["drawn"], sorted(np.unique(replacement).tolist()))

    def test_bad_arrays_are_refused_before_anything_is_written(self):
        viewer = _viewer(self.base)
        cases = [
            ({"FOV1": np.zeros((2,) + SHAPE)}, "drawn"),
            ({"FOV1": -np.ones(SHAPE)}, "drawn"),
            ({"FOV1": np.full(SHAPE, 0.5)}, "drawn"),
            ({"FOV9": _class_image()}, "drawn"),
            ({"FOV1": np.zeros((3, 3), dtype=np.uint8)}, "drawn"),
            ({"FOV1": _class_image()}, "bad name"),
            ({}, "drawn"),
        ]
        for arrays, name in cases:
            with self.subTest(name=name, arrays=list(arrays)):
                with self.assertRaises(ValueError):
                    viewer.add_pixel_annotations(arrays, name=name)
        with self.assertRaises(ValueError):
            viewer.add_pixel_annotations({"FOV1": _class_image()})  # no name
        self.assertFalse(pc.pixel_annotation_dir(viewer).exists())

    def test_the_size_check_uses_full_resolution_for_wrapped_fovs(self):
        from ueler.data_loader import OMEFovWrapper

        viewer = _viewer(self.base)
        wrapper = OMEFovWrapper.__new__(OMEFovWrapper)
        wrapper._level_specs = [{"shape": (1,) + SHAPE, "axes": "CYX"}]
        # Its channels would come back downsampled; the check must not use them.
        wrapper.values = lambda: [np.zeros((SHAPE[0] // 2, SHAPE[1] // 2))]
        viewer.image_cache = {"FOV1": wrapper}
        self.assertEqual(viewer._fov_shape("FOV1"), SHAPE)
        viewer.add_pixel_annotations({"FOV1": _class_image()}, name="full")
        with self.assertRaises(ValueError):
            viewer.add_pixel_annotations({"FOV1": np.zeros((3, 4), np.uint8)}, name="half")

    def test_whole_number_floats_and_booleans_are_accepted(self):
        viewer = _viewer(self.base)
        viewer.add_pixel_annotations({"FOV1": _class_image().astype(float), "FOV2": np.ones(SHAPE, bool)}, name="ok")
        stored = pc.pixel_annotation_dir(viewer)
        self.assertEqual(_TIFFFILE.imread(stored / "FOV1_ok.tiff").dtype, np.uint16)
        self.assertEqual(int(_TIFFFILE.imread(stored / "FOV2_ok.tiff").max()), 1)

    def test_the_datasets_folder_wins_a_name_clash(self):
        dataset_image = _class_image(3)
        dataset_folder = self._folder("dataset_annotations", {"FOV1_tissue.tiff": dataset_image})
        viewer = _viewer(self.base, annotations_folder=str(dataset_folder))
        other = self._folder("other", {"FOV1_tissue.tiff": _class_image(4), "FOV1_extra.tiff": _class_image(5)})
        with self.assertLogs("ueler.data_loader", level="WARNING"):
            viewer.add_pixel_annotations(other)
        cached = viewer.annotation_cache["FOV1"]
        np.testing.assert_array_equal(np.asarray(cached["tissue"]), dataset_image)
        self.assertIn("extra", cached)

    def test_a_pixel_clustering_result_brings_its_class_names(self):
        viewer = _viewer(self.base)
        root = pc.pixel_annotation_dir(viewer)
        store = pc.ResultStore(root, "clusters")
        store.write_nodes("FOV1", np.array([[0, 1], [2, 2]], dtype=np.uint16))
        result = pc.PixelClusterResult(
            params=pc.PixelClusterParams(channels=["A"]),
            fovs=["FOV1"],
            channel_norm=np.ones(1),
            pixel_threshold=0.0,
            post_norm=np.ones(1),
            nodes=np.zeros((2, 1)),
            node_sums=np.zeros((3, 1)),
            node_counts=np.array([0, 1, 2]),
            lut=np.array([0, 2, 1], dtype=np.uint16),
            class_names={1: "stroma", 2: "tumour"},
            store=store,
        )
        result.save()

        self.assertEqual(viewer.add_pixel_annotations(result), ["clusters"])
        np.testing.assert_array_equal(np.asarray(viewer.annotation_cache["FOV1"]["clusters"]), [[0, 2], [1, 1]])
        self.assertEqual(viewer.annotation_class_labels["clusters"]["1"], "stroma")
        # Its own folder is read anyway; it is not added a second time.
        self.assertEqual(viewer._extra_annotation_folders, [])

    def test_a_result_name_cannot_be_replaced_by_arrays(self):
        viewer = _viewer(self.base)
        pc.ResultStore(pc.pixel_annotation_dir(viewer), "clusters").write_model({"fovs": []})
        with self.assertRaises(ValueError):
            viewer.add_pixel_annotations({"FOV1": _class_image()}, name="clusters", overwrite=True)

    def test_the_button_reports_success_and_errors(self):
        viewer = _viewer(self.base)
        folder = self._folder("external", {"FOV1_tissue.tiff": _class_image()})
        feedback = SimpleNamespace(value="")
        path_input = SimpleNamespace(value="")
        viewer.ui_component.annotation_add_picker = None
        viewer.ui_component.annotation_add_path_input = path_input
        viewer.ui_component.annotation_add_feedback = feedback

        viewer.add_pixel_annotations_from_ui()
        self.assertIn("Choose a folder", feedback.value)
        path_input.value = str(folder)
        viewer.add_pixel_annotations_from_ui()
        self.assertEqual(feedback.value, "Added: tissue")


class LoaderFoldersTests(unittest.TestCase):
    def test_several_folders_and_missing_ones(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "ueler.data_loader._ensure_imread", return_value=lambda path: np.full((2, 2), len(Path(path).parent.name))
        ):
            first, second = Path(tmp, "a"), Path(tmp, "bb")
            first.mkdir()
            second.mkdir()
            (first / "F_x.tiff").write_bytes(b"")
            (second / "F_x.tiff").write_bytes(b"")
            (second / "F_y.tif").write_bytes(b"")
            names = set()
            with self.assertLogs("ueler.data_loader", level="WARNING"):
                loaded = load_annotations_for_fov("F", [str(first), None, str(Path(tmp, "missing")), str(second)], names)
        self.assertEqual(sorted(loaded), ["x", "y"])
        self.assertEqual(int(loaded["x"][0, 0]), 1)  # from the first folder
        self.assertEqual(names, {"x", "y"})


class SectionTests(unittest.TestCase):
    def test_the_section_is_shown_without_annotations(self):
        viewer = palette_tests.AnnotationLayoutTests("test_masks_section_precedes_annotations")._make_viewer()
        widgets = palette_tests.sys.modules["ipywidgets"]
        viewer.annotations_available = False
        viewer.ui_component.annotation_add_box = widgets.VBox()

        viewer.update_controls(None)

        sections = viewer.ui_component.control_sections.children
        self.assertIs(sections[-1], viewer.ui_component.annotation_controls_box)
        self.assertEqual(
            tuple(viewer.ui_component.annotation_controls_box.children),
            (viewer.ui_component.no_annotations_label, viewer.ui_component.annotation_add_box),
        )

    def test_the_add_box_follows_the_controls_once_there_are_annotations(self):
        viewer = palette_tests.AnnotationLayoutTests("test_masks_section_precedes_annotations")._make_viewer()
        widgets = palette_tests.sys.modules["ipywidgets"]
        viewer.ui_component.annotation_add_box = widgets.VBox()

        viewer.update_controls(None)

        children = tuple(viewer.ui_component.annotation_controls_box.children)
        self.assertIs(children[0], viewer.ui_component.annotation_controls_header)
        self.assertIs(children[-1], viewer.ui_component.annotation_add_box)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
