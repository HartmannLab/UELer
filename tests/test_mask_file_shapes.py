"""Mask and annotation TIFFs saved with an extra size-1 axis load as 2-D images.

``dask_image.imread`` adds a page axis in front of every TIFF, so a label image
saved as ``(H, W, 1)`` reads as ``(1, H, W, 1)``; it used to reach the viewer as
a 4-D array.
"""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

from unittest import mock

import dask.array as da

import ueler.data_loader as data_loader
from ueler.data_loader import _squeeze_to_2d, load_annotations_for_fov, load_masks_for_fov

LABELS = np.array(
    [[0, 1, 1, 0],
     [2, 2, 0, 3],
     [0, 0, 3, 3]],
    dtype=np.int32,
)

#: What ``dask_image.imread`` returns for a label image saved in each layout
#: (measured with tifffile 2D, (H, W, 1) and (1, H, W) writes).
READ_AS = {
    "plain": LABELS[None],                 # saved (H, W)    -> (1, H, W)
    "trailing": LABELS[None, ..., None],   # saved (H, W, 1) -> (1, H, W, 1)
    "leading": LABELS[None, None],         # saved (1, H, W) -> (1, 1, H, W)
}


def _fake_imread(path):
    suffix = os.path.splitext(os.path.basename(path))[0].split("_", 1)[1]
    return da.from_array(READ_AS[suffix])


class TestMaskFileShapes(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name
        for suffix in READ_AS:
            open(os.path.join(self.folder, f"fov1_{suffix}.tiff"), "wb").close()
        patcher = mock.patch.object(data_loader, "_ensure_imread", return_value=_fake_imread)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def test_every_layout_loads_as_the_same_2d_mask(self):
        names = set()
        masks = load_masks_for_fov("fov1", self.folder, names)
        self.assertEqual(names, set(READ_AS))
        for suffix in READ_AS:
            with self.subTest(layout=suffix):
                loaded = np.asarray(masks[suffix].compute())
                self.assertEqual(loaded.shape, LABELS.shape)
                np.testing.assert_array_equal(loaded, LABELS)

    def test_every_layout_loads_as_the_same_2d_annotation(self):
        annotations = load_annotations_for_fov("fov1", self.folder, set())
        for suffix in READ_AS:
            with self.subTest(layout=suffix):
                loaded = np.asarray(annotations[suffix])
                self.assertEqual(loaded.shape, LABELS.shape)
                np.testing.assert_array_equal(loaded, LABELS)


class TestSqueezeTo2d(unittest.TestCase):
    def test_singleton_axes_at_either_end_are_dropped(self):
        for shape in [(3, 4), (1, 3, 4), (3, 4, 1), (1, 3, 4, 1), (1, 1, 3, 4)]:
            with self.subTest(shape=shape):
                self.assertEqual(_squeeze_to_2d(np.zeros(shape)).shape, (3, 4))

    def test_a_multi_plane_image_keeps_its_shape(self):
        self.assertEqual(_squeeze_to_2d(np.zeros((1, 2, 3, 4))).shape, (2, 3, 4))
        self.assertEqual(_squeeze_to_2d(np.zeros((3, 4, 2))).shape, (3, 4, 2))


if __name__ == "__main__":
    unittest.main()
