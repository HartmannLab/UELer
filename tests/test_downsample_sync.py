"""The downsample factor reaches every cached pyramid wrapper, whatever opened it."""

from __future__ import annotations

import unittest
from collections import OrderedDict
from types import SimpleNamespace

import tests  # noqa: F401  (installs the test bootstrap)
from ueler.data_loader import OMEFovWrapper
from ueler.viewer.main_viewer import ImageMaskViewer


def _wrapper(ds: int) -> OMEFovWrapper:
    wrapper = object.__new__(OMEFovWrapper)
    wrapper.ds_factor = ds
    wrapper._channel_cache = {("a", ds, 0): object()}
    wrapper._closed = True  # nothing to close
    return wrapper


class DownsampleSyncTests(unittest.TestCase):
    def _viewer(self, mode: str, wrapper: OMEFovWrapper):
        return SimpleNamespace(
            _fov_mode=mode,
            current_downsample_factor=8,
            image_cache=OrderedDict(fov=wrapper, folder_fov={"a": None}),
        )

    def test_every_mode_updates_the_wrappers(self):
        # "bia" is the mode of every data source: BIA studies and Zarr stores.
        for mode in ("ome-tiff", "bia"):
            with self.subTest(mode=mode):
                wrapper = _wrapper(8)
                viewer = self._viewer(mode, wrapper)
                ImageMaskViewer.on_downsample_factor_changed(viewer, 1)
                self.assertEqual(viewer.current_downsample_factor, 1)
                self.assertEqual(wrapper.ds_factor, 1)
                self.assertEqual(wrapper._channel_cache, {})

    def test_unchanged_factor_is_a_no_op(self):
        wrapper = _wrapper(8)
        viewer = self._viewer("bia", wrapper)
        ImageMaskViewer.on_downsample_factor_changed(viewer, 8)
        self.assertEqual(len(wrapper._channel_cache), 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
