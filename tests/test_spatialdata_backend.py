"""Tests for ``ueler.spatialdata_backend``: SpatialData stores and plain OME-Zarr images.

The fixtures are built with SpatialData's own models, so the tests need the
``spatialdata`` extra (Python 3.12+); without it the whole module is skipped.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import contextlib
import sys
import types
from unittest import mock

_STUBBED_ROOTS = {"skimage", "dask", "dask_image", "tifffile", "matplotlib", "cv2"}
#: Real modules imported while the bootstrap stubs were lifted; see _real_modules().
_REAL_MODULES: dict = {}


def _import_spatialdata():
    """Import spatialdata with the test bootstrap's stub modules lifted.

    ``tests/bootstrap.py`` replaces modules such as ``skimage`` with lightweight
    stubs, which spatialdata cannot import. The stubs are moved aside for the
    import and put back afterwards, so the other tests keep seeing them.
    """
    stubs = {
        name: module
        for name, module in list(sys.modules.items())
        if name.split(".")[0] in _STUBBED_ROOTS
        # Every real module under these roots is a file; a stub (a bare module,
        # a stub package with __path__, or a MagicMock) is not.
        and not isinstance(getattr(module, "__file__", None), str)
    }
    for name in stubs:
        del sys.modules[name]
    try:
        import spatialdata  # noqa: F401
        import spatialdata.models  # noqa: F401
        import spatialdata.transformations  # noqa: F401
        import tifffile  # noqa: F401
        import dask_image.imread  # noqa: F401

        _REAL_MODULES.update(
            {
                name: module
                for name, module in sys.modules.items()
                if name.split(".")[0] in _STUBBED_ROOTS and getattr(module, "__file__", None)
            }
        )
    finally:
        for name, module in stubs.items():
            sys.modules[name] = module


@contextlib.contextmanager
def _real_modules():
    """Put the real file-reading modules in ``sys.modules`` for one test.

    Only the stubbed entries are swapped and put back. ``mock.patch.dict``
    would also drop every module imported during the test, and a later import
    of one of those would build a second copy whose classes no longer match.
    """
    previous = {name: sys.modules.get(name) for name in _REAL_MODULES}
    sys.modules.update(_REAL_MODULES)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


try:  # pragma: no cover - depends on the environment
    _import_spatialdata()
    import anndata as ad
    import pandas as pd
    import spatialdata as sd
    from spatialdata.models import Image2DModel, Image3DModel, Labels2DModel, TableModel
    from spatialdata.transformations import Scale, Translation

    HAVE_SPATIALDATA = True
except Exception:  # pragma: no cover
    HAVE_SPATIALDATA = False

CHANNELS = ["DAPI", "CD3", "CD8"]


def _image(seed: int, shape=(3, 128, 160), scale_factors=None):
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 4000, size=shape, dtype=np.uint16)
    kwargs = {"scale_factors": scale_factors} if scale_factors else {}
    return data, Image2DModel.parse(data, dims=("c", "y", "x"), c_coords=CHANNELS, **kwargs)


def _labels(shape=(128, 160)):
    lab = np.zeros(shape, dtype=np.int32)
    lab[10:20, 10:20] = 1
    lab[40:60, 50:80] = 2
    lab[90:100, 100:140] = 3
    return lab


def _table(regions_and_ids):
    regions = [r for r, _ in regions_and_ids]
    ids = [i for _, i in regions_and_ids]
    obs = pd.DataFrame(
        {"region": pd.Categorical(regions), "cell_id": np.array(ids, dtype=np.int64)},
        index=[f"cell{i}" for i in range(len(ids))],
    )
    adata = ad.AnnData(
        X=np.arange(len(ids) * 3, dtype=float).reshape(len(ids), 3),
        obs=obs,
        var=pd.DataFrame(index=CHANNELS),
    )
    adata.obsm["spatial"] = np.column_stack([np.arange(len(ids)) + 0.5, np.arange(len(ids)) + 1.5])
    return TableModel.parse(
        adata, region=sorted(set(regions)), region_key="region", instance_key="cell_id"
    )


def _two_fov_sdata():
    raw_a, img_a = _image(0, scale_factors=[2, 2])
    raw_b, img_b = _image(1)
    lab = _labels()
    sdata = sd.SpatialData(
        images={"fovA": img_a, "fovB": img_b},
        labels={
            "fovA_cells": Labels2DModel.parse(lab, dims=("y", "x")),
            "fovB_cells": Labels2DModel.parse(lab * 2, dims=("y", "x")),
        },
        tables={
            "table": _table(
                [("fovA_cells", 1), ("fovA_cells", 2), ("fovA_cells", 3), ("fovB_cells", 2), ("fovB_cells", 4)]
            )
        },
    )
    return sdata, raw_a, raw_b, lab


@unittest.skipUnless(HAVE_SPATIALDATA, "spatialdata is not installed (needs Python 3.12+)")
class ZarrFovWrapperTests(unittest.TestCase):
    def setUp(self):
        from ueler.spatialdata_backend import ZarrFovWrapper, _xarray_levels

        self.ZarrFovWrapper = ZarrFovWrapper
        self.raw, element = _image(0, scale_factors=[2, 2])
        self.levels, self.dims, self.channels = _xarray_levels(element)

    def test_is_an_ome_wrapper_with_channel_names(self):
        from ueler.data_loader import OMEFovWrapper

        wrapper = self.ZarrFovWrapper(self.levels, self.dims, self.channels, 1, name="fovA")
        self.assertIsInstance(wrapper, OMEFovWrapper)
        self.assertEqual(wrapper.get_channel_names(), CHANNELS)
        self.assertEqual(wrapper.shape, (128, 160))
        self.assertEqual([s["scale"] for s in wrapper._level_specs], [1, 2, 4])
        self.assertIn("CD3", wrapper)

    def test_full_resolution_slice_matches_the_source(self):
        wrapper = self.ZarrFovWrapper(self.levels, self.dims, self.channels, 1)
        np.testing.assert_array_equal(np.asarray(wrapper["CD3"]), self.raw[1])

    def test_downsample_uses_the_pyramid_level(self):
        wrapper = self.ZarrFovWrapper(self.levels, self.dims, self.channels, 1)
        wrapper.set_downsample_factor(2)
        level, residual = wrapper._select_level(2)
        self.assertEqual((level["scale"], residual), (2, 1))
        self.assertEqual(np.asarray(wrapper["DAPI"]).shape, (64, 80))
        wrapper.set_downsample_factor(8)
        level, residual = wrapper._select_level(8)
        self.assertEqual((level["scale"], residual), (4, 2))
        self.assertEqual(np.asarray(wrapper["DAPI"]).shape, (16, 20))

    def test_nothing_is_computed_before_a_slice_is_used(self):
        wrapper = self.ZarrFovWrapper(self.levels, self.dims, self.channels, 1)
        self.assertTrue(hasattr(wrapper["CD8"], "dask"))

    def test_single_level_and_no_channel_axis(self):
        data = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30)
        wrapper = self.ZarrFovWrapper([data], ("y", "x"), None, 1, name="plain")
        self.assertEqual(wrapper.get_channel_names(), ["Channel_0"])
        np.testing.assert_array_equal(np.asarray(wrapper["Channel_0"]), data)

    def test_mismatched_and_duplicate_names(self):
        wrapper = self.ZarrFovWrapper(self.levels, self.dims, ["a", "b"], 1)
        self.assertEqual(wrapper.get_channel_names(), ["Channel_0", "Channel_1", "Channel_2"])
        wrapper = self.ZarrFovWrapper(self.levels, self.dims, ["a", "a", "b"], 1)
        self.assertEqual(wrapper.get_channel_names(), ["a", "a_1", "b"])

    def test_z_stack_uses_the_frame_index(self):
        from ueler.spatialdata_backend import _xarray_levels

        data = np.stack([np.full((2, 16, 16), z, dtype=np.uint8) for z in range(4)], axis=1)  # c, z, y, x
        element = Image3DModel.parse(data, dims=("c", "z", "y", "x"), c_coords=["a", "b"])
        levels, dims, channels = _xarray_levels(element)
        wrapper = self.ZarrFovWrapper(levels, dims, channels, 1)
        self.assertEqual((wrapper.frame_axis, wrapper.frame_count), ("Z", 4))
        wrapper.set_frame_index(3)
        self.assertEqual(int(np.asarray(wrapper["b"])[0, 0]), 3)


@unittest.skipUnless(HAVE_SPATIALDATA, "spatialdata is not installed (needs Python 3.12+)")
class SpatialDataSourceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sdata, self.raw_a, self.raw_b, self.lab = _two_fov_sdata()

    def tearDown(self):
        self._tmp.cleanup()

    def _source(self, sdata=None, **kwargs):
        from ueler.spatialdata_backend import SpatialDataSource

        return SpatialDataSource(sdata or self.sdata, cache_dir=self.tmp / "cache", **kwargs)

    def test_fovs_masks_and_layer_names(self):
        source = self._source()
        self.assertEqual(source.list_fovs(), ["fovA", "fovB"])
        self.assertTrue(source.has_masks)
        self.assertEqual(source.mask_layers(), ["cells"])
        self.assertEqual(source.label_map["fovB_cells"][:2], ("fovB", "cells"))
        self.assertEqual(source.table_name, "table")

    def test_layer_names_drop_the_shared_prefix(self):
        from ueler.spatialdata_backend import _layer_name

        self.assertEqual(_layer_name("fovA_cells", "fovA"), "cells")
        self.assertEqual(_layer_name("point16_labels", "point16_image"), "labels")
        self.assertEqual(_layer_name("fovA", "fovA"), "labels")
        self.assertEqual(_layer_name("nuclei", "fovA"), "nuclei")
        self.assertEqual(_layer_name("fovA_x_cells", "fovA_x"), "cells")

    def test_open_fov_serves_the_image(self):
        source = self._source()
        wrapper = source.open_fov("fovB", 1)
        np.testing.assert_array_equal(np.asarray(wrapper["CD8"]), self.raw_b[2])

    def test_prefetch_writes_masks_the_folder_loader_reads(self):
        from ueler.data_loader import load_masks_for_fov

        source = self._source()
        with _real_modules():
            source.prefetch_masks("fovB")
            masks = load_masks_for_fov("fovB", source.masks_folder, set())
        self.assertTrue((Path(source.masks_folder) / "fovB_cells.tiff").exists())
        self.assertFalse((Path(source.masks_folder) / "fovA_cells.tiff").exists())
        self.assertEqual(list(masks), ["cells"])
        np.testing.assert_array_equal(np.asarray(masks["cells"]), self.lab * 2)

    def test_cell_table_maps_regions_to_fovs(self):
        source = self._source()
        adata, keys = source.cell_table()
        self.assertEqual(list(adata.obs["fov"].astype(str)), ["fovA", "fovA", "fovA", "fovB", "fovB"])
        self.assertEqual(
            keys,
            {"fov_key": "fov", "label_key": "cell_id", "mask_key": "cells", "x_key": "spatial1", "y_key": "spatial2"},
        )
        # The stored table is left as it was, and X is shared rather than copied.
        self.assertNotIn("fov", self.sdata.tables["table"].obs.columns)
        self.assertIs(adata.X, self.sdata.tables["table"].X)

    def test_cell_table_flattens_for_the_viewer(self):
        from ueler.cell_table import flatten_anndata

        adata, keys = self._source().cell_table()
        frame, _ = flatten_anndata(adata)
        for key in ("fov_key", "label_key", "x_key", "y_key"):
            self.assertIn(keys[key], frame.columns)
        self.assertIn("CD3", frame.columns)

    def test_existing_fov_column_is_not_overwritten(self):
        self.sdata.tables["table"].obs["fov"] = "something else"
        adata, keys = self._source().cell_table()
        self.assertEqual(keys["fov_key"], "ueler_fov")
        self.assertEqual(set(adata.obs["fov"]), {"something else"})

    def test_translated_label_is_skipped_not_misaligned(self):
        lab = Labels2DModel.parse(
            self.lab, dims=("y", "x"), transformations={"global": Translation([5, 0], axes=("x", "y"))}
        )
        self.sdata.labels["fovA_shifted"] = lab
        source = self._source()
        self.assertNotIn("fovA_shifted", source.label_map)
        self.assertIn("translated", source.skipped["fovA_shifted"])

    def test_lower_resolution_label_is_resampled_to_the_image(self):
        small = self.lab[::2, ::2]
        self.sdata.labels["fovA_coarse"] = Labels2DModel.parse(
            small, dims=("y", "x"), transformations={"global": Scale([2, 2], axes=("y", "x"))}
        )
        source = self._source()
        self.assertEqual(source.label_map["fovA_coarse"][2], (2.0, 2.0))
        with _real_modules():
            source.prefetch_masks("fovA")
            import tifffile

            written = tifffile.imread(Path(source.masks_folder) / "fovA_coarse.tiff")
        self.assertEqual(written.shape, self.lab.shape)
        np.testing.assert_array_equal(written[::2, ::2], small)

    def test_unmatched_label_is_skipped(self):
        self.sdata.labels["other"] = Labels2DModel.parse(np.zeros((7, 9), dtype=np.int32), dims=("y", "x"))
        source = self._source()
        self.assertIn("other", source.skipped)

    def test_image_elements_restricts_fovs(self):
        source = self._source(image_elements=["fovB"])
        self.assertEqual(source.list_fovs(), ["fovB"])
        self.assertEqual({fov for fov, _, _ in source.label_map.values()}, {"fovB"})
        with self.assertRaises(KeyError):
            self._source(image_elements=["nope"])

    def test_reads_a_written_store(self):
        from ueler.spatialdata_backend import SpatialDataSource, open_spatialdata

        path = self.tmp / "store.zarr"
        self.sdata.write(path)
        source = SpatialDataSource(open_spatialdata(path), cache_dir=self.tmp / "cache")
        self.assertEqual(source.list_fovs(), ["fovA", "fovB"])
        wrapper = source.open_fov("fovA", 2)
        self.assertEqual(np.asarray(wrapper["CD3"]).shape, (64, 80))
        np.testing.assert_array_equal(np.asarray(source.open_fov("fovA", 1)["CD3"]), self.raw_a[1])


@unittest.skipUnless(HAVE_SPATIALDATA, "spatialdata is not installed (needs Python 3.12+)")
class OMEZarrTests(unittest.TestCase):
    def test_plain_ome_zarr_image(self):
        from ueler.spatialdata_backend import OMEZarrDataSource, is_ome_zarr

        raw, element = _image(3, scale_factors=[2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.zarr"
            sd.SpatialData(images={"sample1": element}).write(path)
            image_group = path / "images" / "sample1"
            self.assertTrue(is_ome_zarr(image_group))
            self.assertFalse(is_ome_zarr(Path(tmp)))
            source = OMEZarrDataSource(image_group, cache_dir=Path(tmp) / "cache")
            self.assertEqual(source.list_fovs(), ["sample1"])
            self.assertFalse(source.has_masks)
            wrapper = source.open_fov("sample1", 1)
            self.assertEqual(wrapper.get_channel_names(), CHANNELS)
            np.testing.assert_array_equal(np.asarray(wrapper["CD8"]), raw[2])
            self.assertEqual(len(wrapper._level_specs), 2)


class _FakeViewer:
    def __init__(self, base_folder, *, data_source=None, **kwargs):
        self.base_folder = base_folder
        self.data_source = data_source
        self.kwargs = kwargs
        self.tables = []
        self.ui_component = types.SimpleNamespace(
            **{k: types.SimpleNamespace(value=None) for k in ("fov_key", "label_key", "mask_key", "x_key", "y_key")}
        )

    def set_cell_table(self, table, **kwargs):
        self.tables.append((table, kwargs))


@unittest.skipUnless(HAVE_SPATIALDATA, "spatialdata is not installed (needs Python 3.12+)")
class RunViewerSpatialDataTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sdata, *_ = _two_fov_sdata()

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, source, **kwargs):
        from ueler.runner import run_viewer_spatialdata

        return run_viewer_spatialdata(
            source,
            local_dir=self.tmp / "ws",
            auto_display=False,
            after_plugins=False,
            viewer_factory=_FakeViewer,
            **kwargs,
        )

    def test_in_memory_object_attaches_table_and_keys(self):
        from ueler.spatialdata_backend import SpatialDataSource

        viewer = self._run(self.sdata, layer=None)
        self.assertIsInstance(viewer.data_source, SpatialDataSource)
        self.assertEqual(len(viewer.tables), 1)
        self.assertEqual(viewer.fov_key, "fov")
        self.assertEqual(viewer.ui_component.label_key.value, "cell_id")
        self.assertEqual(viewer.mask_key, "cells")
        self.assertEqual(Path(viewer.base_folder), self.tmp / "ws")

    def test_cell_table_false_opens_images_only(self):
        viewer = self._run(self.sdata, cell_table=False)
        self.assertEqual(viewer.tables, [])

    def test_zip_store_is_extracted_once(self):
        import shutil

        self.sdata.write(self.tmp / "s.zarr")
        archive = shutil.make_archive(str(self.tmp / "arch"), "zip", self.tmp, "s.zarr")
        viewer = self._run(archive)
        self.assertEqual(viewer.data_source.list_fovs(), ["fovA", "fovB"])
        marker = self.tmp / "ws" / "cache" / "extracted" / "arch" / ".ueler_extracted"
        self.assertTrue(marker.exists())

    def test_missing_path_and_no_images(self):
        with self.assertRaises(FileNotFoundError):
            self._run(str(self.tmp / "missing.zarr"))
        with self.assertRaises(ValueError):
            self._run(sd.SpatialData(tables={"t": self.sdata.tables["table"]}))

    def test_default_workspace_separates_same_named_stores(self):
        from ueler.runner import _spatialdata_workspace

        with mock.patch.object(Path, "home", return_value=self.tmp):
            one = _spatialdata_workspace(str(self.tmp / "a" / "data.zarr"), None)
            two = _spatialdata_workspace(str(self.tmp / "b" / "data.zarr"), None)
        self.assertNotEqual(one, two)
        self.assertTrue(one.name.startswith("data-"))


class ImportWithoutSpatialDataTests(unittest.TestCase):
    def test_module_imports_and_names_the_extra(self):
        import ueler.spatialdata_backend as backend

        self.assertIn("ueler-viewer[spatialdata]", backend._INSTALL_HINT)
        self.assertFalse(backend.is_spatialdata(object()))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
