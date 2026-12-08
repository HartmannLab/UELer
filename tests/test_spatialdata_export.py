"""Tests for ``ueler.spatialdata_export``: table write-back and the whole-dataset export.

Like ``test_spatialdata_backend``, these need the ``spatialdata`` extra
(Python 3.12+) and are skipped without it.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tests.test_spatialdata_backend import (
    CHANNELS,
    HAVE_SPATIALDATA,
    _real_modules,
    _two_fov_sdata,
)

if HAVE_SPATIALDATA:  # pragma: no branch
    import spatialdata as sd

from ueler.spatialdata_export import safe_name


class SafeNameTests(unittest.TestCase):
    def test_names_spatialdata_accepts(self):
        self.assertEqual(safe_name("cell type (FlowSOM)"), "cell_type_FlowSOM_")
        self.assertEqual(safe_name("__x"), "xx")
        self.assertEqual(safe_name("_index"), "xindex")
        self.assertEqual(safe_name(""), "x")
        taken = {"a"}
        self.assertEqual(safe_name("A", taken), "A_2")
        self.assertEqual(safe_name("a", taken), "a_3")


class _TableViewer:
    """The part of the viewer the exports use, over a real AnnData cell table."""

    def __init__(self, base_folder, source=None, *, frame=None, keys=None):
        from ueler.cell_table import flatten_anndata

        self.base_folder = str(base_folder)
        self.settings_root = None
        self.data_source = source
        self._map_descriptors = {}
        self.frame_index_by_fov = {}
        self.current_frame_index = 0
        self.cell_table_adata = None
        self.cell_table_columns = None
        if source is not None:
            adata, keys = source.cell_table()
            self.cell_table_adata = adata
            self.cell_table, self.cell_table_columns = flatten_anndata(adata)
            self._fov_mode = "bia"
            self.available_fovs = source.list_fovs()
            self.masks_available = source.has_masks
            self.masks_folder = source.masks_folder
        else:
            self.cell_table = frame
        for name, value in (keys or {}).items():
            setattr(self, name, value)

    def get_cell_table_adata(self):
        from ueler.cell_table import dataframe_to_anndata, sync_cell_table_to_obs

        if self.cell_table_adata is not None:
            sync_cell_table_to_obs(self.cell_table_adata, self.cell_table, self.cell_table_columns)
            return self.cell_table_adata
        system = [self.fov_key, self.label_key, self.x_key, self.y_key]
        return dataframe_to_anndata(self.cell_table, None, system_keys=system)


def _save_set(viewer, name, cells, **kwargs):
    from ueler.viewer.cell_set_store import CellSetStore

    store = CellSetStore(viewer.base_folder)
    return store, store.save_set(name, pd.DataFrame(cells), **kwargs)


@unittest.skipUnless(HAVE_SPATIALDATA, "spatialdata is not installed (needs Python 3.12+)")
class WriteBackTests(unittest.TestCase):
    def setUp(self):
        from ueler.spatialdata_backend import SpatialDataSource

        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        sdata, *_ = _two_fov_sdata()
        sdata.write(self.tmp / "s.zarr")
        self.store = self.tmp / "s.zarr"
        self.sdata = sd.read_zarr(self.store)
        self.source = SpatialDataSource(self.sdata, cache_dir=self.tmp / "cache")
        self.viewer = _TableViewer(self.tmp / "ws", self.source)

    def tearDown(self):
        self._tmp.cleanup()

    def test_new_table_next_to_an_untouched_original(self):
        from ueler.spatialdata_export import write_spatialdata_table

        self.viewer.cell_table["cell type"] = ["T", "B", "T", "NK", "T"]
        result = write_spatialdata_table(self.viewer)
        self.assertEqual(result["table"], "table_ueler")
        self.assertEqual(result["columns"], ["cell_type"])
        self.assertEqual(result["renamed"], {"cell_type": "cell type"})

        disk = sd.read_zarr(self.store)
        self.assertEqual(sorted(disk.tables), ["table", "table_ueler"])
        original = disk.tables["table"]
        self.assertEqual(list(original.obs.columns), ["region", "cell_id"])
        written = disk.tables["table_ueler"]
        self.assertEqual(list(written.obs["cell_type"].astype(str)), ["T", "B", "T", "NK", "T"])
        self.assertNotIn("fov", written.obs.columns)  # UELer's own column stays out
        np.testing.assert_array_equal(np.asarray(written.X), np.asarray(original.X))
        self.assertEqual(list(written.obs_names), list(original.obs_names))
        self.assertEqual(written.uns["spatialdata_attrs"]["instance_key"], "cell_id")
        self.assertEqual(json.loads(written.uns["ueler_renamed_columns"]), {"cell_type": "cell type"})

    def test_existing_names_need_overwrite(self):
        from ueler.spatialdata_export import write_spatialdata_table

        write_spatialdata_table(self.viewer)
        with self.assertRaises(FileExistsError):
            write_spatialdata_table(self.viewer)
        with self.assertRaises(FileExistsError):
            write_spatialdata_table(self.viewer, name="table")
        with self.assertRaises(ValueError):
            write_spatialdata_table(self.viewer, name="bad name")

        self.viewer.cell_table["score"] = [1.0, 2.0, 3.0, 4.0, 5.0]
        write_spatialdata_table(self.viewer, name="table", overwrite=True)
        disk = sd.read_zarr(self.store)
        self.assertIn("score", disk.tables["table"].obs.columns)
        self.assertEqual(disk.tables["table"].n_obs, 5)

    def test_table_only_files(self):
        import anndata as ad

        from ueler.spatialdata_export import write_spatialdata_table

        self.viewer.cell_table["cell type"] = "T"
        result = write_spatialdata_table(self.viewer, path=self.tmp / "t.h5ad")
        self.assertIn("cell type", ad.read_h5ad(result["path"]).obs.columns)  # h5ad keeps the name
        write_spatialdata_table(self.viewer, path=self.tmp / "t.zarr", name="annotations")
        self.assertEqual(list(sd.read_zarr(self.tmp / "t.zarr").tables), ["annotations"])
        self.assertEqual(sorted(sd.read_zarr(self.store).tables), ["table"])  # store untouched
        with self.assertRaises(FileExistsError):
            write_spatialdata_table(self.viewer, path=self.tmp / "t.h5ad")
        with self.assertRaises(ValueError):
            write_spatialdata_table(self.viewer, path=self.tmp / "t.csv")

    def test_cell_sets_become_boolean_columns(self):
        from ueler.spatialdata_export import cell_set_columns, write_spatialdata_table

        store, entry = _save_set(
            self.viewer,
            "CD8 T",
            {"fov": ["fovA", "fovB", "fovB"], "mask": "cells", "label": [2, 4, 99]},
            tags=["pilot"],
        )
        store.star(entry["id"], pd.DataFrame({"fov": ["fovA"], "mask": "cells", "label": [2]}))
        frame, meta = cell_set_columns(self.viewer)
        self.assertEqual(list(frame.columns), ["cellset_CD8_T", "cellset_CD8_T_favourites"])
        self.assertEqual(list(frame["cellset_CD8_T"]), [False, True, False, False, True])
        self.assertEqual(list(frame["cellset_CD8_T_favourites"]), [False, True, False, False, False])
        self.assertEqual((meta[0]["cells"], meta[0]["rows"], meta[0]["missing"]), (3, 2, 1))
        self.assertEqual(meta[0]["tags"], ["pilot"])

        write_spatialdata_table(self.viewer)
        written = sd.read_zarr(self.store).tables["table_ueler"]
        self.assertEqual(list(written.obs["cellset_CD8_T"]), [False, True, False, False, True])
        self.assertEqual(json.loads(written.uns["ueler_cell_sets"])[1]["parent"], "CD8 T")

    def test_no_sets_saved_creates_no_folder(self):
        from ueler.spatialdata_export import cell_set_columns

        frame, meta = cell_set_columns(self.viewer)
        self.assertEqual((frame.shape[1], meta), (0, []))
        self.assertFalse((self.tmp / "ws").exists())

    def test_needs_a_spatialdata_viewer(self):
        from ueler.spatialdata_export import write_spatialdata_table

        with self.assertRaises(ValueError):
            write_spatialdata_table(_TableViewer(self.tmp, frame=pd.DataFrame()))


@unittest.skipUnless(HAVE_SPATIALDATA, "spatialdata is not installed (needs Python 3.12+)")
class ExportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        # Real tifffile / dask_image / skimage for the whole test: the fixtures
        # write TIFFs and the export reads them through the folder loader.
        real = _real_modules()
        real.__enter__()
        self.addCleanup(real.__exit__, None, None, None)

    def tearDown(self):
        self._tmp.cleanup()

    def _folder_dataset(self):
        """Two FOVs in UELer's folder layout, a CSV-style cell table and a map."""
        import tifffile

        from ueler.viewer.map_descriptor_loader import MapFOVSpec

        base = self.tmp / "data"
        masks = base / "segmentation"
        masks.mkdir(parents=True)
        rng = np.random.default_rng(0)
        raw = {}
        for fov in ("fov 1", "fov2"):
            (base / fov).mkdir()
            raw[fov] = {}
            for channel in CHANNELS:
                image = rng.integers(0, 4000, size=(96, 128), dtype=np.uint16)
                tifffile.imwrite(base / fov / f"{channel}.tiff", image)
                raw[fov][channel] = image
            lab = np.zeros((96, 128), dtype=np.int32)
            lab[5:15, 5:15], lab[30:50, 40:70] = 1, 2
            tifffile.imwrite(masks / f"{fov}_whole_cell.tiff", lab)
            tifffile.imwrite(masks / f"{fov}_nuclear.tiff", (lab > 0).astype(np.int32) * 7)
        frame = pd.DataFrame(
            {
                "fov": ["fov 1", "fov 1", "fov2", "fov2", "other"],
                "label": [1, 2, 1, 2, 1],
                "X": [10.0, 55.0, 10.0, 55.0, 1.0],
                "Y": [10.0, 40.0, 10.0, 40.0, 1.0],
                "CD3": [1.0, 2.0, 3.0, 4.0, 5.0],
                "cluster (heatmap)": ["a", "b", "a", None, "b"],
            }
        )
        viewer = _TableViewer(
            base,
            frame=frame,
            keys={"fov_key": "fov", "label_key": "label", "x_key": "X", "y_key": "Y", "mask_key": "whole_cell"},
        )
        viewer._fov_mode = "folder"
        viewer.available_fovs = ["fov 1", "fov2"]
        viewer.masks_available = True
        viewer.masks_folder = str(masks)
        viewer._map_descriptors = {
            "slide1": SimpleNamespace(
                fovs=(MapFOVSpec("fov2", "slide1", (1000.0, 500.0), (128, 96), 64.0, {}),)
            )
        }
        return viewer, raw

    def test_folder_round_trip(self):
        from ueler.spatialdata_backend import SpatialDataSource
        from ueler.spatialdata_export import export_spatialdata

        viewer, raw = self._folder_dataset()
        _save_set(viewer, "picked", {"fov": ["fov2"], "mask": "whole_cell", "label": [2]})
        result = export_spatialdata(viewer, self.tmp / "out.zarr", chunk=64)
        self.assertEqual(result["images"], ["fov_1", "fov2"])
        self.assertEqual(
            sorted(result["labels"]),
            ["fov2_nuclear", "fov2_whole_cell", "fov_1_nuclear", "fov_1_whole_cell"],
        )
        self.assertEqual(result["table_rows"], 4)
        self.assertEqual(result["notes"], {"rows_outside_exported_fovs": 1})

        sdata = sd.read_zarr(self.tmp / "out.zarr")
        image = sdata.images["fov_1"]
        self.assertEqual(list(image.children), ["scale0", "scale1"])  # pyramid down to ~chunk
        level0 = image["scale0"]["image"]
        self.assertEqual(list(level0.coords["c"].values), sorted(CHANNELS))  # folder order
        self.assertEqual(level0.dtype, np.uint16)
        np.testing.assert_array_equal(level0.sel(c="CD3").data.compute(), raw["fov 1"]["CD3"])

        from spatialdata.transformations import get_transformation

        moved = get_transformation(sdata.images["fov2"], to_coordinate_system="slide1")
        corner = moved.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")) @ [0, 0, 1]
        np.testing.assert_allclose(corner[:2], [1000 - 32, 500 - 24])  # 0.5 µm/px, 128 x 96 px
        self.assertNotIn("slide1", get_transformation(sdata.images["fov_1"], get_all=True))

        table = sdata.tables["table"]
        self.assertEqual(table.uns["spatialdata_attrs"]["region_key"], "region")
        self.assertEqual(sorted(table.obs["region"].unique()), ["fov2_whole_cell", "fov_1_whole_cell"])
        self.assertEqual(list(table.obs["cellset_picked"]), [False, False, False, True])
        self.assertIn("cluster_heatmap_", table.obs.columns)
        self.assertEqual(json.loads(table.uns["ueler_fov_names"]), {"fov_1": "fov 1", "fov2": "fov2"})
        self.assertEqual(list(table.obs["fov"]), ["fov_1", "fov_1", "fov2", "fov2"])  # follows the elements
        np.testing.assert_allclose(table.obsm["spatial"][1], [55.0, 40.0])

        # Reopen it the way run_viewer_spatialdata does: same FOVs, masks and keys.
        source = SpatialDataSource(sdata, cache_dir=self.tmp / "cache")
        self.assertEqual(sorted(source.list_fovs()), ["fov2", "fov_1"])
        self.assertEqual(sorted(source.mask_layers()), ["nuclear", "whole_cell"])
        adata, keys = source.cell_table()
        self.assertEqual(keys["fov_key"], "fov")  # the exported column, reused
        self.assertEqual((keys["label_key"], keys["mask_key"]), ("label", "whole_cell"))
        self.assertIsNone(source.fov_column)
        with _real_modules():
            source.prefetch_masks("fov2")
            import tifffile

            mask = tifffile.imread(Path(source.masks_folder) / "fov2_whole_cell.tiff")
        self.assertEqual(set(np.unique(mask)), {0, 1, 2})

    def test_restrictions_and_refusals(self):
        from ueler.spatialdata_export import export_spatialdata

        viewer, _ = self._folder_dataset()
        with _real_modules():
            result = export_spatialdata(
                viewer, self.tmp / "one.zarr", fovs=["fov2"], channels=["CD3"], masks=False
            )
        sdata = sd.read_zarr(self.tmp / "one.zarr")
        self.assertEqual(list(sdata.images), ["fov2"])
        self.assertEqual(list(sdata.labels), [])
        self.assertEqual(list(sdata.images["fov2"].coords["c"].values), ["CD3"])
        self.assertNotIn("spatialdata_attrs", sdata.tables["table"].uns)  # no labels to annotate
        self.assertEqual(result["table_rows"], 2)
        with self.assertRaises(FileExistsError):
            export_spatialdata(viewer, self.tmp / "one.zarr")
        with self.assertRaises(KeyError):
            export_spatialdata(viewer, self.tmp / "x.zarr", fovs=["nope"])

    def test_mismatched_mask_is_skipped(self):
        import tifffile

        from ueler.spatialdata_export import export_spatialdata

        viewer, _ = self._folder_dataset()
        tifffile.imwrite(Path(viewer.masks_folder) / "fov2_small.tiff", np.ones((10, 10), np.int32))
        with _real_modules():
            result = export_spatialdata(viewer, self.tmp / "out.zarr", cell_table=False)
        self.assertIn("fov2_small", result["skipped"])
        self.assertEqual(len(sd.read_zarr(self.tmp / "out.zarr").tables), 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
