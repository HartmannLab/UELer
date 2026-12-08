"""Tests for ``ueler.pixel_clustering``.

The preprocessing, grouping and storage tests need only NumPy and SciPy. The
pipeline tests run with a small stand-in SOM, so they need no pyFlowSOM; the
tests that check the method's result with the real SOM are skipped without it.
"""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ueler import pixel_clustering as pc


def _real_module(name):
    """Import the real *name* even when the test bootstrap has put a stub in its place."""
    current = sys.modules.get(name)
    if current is not None and getattr(current, "__file__", None):
        return current
    sys.modules.pop(name, None)
    try:
        import importlib

        return importlib.import_module(name)
    except Exception:  # pragma: no cover - depends on the environment
        return None
    finally:
        if current is not None:
            sys.modules[name] = current
        else:
            sys.modules.pop(name, None)


_TIFFFILE = _real_module("tifffile")


def _have_real_scipy() -> bool:
    try:
        from scipy import ndimage  # noqa: F401
        from scipy.cluster.hierarchy import fcluster  # noqa: F401
    except Exception:
        return False
    return True


try:  # pragma: no cover - depends on the environment
    import pyFlowSOM  # noqa: F401

    HAVE_PYFLOWSOM = True
except Exception:  # pragma: no cover
    HAVE_PYFLOWSOM = False

HAVE_SCIPY = _have_real_scipy()


@contextlib.contextmanager
def _with_tifffile():
    previous = sys.modules.get("tifffile")
    sys.modules["tifffile"] = _TIFFFILE
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop("tifffile", None)
        else:
            sys.modules["tifffile"] = previous


def _fake_som(data, xdim=10, ydim=10, rlen=1, alpha_range=(0.05, 0.01), seed=42, **_):
    """Stand-in for ``pyFlowSOM.som``: nodes picked from the data."""
    rng = np.random.default_rng(seed)
    n_nodes = xdim * ydim
    return np.array(data[rng.choice(data.shape[0], n_nodes, replace=False)], dtype=np.float64)


def _fake_map(nodes, data, distf=2):
    """Stand-in for ``pyFlowSOM.map_data_to_nodes``: nearest node, 1-based."""
    distances = ((data[:, None, :] - nodes[None, :, :]) ** 2).sum(axis=2)
    nearest = distances.argmin(axis=1)
    return (nearest + 1).astype(np.int32), np.sqrt(distances[np.arange(len(data)), nearest])


def _fake_pyflowsom():
    return mock.patch.object(pc, "_require_pyflowsom", return_value=(_fake_som, _fake_map))


def _three_regions(height=120, width=180, seed=0, empty_rows=10):
    """Channel A marks the left third, B the middle, C the right; the top rows are empty."""
    rng = np.random.default_rng(seed)
    image = rng.gamma(1.0, 0.2, (3, height, width)).astype(np.float32)
    third = width // 3
    for channel in range(3):
        image[channel][:, channel * third:(channel + 1) * third] += 5.0
    image[:, :empty_rows, :] = 0.0
    return image


def _opener(images):
    def opener(fov):
        image = images[fov]
        return [image[c] for c in range(image.shape[0])], lambda: None

    return opener


def _whole_fov(arrays, shape, params, stats):
    """Concatenate the tiles back into ``(keep, rows)`` in row-major pixel order."""
    height, width = shape
    keep_image = np.zeros((height, width), dtype=bool)
    rows_image = np.zeros((height, width, len(arrays)), dtype=np.float64)
    for ys, xs, keep, rows in pc._blocks(arrays, shape, params, stats):
        tile_keep = keep.reshape(ys.stop - ys.start, xs.stop - xs.start)
        keep_image[ys, xs] = tile_keep
        tile_rows = np.zeros((tile_keep.size, len(arrays)))
        tile_rows[keep] = rows
        rows_image[ys, xs] = tile_rows.reshape(tile_keep.shape + (len(arrays),))
    return keep_image, rows_image


class ParamsTests(unittest.TestCase):
    def test_defaults_are_pixies(self):
        params = pc.PixelClusterParams(channels=["A", "B"])
        self.assertEqual(params.channels, ("A", "B"))
        self.assertEqual((params.blur_sigma, params.channel_quantile, params.threshold_quantile), (2.0, 0.99, 0.05))
        self.assertEqual((params.post_quantile, params.subset_fraction), (0.999, 0.1))
        self.assertEqual((params.xdim, params.ydim, params.rlen), (10, 10, 1))
        self.assertEqual((params.alpha_start, params.alpha_end, params.seed), (0.05, 0.01, 42))
        self.assertEqual(params.n_nodes, 100)
        # ndimage.gaussian_filter reaches int(4 * sigma + 0.5) pixels.
        self.assertEqual(params.halo, 8)
        self.assertEqual(pc.PixelClusterParams(channels=["A"], blur_sigma=0).halo, 0)

    def test_invalid_settings_are_refused(self):
        with self.assertRaises(ValueError):
            pc.PixelClusterParams(channels=[])
        with self.assertRaises(ValueError):
            pc.PixelClusterParams(channels=["A", "A"])
        with self.assertRaises(ValueError):
            pc.PixelClusterParams(channels=["A"], channel_quantile=1.5)
        with self.assertRaises(ValueError):
            pc.PixelClusterParams(channels=["A"], subset_fraction=0)
        with self.assertRaises(ValueError):
            pc.PixelClusterParams(channels=["A"], blur_sigma=-1)


@unittest.skipUnless(HAVE_SCIPY, "needs scipy")
class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        image = rng.gamma(0.8, 1.0, (3, 70, 95)).astype(np.float32)
        image[:, rng.random((70, 95)) < 0.2] = 0.0  # scattered empty pixels
        image[1, :, :30] = 0.0  # a channel that is empty in part of the FOV
        self.image = image
        self.arrays = [image[c] for c in range(3)]

    def test_tiles_give_the_same_result_as_the_whole_image(self):
        whole = pc.PixelClusterParams(channels=["a", "b", "c"], tile_size=4096)
        tiled = pc.PixelClusterParams(channels=["a", "b", "c"], tile_size=16)
        stats = pc.compute_statistics(["f"], _opener({"f": self.image}), whole)
        keep_whole, rows_whole = _whole_fov(self.arrays, (70, 95), whole, stats)
        keep_tiled, rows_tiled = _whole_fov(self.arrays, (70, 95), tiled, stats)
        np.testing.assert_array_equal(keep_tiled, keep_whole)
        np.testing.assert_allclose(rows_tiled, rows_whole, rtol=1e-5, atol=1e-7)

    def test_tiled_statistics_match_whole_image_statistics(self):
        whole = pc.PixelClusterParams(channels=["a", "b", "c"], tile_size=4096)
        tiled = pc.PixelClusterParams(channels=["a", "b", "c"], tile_size=16)
        first = pc.compute_statistics(["f"], _opener({"f": self.image}), whole)
        second = pc.compute_statistics(["f"], _opener({"f": self.image}), tiled)
        np.testing.assert_allclose(second.channel_norm, first.channel_norm)
        self.assertAlmostEqual(second.pixel_threshold, first.pixel_threshold, places=5)

    def test_matches_a_direct_implementation_of_the_pixie_steps(self):
        from scipy import ndimage

        rng = np.random.default_rng(5)
        second = rng.gamma(1.5, 2.0, (3, 40, 50)).astype(np.float32)
        images = {"f1": self.image, "f2": second}
        params = pc.PixelClusterParams(channels=["a", "b", "c"], tile_size=24, subset_fraction=1.0)
        stats = pc.compute_statistics(["f1", "f2"], _opener(images), params)

        # Step 1: 99th percentile of the non-zero pixels, per FOV, averaged.
        expected_norm = np.mean(
            [[np.quantile(img[c][img[c] > 0], 0.99) for c in range(3)] for img in images.values()], axis=0
        )
        np.testing.assert_allclose(stats.channel_norm, expected_norm, rtol=1e-6)
        # Step 2: 5th percentile of the scaled, unblurred channel sum, per FOV, averaged.
        expected_threshold = np.mean(
            [np.quantile((img / expected_norm[:, None, None]).sum(axis=0), 0.05) for img in images.values()]
        )
        self.assertAlmostEqual(stats.pixel_threshold, expected_threshold, places=5)

        # Steps 3-4 and row normalisation, on the whole image.
        rows_all = []
        for fov, img in images.items():
            scaled = img / expected_norm[:, None, None].astype(np.float32)
            blurred = np.stack([ndimage.gaussian_filter(scaled[c], sigma=2) for c in range(3)])
            flat = blurred.reshape(3, -1).T
            summed = flat.sum(axis=1)
            keep = (summed > stats.pixel_threshold) & np.any(flat != 0, axis=1)
            expected_rows = flat[keep] / summed[keep, None]
            arrays = [img[c] for c in range(3)]
            keep_image, rows_image = _whole_fov(arrays, img.shape[1:], params, stats)
            np.testing.assert_array_equal(keep_image.ravel(), keep)
            np.testing.assert_allclose(rows_image.reshape(-1, 3)[keep], expected_rows, rtol=1e-5, atol=1e-7)
            rows_all.append(expected_rows)

        # Step 5: 99.9th percentile of the non-zero row-normalised values, per FOV, averaged.
        _, post_norm = pc.draw_sample(["f1", "f2"], _opener(images), params, stats)
        expected_post = np.mean(
            [[np.quantile(rows[:, c][rows[:, c] != 0], 0.999) for c in range(3)] for rows in rows_all], axis=0
        )
        np.testing.assert_allclose(post_norm, expected_post, rtol=1e-5)

    def test_a_channel_that_is_always_zero_does_not_divide_by_zero(self):
        image = self.image.copy()
        image[2] = 0.0
        params = pc.PixelClusterParams(channels=["a", "b", "c"])
        stats = pc.compute_statistics(["f"], _opener({"f": image}), params)
        self.assertEqual(stats.channel_norm[2], 1.0)
        self.assertTrue(np.all(np.isfinite(stats.channel_norm)))

    def test_channels_of_different_sizes_are_refused(self):
        arrays = [np.ones((10, 10)), np.ones((10, 12))]
        params = pc.PixelClusterParams(channels=["a", "b"])
        with self.assertRaises(ValueError):
            pc.compute_statistics(["f"], lambda fov: (arrays, lambda: None), params)


@unittest.skipUnless(HAVE_SCIPY, "needs scipy")
class MetaclusterTests(unittest.TestCase):
    def test_classes_are_numbered_by_size_and_unused_nodes_get_none(self):
        # Node 0 is the "dropped" slot; nodes 1-2 look alike, 3-4 look alike, 5 is unused.
        sums = np.array([[0, 0], [10, 1], [11, 1], [1, 30], [1, 33], [0, 0]], dtype=float)
        counts = np.array([0, 10, 10, 30, 30, 0])
        lut = pc.metacluster(sums, counts, n_classes=2)
        self.assertEqual(lut[0], 0)
        self.assertEqual(lut[5], 0)
        self.assertEqual(lut[1], lut[2])
        self.assertEqual(lut[3], lut[4])
        # Nodes 3-4 hold 60 pixels, nodes 1-2 hold 20: the larger class is class 1.
        self.assertEqual(int(lut[3]), 1)
        self.assertEqual(int(lut[1]), 2)
        means, class_counts = pc.class_profiles(sums, counts, lut)
        self.assertEqual(class_counts.tolist(), [60, 20])
        np.testing.assert_allclose(means[0], [2 / 60, 63 / 60])

    def test_nearest_nodes_matches_a_brute_force_search(self):
        rng = np.random.default_rng(7)
        nodes = rng.random((16, 5))
        data = rng.random((3000, 5))
        expected, _ = _fake_map(nodes, data)
        np.testing.assert_array_equal(pc.nearest_nodes(nodes, data, chunk=700), expected)

    def test_more_classes_than_nodes_keeps_every_node_apart(self):
        sums = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
        counts = np.array([0, 1, 2])
        lut = pc.metacluster(sums, counts, n_classes=20)
        self.assertEqual(sorted(lut[1:].tolist()), [1, 2])


@unittest.skipUnless(HAVE_SCIPY and _TIFFFILE is not None, "needs scipy and tifffile")
class PipelineTests(unittest.TestCase):
    """The whole run with a stand-in SOM, so these need no pyFlowSOM."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = {"fovA": _three_regions(), "fovB": _three_regions(90, 150, seed=1)}
        self.params = pc.PixelClusterParams(channels=["A", "B", "C"], tile_size=40, xdim=4, ydim=4)
        tifffile = _with_tifffile()
        tifffile.__enter__()
        self.addCleanup(tifffile.__exit__, None, None, None)

    def _run(self, **kwargs):
        with _fake_pyflowsom():
            return pc.cluster_pixels(
                list(self.images), _opener(self.images), self.params, n_classes=3, out_dir=self.root, **kwargs
            )

    def test_files_are_written_where_the_annotation_layer_reads(self):
        result = self._run(name="tissue")
        for fov, image in self.images.items():
            class_path = self.root / f"{fov}_tissue.tiff"
            node_path = self.root / "tissue" / "nodes" / f"{fov}.tiff"
            self.assertTrue(class_path.exists())
            self.assertTrue(node_path.exists())
            classes = _TIFFFILE.imread(class_path)
            nodes = _TIFFFILE.imread(node_path)
            self.assertEqual(classes.shape, image.shape[1:])
            self.assertEqual(classes.dtype, np.uint16)
            np.testing.assert_array_equal(classes, result.lut[nodes])
        model = json.loads((self.root / "tissue" / "model.json").read_text())
        self.assertEqual(model["params"]["channels"], ["A", "B", "C"])
        self.assertEqual(model["fovs"], ["fovA", "fovB"])
        self.assertEqual(len(model["nodes"]), 16)
        self.assertEqual(len(model["lut"]), 17)

    def test_dropped_pixels_are_zero_in_node_and_class_images(self):
        result = self._run()
        for fov in self.images:
            # Rows 0-9 are empty; the blur (sigma 2, reach 8) lifts rows 2-9, as in Pixie.
            self.assertTrue(np.all(result.node_image(fov)[:2] == 0))
            self.assertTrue(np.all(result.class_image(fov)[:2] == 0))
            self.assertTrue(np.all(result.node_image(fov)[20:] > 0))
        self.assertEqual(int(result.node_counts[0]), 0)
        total_kept = sum(int((result.node_image(f) > 0).sum()) for f in self.images)
        self.assertEqual(int(result.node_counts.sum()), total_kept)

    def test_regrouping_rewrites_the_classes_and_leaves_the_nodes(self):
        result = self._run()
        nodes_before = result.node_image("fovA").copy()
        result.regroup(2)
        self.assertEqual(result.n_classes, 2)
        np.testing.assert_array_equal(result.store.read_nodes("fovA"), nodes_before)
        on_disk = _TIFFFILE.imread(self.root / "fovA_pixel_clusters.tiff")
        np.testing.assert_array_equal(on_disk, result.lut[nodes_before])
        self.assertLessEqual(int(on_disk.max()), 2)

    def test_lookup_and_names_survive_a_reload(self):
        result = self._run()
        lut = result.lut.copy()
        lut[lut == 2] = 1  # merge class 2 into class 1 by hand
        result.set_lut(lut, {1: "epithelium"})
        result.set_class_names({1: "epithelium", 3: "stroma", 4: " "})
        loaded = pc.PixelClusterResult.load(self.root, "pixel_clusters")
        np.testing.assert_array_equal(loaded.lut, lut)
        self.assertEqual(loaded.class_names, {1: "epithelium", 3: "stroma"})
        self.assertEqual(loaded.params, self.params)
        np.testing.assert_array_equal(loaded.class_image("fovB"), result.class_image("fovB"))

    def test_an_existing_name_is_refused_unless_overwritten(self):
        self._run()
        with self.assertRaises(FileExistsError):
            self._run()
        other = self.root / "fovA_other.tiff"
        other.write_bytes(b"not ours")
        self._run(overwrite=True)
        self.assertTrue(other.exists())

    def test_bad_names_are_refused(self):
        for name in ("", "_x", "a/b", "a b"):
            with self.assertRaises(ValueError):
                pc.ResultStore(self.root, name)

    def test_in_memory_without_an_output_folder(self):
        with _fake_pyflowsom():
            result = pc.cluster_pixels(["fovA"], _opener(self.images), self.params, n_classes=3)
        self.assertIsNone(result.store)
        self.assertEqual(result.class_image("fovA").shape, self.images["fovA"].shape[1:])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_too_few_pixels_for_the_som_is_explained(self):
        params = pc.PixelClusterParams(channels=["A", "B", "C"], xdim=50, ydim=50, subset_fraction=0.01)
        with _fake_pyflowsom(), self.assertRaises(ValueError) as caught:
            pc.cluster_pixels(["fovA"], _opener(self.images), params)
        self.assertIn("fewer than the 2500 SOM nodes", str(caught.exception))

    def test_progress_reports_each_pass_and_fov(self):
        seen = []
        self._run(progress=lambda stage, done, total, fov: seen.append((stage, done, total, fov)))
        self.assertEqual(
            seen,
            [(stage, i + 1, 2, fov) for stage in ("statistics", "sample", "assign") for i, fov in enumerate(self.images)],
        )


@unittest.skipUnless(HAVE_SCIPY and HAVE_PYFLOWSOM, "needs scipy and pyFlowSOM")
class PyFlowSOMTests(unittest.TestCase):
    def setUp(self):
        self.image = _three_regions(150, 240)
        self.params = pc.PixelClusterParams(channels=["A", "B", "C"], tile_size=64)

    def _run(self):
        return pc.cluster_pixels(["f"], _opener({"f": self.image}), self.params, n_classes=3)

    def test_three_marked_regions_become_three_classes(self):
        result = self._run()
        classes = result.class_image("f")
        found = []
        for channel in range(3):
            # Inside each region, away from the blurred borders and the empty rows.
            region = classes[20:, channel * 80 + 10:(channel + 1) * 80 - 10]
            values = np.unique(region)
            self.assertEqual(len(values), 1, f"region {channel} has classes {values}")
            found.append(int(values[0]))
        self.assertEqual(sorted(found), [1, 2, 3])
        means, _ = result.profiles()
        # Each class's profile is dominated by its region's marker.
        for channel, class_id in enumerate(found):
            self.assertEqual(int(np.argmax(means[class_id - 1])), channel)

    def test_assignment_matches_pyflowsom(self):
        from pyFlowSOM import map_data_to_nodes, som

        rng = np.random.default_rng(11)
        data = rng.gamma(0.5, 1.0, (20000, 12))
        data /= data.sum(axis=1, keepdims=True)
        nodes = som(np.asfortranarray(data[:5000]), xdim=6, ydim=6, rlen=2, seed=3)
        expected, _ = map_data_to_nodes(nodes, np.asfortranarray(data))
        np.testing.assert_array_equal(pc.nearest_nodes(nodes, data), np.asarray(expected))

    def test_the_same_seed_gives_the_same_result(self):
        first, second = self._run(), self._run()
        np.testing.assert_array_equal(first.nodes, second.nodes)
        np.testing.assert_array_equal(first.class_image("f"), second.class_image("f"))


class ViewerOpenerTests(unittest.TestCase):
    def test_channels_come_back_in_the_requested_order(self):
        arrays = {"CD3": np.zeros((2, 2)), "CD8": np.ones((2, 2)), "DNA": np.full((2, 2), 2.0)}
        closed = []

        def fake_open(viewer, fov, channels):
            names = [n for n in arrays if n in channels]
            return names, [arrays[n] for n in names], lambda: closed.append(fov)

        with mock.patch("ueler.fov_reader.open_channels", fake_open):
            got, close = pc.viewer_opener(object(), ["DNA", "CD3"])("fov1")
            np.testing.assert_array_equal(got[0], arrays["DNA"])
            np.testing.assert_array_equal(got[1], arrays["CD3"])
            close()
            self.assertEqual(closed, ["fov1"])
            with self.assertRaises(KeyError):
                pc.viewer_opener(object(), ["DNA", "Ki67"])("fov2")
            self.assertEqual(closed, ["fov1", "fov2"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
