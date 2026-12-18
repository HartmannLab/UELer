"""ComBat batch correction of cell-table marker columns (``ueler.batch_correction``)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

from ueler.batch_correction import combat, correct_batches

#: 12 cells × 3 markers in 4 batches of 3, and ``scanpy.pp.combat`` on them
#: (scanpy 1.11). The two stop the empirical-Bayes iteration slightly
#: differently (scanpy divides by the signed shift), so they agree to the
#: convergence tolerance; on larger data they agree to ~1e-14.
SMALL_IN = [[2.12573, 2.867895, 4.640423], [3.304, 3.947081, 3.296265], [-0.325031, 2.781208, 2.754089], [4.18599, 3.050626, 5.61096], [2.003397, 6.818151, 4.078187], [3.886222, 2.301876, 5.546132], [4.271826, 3.231286, 4.668375], [5.550651, 2.247245, 5.580004], [0.698364, 7.390085, 2.852729], [4.389483, 5.500836, 8.113346], [4.588825, 9.028825, 5.889459], [3.818869, 3.64272, 9.522184]]
SMALL_BATCHES = ["b0"] * 3 + ["b1"] * 3 + ["b2"] * 3 + ["b3"] * 3
SCANPY_OUT = [[3.61609511, 4.63122648, 6.06298868], [4.77275534, 6.02149052, 4.55781785], [1.2102817, 4.51955173, 3.95069615], [4.32878801, 3.20870932, 5.72087954], [2.01272068, 6.90056726, 4.07297373], [4.01068799, 2.47499724, 5.65118204], [4.01496175, 3.84339857, 5.07925411], [4.84549166, 3.18400805, 5.6922239], [1.69418518, 6.63014485, 3.85843276], [3.02714842, 3.61804178, 5.84845695], [3.21890619, 6.4019177, 4.23761931], [2.47824418, 2.15183415, 6.86892664]]


def _batched(seed=0, sizes=(200, 150, 80), shifts=(0.0, 2.0, -1.0), scales=(1.0, 1.5, 0.7), markers=5):
    rng = np.random.default_rng(seed)
    blocks, labels = [], []
    for k, (n, shift, scale) in enumerate(zip(sizes, shifts, scales)):
        noise = rng.normal(0.0, 1.0, size=(n, markers))
        blocks.append(np.arange(markers) + noise * scale + shift)
        labels += [f"slide{k}"] * n
    return np.vstack(blocks), np.array(labels)


class CombatTests(unittest.TestCase):
    def test_matches_scanpy(self):
        out = combat(np.array(SMALL_IN), SMALL_BATCHES)
        np.testing.assert_allclose(out, SCANPY_OUT, atol=1e-4)

    def test_batch_shifts_and_scales_are_removed(self):
        values, batches = _batched()
        out = combat(values, batches)
        means = np.vstack([out[batches == b].mean(axis=0) for b in np.unique(batches)])
        stds = np.vstack([out[batches == b].std(axis=0) for b in np.unique(batches)])
        raw_means = np.vstack([values[batches == b].mean(axis=0) for b in np.unique(batches)])
        raw_stds = np.vstack([values[batches == b].std(axis=0) for b in np.unique(batches)])
        # Empirical Bayes pulls each batch's estimates towards the average over
        # markers, so batches end up close, not identical.
        self.assertGreater(np.ptp(raw_means, axis=0).min(), 2.5)
        self.assertLess(np.ptp(means, axis=0).max(), 0.1 * np.ptp(raw_means, axis=0).min())
        self.assertLess(np.ptp(stds, axis=0).max(), 0.25 * np.ptp(raw_stds, axis=0).min())
        # Differences between markers, within the data, are kept.
        np.testing.assert_allclose(out.mean(axis=0) - out.mean(axis=0)[0], np.arange(5), atol=0.25)

    def test_order_of_cells_does_not_matter(self):
        values, batches = _batched(seed=3)
        order = np.random.default_rng(1).permutation(len(batches))
        np.testing.assert_allclose(combat(values, batches)[order], combat(values[order], batches[order]), atol=1e-10)

    def test_constant_markers_are_kept(self):
        values, batches = _batched()
        values[:, 2] = 7.0
        out = combat(values, batches)
        np.testing.assert_array_equal(out[:, 2], 7.0)
        self.assertTrue(np.isfinite(out).all())

    def test_a_marker_constant_in_one_batch_is_only_shifted(self):
        values, batches = _batched()
        values[batches == "slide1", 0] = 3.0
        self.assertTrue(np.isfinite(combat(values, batches)).all())

    def test_one_marker_works_without_shrinkage(self):
        values, batches = _batched(markers=1)
        out = combat(values, batches)
        means = [out[batches == b].mean() for b in np.unique(batches)]
        self.assertLess(np.ptp(means), 1e-9)

    def test_bad_input_is_refused(self):
        values, batches = _batched()
        with self.assertRaisesRegex(ValueError, "two batches"):
            combat(values, ["one"] * len(batches))
        with self.assertRaisesRegex(ValueError, "at least two cells"):
            combat(values[:201], batches[:201])
        with self.assertRaisesRegex(ValueError, "one batch label per cell"):
            combat(values, batches[:-1])
        bad = values.copy()
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            combat(bad, batches)


class CorrectBatchesTests(unittest.TestCase):
    def setUp(self):
        values, batches = _batched(markers=3)
        self.table = pd.DataFrame(values, columns=["CD3", "CD20", "PanCK"])
        self.table["slide"] = batches
        self.table["fov"] = "fov1"
        self.notified = []
        self.viewer = SimpleNamespace(cell_table=self.table, inform_plugins=self.notified.append)

    def test_adds_corrected_columns_and_keeps_the_raw_ones(self):
        names = correct_batches(self.viewer, ["CD3", "CD20"], "slide")
        self.assertEqual(names, ["CD3_combat", "CD20_combat"])
        table = self.viewer.cell_table
        pd.testing.assert_frame_equal(table[self.table.columns], self.table)
        expected = combat(self.table[["CD3", "CD20"]].to_numpy(), self.table["slide"].to_numpy())
        np.testing.assert_allclose(table[names].to_numpy(), expected)
        self.assertEqual(self.notified, ["on_cell_table_change"])

    def test_arcsinh_is_applied_first(self):
        positive = self.table.copy()
        positive[["CD3", "CD20", "PanCK"]] = positive[["CD3", "CD20", "PanCK"]].abs() * 10
        self.viewer.cell_table = positive
        correct_batches(self.viewer, ["CD3", "CD20"], "slide", arcsinh_cofactor=5)
        expected = combat(np.arcsinh(positive[["CD3", "CD20"]].to_numpy() / 5), positive["slide"].to_numpy())
        np.testing.assert_allclose(self.viewer.cell_table[["CD3_combat", "CD20_combat"]].to_numpy(), expected)

    def test_rows_with_missing_values_get_nan(self):
        table = self.table.copy()
        table.loc[0, "CD3"] = np.nan
        table.loc[1, "slide"] = None
        self.viewer.cell_table = table
        correct_batches(self.viewer, ["CD3", "CD20"], "slide")
        corrected = self.viewer.cell_table["CD20_combat"]
        self.assertTrue(np.isnan(corrected[0]) and np.isnan(corrected[1]))
        self.assertTrue(corrected[2:].notna().all())

    def test_existing_columns_need_overwrite(self):
        correct_batches(self.viewer, ["CD3"], "slide")
        with self.assertRaisesRegex(ValueError, "already in the cell table"):
            correct_batches(self.viewer, ["CD3"], "slide")
        correct_batches(self.viewer, ["CD3"], "slide", overwrite=True)

    def test_bad_requests_are_refused(self):
        with self.assertRaisesRegex(ValueError, "not in the cell table"):
            correct_batches(self.viewer, ["CD99"], "slide")
        with self.assertRaisesRegex(ValueError, "batch column"):
            correct_batches(self.viewer, ["slide"], "slide")
        with self.assertRaisesRegex(ValueError, "suffix"):
            correct_batches(self.viewer, ["CD3"], "slide", suffix="")
        with self.assertRaisesRegex(ValueError, "two batches"):
            correct_batches(self.viewer, ["CD3"], "fov")

    def test_available_from_the_package(self):
        import ueler

        self.assertIs(ueler.correct_batches, correct_batches)


if __name__ == "__main__":
    unittest.main()
