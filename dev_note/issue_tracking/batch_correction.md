# Batch correction of cell-table markers (ComBat)

**Status:** planned 2026-12-18 for 0.6.3-alpha1. One method, ComBat, set up in **Data mapping** (a **Batch key:** and a **Correct batches (ComBat)** section), offered as an optional step of the setup dialog, and callable as `ueler.correct_batches`.

## Problem

Cell tables pooled from several slides, runs or patients carry technical differences between them: a marker reads brighter on one slide for reasons of staining or acquisition. FlowSOM then splits cells by batch rather than by type, and the heatmap shows batch as biology. UELer had no way to correct for this; FlowSOM clustered the cell-table columns exactly as they were (`RunFlowsom.run_flowsom`).

There is no gold standard for batch correction. Every method trades removing technical variation against removing real differences, and which trade is right depends on the study. UELer therefore offers one well-known method, documents its assumption, and keeps the raw values beside the corrected ones so the two can be compared.

## Decisions

- **ComBat, parametric, without covariates** (Johnson, Li and Rabinovic, *Biostatistics* 2007). Each marker in each batch is a shift and a scale of a common distribution; the estimates are shrunk with empirical Bayes towards their average over markers, so a small batch is not over-corrected. It is the most widely used method for this, and it returns corrected marker values, which FlowSOM, the heatmap and the plots can use directly.
- **Ruled out:** per-batch scaling (z-score or percentile per batch), which is transparent but has no shrinkage and erases real level differences; Harmony and other embedding-space methods, which correct a low-dimensional embedding, not the marker values the heatmap shows; offering several methods, more to test and document for one step.
- **Written in numpy in UELer**, not taken from scanpy, which is not a dependency and would bring a large stack for one function. The estimators are scanpy's (`scanpy.pp.combat`): pooled variance over all cells, per-batch variance with `ddof=1`, the shift prior's variance with `ddof=0`, the inverse-gamma prior by method of moments. One deliberate difference: the iteration stops when no estimate moves by more than 1e-4 relative to its absolute value; scanpy divides by the signed shift, which can stop early when a shift is negative.
- **Corrected values are new columns,** `<marker>_combat`; raw columns are never changed. With an optional `arcsinh(x / cofactor)` first, for raw intensities; the corrected columns stay on that scale rather than being transformed back.
- **In Data mapping, not in a plugin.** Which column says where a cell came from (slide, run, patient) is a property of the dataset, like the FOV and label columns, so it is a **Batch key:** next to them, and the correction that uses it sits in a collapsed **Correct batches (ComBat)** section of the same tab. Every plugin then sees the `<marker>_combat` columns.
- **Ruled out as homes:** a plugin of its own (one action does not need a panel); the FlowSOM panel, where it was first built (correction is not a clustering step, and the heatmap, scatter and histogram need the columns too); **Advanced Settings** (display preferences); the Heatmap **Setup** tab; **Cell sets**; the old Cell Table Editor, replaced by Cell sets in 0.6.1.
- **Batch key never guesses.** The other keys are pre-filled from column aliases because a wrong guess shows nothing and is noticed; a wrongly guessed batch column would silently remove real differences. It starts empty, its options are the table's columns, and nothing is corrected until **Correct** is clicked.
- **Markers default to the image channels found in the table.** The section's list offers the numeric columns and preselects those named like a channel, so the usual case is one click; coordinates and labels are not preselected.
- **An optional setup-dialog step,** *Batches*, shown once per dataset when a cell table is loaded, with the same live widgets; skipping it leaves the key empty.
- **Corrected columns live in the session's table.** They are not written back to the CSV; correcting again after a restart takes one click because the key and the options are restored with the other widget states.

## Plan

1. `ueler/batch_correction.py` (kept from the first build): `combat(values, batches)` and `correct_batches(viewer, markers, batch_column, *, arcsinh_cofactor=None, suffix="_combat", overwrite=False)`.
2. `ueler/viewer/data_mapping.py`: `BATCH_FIELD`, and `batch_column_options` / marker defaults; `refresh_data_mapping_options` fills **Batch key:** without choosing a value, and the marker list.
3. `ueler/viewer/ui_components.py`: **Batch key:** under the five keys, and the collapsed **Correct batches (ComBat)** section (markers, arcsinh and cofactor, replace, **Correct**, status). `on_key_change` / `update_keys` learn `batch_key`.
4. `ueler/viewer/main_viewer.py`: `correct_batches_from_ui`, reporting in the status line.
5. `ueler/viewer/setup_dialog.py`: the optional *Batches* step.
6. Remove the FlowSOM section; tests for the field, the section, the step; docs.

---

## **Update Summary: ComBat set up in Data mapping (commit pending)**

ComBat batch correction of cell-table markers, reachable from **Data mapping**, the setup dialog and the notebook, released as 0.6.3-alpha1.

---

### **Actions Taken**
- **`combat` and `correct_batches`** (from the first build, unchanged):
  ComBat with scanpy's estimators (pooled variance over all cells, per-batch variance with `ddof=1`, the shift prior's variance with `ddof=0`, the inverse-gamma prior by the method of moments, iteration until no estimate changes by more than 1e-4 relative to its absolute old value). Checked against scanpy 1.11 to 4e-15 on 158 cells in 4 uneven batches, and to 2e-5 on the 12-cell fixture (scanpy's stopping rule divides by the signed value). `correct_batches` materialises the columns, gives rows with a missing batch or value NaN, refuses unknown columns, an empty suffix, a batch column among the markers and an existing target without `overwrite`, and informs the plugins.
- **Moved the controls from the FlowSOM panel to Data mapping:**
  the first build put a **Correct batches (ComBat)** section under FlowSOM's **Run** and corrected the ticked channels. It was never committed: correction is a property of the dataset, used by the heatmap and the plots as much as by FlowSOM. **Batch key:** is now a sixth field in **Data mapping** (a `Combobox`, offered the table's columns by `apply_batch_key_options`, never given a value), and the section sits under the keys with its own **Markers:** list (`marker_options` without the mapping keys and earlier `_combat` columns, preselected with `default_markers`, the columns named like an image channel).
- **Wired it into the viewer:**
  `on_key_change` and `update_keys` know `batch_key`; `refresh_data_mapping_options` fills the batch key's suggestions and the markers, through `getattr` so the light test viewers that borrow the method keep working; `correct_batches_from_ui` reads the section and reports in its status line, never raising. The status line and the marker list are in `UICOMPNENTS_SKIP`: the markers are recomputed from the table, and a status message should not come back after a restart.
- **Added the optional Batches step** to the setup dialog after **Cell table mapping**, showing the same live **Batch key:** and the section's box (`batch_correction_box`), open.
- **Checked in a real viewer:**
  with a cell table whose slide s2 reads +2 on CD3, the key started empty, the markers offered CD3, CD20 and area with the two channels chosen, and **Correct batches** brought the slide means of `CD3_combat` to 5.64 / 5.67 / 5.63 (raw 4.95 / 7.05 / 4.96).

---

### **Files Changed**
- `ueler/batch_correction.py` — new: `combat`, `correct_batches`.
- `ueler/viewer/data_mapping.py` — `BATCH_KEY`, `apply_batch_key_options`, `marker_options`, `default_markers`.
- `ueler/viewer/ui_components.py` — **Batch key:**, the **Correct batches (ComBat)** section and `batch_correction_box`; `FloatText` resolved like the other widget classes.
- `ueler/viewer/main_viewer.py` — `batch_key`, `_refresh_batch_markers`, `correct_batches_from_ui`; the key handler, `update_keys` and `refresh_data_mapping_options`.
- `ueler/viewer/setup_dialog.py` — the *Batches* step.
- `ueler/constants.py` — the marker list and status line are not saved with the widget states.
- `ueler/__init__.py` — `correct_batches` exported lazily.
- `tests/test_batch_correction.py` (13), `tests/test_batch_correction_ui.py` (9) — new.
- `docs/tutorials/clustering-annotation.md`, `setup-dialog.md`, `user-interface.md`; `dev_note/topic_heatmap_flowsom_cell_annotation.md`; `doc/log.md`, `README.md`.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
```
- ✅ 1869 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12

---

## **Update Summary: Run setup again (follow-up)**

Once setup was done, the optional *Batches* step could not be shown again: the dialog opens once per dataset, and the only way back was deleting `.UELer/setup_dialog.json`.

---

### **Actions Taken**
- **Added Run setup again at the top of the Data mapping tab:**
  `rerun_setup_button` calls `ImageMaskViewer.rerun_setup_dialog`, which opens every step that applies, ignoring the record of answered ones; closing it records them as before. Placed in **Advanced Settings**, where the fields it shows already live, rather than in the FlowSOM panel or as a notebook-only call: the batch controls stay in one place.
- **One opener for both triggers:**
  `_open_setup_dialog(viewer, *, ask_all)` is a module-level function, because the setup tests call the trigger methods on light stand-ins; it keeps the first-run rules (no dialog before the widget tree is displayed, none stacked over an open one).

---

### **Files Changed**
- `ueler/viewer/ui_components.py` — `rerun_setup_button`, first in the Data mapping tab.
- `ueler/viewer/main_viewer.py` — `rerun_setup_dialog`; `_open_setup_dialog` shared with `maybe_show_setup_dialog`.
- `tests/test_issue142_setup_dialog.py` — 2 new tests.
- `docs/tutorials/setup-dialog.md`, `docs/tutorials/user-interface.md`; `doc/log.md`, `README.md`.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
```
- ✅ 1871 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12
