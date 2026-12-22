# Benchmark extensions: cell-table operations, scale, remote data

**Status:** steps 1–3 built 2026-12-22 (commit pending): datasets with tables, `compat.py`, the cell-table scenarios and their before/after comparison. Next: the breaking-point search (step 4), the remote-server protocol (step 5), then the runs. Extends the render benchmark in [`render_path_performance.md`](render_path_performance.md) (its "Still to do on the harness").

## Problem

`tools/benchmark/` times the render path only: adding channels, pan and zoom, mask outlines, FOV switches, and the peak memory of those. What UELer is used for beyond looking at images is not measured, and neither is how it scales:

- **Cell-table operations:** loading a table, selecting cells (lasso, from a plot), the Cell Gallery, writing results back to an AnnData file.
- **Scale:** many FOVs and tables of a million cells and more; the point at which UELer becomes too slow or runs out of memory.
- **UELer on a remote server:** the kernel and the data on a server (for example the cluster's JupyterHub), the user in a browser on their own machine. Every frame then crosses the network, which the headless harness cannot see.
- **The machine:** every figure has to state the hardware, storage and network it was measured on.

Every scenario must also run on the baseline commit `3c80506` (0.5.2-alpha1), so the same table shows before and after.

## Decisions

- **The toolkit stays outside `ueler/` and drives whichever `ueler` is first on the path**, as `run.py` and `compare.py` already do: `compare.py` extracts the old `ueler/` with `git archive` (no checkout, no install) and runs the same scenarios on it and on the working tree, interleaved, in separate processes. Nothing is added to `ueler/` for the benchmark, so the baseline needs no changes.
- **The viewer is driven through its interface**, as a user would: canvas events and widget values. That is the most stable surface across versions; internal names are not.
- **Differences between versions live in one file, `compat.py`.** One function per action (`load_table`, `select_cells`, `open_gallery`, `write_back`, …) tries the current way, then the older one. A version that cannot do something reports *n/a (not in this version)* in the table rather than failing the run. Scenarios are identical for both versions.
- **Datasets are fixed files generated once**, read by both versions: the folder layout (`images/`, `masks/`) plus the cell table as CSV, Parquet and h5ad. Three sizes:

  | Preset | FOVs | Cells | Purpose |
  | --- | --- | --- | --- |
  | S | 4 | 12 000 | quick check, same scale as the render baseline |
  | M | 50 | 250 000 | a typical cohort |
  | L | 500 | 1 000 000 | a large cohort |

  A larger preset was considered and dropped: the breaking-point search below covers what lies beyond L.
- **Memory is measured per process:** one process per dataset × version × repeat, each reporting its own peak RSS, so measurements do not carry over.
- **Breaking point:** sizes are stepped up under a memory cap and a time limit; the report says where each version stops (over the time threshold, out of memory, crashed) instead of only how fast it is below that point.
- **Remote server, both versions, in two parts.** Decided 2026-12-22: the remote case is UELer running on a server with its data, used from a local browser. Streaming a study from the BioImage Archive, and the Binder demo, are not benchmarked: their numbers would mostly measure the archive's server, which refused connections for minutes during testing.
  - **Kernel side, headless:** the same `compare.py` run in a terminal on the server, with the datasets on the server's storage. It shows what the server's CPU and (often networked) storage cost, for both versions, with no browser involved.
  - **End to end, in the browser:** `ueler.viewer.latency_timer.LatencyTimer` times live sessions from the user's input to the frame on screen, network and browser decode included. It is self-contained (standard library only) and hooks only `viewer.image_display.fig.canvas` and `viewer.update_display`, both of which exist in `3c80506`, so a copy in `tools/benchmark/` attaches to either version. Each version runs in its own notebook on the server (the old one imports the `git archive` copy of `ueler/` first on the path), on the same dataset, with a fixed list of interactions done by hand: a 10-step pan, a rectangle zoom, adding a channel, showing mask outlines, a cold and a warm FOV switch. Sessions alternate between versions, several repeats each.
  - **The link is recorded with the results:** round-trip time and throughput between the browser's machine and the server, measured alongside each session.
- **Every result records the machine:** CPU, RAM, storage type, OS, Python and package versions, the commit and whether `ueler/` had uncommitted changes (`run.py` already records most of this).

## Open

- ~~**Does `3c80506` still run on today's dependencies?**~~ Yes (2026-12-22): the render scenarios and all six cell-table scenarios run on it in the `ueler` environment (pandas 2.3, anndata 0.11), so no second environment is needed.

## Plan

1. `synth.py`: cell tables (CSV, Parquet, h5ad) with marker columns, centroids and area; presets S, M, L.
2. `compat.py`: the action functions, each with a current and an older path and an *n/a* result.
3. Scenarios in `run.py`: table load, selection, Cell Gallery, write-back; peak RSS per scenario.
4. `scale.py`: the breaking-point search (memory cap, time limit).
5. The remote-server protocol: `tools/benchmark/latency_timer.py` (a copy that attaches to either version), a notebook per version with the interaction list, a link probe (round trip, throughput), and the headless `compare.py` run on the server.
6. Machine record completed (storage type, and for the remote runs the server and the link).
7. Run on the developer machine; results to `dev_note/benchmarks/`, tables into this document.

---

## **Update Summary: steps 1–3 — tables, version adapters, cell-table scenarios (commit pending)**

The datasets now carry cell tables, the actions that differ between versions are isolated in one file, and the cell-table operations run on the baseline and the working tree from one command.

---

### **Actions Taken**
- **`synth.py`: tables and presets.**
  The table is built per FOV with vectorised columns (the row loop it replaces would take minutes at 1 M cells): `fov`, `label`, centroids, `area` (pixels per label), `cell_type` (one of five types, from the highest-expressed marker group, so a categorical column exists) and one mean per marker. It is written as CSV, Parquet and h5ad (markers in `X`, the rest in `obs`, centroids in `obsm["spatial"]`), so a load benchmark compares formats on the same cells. `--preset S|M|L`; image edges shrink as FOVs grow (L: 500 × 512², 10 channels), to keep L at a few GB on disk.
- **`compat.py`.**
  `load_table`, `show_viewer`, `lasso`, `clear_selection`, `gallery`, `write_back`, `fov_column`. Each goes through the entry point the viewer uses for the action: `ueler.load_cell_table`; `display_ui` with its IPython `display` switched off; `image_display._on_lasso_selected(verts)`, the call matplotlib's `LassoSelector` makes; `SidePlots.cell_gallery_output.set_selected_cells`, as the chart and heatmap do; `get_cell_table_adata().write_h5ad`. A missing entry point raises `NotAvailable`. All exist under the same names in 3c80506.
- **Plugins load with the UI, not with the viewer.** In both versions `display_ui` creates the cell plugins, and only when a table is attached; the headless session never displays, so it had none and the gallery was *n/a*. Copying `display_ui`'s plugin code into the harness was ruled out (it would drift from the real start-up); `show_viewer` runs the real function, and it is timed as a scenario of its own, since it is what a user waits on after opening a dataset with a table.
- **`cells.py`** runs load → show → lasso (first mask layer shown, loop around the central quarter) → gallery with 20 and 100 tiles → write-back; wall time, renders, frames and RSS before/after per scenario, peak RSS per run. An exception in one scenario is recorded with its traceback and the next one still runs.
- **`compare.py --suite cells`** runs `cells.py` for both versions, interleaved, one process per run, per dataset and `--table-format`; the table gives the median wall time per operation, failed or *n/a* counts, and peak memory.
- **`run.py`** records pandas and pyarrow versions too.

---

### **Files Changed**
- `tools/benchmark/synth.py`, `tools/benchmark/compare.py`, `tools/benchmark/run.py`, `tools/benchmark/README.md` — as above.
- `tools/benchmark/compat.py`, `tools/benchmark/cells.py` — new.
- `tests/test_benchmark_tools.py` — new: preset sizes, the three table formats holding the same cells, `NotAvailable`, one gallery render whether or not the setter renders.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
python tools/benchmark/compare.py --suite cells --data <tiny synth dataset> --table-format csv h5ad --runs 1 --out <folder>
```
- ✅ 1891 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12
- ✅ All six cell-table scenarios ran on 3c80506 and the working tree
