# Benchmark extensions: cell-table operations, scale, remote data

**Status:** steps 1–5 built 2026-12-22 (step 5 commit pending). Next: the runs (step 7) — the local S/M/L comparisons and the scaling ladder on the developer machine; remote sessions on the server, done by hand.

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

---

## **Update Summary: step 4 — the breaking-point search (commit pending)**

A size ladder that finds where each version stops coping, instead of only timing it below that point.

---

### **Actions Taken**
- **`scale.py`.**
  Ladder of FOV counts at a fixed number of cells per FOV, so FOVs and cells grow together as in a real cohort (default 125 to 2 000 FOVs at 2 000 cells: 250 000 to 4 000 000 cells; 256² images with 6 channels, about a gigabyte at the top). Each step's dataset is generated once by `synth.generate` and reused when its `dataset.json` matches. Per step, `cells.py` runs for the older commit and the working tree, interleaved.
- **Limits from outside the run.**
  The child's RSS is polled (`psutil`, every 0.2 s) and the child is killed above `--mem-cap-gb` (default 12 GB) or after `--timeout-s` (30 min). `setrlimit(RLIMIT_AS)` was ruled out: macOS does not enforce it, and on Linux an address-space limit also counts memory that is mapped but never touched. A child killed by the OS (exit −9/137) counts as over memory; any other non-zero exit as a crash, with the end of its stderr kept.
- **Too slow is an outcome, not a stop.**
  An operation over `--slow-s` (10 s) marks the step *too slow* and is shown in bold; the run continues, so the step keeps every timing. Over memory, timed out and crashed stop that version's ladder; larger steps are listed as not run.
- **Where a run stopped.**
  `cells.py --progress` appends a JSON line when each step (viewer construction, then the six scenarios) starts and ends; `scale.py` reads it to name the step a killed run was in.
- **Fixed while testing:** a child that exited between two polls was reported as crashed, because the watcher left the loop without collecting the exit code; it now always waits for it.

---

### **Files Changed**
- `tools/benchmark/scale.py` — new.
- `tools/benchmark/cells.py` — `--progress`.
- `tools/benchmark/README.md` — the scaling section.
- `tests/test_benchmark_tools.py` — the watcher: clean exit, over the memory cap, over the time limit, a crash; the step a stopped run was in.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
python tools/benchmark/scale.py --root <folder> --out <folder> --fovs 2 4 8 --cells-per-fov 300 --size 128 --channels 4 --mem-cap-gb 0.5 --slow-s 0.3
```
- ✅ 1896 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12
- ✅ A tiny ladder ran on 3c80506 and the working tree; with a cap below the viewer's footprint both were stopped in "show the viewer", and the larger steps were listed as not run

---

## **Update Summary: step 5 — the remote-server kit (commit pending)**

What a user waits for when UELer runs on a server and they work in a local browser: from each input to the frame decoded on screen, network included, for both versions.

---

### **Actions Taken**
- **`remote_kit.py`.**
  `use_version(ref)` puts the working tree, or an older commit extracted with `compare.extract`, first on `sys.path`; it refuses once `ueler` is imported, since a kernel cannot swap packages. `loaded_version()` says where `ueler` came from, so a session shows that the switch took effect. `attach_timer(viewer)` loads `ueler/viewer/latency_timer.py` from this repository by file path: one timer for every version, rather than a copy that could drift. It hooks only `viewer.image_display.fig.canvas` and `viewer.update_display`, which 3c80506 has; checked by attaching it to a 3c80506 viewer. Importing the kit imports neither `ueler` nor `run.py`, which switches matplotlib to Agg; the kit records the machine itself.
- **`LinkProbe`.**
  An `anywidget` widget whose front end acknowledges each message: 20 empty pings, then 5 messages of 2 MB, one at a time; a payload's time minus the median round trip is its transfer time. Over widget messages because that is the channel the frames take, and because it works in VS Code, which has no HTTP server the browser could time; timing a file download from the Jupyter server was ruled out for that reason. Results arrive while the kernel is idle, so they are read in a later cell. Its front-end half can only be checked in a browser: not yet done.
- **`remote_session.ipynb`.**
  One session per run: settings (version, dataset, a free-text setup name, output folder), the viewer, the probe, the timer, the list of interactions (`remote_kit.INTERACTIONS`: pan, rectangle zoom, add a channel, mask outlines, a cold and a warm FOV switch, three times each), the browser panel's text pasted back, and `save`. The browser-side numbers come from the panel's copy box because the panel has no channel back to the kernel.
- **`remote_report.py`.**
  Reads the saved sessions, groups them by setup and version, and gives the median of each browser-side measure, the change between two versions, and the link measured in the same sessions.

---

### **Files Changed**
- `tools/benchmark/remote_kit.py`, `tools/benchmark/remote_report.py`, `tools/benchmark/remote_session.ipynb` — new.
- `tools/benchmark/scale.py` — closes the child's stderr pipe.
- `tools/benchmark/README.md` — the remote section.
- `tests/test_benchmark_tools.py` — browser text parsing, the probe's message sequence (with a fake widget), save → report.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
```
- ✅ 1899 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12
- ✅ `use_version` + `attach_timer` on 3c80506 (0.5.2a1) and the working tree (0.6.3a3), in separate processes
- ⏳ The probe and a full session in a real browser on a remote server
