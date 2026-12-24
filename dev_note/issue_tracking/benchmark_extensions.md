# Benchmark extensions: cell-table operations, scale, remote data

**Status:** steps 1–5 built 2026-12-22; step 7 done: the local runs 2026-12-23 (with the selection-lookup fix they led to) and the remote browser sessions 2026-12-24. Open: the headless `compare.py` run on the server, to split the ~1 s a widget change takes there.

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

---

## **Update Summary: step 7 — the local runs, and the selection lookup they exposed (commit pending)**

The S, M and L datasets and the scaling ladder were run on the developer machine for 3c80506 and the working tree. One operation came out slower in the working tree: the lasso on a large table. It was traced and fixed, and the cell-table comparison and the ladder were run again with the fix. Machine: Apple M3 Pro, 12 CPUs, 18 GB RAM, internal SSD (APFS), macOS 26.7, Python 3.10, pandas 2.3.3, anndata 0.11.4.

---

### **Actions Taken**
- **Render path, S/M/L at device pixel ratio 1 and 2, 3 runs per version** (`dev_note/benchmarks/render_SML_vs_3c80506.md`).
  Every operation is faster in the working tree. Panning gains most (63–87 %), since the old version sends two frames until the correct image and the working tree one, and at pixel ratio 2 sends about 1 MB per pan step against about 150 KB. Zoom, adding a channel, mask outlines and FOV switches are 28–66 % faster. The one row showing an increase, *sharp frame after letting go* (+229 % to +322 %), measures different work in the two versions: the old one sends a 1–6 KB diff frame after the release, since its last drag step was already sharp; the working tree sends coarse frames while dragging and the full sharp frame (0.3–1 MB, 34–126 ms) after it, as described in `render_path_performance.md`.

  | Operation (M, pixel ratio 2) | 3c80506 (ms) | Working tree (ms) | Change |
  | --- | --- | --- | --- |
  | Pan, one step | 284 | 36 | −87 % |
  | Pan with mask outlines shown | 320 | 48 | −85 % |
  | Zoom to a rectangle | 195 | 105 | −46 % |
  | Add a marker channel | 326 | 172 | −47 % |
  | Switch FOV, first visit | 507 | 260 | −49 % |
  | Switch FOV, visited before | 262 | 134 | −49 % |

- **Cell-table operations, S/M/L × CSV/Parquet/h5ad, 3 runs per version** (`dev_note/benchmarks/cells_SML_vs_3c80506.md`, after the fix).
  Loading a CSV or Parquet table is 30–39 % faster on S, and Parquet 24 % faster on M; CSV on M and L, and h5ad everywhere, are within 8 %. The gallery and the write-back are within ±9 %, opening the viewer with its plugins within ±5 %, and peak memory within 4 %. The lasso is 5–16 % slower (on L 62 ms against 54 ms): the outlines take the same time, and the difference is the full PNG frame the working tree sends where the old version sent a small diff.
- **The lasso cost that grew with the table, and its fix.**
  Before the fix the lasso on L took 126 ms against 54 ms, and on the ladder 0.3 s at 4 M cells while 3c80506 stayed near zero. A profile put 70 ms of it in `publish_image_selection`, the step that tells the selection hub (and through it the plots and the selection bar) what was selected — work 3c80506 does not do. `viewer_selection_indices` converted the whole FOV column to strings and compared it, and `cells_in_shown_fov` ran `isin` over the whole index, so the cost followed the table's length, not the selection's size. Both now use `_chart_common.fov_row_positions`, an index of each FOV's row positions built in one pass (`factorize` and one stable sort, about 20 ms per million rows, half the cost of grouping on strings) when `set_cell_table` attaches a table, and looked up per FOV afterwards. The selection report went from 70 ms to 2 ms on L.
  - **Rebuilt when:** the table object is replaced (held by weak reference, so a replaced table is not kept alive), its length changes, the FOV column is assigned anew (the column's data pointer, or its extension array, changes), the FOV key changes, or the rows cached for a FOV no longer all carry it (checked on that FOV's rows only). A FOV that has no rows in the cache also rebuilds, so a selection in such a FOV pays the old full pass.
  - **Not detected:** a FOV value edited in place so that a row joins another FOV. Catching that needs a pass over the column on every lookup, which is the cost being removed; UELer itself never edits FOV values in place (plugins add or drop columns, or replace the table), and the docstring and `topic_plugin_development.md` say so.
  - **Considered and ruled out:** keeping a strong reference to the table for the identity check (it would hold a replaced table, possibly gigabytes, until the next lookup), and keying on `id(table)` alone (an id can be reused after the old table is freed).
- **Scaling ladder, 125 to 8 000 FOVs at 2 000 cells each (250 000 to 16 000 000 cells), 256² px, 6 channels, CSV, 12 GB cap, 10 s *too slow* mark** (`dev_note/benchmarks/scale_vs_3c80506.md`, after the fix).
  Neither version runs out of memory or time. Both pass the 10 s mark at the last step only, on loading the CSV table (18.2 s working tree, 18.3 s 3c80506); loading costs about 1.1 s per million rows from CSV in both, so the limit lies between 8 M and 16 M cells. Everything else stays flat: the lasso, the gallery and opening the viewer are under 1.1 s at 16 M cells; the write-back reaches 9.9 s. Peak memory is 6.4 GB at 16 M cells against 6.0 GB for 3c80506; the difference of 0.3–0.4 GB from 4 M cells up was there before the fix and is not explained by the lookup (its index is 8 bytes per row) — not yet traced.

  | Cells | Version | Load table (s) | Lasso (s) | Write back (s) | Peak memory (GB) |
  | --- | --- | --- | --- | --- | --- |
  | 4 M | 3c80506 | 4.6 | 0.0 | 2.5 | 1.89 |
  | 4 M | working tree | 4.5 | 0.0 | 2.5 | 2.20 |
  | 8 M | 3c80506 | 9.5 | 0.0 | 5.3 | 3.31 |
  | 8 M | working tree | 8.9 | 0.0 | 5.3 | 3.34 |
  | 16 M | 3c80506 | **18.3** | 0.0 | 9.9 | 6.02 |
  | 16 M | working tree | **18.2** | 0.0 | 9.9 | 6.38 |

---

### **Files Changed**
- `ueler/viewer/plugin/_chart_common.py` — `fov_row_positions` (with `_positions_by_value` and `_column_fingerprint`); `viewer_selection_indices` looks up one FOV's rows.
- `ueler/viewer/main_viewer.py` — `set_cell_table` builds the index (`_index_fov_rows`); `cells_in_shown_fov` counts within the shown FOV's rows.
- `tests/test_fov_row_positions.py` — new: positions per FOV, one pass serving later lookups, values printing alike, missing and categorical FOVs, every rebuild trigger, no strong reference to a replaced table, the index built by `set_cell_table`, and both callers.
- `dev_note/benchmarks/render_SML_vs_3c80506.*`, `cells_SML_vs_3c80506.*`, `scale_vs_3c80506.*` — the results (Markdown and JSON).
- `dev_note/topic_plugin_development.md` — Pattern 5 names the lookup and what it does not see.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
```
- ✅ 1915 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12
- ✅ Profile of the lasso on L: the selection report 70 ms → 2 ms

---

## **Update Summary: step 7 — remote sessions from a browser (commit pending)**

UELer and the M dataset on a shared cluster node, the browser in VS Code on Windows over the office network, three sessions per version, alternating (`dev_note/benchmarks/remote_vs_3c80506.md`). The working tree sent JPEG frames, 3c80506 PNG.

---

### **Actions Taken**
- **Results.**
  Dragging is 2–3× faster end to end: a frame every 300 ms instead of 788 ms, 270 ms instead of 613 ms from input to frame on screen, and the sharp frame after letting go 355 ms instead of 1 401 ms. Frames are 75–79 % smaller (sharp frame 152 KB instead of 733 KB). A widget change (adding a channel, a mask layer, a FOV switch) takes 983 ms instead of 1 165 ms (−16 %), although its frame is 77 % smaller (191 KB instead of 835 KB). The link was the same for both versions: about 63 ms round trip, 13.4 Mbit/s.

  | Measure | 3c80506, PNG | Working tree, JPEG | Change |
  | --- | --- | --- | --- |
  | Drag: frame interval | 788 ms | 300 ms | −62 % |
  | Drag: input → frame on screen | 613 ms | 270 ms | −56 % |
  | Drag: release → sharp frame on screen | 1 401 ms | 355 ms | −75 % |
  | Drag: sharp frame size | 733 KB | 152 KB | −79 % |
  | Widget change: input → frame on screen | 1 165 ms | 983 ms | −16 % |
  | Widget change: frame size | 835 KB | 191 KB | −77 % |

- **Reading the widget-change row.**
  At 13.4 Mbit/s, 835 KB take about 0.50 s to transfer and 191 KB about 0.11 s, so the smaller frame should save about 0.39 s; the measured saving is 0.18 s. Most of the second is spent before the frame leaves the server: reading the channel from the node's network storage, rendering, encoding (JPEG encoding on that node costs more than PNG's diff frames), and the browser decodes a JPEG frame in 62 ms against 47 ms for PNG. The headless `compare.py` run on the server, with `--frame-format jpeg`, is what splits this up; it is still to do. Kernel-side timer reports from single sessions put render at 50–150 ms and encoding at about 300 ms per frame on that node, with large swings between sessions on the shared machine.
- **The protocol, as it had to be fixed during the sessions** (each fix in `doc/log.md`):
  - The browser panel kept its events in the page, which outlives the kernel; a new timer now clears them.
  - It missed every press on the image in VS Code (pointer events only, matched on `e.target`); it now matches on the event path and listens to mouse events too.
  - A frame reaching two views of the figure (VS Code keeping an old view after re-rendering an output) counted twice, which gave a 0 ms drag frame interval; same-size blobs within 40 ms now count once. The canvas size read at the start (600 px, before VS Code fitted it) set the threshold for telling the viewer's frames from other figures; the largest frame seen now raises it.
  - Sessions had different channel counts; the notebook now sets the same three channels and names the three to add.
  - The working tree sent PNG by default, so the first sessions compared PNG with PNG; the notebook now sets `FRAME_FORMAT` (JPEG by default) and labels the session with it.
  - The kernel did not always start next to the notebook; the notebook searches upwards and takes a `KIT_DIR` setting.
  - What a user has to keep fixed, learned from the discarded sessions: the VS Code window size (it sets the canvas size: 952 px here, 1 135 px in an earlier window), each pan and zoom as one continuous drag, and *Clear All Outputs* plus a kernel restart before each session.
- **Not compared:** the scroll row (stray wheel events, only in 3c80506 sessions), and PNG against PNG — the first two sessions did that by accident and were discarded together with the others recorded before the fixes.

---

### **Files Changed**
- `dev_note/benchmarks/remote_vs_3c80506.md` — the report, with the setup.

---

### **Tests**
- ✅ Six sessions saved and summarised with `remote_report.py`: 3 per version, the same canvas size (952 px) and link in all.
