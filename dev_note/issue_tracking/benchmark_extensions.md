# Benchmark extensions: cell-table operations, scale, remote data

**Status:** steps 1–5 built 2026-12-22; step 7 done: the local runs 2026-12-23 (with the selection-lookup fix they led to), the remote browser sessions 2026-12-24, and on 2026-12-25 the channel-count sweep, one very large image, the KB each cell-table operation sends to the browser (with the lasso and Gallery fixes they led to). Server hardware recorded and the headless runs on the server done, 2026-12-25 (2 × AMD EPYC 7763, 2 TB RAM, NFS v4 storage). Found 2026-12-25: the ~0.6 s of a remote channel add not spent in the kernel's render, transfer or decode is the browser building the rebuilt channel-controls panel (65–93 new widget models per add) before it requests the frame; fixed the same day: a channel add now creates only the new channel's 19 widget models (see the last two update summaries). Still to do: a remote session to measure the effect in the browser.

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

UELer and the M dataset on a shared cluster node (2 × AMD EPYC 7763, 128 cores, 2 TB RAM, data on NFS v4 network storage), the browser in VS Code on Windows over the office network, three sessions per version, alternating (`dev_note/benchmarks/remote_vs_3c80506.md`). The working tree sent JPEG frames, 3c80506 PNG.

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

---

## **Update Summary: step 7 — channel count, one very large image, traffic to the browser, and the lasso and Gallery fixes (commit pending)**

The runs so far varied the dataset's size but never its channel count (10 in every preset, 6 on the ladder), and no FOV was larger than 2048² px; the cell-table operations reported kernel time only, not what reaches a remote browser. All three were added and run against 3c80506. The large image exposed two slow paths, both present in 3c80506 as well, which were fixed before the cell-table numbers were kept. Machine as before: Apple M3 Pro, 12 CPUs, 18 GB RAM, internal SSD, macOS 26.7, Python 3.10.

---

### **Actions Taken**
- **Channels shown as a parameter:**  
  `run.py --shown N` shows only the first N channels; `compare.py --shown 3 0` runs one block per value (0 = all) and adds a table across datasets (add a channel, pan step, first FOV visit, opening the viewer, peak memory). Every render block now also lists the time to open the viewer, its first frame and the process's peak memory.
- **Traffic to the browser in the cell-table suite:**  
  `cells.py` counts every widget message where ipywidgets sends it (`Widget._send`), plus the main canvas's frames that `run.Session` already counts, as `to_browser_kb` per scenario, with the largest senders by widget type. Counting at `Widget._send` was chosen because it is the one path every state sync and custom message takes, anywidget's and ipympl's included, so it counts the same in both versions without knowing their widgets. Timing these operations in the browser was ruled out: the Gallery's tiles are data URIs inside a widget trait in both versions, which the browser panel (it hooks blob URLs) cannot see, and the lasso would be counted as a drag. `compare.py --suite cells --link MBIT_S RTT_MS` adds the transfer time over a link: the KB at that rate plus one round trip. Write-back sends only a status line, so its remote cost is the server's storage, which the headless run on the server measures.
- **Datasets:** 4 FOVs of 1024² px, 3 000 cells each, with 5, 10 (preset S), 20, 40 and 80 channels; and 3 FOVs of 8192² px, 10 channels, 192 000 cells each (2.2 GB on disk, uncompressed TIFF strips of 16 rows, zlib).
- **Lasso outline fix:**  
  `ImageDisplay.update_patches` compared the visible label slice with each selected cell in turn, so a selection cost cells × pixels; a lasso around the central quarter of the 8192² FOV selects 47 868 cells and took 11.6 s in the outline step alone. One `np.isin` pass over the slice now marks all selected cells; `ChannelGridDisplay` had the same loop and got the same change. The profile also showed nine `update_patches` calls in the run, which first looked like nine per lasso; a stack trace showed one per lasso, the others from clearing the selection and other scenarios.
- **Gallery decode fix:**  
  `_render_tile_for_index` decoded the FOV's whole label mask for every tile (`_resolve_mask_array` → `compute()` on the lazy mask, about 225 ms each at 8192²), and each channel crop decoded the whole channel TIFF (about 120 ms), because one TIFF page is one Dask task. The tiles of one FOV now share what was decoded for it within a render (`_fov_scratch`): the mask once, and each channel through the viewer's decoded channel cache (`_gallery_channel_reader`, the cache the main view uses) or, when the channel is too large for that cache's per-entry cap (64 MB, so above about 5 800² px for uint16), decoded once and cropped from memory. `render_crop_to_array` gained a `channel_reader` argument passed through to `render_fov_to_array`.  
  Only one FOV is held at a time: a gallery drawn from many FOVs would otherwise keep every FOV's decoded channels until the render ends. Caching the decoded mask on the viewer across renders was ruled out for the same reason (268 MB per 8192² int32 mask); within one render it is freed when the next FOV starts or the render ends. Peak memory of the 8192² run went down (2.9 → 2.4 GB), because tiles no longer each materialise a full channel.
- **Not rerun:** the scaling ladder (125 to 8 000 FOVs) keeps its lasso and Gallery times from before these fixes; they were under 1.1 s there, as its FOVs are 256² px.

---

### **Results**

- **Channel count** (`dev_note/benchmarks/channels_vs_3c80506.md`, pixel ratio 1, median of 3 runs).
  The channels a dataset holds do not matter, only those shown: with 3 shown every operation is flat from 5 to 80 channels in both versions (working tree: pan step 34–36 ms, add a channel 68–73 ms, first FOV visit 95–100 ms). Adding the k-th channel with k already shown, from the 80-channel runs:

  | Channels shown | 2 | 5 | 10 | 20 | 40 | 60 | 80 |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 3c80506 (ms) | 119 | 203 | 334 | 626 | 1 177 | 1 744 | 2 333 |
  | Working tree (ms) | 69 | 79 | 87 | 101 | 146 | 200 | 238 |

  With all channels shown, a pan step stays at 30–49 ms from 5 to 80 channels (3c80506: 127–1 138 ms). A first FOV visit still grows with the channels shown, since each is read from disk: 128 ms with 5, 1 173 ms with 80 (3c80506: 176 ms, 3 135 ms). Peak memory with all 80 shown is higher in the working tree, 1.10 against 0.87 GB, because decoded channels are kept up to the cache's 512 MiB budget; with 3 shown it is lower (0.52–0.56 against 0.59–0.62 GB).
- **One very large image** (`dev_note/benchmarks/large_image_vs_3c80506.md`, 3 or 10 channels shown, pixel ratio 1 and 2).
  Pan and zoom stay interactive: a pan step takes 32–39 ms (3c80506: 0.67–2.04 s), a rectangle zoom 48–182 ms (0.60–1.85 s). Adding a channel takes 0.64–0.78 s and a first FOV visit 1.6–1.7 s with 3 shown and 5.1–5.3 s with all 10: it reads and decompresses 128 MB per channel. Peak memory is 2.1–2.8 GB against 3.5–4.0 GB; nothing ran out of memory. Opening the viewer takes 1.8 s (3c80506: 2.2 s).
- **Cell-table operations on the large image, after the fixes** (`dev_note/benchmarks/cells_large_image_vs_3c80506.md`): lasso 0.51 s (3c80506: 51.9 s), Gallery with 20 tiles 0.61 s (6.6 s), with 100 tiles 0.76 s (33.5 s), table load 1.0 s (1.5 s), write-back 0.46 s (0.48 s), peak memory 2.4 GB (2.9 GB).
- **Cell-table operations on S, M, L with traffic and transfer** (`dev_note/benchmarks/cells_SML_transfer_vs_3c80506.md`, link 13.4 Mbit/s and 63 ms as measured in the remote sessions). The fixes also pay off at ordinary sizes: the lasso takes 32–78 ms (3c80506: 53–358 ms), the Gallery with 100 tiles 192–201 ms (667–845 ms). What goes to the browser:

  | Operation | KB, 3c80506 → working tree | Transfer at the link (ms) |
  | --- | --- | --- |
  | Lasso | 9 → 106–156 | 69 → 128–158 |
  | Gallery, 20 tiles | 479–497 → 511–526 | 356–367 → 376–385 |
  | Gallery, 100 tiles | 2 439–2 524 → 2 422–2 505 | 1 554–1 606 → 1 544–1 595 |
  | Opening the viewer with its plugins | 186–197 → 203–214 | 177–183 → 187–194 |
  | Write-back | 8 → 8 | 68 → 68 |

  The lasso now sends the full frame where 3c80506 sent a small diff (the same trade as for the release frame of a pan). The Gallery sends the same in both versions, about 25 KB per tile as PNG data URIs; over this link 100 tiles take about 1.6 s, longer than the kernel needs to render them. That is the largest remaining remote cost among the cell-table operations; JPEG tiles would cut it, and are not done.

---

### **Files Changed**
- `ueler/viewer/image_display.py` — `update_patches` matches all selected cells in one `np.isin` pass.
- `ueler/viewer/channel_grid_view.py` — the same for the channel grid's panes.
- `ueler/viewer/plugin/cell_gallery.py` — `_fov_scratch` and `_gallery_channel_reader`; `_RenderContext.fov_arrays`; tiles share one FOV's decoded mask and channels.
- `ueler/rendering/engine.py` — `render_crop_to_array(channel_reader=...)`.
- `tools/benchmark/run.py` — `--shown`.
- `tools/benchmark/compare.py` — `--shown`, the opening and peak-memory rows, the table across datasets, `--link` and the KB and transfer columns of the cell-table report.
- `tools/benchmark/cells.py` — `WidgetTraffic`, `to_browser_kb` per scenario.
- `tools/benchmark/README.md` — channels shown, traffic and `--link`.
- `tests/test_selection_style.py` — only the selected cells of many are drawn.
- `tests/test_cell_gallery.py` — one decode per FOV for mask and channel, one FOV held, reading through the viewer's channel cache, tiles unchanged.
- `tests/test_benchmark_tools.py` — `shown_label`, the opening rows and the table across datasets, `WidgetTraffic`, the transfer column.
- `dev_note/benchmarks/channels_vs_3c80506.{md,json}`, `large_image_vs_3c80506.{md,json}`, `cells_large_image_vs_3c80506.{md,json}`, `cells_SML_transfer_vs_3c80506.{md,json}` — new results.
- `dev_note/topic_mask_rendering_highlighting_coloring.md`, `dev_note/topic_roi_gallery_expression.md` — the one-pass highlight, the shared decode and the tile size.

---

### **Tests**
```bash
python -m unittest tests.test_benchmark_tools tests.test_cell_gallery tests.test_selection_style
python tools/run_test_suite.py --max-skips 0
```
- ✅ All tests passed (1 926 on Python 3.10 and 3.12, none skipped)

---

## **Update Summary: step 7 — the headless runs on the server (commit pending)**

The kernel side of the remote setup: `compare.py` for the render path and for the cell-table operations, run in a terminal on the cluster node of the browser sessions, against 3c80506. Results in `dev_note/benchmarks/server_render_S_vs_3c80506.md`, `server_cells_S_vs_3c80506.md` and `server_render_M952_vs_3c80506.md` (the browser sessions' dataset and canvas).

---

### **Actions Taken**
- **Server recorded:**  
  2 × AMD EPYC 7763 (128 cores, 256 threads), 2 TB RAM, data on NFS v4 network storage, Linux 6.1, Python 3.10; shared with other users' jobs. Added to `remote_vs_3c80506.md` and the remote update summary above.
- **Datasets:**  
  first 4 FOVs of 1024² px, 3 000 cells each, generated with **5 channels** (the README's quick-start line, used by mistake in place of `--preset S`), so comparisons with the developer machine are approximate; then the render path again on the browser sessions' own dataset (preset M) and canvas (952 px), which is what the split below rests on.
- **Render path on the server** (pixel ratio 1, working tree sending JPEG, 3c80506 PNG):  
  every operation but the sharp frame after a drag is faster, as on the developer machine: pan step 126 ms (3c80506: 313), zoomed pan 22 ms (272), rectangle zoom 27 ms (200), add a channel 105 ms (360), mask outlines 115 ms (254), first FOV visit 244 ms (410), FOV visited before 69 ms (287). The whole-view pan step is slower than on the developer machine (126 against 33 ms there, with twice the channels), consistent with the slower JPEG encoding the kernel-side timer reported on this node; zoomed-in steps, which send small frames, are as fast (22 ms).
- **Cell-table operations on the server** (CSV, link 13.4 Mbit/s, 63 ms):  
  lasso 156 ms (3c80506: 322), Gallery 20 tiles 173 ms (457), 100 tiles 785 ms (2 395), table load 116 ms (175), write-back 231 ms (235), opening the viewer with its plugins 972 ms (922), peak memory 443 MB (431). The KB to the browser match the developer machine's, as they should: they do not depend on the machine.
- **Render path in the browser sessions' setup** (M, 952 px, JPEG):  
  add a channel 134 ms (3c80506: 707), mask outlines 141 ms (446), first FOV visit 410 ms (978), FOV visited before 114 ms (535), pan step 82 ms (612), rectangle zoom 57 ms (383). The frames match the sessions: 190–195 KB per widget change here, 190.8 KB in the browser.
- **Where the ~1 s of a remote widget change goes.**  
  The sessions' widget changes (three channels added, mask outlines, a first and a repeated FOV visit) need a median of about 134 ms in the kernel on this node in the headless run; transfer of the 191 KB frame takes about 0.18 s with the round trip, and the browser decodes it in 62 ms. That is about 0.37 s, against 0.98 s measured in the browser, while for 3c80506 the same sum (about 1.24 s) matches its 1.16 s.
- **The gap is the browser building widgets before it asks for the frame.**  
  The sessions' kernel-side records (`kernel_interactions` in the saved session files, kept outside the repository) time each widget change in the live kernel, from the message arriving to the frame sent. Adding a channel took 685–1 078 ms there in the working tree, of which render and encode were 65–160 ms; mask outlines and FOV switches took 154–403 ms. 3c80506 shows the same pattern (channel adds 1.0–1.8 s against about 0.55 s of render and encode), but its larger render and its PNG frames made the parts add up there. Two facts explain it:
  - matplotlib's `draw_idle` on the web canvas does not draw: it sends a `draw` event to the browser, and the frame is drawn and sent only when the browser answers with a draw request (`handle_draw`). The headless harness answers at once.
  - Adding a channel rebuilds the whole channel-controls panel (`update_controls` → `_rebuild_controls`): new boxes and labels for every channel shown and fresh `layout` and `style` objects for the reused controls, each a new widget model. Counted headless on preset S: 65 new widget models for the 4th channel, 79 for the 5th, 93 for the 6th (3c80506: 59, 73, 87). The browser creates a view for each, and tears down the old panel, before it answers the draw request; in VS Code over the remote link that took 0.5–0.9 s.
  So the gap is neither the network nor the kernel's render: it grows with the number of channels shown and would shrink if adding a channel created only the new channel's controls. Mask outlines and FOV switches create no such widgets, which is why they show no gap.
---

### **Files Changed**
- `dev_note/benchmarks/server_render_S_vs_3c80506.md`, `server_cells_S_vs_3c80506.md`, `server_render_M952_vs_3c80506.md` — new: the three reports (Markdown only; the server's mount path removed).
- `dev_note/benchmarks/remote_vs_3c80506.md` — the server's hardware in the setup line.

---

### **Tests**
- ✅ No code changed; the three runs completed with 3 runs per version.

---

## **Update Summary: adding a channel creates only that channel's controls (commit pending)**

The remote sessions' kernel-side records showed adding a channel spending 0.5–0.9 s waiting for the browser, which was building the channel-controls panel rebuilt on every add (previous summary). The panel now reuses what it built.

---

### **Actions Taken**
- **Rows, layouts and styles built once:**  
  `ImageMaskViewer._rebuild_controls` keeps each channel's row (`ui_component.channel_group_controls`) and each mask's row (`mask_row_controls`) and reuses them; reused controls no longer get fresh `layout`, `style` and `description` values, which were identical to those set at creation but each a new widget model. Slider ranges are still updated (unchanged values send nothing). A colour dropdown is re-laid out only when the colour list changes, since its width follows the longest name. A cached row that no longer holds its channel's controls (`_channel_group_holds`) is rebuilt.
- **Effect, counted headless** (preset S, channels whose controls were never built):  
  adding the 4th, 5th and 6th channel creates 19 widget models each, against 65, 79 and 93 before (3c80506: the same 65, 79, 93); a channel shown again, a reorder and a FOV switch create none. Kernel time of the control rebuild goes from 34 to 12–16 ms.
- **Ruled out:** updating the existing rows' children in place without caching rows (the `HBox`/`VBox` and their layouts would still be created anew per rebuild), and hiding rows of channels not shown instead of removing them (every channel would keep a row in the browser from the start, which with tens of channels is the cost being removed).
- **Not measured yet:** the effect in the browser. A remote session (`tools/benchmark/remote_session.ipynb`) would show it in the *Widget change* rows; the headless benchmark cannot, since it answers the draw request at once.

---

### **Files Changed**
- `ueler/viewer/main_viewer.py` — `_control_cache`, `_channel_group_holds`; `_rebuild_controls` reuses rows, layouts and styles.
- `ueler/viewer/ui_components.py` — `channel_group_controls`, `mask_row_controls`.
- `tests/test_channel_controls_reuse.py` — new: existing rows kept on an add, layouts and styles kept, a channel shown again gets its row back, slider ranges still follow the statistics, colour dropdowns re-laid out only when the colour list changes, a stale row rebuilt, mask rows built once.
- `dev_note/FOV_load_cycle.md` — the control rows built once, and why.

---

### **Tests**
```bash
python -m unittest tests.test_channel_controls_reuse tests.test_issue126_chip_reorder
python tools/run_test_suite.py --max-skips 0
```
- ✅ The new tests fail on the previous code (5 of 9) and pass now
- ✅ All tests passed (1 935 on Python 3.10 and 3.12, none skipped)

## **Update Summary: how large an image — the image-size ladder (commit pending)**

The cell scaling run (`scale.py`) steps the number of cells but times only cell-table operations. Nothing showed how image handling grows with the image edge at a fixed channel count, up to a whole-slide size. `imgsize.py` adds that axis.

---

### **Actions Taken**
- **`imgsize.py`:**  
  steps the image edge (default 2048, 4096, 8192, 16384, 32768 px) at 10 channels, 3 FOVs and the cell density of the 8192 px dataset (2 861 cells per megapixel), runs `run.py` on each step for the older commit and the working tree, interleaved, with 3 channels shown and with all shown, under `scale.py`'s memory cap (12 GB) and time limit. A step is marked *too slow* when any interactive operation takes over 10 s, and that version and channel setting is not run on larger steps. The table reports each pan as its parts: one step, the release to the sharp image, and the whole pan from press to sharp image, since a step renders a coarse preview and only the release renders the sharp image.
- **`run.py --progress`:**  
  writes each scenario to a JSON-lines file as it finishes, so a run stopped at the memory cap or time limit keeps what it measured.
- **`synth.py` in tiles above 16384 px:**  
  the distance transform with indices on a 32768² mask would need over 20 GB. Each tile is computed with a margin wider than the cell radius and the blur, so the labels equal those of the whole image (checked: identical) and only the noise is drawn per tile; masks of 4 GB and more are written as BigTIFF.
- **Ruled out:** a single 32768² FOV generated in one piece (memory), and stopping a step at the first slow operation (the remaining operations still say where the time goes).

---

### **Results**
Laptop (12 CPUs, 18 GB), kernel ms, median of 3 runs up to 8192 px and 1 run per version above. Full table in `dev_note/benchmarks/imgsize_vs_3c80506.md`.

- **Pan:** a step takes 35–40 ms at every size up to 32768² (3c80506: 0.29–7.5 s), the release to the sharp image 50–63 ms (42–45 ms). The whole pan of 10 steps takes 0.43–0.85 s up to 8192² with 3 channels shown and 1.7 s with all 10 (3c80506: 2.9–6.7 s and 19 s); at 16384² 2.2 s and 6.9 s (21.7 s and 74.9 s).
- **Where it stops:** the first visit of a FOV, which reads every channel shown in full. With all 10 channels shown it takes 5.2 s at 8192² and 22 s at 16384² (3c80506: 7.9 s and 32 s), so 16384² is *too slow* for both versions. With 3 shown, 16384² passes (7.3 s) and 32768² does not: the first visit takes 29 s in both versions and opening the viewer 13 s (20 s); peak memory 9.0 GB (8.3 GB).
- **Largest image handled** under the 10 s rule, 10 channels: 16384² with 3 shown, 8192² with all 10 shown, for both versions. The rule counts only the slowest operation, so it does not separate the versions; the pan, zoom and add-channel times do.
- **Generating the 32768² step** took about 45 minutes and 34 GB of disk.

---

### **Files Changed**
- `tools/benchmark/imgsize.py` — new: the image-size ladder.
- `tools/benchmark/run.py` — `--progress`, `progress_writer`, `_Noted`.
- `tools/benchmark/synth.py` — tiled labels and channel images above 16384 px, BigTIFF masks.
- `tests/test_benchmark_tools.py` — `ImageSizeLadderTests`: cell density, tiled labels equal untiled, tiled image matches up to noise, the summary takes the whole pan and its parts, a stopped run stands for its step, progress lines give the finished scenarios.
- `tools/benchmark/README.md` — section on `imgsize.py`.
- `dev_note/benchmarks/imgsize_vs_3c80506.md`, `.json` — results.

---

### **Tests**
```bash
python -m unittest tests.test_benchmark_tools
python tools/run_test_suite.py --max-skips 0
```

## **Update Summary: the image-size report — the first pan step and the pan with mask outlines (commit pending)**

The previous summary reported a pan step of 35–40 ms "at every size". That was the median of the 10 steps of a pan without mask outlines. The per-input latencies in the raw runs show two costs the median hid, so the statement holds only for the later steps of a pan without outlines.

---

### **Actions Taken**
- **First step recorded:**  
  `summarise_latency` stores the latency of the first input it summarises as `first_latency_ms`; `median_record` keeps that of the first repeat, since only the first pan of a FOV pays the one-off. `imgsize.py` reports it as *Pan, first step* and counts it as interactive for the 10 s rule.
- **Pan with mask outlines:**  
  `imgsize.py` reports `pan_full_view_with_masks` (one step, whole pan), which `run.py` already measured.
- **`--report-only`:**  
  rebuilds `imgsize.json` and `imgsize.md` from the raw runs (the full `run.py` output, else the progress lines), recomputing each operation from the inputs' latencies and keeping outcomes and peak memory. The report in `dev_note/benchmarks/` was rebuilt this way, without new runs.

---

### **Results**
Working tree, kernel ms (3c80506 in brackets):

- **First step of the first whole-FOV pan:** 38–41 ms up to 4096²; 443 at 8192² with 3 channels shown and 1 278 with all 10; 1 770 and 6 441 at 16384²; 6 781 at 32768² with 3 shown. The original had no one-off: every step cost 0.29–7.5 s. The later steps stay at 35–40 ms at every size, so the whole pan stays far shorter.
- **Pan with mask outlines, one step:** 47–51 at 2048², 93–96 at 4096², 308–322 at 8192², 1 119–1 322 at 16384², 4 759 at 32768² (384–745, 522–1 014, 1 119–2 325, 3 753–8 989, 13 776). The outlines appear to be drawn at full resolution on each preview step; that the preview path should draw them on the coarse image is a lead, not verified.
- **Zoom to a rectangle** grows too: 308 ms at 8192² with 3 shown, 1 172 with all 10, 1 110 and 4 670 at 16384². This was already in the table.
- No outcome changed under the 10 s rule except that 3c80506's pan with outlines at 32768² now also counts as too slow (13.8 s); that step was already too slow.

---

### **Files Changed**
- `tools/benchmark/run.py` — `first_latency_ms` in `summarise_latency` and `median_record`.
- `tools/benchmark/imgsize.py` — first step and pan-with-outlines columns, `read_run`, `rebuild`, `--report-only`; `summarise` drops missing values.
- `tests/test_benchmark_tools.py` — the summary takes the first step and the pan with masks; the first step kept beside the median; the report rebuilt from raw runs.
- `tools/benchmark/README.md` — the new columns and `--report-only`.
- `dev_note/benchmarks/imgsize_vs_3c80506.md`, `.json` — rebuilt.

---

### **Tests**
```bash
python -m unittest tests.test_benchmark_tools
python tools/run_test_suite.py --max-skips 0
```


## **Update Summary: a BioImage Archive study, cold and warm cache, on Binder and locally (commit pending)**

The benchmarks so far read synthetic data from local disk. The Binder demo streams a BioImage Archive study instead, and there the cost a user notices is the first read of each FOV, which goes over the network; once the data are cached, interaction should cost what it costs locally. Nothing measured that.

---

### **Actions Taken**
- **`bia_run.py`:**  
  times `run.py`'s scenarios on a study opened with `run_viewer_bia`, in a cold pass (workspace emptied first) and a warm pass (a new process on the filled cache), alternating over `--runs` pairs, plus attaching the cell table and the MB fetched into the cache. A process per pass, so nothing is kept in memory between passes and *warm* means the disk cache only. `--report` puts several result folders side by side, for Binder against a local machine.
- **Failures of the archive are handled, not hidden:**  
  `ftp.ebi.ac.uk` refuses connections and drops transfers at times. A failed pass is retried after a pause; a cold pass starts again from an empty workspace, so a half-filled cache is never timed as cold; a run whose cold pass fails for good gets no warm pass. Failures are listed in the report.
- **`binder_benchmark.ipynb`:**  
  runs `bia_run.py` on Binder, shows the table, measures the browser–kernel link with `remote_kit.LinkProbe` and zips the results for download.
- **`run.Session(viewer_factory=...)`:**  
  the harness takes a callable that builds the viewer, so it can drive a BIA viewer as well as a local folder.

---

### **First local attempt (2026-12-27)**
No complete result. In one attempt the cold pass broke off and the following warm pass fetched the remaining 48 MB; its interactions on cached data took 36–67 ms (pan, zoom, adding a channel, mask outlines), opening the viewer and a first FOV visit about 6.5 s each and attaching the cell table 7.3 s, which may still include network time. In the next run all eight cold attempts failed within about 15 minutes: five refused or dropped connections, three transfers cut off part-way (for example 1.9 of 5.2 MB). UELer does not retry a truncated download, so the whole open fails; that is a robustness question for the BIA loader, separate from this benchmark.

---

### **Files Changed**
- `tools/benchmark/bia_run.py` — new.
- `tools/benchmark/binder_benchmark.ipynb` — new.
- `tools/benchmark/run.py` — `Session(viewer_factory=...)`.
- `tests/test_benchmark_tools.py` — the summary adds the first channel and the cell table; a failed cold pass is retried from an empty cache; no warm pass after a cold pass that failed.
- `tools/benchmark/README.md` — the new section.

---

### **Tests**
```bash
python -m unittest tests.test_benchmark_tools
python tools/run_test_suite.py --max-skips 0
```


## **Update Summary: the cold/warm benchmark — warm passes start from the same settings, and an incomplete cache rejects the run (commit pending)**

The first Binder runs (after the proxy fix in `issue110_bia_streaming.md`) completed two cold/warm pairs, and both warm passes reported no time for the first visit to another FOV; the second warm pass also fetched 12 MB.

---

### **Actions Taken**
- **Found the missing FOV time:**  
  the viewer saves every control's value in `<workspace>/.UELer/widget_states.json` and restores it at start. The cold pass ends on the second FOV (`fov_switch_warm` goes back to it), so the warm pass opened on that FOV and its first FOV switch changed nothing: no frame, no latency. Confirmed in a local workspace, where the saved `image_selector` was the second FOV and the channels those the cold pass ended with. `bia_run.py` now removes `.UELer` before each warm pass and keeps the downloaded files, so both passes start on the first FOV with no channels shown.
- **A warm pass that downloads rejects its run:**  
  a cold pass can finish while a fetch failed and the viewer carried on without the file (the 72 MB cold pass on Binder against 84 MB in the clean one). The warm pass then fetches it, which is the observable sign. Both passes of such a run are now recorded as failed.
- **Found, not changed: a warm pass still needs the archive.**  
  The study's file listing and each FOV zip's central directory are kept in memory only, so every new process reads them again: a warm open took 6.9 s with nothing downloaded on Binder, and locally every warm attempt failed while the archive refused connections ("No FOVs found in the BIA study" is a listing that did not come back). Keeping both in the workspace cache is a change to `bia_loader.py`, together with retrying failed reads.

---

### **Binder runs so far (2026-12-27, one clean pair)**
Cold: open 18.5 s, adding a channel 1.27 s, first visit to another FOV 41.2 s, 84 MB fetched, 85 s for the pass. Warm: open 6.9 s, adding a channel 165 ms, 0 MB fetched; the FOV visit unmeasured, for the reason above. Seven of ten cold attempts failed on refused connections, TLS errors, a server disconnect and a transfer cut off at 128 KB of 5.2 MB. Not enough for medians.

---

### **Files Changed**
- `tools/benchmark/bia_run.py` — `.UELer` removed before warm passes; a warm pass that fetches rejects the run; docstring states what a warm pass still reads from the archive.
- `tests/test_benchmark_tools.py` — the warm pass starts without the cold pass's settings; a warm pass that downloads rejects the run.

---

### **Tests**
```bash
python -m unittest tests.test_benchmark_tools
python tools/run_test_suite.py --max-skips 0
```
