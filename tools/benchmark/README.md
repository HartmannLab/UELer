# UELer render benchmark

Measures how long UELer's interactive operations take and where the time goes, without a browser. It covers load time, pan/zoom latency, memory and scaling, and serves as the before/after yardstick for render-path optimisations. Design notes on the render path: [`dev_note/main_viewer.md`](../../dev_note/main_viewer.md).

## Quick start

```bash
micromamba activate ueler
python tools/benchmark/synth.py /tmp/ueler_bench/small --fovs 4 --size 1024 --channels 5 --cells 3000
python tools/benchmark/run.py --data /tmp/ueler_bench/small --out /tmp/ueler_bench/results/small.json
```

`run.py` prints a Markdown table and, with `--out`, writes the full JSON plus a `.md` copy next to it. It always imports `ueler` from this repository, not from an installed copy, so results reflect the working tree (the JSON records the commit and whether `ueler/` had uncommitted changes).

For a before/after table, `compare.py` runs the same scenarios against an older commit and the working tree:

```bash
python tools/benchmark/compare.py --data /tmp/ueler_bench/small /tmp/ueler_bench/medium --dpr 1 2 --runs 3 --out /tmp/ueler_bench/compare
```

It extracts `ueler/` at `--before` (default `3c80506`, the v0.5.1-era nightly) with `git archive`, runs `run.py --ueler-src` against it and against the working tree, interleaving the two so machine drift hits both alike, and writes `compare.md` (median latency per operation over `--runs` processes) plus `compare.json` and every raw run.

Real datasets work too: `--data` takes either a `synth.py`-style root (`images/` + `masks/`) or a plain image folder, with `--masks` for the mask folder and `--channels` to choose channels.

## What it does

`run.py` builds the real `ImageMaskViewer` on an Agg-backed ipympl canvas and drives it through the same message path a browser uses: mouse events enter through `canvas.handle_event`, exactly as ipympl's front end sends them. The browser itself is replaced by a model of ipympl's `mpl_widget.js` handshake:

- when the kernel sends a `draw` request, the browser answers with a `draw` message only if it is not already waiting for an image (`waiting_for_image`), otherwise the request is dropped;
- receiving a PNG clears the waiting flag and becomes the frame on screen.

After every browser message (mouse event, draw request, widget change) the harness also runs what ipykernel runs after each comm message: IPython's `post_execute` event, onto which `%matplotlib widget` hooks a redraw of every stale figure. In a real session this hook is what delivers a render installed *during* a draw, one frame later. Interactive mode is on by default, as under `%matplotlib widget`; `--no-interactive` turns it off.

There is no event loop, so matplotlib timers (`canvas.new_timer`) are recorded instead of scheduled; after each interaction the pending ones are fired in interval order, as a real event loop would.

That makes measurable what wall time alone hides: how many renders and PNG frames one interaction costs, how many of those frames show an outdated image, and whether the latest render reaches the screen at all (**Latest render shown**). Dropped draw requests are kept in the JSON (`dropped_draw_requests`).

## Scenarios

| Scenario | What it does |
| --- | --- |
| add channel → k | Adds the k-th channel to the selection (first read of that channel) |
| pan_full_view / pan_zoomed_4x | 10-step pan drag with the pan tool, whole FOV / central quarter |
| zoom_rectangle | Rectangle-zoom drag into 40 % of the view |
| mask_overlay_on | Ticks the first mask's display checkbox |
| pan_full_view_with_masks | Pan drag with the mask outlines shown |
| fov_switch_cold / warm | From the full view, switches to an unvisited FOV / back to a cached one |
| fov_switch_cold_while_zoomed | Switches to an unvisited FOV while zoomed in 4× (the switch resets the view) |

Drags report the median of `--repeats` runs.

## Display

`--canvas-px` sets the square canvas edge in CSS pixels (default: the viewer's 600) and `--dpr` the browser's device pixel ratio (2 on a Retina screen). ipympl renders at CSS size × ratio, so the ratio sets the Agg draw, PNG encode and transfer size. The ratio is applied the way the browser does it, with a `set_device_pixel_ratio` message.

## Columns

- **Latency ms**: kernel time from the user's input until the PNG that shows the correct (latest) image is sent. For a pan this is per motion step, for a rectangle zoom the release, for a widget change the change itself; drags report the median over steps and repeats. Network transfer and browser decode come on top, as does one browser round trip for every frame sent before the correct one. **Frames until correct (KB)**: how many PNGs, and how much data, the browser receives up to and including the correct one.
- **Wall ms**: kernel time for the whole interaction. **ms / motion**: per mouse-motion event, i.e. the kernel-side cost of one pan frame.
- **Renders**: `render_image` calls (re-read + composite). Not `update_display` calls: since the render batching, a call made while a batch is open only records the request. **PNG frames / PNG KB**: what ipympl would send to the browser.
- **Stale PNG frames (KB)**: frames whose image was rasterised before the render installed during the same draw — the browser shows an outdated image until the next frame arrives.
- **Latest render shown**: whether the last frame sent at the end of the interaction contains the latest render. `no` means it does. Otherwise the browser is showing an outdated image: `+N ms (timer)` means a pending matplotlib timer (the viewer's 300 ms hover timer) triggers the draw that fixes it, and `until next event` means nothing pending will.
- **Stages**: each instrumented function's *self* time (excluding nested stages). matplotlib fires `draw_event` inside the Agg draw, so a re-render triggered from `on_draw` runs within `agg_draw`; the JSON also has inclusive `ms` and call counts.

| Stage | Function |
| --- | --- |
| read_channels | `engine._slice_and_materialise` / `_slice_downsampled` — slicing and materialising channel arrays (disk read + decode for lazy arrays) |
| composite_channels | `engine._composite_channels` — contrast scaling and colour blending |
| mask_overlay / annotation_overlay | `engine._apply_mask_overlays` / `_apply_annotation_overlay` |
| render_fov | `engine.render_fov_to_array` |
| update_display, load_fov, plugin_hooks, scale_bar | the viewer methods of those names (`plugin_hooks` = `inform_plugins`) |
| selection_outlines | `ImageDisplay.update_patches` |
| status_bar | `decorators._set_status_bar` |
| agg_draw | `FigureCanvasAgg.draw` — rasterising the figure |
| png_encode | `canvas.get_diff_image` — the PNG ipympl sends |

## Not measured

Network round-trip time, browser-side PNG decode and paint, and front-end widget rendering. On a remote setup each PNG frame additionally costs its transfer time (PNG KB ÷ bandwidth) plus one round trip. Run the benchmark on the machine that holds the data to include its storage.

### Drag preview

While a pan drag is in progress the viewer renders a coarse preview (`drag_preview_px`, 256 px across the view by default) and one sharp frame when the mouse is released. The pan rows therefore time the preview frames, and `release_latency_ms` / `release_kb` in the JSON (the "sharp frame after letting go" row in `compare.md`) time the sharp frame. `--drag-preview-px 0` turns the preview off, for a comparison with sharp frames throughout. `compare.md` also lists the KB sent until the correct image, the figure that matters on a remote connection.

### On a real device

The harness does not see network transfer or the browser. To time a live session on the device you use, run in the notebook (after `viewer` is shown):

```python
from ueler.viewer.latency_timer import LatencyTimer
timer = LatencyTimer(viewer)   # browser panel appears below the cell
# pan, zoom, release, switch FOV, add a channel ...
timer.report()                 # kernel-side summary
timer.stop()
```

The browser panel times each input until its frame is decoded on screen; `timer.report()` times the same interactions in the kernel. The difference is network plus browser.

### Frame format

`--frame-format png|jpeg|webp` (both `run.py` and `compare.py`) sets the viewer's frame format (Advanced Settings → Frame format). A version without the setting ignores it, so `compare.py` against an older commit compares PNG before with the chosen format after.

### Channels shown

`--shown N` (`run.py`) shows only the first N channels of the dataset; `compare.py --shown 3 0` runs one block per value (0 = all) and adds a table across datasets: adding a channel, a pan step, a first FOV visit, opening the viewer and peak memory, before → after. Every render block also lists the time to open the viewer, its first frame and the process's peak memory. With datasets that differ only in their channel count, this separates the channels a dataset holds from the channels on screen:

```bash
for c in 5 20 40 80; do python tools/benchmark/synth.py /tmp/ueler_bench/ch$c --fovs 4 --size 1024 --channels $c --cells 3000; done
python tools/benchmark/compare.py --data /tmp/ueler_bench/ch5 /tmp/ueler_bench/ch20 /tmp/ueler_bench/ch40 /tmp/ueler_bench/ch80 --dpr 1 --shown 3 0 --runs 3 --out /tmp/ueler_bench/compare_channels
```

In a run with all channels shown, the k-th add in `scenarios.add_channel` of the raw JSON is the latency with k channels on screen.

### Map mode

`map_run.py` lays the FOVs of a `synth.py` dataset out on a square grid, writes a map descriptor for them and times map activation, zooming in 4x and back out to the whole map, zooming in 2x and out, and a contrast change at the whole-map view. Each line lists latency, KB sent, the top stages, the channel cache's size and hit/miss counts and the number of cached tiles. Use a dataset larger than the channel cache's budget (512 MiB) to see what a real slide does, for example:

```bash
python tools/benchmark/synth.py /tmp/ueler_bench/map25 --fovs 25 --size 2048 --channels 6 --cells 2000
python tools/benchmark/map_run.py --data /tmp/ueler_bench/map25
```

## Cell-table operations

`cells.py` times what a user does with a cell table, on the same headless session as `run.py`:

| Scenario | What it does |
| --- | --- |
| load_table | Attaches `cell_table.<format>` (`--table-format csv`, `parquet` or `h5ad`) with `ueler.load_cell_table` |
| show_viewer | Builds the UI with the table attached (`display_ui`, its final IPython `display` switched off); this is when the plugins that work on cells are created |
| lasso_select | Shows the first mask layer, then completes a lasso loop around the central quarter of the FOV |
| gallery_20 / gallery_100 | Sends up to 500 cells of the FOV on screen to the Cell Gallery, shown as 20 and as 100 tiles |
| write_back | Writes the table, with what the plugins added, as h5ad (`get_cell_table_adata().write_h5ad`) |

Each scenario reports wall time, renders, frames and the process memory before and after it; the run reports its peak memory. It also reports what the scenario sends to the browser (`to_browser_kb`): the main canvas's frames plus every other widget message, counted where ipywidgets sends them (`Widget._send`), so the Gallery's tiles, the plots and the selection bar count the same in every version (`widget_kb_by_type` names the largest senders). `compare.py --suite cells --link MBIT_S RTT_MS` adds the transfer time over a link of that throughput and round trip, for example the one `remote_kit.LinkProbe` measured; that is what a remote user waits for on top of the kernel time. Write-back sends only a status line.

`synth.py --preset S|M|L` writes the datasets the plan uses (12 000, 250 000 and 1 000 000 cells), each with the table as CSV, Parquet and h5ad holding the same cells:

```bash
python tools/benchmark/synth.py /tmp/ueler_bench/M --preset M
python tools/benchmark/cells.py --data /tmp/ueler_bench/M --table-format parquet
python tools/benchmark/compare.py --suite cells --data /tmp/ueler_bench/S /tmp/ueler_bench/M --table-format csv h5ad --runs 3 --out /tmp/ueler_bench/compare_cells
```

### Older versions: `compat.py`

The scenarios call `compat.py`, one function per user action, never the viewer's internals directly. Everything that differs between versions belongs there, so the scenarios stay the same for every commit `compare.py` extracts. Each function goes through the entry point the viewer itself uses: the lasso tool's callback, the gallery's selection setter, a mask checkbox. A version that cannot do an action raises `compat.NotAvailable`, and the scenario shows `n/a` instead of failing the run. The baseline 3c80506 has every entry point under the same name, and runs all scenarios on today's dependencies (checked 2026-12-22).

## Scaling: where it stops coping

`scale.py` steps the dataset size up, FOVs and cells together, and runs `cells.py` on each step for an older commit (default 3c80506) and the working tree, interleaved. Each run is a child process watched by `scale.py`: its memory is polled against `--mem-cap-gb` (polling, because macOS does not enforce `setrlimit` address-space limits) and it is stopped after `--timeout-s`. An operation slower than `--slow-s` marks the step *too slow*, and the run goes on so the step keeps all its timings.

Per step and version the outcome is `ok`, `too slow`, `over memory cap`, `timed out` or `crashed`; `cells.py --progress` writes a line as each step starts and ends, so a stopped run shows the step it was in. A version that is stopped is not run on larger steps.

```bash
python tools/benchmark/scale.py --root /tmp/ueler_bench/scale --out /tmp/ueler_bench/scale_out
```

The default ladder is 125, 250, 500, 1 000 and 2 000 FOVs at 2 000 cells each (250 000 to 4 000 000 cells), 256 × 256 px images with 6 channels, a 12 GB memory cap, 30 minutes per run and 10 s per operation. Datasets are generated once into `--root` and reused.

### How large an image: `imgsize.py`

`imgsize.py` is the same idea along the other axis: it steps the image edge up at a fixed channel count, by default 2048, 4096, 8192, 16384 and 32768 px (the last a whole-slide size, 2 GB per channel), 10 channels, 3 FOVs per step and the cell density of the 8192 px large-image dataset. It runs `run.py` on each step for the older commit and the working tree, interleaved, once with 3 channels shown and once with all shown (`--shown 3 0`), under `scale.py`'s memory cap and time limit. `run.py --progress` writes each scenario as it finishes, so a run stopped at the cap keeps what it measured.

Per step it reports opening the viewer (to the first image), adding a channel, the first pan step and the median step, the release to the sharp image, the whole pan (10 steps, press to the sharp image after the release), the same pan with mask outlines shown, zooming, switching FOV and showing mask outlines, with peak memory. A run with an interactive operation over `--slow-s` is *too slow*; a version stopped or too slow at one size is not run on larger sizes of the same `--shown` series, so the last size it finished within the limits is the largest it handles. Three runs per step up to 8192 px and one from 16384 px on (`--runs`, `--runs-from`). The first step is listed apart because it can cost far more than the others: on a large image the first pan of a FOV builds the coarse preview the later steps reuse.

```bash
python tools/benchmark/imgsize.py --root /tmp/ueler_bench/imgsize --out /tmp/ueler_bench/imgsize_out
```

`--report-only` runs nothing and rebuilds `imgsize.json` and `imgsize.md` in `--out` from the raw runs, taking each operation again from the inputs' latencies; outcomes and peak memory stay as recorded.

`synth.py` builds images with an edge above 16384 px in tiles: each tile is computed with a margin wider than the cell radius and the blur, so the labels are those of the whole image and only the noise is drawn tile by tile. On a 12-core laptop with 18 GB of memory, generating the 32768 px step (3 FOVs, 10 channels) took about 45 minutes and 34 GB of disk; masks of that size are written as BigTIFF.

## A BioImage Archive study, cold and warm: `bia_run.py`

A study streamed from the BioImage Archive (the Binder demo, `script/run_ueler_binder.ipynb`) is fetched on first use: each FOV's channels and masks are range-read from the archive into the workspace cache and read from there afterwards. `bia_run.py` times `run.py`'s interactions on such a study twice, each pass in a new Python process: **cold**, with the workspace emptied first so every first read goes to the archive, and **warm**, on the filled cache so every read comes from local disk. It also times attaching the cell table and records how much was fetched into the cache. `--runs` cold/warm pairs (default 3) alternate; the report gives the median per pass.

```bash
python tools/benchmark/bia_run.py --out bia_local
python tools/benchmark/bia_run.py --report bia_binder bia_local --out bia_compare
```

The default study and layout are the Binder demo's (`S-BIAD2557`); `--source` and `--descriptor` take another. The archive's file server refuses connections or drops a transfer at times: a failed pass is retried (`--retries`, `--retry-wait-s`), a cold pass from an empty workspace again, and a run whose cold pass fails for good gets no warm pass, since its cache would be only partly filled. Each pass's output goes to `raw/<pass>_<run>.log`.

On Binder, open `binder_benchmark.ipynb` from the branch to measure (`https://mybinder.org/v2/gh/HartmannLab/UELer/<branch>?urlpath=%2Fdoc%2Ftree%2Ftools%2Fbenchmark%2Fbinder_benchmark.ipynb`). It runs `bia_run.py`, shows the table, measures the link between the browser and the Binder kernel with `remote_kit.LinkProbe`, and zips the results for download, since a Binder session's files are deleted when it ends.

## UELer on a remote server, from a browser

The scripts above time the kernel. When UELer and its data run on a server (a cluster's JupyterHub, VS Code connected to a remote kernel) and the user works in a local browser, every frame also crosses the network and is decoded by the browser; that needs a real browser and a person at it. `remote_session.ipynb` walks through one measured session, using `remote_kit.py`:

- `use_version("3c80506")` or `use_version("working tree")` before `import ueler`: the older commit is taken out of git as `compare.py` does. Restart the kernel to switch versions.
- `attach_timer(viewer)`: `LatencyTimer` loaded from this repository's `ueler/viewer/latency_timer.py` by file path, so the same timer measures every version (3c80506 predates it; it hooks only the figure canvas and `update_display`, which both versions have).
- `LinkProbe()`: round-trip time and kernel → browser throughput over widget messages, the channel the frames take, so it works in JupyterLab, the classic Notebook and VS Code.
- `FRAME_FORMAT` (default `jpeg`) sets the working tree's frame format (Advanced Settings → Frame format); 3c80506 always sends PNG. The format becomes part of the session's label, so the report shows `3c80506, png` and `working tree, jpeg` (and `working tree, png`, if sessions with PNG are run too) as separate columns, each later one compared with the older version.
- Every session starts with the same three channels, set by the notebook, and adds the same three: a frame's cost depends on how many channels are shown. The interactions are listed in the notebook (`remote_kit.INTERACTIONS`): pan, rectangle zoom, adding a channel, mask outlines, a cold and a warm FOV switch, three times each, a few seconds apart.
- `save(...)` writes the session to JSON, with the text pasted from the timer panel's copy box.

Run sessions alternately (old, new, old, new), at least three per version, on the same dataset, browser and network. Then:

```bash
python tools/benchmark/remote_report.py path/to/sessions --out remote_report.md
```

gives the median of each browser-side measure per version and setup, with the link measured in the same sessions next to it.

For the kernel side on the server, run `compare.py`, `cells.py` or `scale.py` in a terminal on the server, with the data on the server's storage.
