# Issue #110 — Stream-load images from the BioImage Archive (BIA)

## Problem

UELer only read datasets from a local directory. `run_viewer(base_folder, ...)` validated
`base_folder` as an existing local dir and `ImageMaskViewer.__init__` discovered FOVs with
`os.listdir`/`glob`; all reads used `dask_image.imread`/`tifffile` on local paths. Exploring a
public BioImage Archive study therefore required downloading the whole dataset first.

Issue #110 asks to explore a BIA study (an `S-BIAD*` accession) **without** a full download.
The hard part is that BIA studies have **no standard folder layout**.

## Decisions (agreed with the maintainer)

- **Descriptor-first structure handling.** An optional JSON descriptor maps the study file
  tree onto FOVs / channels / masks. Auto-detection is a convenience limited to the two clean
  layouts that mirror UELer's local modes (folder-per-FOV, OME-TIFF-per-FOV).
- **Stream + download/cache fallback.** Byte-range streaming via `fsspec` is only fast for
  pyramidal / cloud-optimised files. Pyramidal OME-TIFFs are streamed; everything else is
  downloaded once into a local cache and read with the existing local loaders.
- **OME-Zarr (NGFF) deferred to a later phase.**
- **Entry point accepts an accession id or a direct base URL.**

## Reference dataset — `S-BIAD2557` (lab's own MIBI study)

Verified structure (folder-per-FOV, matches UELer's local folder mode directly):

```
Files/spatial_murine_iCCAvsHCC/
  image_data/<FOV>/<channel>.tiff                   # per-channel MIBI TIFFs (~8 MB, single-res)
  segmentation/cleaned_mask/<FOV>_cleaned_mask.tiff # <fov>_<name>.tiff — matches load_masks_for_fov
  tumor_border/<FOV>.csv, extracellular_region/, SMA_positive_pixels/   # region CSVs (out of scope)
```

Confirmed facts that shaped the implementation:
- `/info` returns `ftpLink = ftp://ftp.ebi.ac.uk/pub/databases/biostudies/S-BIAD/557/S-BIAD2557`
  (the `pub/databases` path — differs from other studies' `fire` path, so the base **must** be
  resolved from the API, never hardcoded).
- The HTTPS mirror serves an Apache autoindex and honours `Accept-Ranges: bytes`.
- The channel TIFFs are single-resolution → S-BIAD2557 uses the download-and-cache path; files
  are small and fetched per opened channel, so caching is efficient.

## Implementation

New module **`ueler/bia_loader.py`**:
- `_open_remote` (fsspec HTTP handle), `_is_streamable` (pyramid / size heuristic),
  `_download` (atomic download-once cache).
- `BIAStudyIndex` — resolves an accession via the BioStudies `/info` endpoint (or takes a base
  URL) and enumerates files by crawling the Apache autoindex (`_parse_autoindex`), cached.
- `_layout_from_descriptor` / `_auto_detect_layout` → `BIALayout` (`folder` | `ome-tiff`).
- `BIADataSource` — the object handed to the viewer: `list_fovs`, `open_fov`, `load_channel`,
  `prefetch_masks/annotations`, `masks_folder`/`annotations_folder`, `has_masks/has_annotations`.

Reuse of existing loaders (the practicality win):
- Folder channels → `_download` then unchanged `load_one_channel_fov` (squeeze/rechunk/stats)
  pointed at a `<fov>/<channel>.tiff` cache root.
- Masks/annotations → `prefetch_*` downloads matching files into a flat local dir; the viewer
  then runs the unchanged `load_masks_for_fov` / `load_annotations_for_fov`.
- OME FOVs → `OMEFovWrapper`, streamed (new `opener=` parameter feeds a remote handle to
  `tifffile.TiffFile`) when pyramidal, otherwise downloaded and opened locally.

`ueler/data_loader.py`: `OMEFovWrapper.__init__` gains `opener=None` (+ remote-handle close in
`close()`); `extract_ome_channel_names` gains `opener=None`.

`ueler/viewer/main_viewer.py`: `ImageMaskViewer.__init__` gains `data_source=None`. When set:
`_fov_mode = "bia"`; FOV discovery, `load_fov` image population + channel fill, and mask/
annotation prefetch route through the data source. `base_folder` is a local workspace dir so
every existing `.UELer` write (ROIs, checkpoints, widget states, maps, palettes) is unchanged.

`ueler/runner.py`: new `run_viewer_bia(source, *, descriptor=None, local_dir=None, ...)` +
shared `_finalise_viewer` tail; workspace default `~/.ueler/bia/<accession>/` with `cache/`
subdir. Exported from `ueler/__init__.py`. Deps declared in `pyproject.toml`
(`fsspec[http]`, `requests`, `tifffile`).

### Local workspace layout

```
~/.ueler/bia/<accession>/
  .UELer/            # persistent user work (ROIs, checkpoints, widget states, maps, palettes)
  cache/
    channels/<FOV>/<channel>.tiff   # downloaded folder-mode channels
    ome/<FOV>.ome.tiff              # downloaded non-pyramidal OME FOVs
    masks_flat/<FOV>_<name>.tiff    # downloaded masks
```
`cache/` is disposable (re-downloaded on demand); `.UELer/` holds the user's work.

## Tests

`tests/test_issue110_bia_loader.py` (22 tests, network mocked): URL rewrite + autoindex
parsing; accession→HTTPS resolution; descriptor + auto-detect classification (folder / OME);
folder-mode `list_fovs` / `_channels_for` / `load_channel` (reuses `load_one_channel_fov`) /
mask prefetch; OME stream-vs-cache selection; `run_viewer_bia` wiring (workspace created,
`data_source` passed, `_normalise_directory` never called, JSON-file descriptor).

Live smoke test against real `S-BIAD2557`: base URL resolved, **562 FOVs**, 30 channels for
FOV0, masks detected, one channel (8.4 MB) downloaded to cache, mask prefetched — all OK.

Full suite: no new failures/errors vs. baseline (20 failures / 40 errors pre-existing, identical
before and after).

## Descriptor reference

```jsonc
{
  "mode": "folder",                 // "folder" | "ome-tiff"
  "base": "Files/.../image_data",   // folder mode: dir whose subdirs (or .zip files) are FOVs
  "fov_container": "zip",           // optional: each FOV is a <FOV>.zip of channel TIFFs
  "fov_glob": "Files/.../*.ome.tiff", // ome mode: glob for per-FOV OME files
  "cell_table": "Files/.../cell_table.csv",  // optional (#140); .parquet is read lazily (#140 reply); or {"path": …, "fov_column": …}

  // Masks: either the single-dir legacy form...
  "mask_dir": "Files/.../cleaned_mask",
  "mask_glob": "{fov}_*.tiff",      // files already named <fov>_<label>.tiff → label = suffix

  // ...or a list of sources (multiple mask folders, <fov>.tiff naming, per-FOV subfolders):
  "masks": [
    {"dir": "Files/segmentation_masks", "name": "segmentation"}, // match defaults to {fov}.*
    {"dir": "Files/follicle_masks",      "name": "follicle"},
    {"dir": "Files/mask_dir",            "per_fov": true}         // reads <dir>/<fov>/*.tiff; label = stem
  ]
  // "annotations": [...]  // same shape as "masks"
}
```

Source resolution rules:
- **`name`** → the cached file is renamed to `<fov>_<name>.tiff` so the UELer label is `name`
  (this is how studies that name masks `<fov>.tiff` are supported). Without a `name`, the original
  filename is kept and the label is the `<fov>_` suffix (legacy).
- **`per_fov: true`** → the source's rasters live in `<dir>/<fov>/*.tiff`; each file's stem becomes
  the label (cached as `<fov>_<stem>.tiff`). Default `match` is `*.tif*`.
- **`match`** (with `{fov}`) can override per source; defaults to `{fov}.*` (named), `{fov}_*`
  (unnamed flat), or `*.tif*` (per-FOV).

`fov_container: "zip"` (folder mode) means each FOV is a `<FOV>.zip` archive of channel TIFFs.
`list_fovs` lists the `.zip` files; a single channel is read out of the remote zip via
`zipfile.ZipFile` over an `fsspec` HTTP handle — only that member's bytes (+ the central directory)
are fetched, then cached to `channels/<fov>/<channel>.tiff`. No full-archive download.

**Worked examples**
- `S-BIAD2557` (folder-per-FOV, masks `<fov>_cleaned_mask.tiff`, single dir): use `mask_dir` +
  `mask_glob="{fov}_*.tiff"`.
- `S-BIAD2864` (folder-per-FOV under `Files/image_data`; masks `<fov>.tiff` in **two** folders
  `segmentation_masks/` and `follicle_masks/`; base path `fire/…`): use the `masks` list with
  `name`s. Verified live: 166 FOVs, 40 channels, masks cached as `<fov>_segmentation.tiff` /
  `<fov>_follicle.tiff`.
- `S-BIAD2708` (DCIS; **zipped FOVs** `image_data/<FOV>.zip`; masks in a **per-FOV subfolder**
  `mask_dir/<FOV>/{ducts,myoep}_labeled.tiff` + flat `segmentation/deepcell_output/<FOV>_*.tiff`):
  ```json
  {
    "mode": "folder",
    "fov_container": "zip",
    "base": "Files/DCIS/image_data",
    "masks": [
      {"dir": "Files/DCIS/mask_dir", "per_fov": true},
      {"dir": "Files/DCIS/segmentation/deepcell_output", "match": "{fov}_*.tiff"}
    ]
  }
  ```
  Verified live: 162 FOVs, 48 channels/zip; opening one channel fetched **41 KB out of the 31 MB
  zip** (per-member range read); masks cached as `<fov>_ducts_labeled.tiff`, `<fov>_myoep_labeled.tiff`,
  `<fov>_nuclear.tiff`, `<fov>_whole_cell.tiff`.

## Follow-up: zipped-FOV studies (S-BIAD2708)

Added `fov_container: "zip"` (folder mode) so studies that pack each FOV's channels into a
`<FOV>.zip` are supported without downloading the archive — a single channel is read from the remote
zip via `zipfile.ZipFile` over an `fsspec` HTTP handle (per-member byte-range read), then cached like
any other channel. Also added `per_fov: true` mask/annotation sources for masks stored in a per-FOV
subfolder (`<dir>/<fov>/*.tiff`). New module helpers: `_open_zip`, `_zip_members`, `_extract_member`;
`BIADataSource` gains `_is_zip`, `_zip_url`, `_zip_channel_map` and a zip branch in
`list_fovs`/`open_fov`/`load_channel`. 7 new unit tests; verified live on S-BIAD2708.

## Follow-up: guard against huge non-pyramidal OME downloads

Some studies (e.g. `S-BSST2926`) ship enormous *single-resolution* OME-TIFFs (55.9 GB / 20.2 GB,
`CYX` 18636², 29 ch, tiled as full-width strips, **no pyramid**). Streaming only helps with a
pyramid, so these hit the cache fallback — which would silently download tens of GB. `open_fov` now
checks `_remote_size` for a non-pyramidal OME and **raises a clear error above `max_download_bytes`
(default 2 GiB)** instead of downloading. `BIADataSource(..., max_download_bytes=…)` /
`run_viewer_bia(..., max_download_bytes=…)` raise the ceiling for anyone who truly wants the full
download. Verified live on `S-BSST2926` (raises; no download). `MAX_OME_CACHE_BYTES` constant;
2 new tests (refuse huge / override allows).

## Known limitations / future work

- Streaming (byte-range, no download) is used for pyramidal OME-TIFFs and for single zip members;
  folder-mode plain files and *reasonably sized* non-pyramidal OME files use the download-and-cache
  path. **Huge non-pyramidal OME-TIFFs are refused** (see above) — they need a pyramidal/OME-Zarr
  copy or a local download. A one-time "build & cache a downsampled overview" path could lift this
  later.
- OME-Zarr (NGFF) not yet supported (phase 2).
- Region CSVs (`tumor_border/` etc. in S-BIAD2557) are not imported.
- Auto-detection covers folder-per-FOV, OME-TIFF-per-FOV, and zip-container FOVs; masks generally
  still need a descriptor.

## Follow-up: the study's cell table (#140) and S-BIAD2557's move to zipped FOVs

The descriptor gained a `cell_table` key so a study's own cell table can be loaded through the same path as its images:

```jsonc
"cell_table": "Files/.../cell_table.csv"
"cell_table": {"path": "Files/.../cell_table.csv", "fov_column": "fov"}   // when the FOV id lives elsewhere
```

`BIADataSource.has_cell_table` / `cell_table_url` / `fetch_cell_table(fovs=None, force=False)` cache it under `cache/tables/`. With `fovs=` the remote CSV is streamed through `_filter_csv_rows` and only the matching rows are written (`<stem>__fovs-<n>-<digest>.csv`), so a large table is never held in memory or on disk — `S-BIAD2557`'s is 361 MB / 439,339 rows × 50 columns / ~400 MB once parsed, against 12.4 MB / 14,344 rows / 13 MB parsed for a 12-FOV slice. The whole remote file is still read either way: a CSV has no index, and sampling `S-BIAD2557` at five offsets showed rows grouped per FOV but **not** globally sorted, so there is no safe early exit. A non-CSV table (`.h5ad`) ignores `fovs` with a warning and downloads whole. Entry points: `run_viewer_bia(..., cell_table=True, cell_table_fovs=[...])` and `ueler.load_bia_cell_table(viewer, fovs=..., force=...)`, plus the read-only `ImageMaskViewer.data_source` property.

**`S-BIAD2557` no longer has folder-per-FOV images.** `Files/spatial_murine_iCCAvsHCC/image_data/` now holds one `<FOV>.zip` of channel TIFFs per FOV (~100 MB each, 562 of them), so the reference descriptor above — and every copy of it in the README, the docs and the notebooks — resolved 0 FOVs until `"fov_container": "zip"` was added. The study's HTTPS base also moved from the `pub/databases/` path to `fire/`, which the BioStudies `/info` resolution absorbs silently — the reason for never hardcoding it. Verified live after the change: 562 FOVs, 30 channels for FOV 0, one channel read out of a 100 MB zip in ~5 s, masks still `<fov>_cleaned_mask.tiff` under `segmentation/cleaned_mask`.

## Follow-up: a Parquet cell table is read in place (#140 reply)

The `cell_table` key needs no new syntax for this — the **suffix decides**. A `.parquet` (or `.pq`) table is never downloaded: `BIADataSource.open_cell_table_source()` opens it over an fsspec HTTP handle held for the session and hands back a `ParquetSource`, and `runner._attach_bia_cell_table` routes both `run_viewer_bia(..., cell_table=True)` and `ueler.load_bia_cell_table(viewer)` to it. `BIADataSource.cell_table_is_parquet` is the test. `fetch_cell_table` is untouched and remains the only route for a CSV, which has no column index.

`fovs=` is ignored for a Parquet table, with a log line rather than an error: the design is row-*complete*, so every row is available from the start and there is nothing to restrict. The reason for that is not convenience — `MaskPainter._compute_auto_range` and the heatmap/FlowSOM/histogram gates are whole-table statistics, and a row-lazy table would silently redefine them as "over the FOVs you happened to open".

**`S-BIAD2557` now publishes `pCSL005_cell_table.parquet` beside the CSV**, so the descriptor in the Binder notebook, `run_ueler_BIA.ipynb`, the README and both docs pages points at it and no longer passes `fovs=`. Against the live study: the viewer opens with all **439,339 rows across 455 FOVs in 3.3 s**, having fetched the footer plus the 9.1 MB spine (6.0% of the file); one marker column is 3.8 MB and ~2.5 s; `lineage_level1` is 0.3 s. The published file is pandas' default output — float64, uncompressed, **one row group** — so it is 150 MB against the ~86 MB `tools/cell_table_to_parquet.py` would produce, and a marker column costs 3.8 MB rather than ~2.1 MB. A single row group is not a problem for this reader: it means exactly one range request per column, which is the best case for round trips.

Measured earlier against the 12-FOV slice cached above (14,344 rows × 50 columns, 12.4 MB CSV → 2.97 MB Parquet) over HTTP with 25 ms of latency per request: the viewer opens in 0.35 s having fetched 340 KB (11.4%, the footer plus the spine) and knows all 50 column names and dtypes; one marker column costs 72 KB and 0.04 s; a second ask for it costs nothing; materialising all 50 costs 2.73 MB and 0.66 s. See `dev_note/issue_tracking/cell_table_parquet_streaming.md` for the design and the full measurement set.

## Follow-up: gallery tiles without masks, and an empty hover tooltip, in streaming mode

Two reports from using `S-BIAD2557` with its Parquet cell table: the cell gallery showed no mask outlines even while the main viewer displayed the masks, and the hover tooltip in the main viewer showed no marker or label values. Both reproduced against the live study in a fresh workspace, and both turned out to be lazy-loading gaps rather than anything in the streaming of the mask files themselves — the masks were downloaded and cached correctly every time.

### Root causes

* **The gallery looked the mask up under the wrong name.** The gallery, the mask painter, the linked-plot highlights and the export all find the cell mask through `viewer.mask_key`; the main viewer draws masks from the `mask_display_controls` checkboxes and never consults it, which is why the two disagreed. `S-BIAD2557`'s only mask layer is `cleaned_mask`, which none of `MASK_FIELD.preferred` (`whole_cell`, `cell`, `nuclear`, `nucleus`) name, so `apply_options` kept the shipped default `whole_cell` under its "never swap an unrecognised key for a guess" rule. In painted-colour mode a missing mask array also skips the fallback to the viewer's own overlay, so the tiles had no masks at all — the rendered tiles were byte-identical with and without the overlay snapshot. The maintainer's own workspace was unaffected because its `widget_states.json` already held `mask_key: cleaned_mask`, which is what made this look like a streaming bug rather than a first-run one.
* **The tooltip read a row that only had the spine.** A Parquet cell table (#141) materialises `fov`, the label and the coordinates up front and every other column on request. The hover path (`_lookup_mask_hit` → `resolve_cell_record`) never requested the displayed channels or the ticked labels, so the resolved row held six columns and `process_hover_event` found none of the names it was asked to show. This is the call-site class the #141 plan warned about — a `name in row.index` test that silently answers "no" for a column that exists but is not loaded — on a site that plan did not list.

### Actions taken

* **`apply_options` takes a `default=`** (`ueler/viewer/data_mapping.py`). When the current value is still that shipped default and neither it nor any preferred alias is among the options, the first option is selected. Only `refresh_data_mapping_options` passes it, and only for `MASK_FIELD`: any mask layer that exists beats one that does not, whereas "the first column" is an arbitrary pick for a coordinate, so the column fields keep the old rule and the setup dialog. A value the user typed is still kept, since the default is the one value nobody chose. A `widget_states.json` that saved `whole_cell` earlier is corrected the same way on the next open, because the refresh in `after_all_plugins_loaded` runs after the restore.
* **The tooltip materialises its own columns** (`ueler/viewer/main_viewer.py`): `_tooltip_columns` lists the selected channels and `selected_tooltip_labels`, and `_ensure_tooltip_columns` passes them to `ensure_columns` just before `resolve_cell_record`. Names that are not columns (a channel with no marker column) are ignored by `ensure_columns`, and an eager table makes it a no-op. The fetch happens on the first hover that needs a column — about 2.5 s per marker column on `S-BIAD2557`, once — and is free afterwards; doing it at channel selection instead would charge every image-only channel change for a table read.
* **Both tooltips stop reusing a cached row** (`image_display.py`, `channel_grid_view.py`). `hit.cell_record` is resolved on every hover anyway, so the per-cell cache only ever served a row that could predate a column materialised since — hovering the same cell after ticking a label would have kept showing the old row.

### Files changed

* `ueler/viewer/data_mapping.py` — `apply_options(..., default=)`.
* `ueler/viewer/main_viewer.py` — `refresh_data_mapping_options` passes the mask default; new `_tooltip_columns` / `_ensure_tooltip_columns`, called from `_lookup_mask_hit`.
* `ueler/viewer/image_display.py`, `ueler/viewer/channel_grid_view.py` — use the fresh `hit.cell_record`.
* `tests/test_bia_mask_key_and_tooltip.py` — new, 8 tests.
* `dev_note/topic_viewer_runtime_ui.md` — the tooltip status line.

### Tests

```bash
python -m unittest tests/test_bia_mask_key_and_tooltip.py tests/test_issue142_setup_dialog.py
python tools/run_test_suite.py --max-skips 0
```

* ✅ 1393 tests, OK, none skipped.
* Live check against `S-BIAD2557` in an empty workspace: before, `mask_key` stayed `whole_cell`, gallery tiles were identical with and without the overlay in both colour modes, and the hovered row held only `cell_id` / `fov` / coordinates; after, `mask_key` is `cleaned_mask`, the tiles carry the outlines, and the row carries `mFoxP3` and `lineage_level1`.

**A trap worth recording:** the `ueler` micromamba environment has a non-editable install of `ueler` 0.5.1a3 in `site-packages`, so a script or notebook run from anywhere but the repo root (including `script/*.ipynb`) imports that copy, not the working tree. Reproductions must set `PYTHONPATH` to the repo, or the environment needs `pip install -e .`.


## **Update Summary: reads through a proxy named in the environment (commit pending)**

On some mybinder.org sessions the study's index loaded but the first image never did: `Cannot connect to host ftp.ebi.ac.uk:443 ssl:default [Connect call failed]`, on every attempt, for minutes, while a `urllib` request to the same file succeeded every time. The session's environment set `HTTPS_PROXY=http://squid:3128` (and `HTTP_PROXY`, `NO_PROXY=localhost,127.0.0.1,hub`): outbound traffic has to go through that proxy. `requests` and `urllib` read these variables by default; aiohttp, which fsspec's HTTP filesystem uses for the byte-range reads, does not unless the session is created with `trust_env=True`. Measured in that session with `fsspec.filesystem("http")`: 0 of 5 reads without it, 4 of 5 with it.

---

### **Actions Taken**
- **`HTTP_STORAGE_OPTIONS` in `bia_loader.py`:**  
  `{"client_kwargs": {"trust_env": True}}`, passed by `_open_remote`, which every streamed image, mask and FOV-zip read goes through.
- **`open_parquet_source`:**  
  sets `client_kwargs["trust_env"] = True` for http(s) URLs, under the caller's `storage_options`, so a caller can still pass `trust_env=False`.
- **Ruled out:** setting the proxy explicitly (`client_kwargs={"proxy": ...}`), which would have to reimplement `NO_PROXY`; aiohttp's `trust_env` already applies the same rules as `requests`.
- **Not done:** retries. Through the proxy one read in five still failed in that session, and one failed read stops the viewer's open (the same happens without a proxy when `ftp.ebi.ac.uk` refuses connections, as it did twice for 10–15 minutes on 2026-12-27). Retrying with a pause in `_open_remote` and the zip-member download would cover both; it needs its own decision on how long a user waits before the error is shown.

---

### **Files Changed**
- `ueler/bia_loader.py` — `HTTP_STORAGE_OPTIONS`; `_open_remote` passes it.
- `ueler/cell_table_source.py` — `open_parquet_source` trusts the environment for http(s) URLs.
- `tests/test_http_proxy.py` — a local forwarding proxy; both readers go through it; `trust_env=False` from the caller still connects directly.

---

### **Tests**
```bash
python -m unittest tests.test_http_proxy
python tools/run_test_suite.py --max-skips 0
```
- ✅ 1950 tests on Python 3.10 (34 more need a newer Python, not counted) and on Python 3.12, none skipped.
