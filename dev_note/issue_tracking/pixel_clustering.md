# Pixel clustering: annotate pixels without a segmentation

**Status:** phase 1 built (2026-12-08): the method in `ueler/pixel_clustering.py`. Phase 2 built (2026-12-08 and 2026-12-11): pixel annotations added while the viewer runs, from the notebook or the panel, the section always shown, and the **Pixel clustering** panel, which runs in the background. Phase 2c built (2026-12-11): per-channel smoothing and nuclear exclusion computed while reading. Phase 2b built (2026-12-11): the classes are grouped, named and coloured in the Heatmap plugin. Phase 3 built (2026-12-17): Pixie's class names read with its `pixel_masks/` folder. Phases 1 to 2b shipped in 0.6.2-beta2; the items under **Later** stay open.

## Problem

The FlowSOM plugin clusters **cells**: its rows are cell-table rows, so it needs a segmentation and a cell table. Some analyses have neither, or do not want them: tissue compartments (stroma, epithelium, necrosis), extracellular structures (collagen, vessels), datasets where segmentation is unreliable. For these, the unit of analysis is the pixel.

UELer can already **show** a per-pixel class map: the **Pixel annotations** layer reads `<annotations_folder>/<fov>_<name>.tiff` as an integer class image and draws it as a filled overlay with a palette, a legend and editable class names (`load_annotations_for_fov` in `ueler/data_loader.py`). What it cannot do is **make** one. Pixel cluster maps have to come from an external pipeline such as Pixie (ark-analysis), whose output does load into that layer as it is (`pixel_masks/<fov>_pixel_mask.tiff`, values 1..N, 0 = background), but with class numbers instead of names.

## Goal

Cluster the pixels of one or more FOVs on chosen channels, group the clusters into named classes, and show the result in the Pixel annotations layer, all inside the viewer, on every data source UELer opens (folder, OME-TIFF, BioImage Archive, SpatialData), without writing a pixel table.

Scale: exploration of one to a few tens of FOVs in a notebook session. Cohort-scale batch clustering stays with Pixie, whose output UELer loads (phase 3 adds its class names).

## Method

Same preprocessing order, defaults and SOM engine as Pixie (ark-analysis `create_pixel_matrix`, `train_pixel_som`, `pixel_consensus_cluster`, read from the ark-analysis main branch on 2026-12-08), so the result is comparable and the method can be described as Pixie's. Only the storage differs.

| Step | Pixie | Default |
|---|---|---|
| 1. Channel scale | per channel and FOV, `quantile(img[img > 0], q)`, mean across FOVs; divide | q = 0.99 |
| 2. Pixel threshold | sum over channels of the scaled, **unblurred** image; per FOV `quantile(sum, q)`, mean across FOVs | q = 0.05 |
| 3. Blur | `ndimage.gaussian_filter` per channel on the scaled image | σ = 2 |
| 4. Drop pixels | keep pixels whose blurred channel sum is `> threshold` and not all zero | — |
| 5. Row normalisation | divide each pixel by its channel sum | — |
| 6. Second channel scale | per channel, `quantile` of the non-zero row-normalised values, mean across FOVs; applied to SOM input | q = 0.999 |
| 7. SOM | `pyFlowSOM.som` on a random pixel subset | 10 × 10, `rlen=1`, `alpha_range=(0.05, 0.01)`, subset 10 %, seed 42 |
| 8. Assign | nearest node (Euclidean) for every kept pixel; Pixie uses `pyFlowSOM.map_data_to_nodes`, UELer the same rule as a matrix product (see phase 1 record) | — |
| 9. Node profiles | mean row-normalised channel value per SOM node, pixel count per node | — |
| 10. Meta-clustering | node profiles z-scored per channel, clipped to ±cap, hierarchical clustering into k classes | k = 20, cap = 3 |

One point to check against `ark/phenotyping/cluster_helpers.py`, which the summary above did not read: where exactly step 6 is applied (training and assignment both, per the template notebook). Step 10 uses hierarchical clustering with `scipy.cluster.hierarchy`, as the cell heatmap does; this is treated as the same grouping as Pixie's consensus hierarchical clustering (decided 2026-12-08), so no separate consensus step is planned.

The optional Pixie pre-steps (extra smoothing of single channels, nuclear exclusion) were left out of phase 1 and added in phase 2c, computed per tile while reading; see below.

## Design: images in, images out, no pixel table

Pixie writes a feather table of every kept pixel × channel per FOV because each step runs as a table operation. None of the steps needs one: each works per pixel, per channel, or on a small sample. UELer works on the image in tiles and keeps only a sample in memory.

**Passes over the data** (each FOV is read tile by tile; channels read through one reader, see below):

1. **Statistics.** Per channel and FOV, the step-1 quantile (one channel at a time, full FOV, exact). Then, per tile, the scaled unblurred channel sum, from which a random pixel sample gives the step-2 quantile per FOV.
2. **Sample.** Per tile with a halo of `ceil(4σ)` pixels: scale, blur, drop, row-normalise; draw the training sample (step 7) and the sample for the step-6 quantile. Only the sample is kept. The halo makes a tiled blur equal to a whole-image blur inside the tile.
3. **Train** the SOM on the sample (scaled by step 6).
4. **Assign.** Per tile again: preprocess as in pass 2, assign every kept pixel, write the node id (1..100, 0 = dropped) into a `uint16` node image, and accumulate per-node channel sums and counts with `np.bincount` for step 9.

Reading each image three times is the price of not storing a table. It is acceptable for exploration; if reruns with new SOM settings prove slow, cache the pass-2 sample, which is small.

**Meta-clustering and naming** act on the node profiles (100 × channels), never on pixels. A class is a set of nodes; the class image is the node image passed through a lookup table (`lut[node_image]`), so regrouping into a different number of classes or moving a node between classes rewrites the class images without recomputing anything.

**Memory** is bounded by the tile size (default 512 × 512 plus halo, × channels) and the sample size, independent of the FOV size. Measured peak for a 40-channel FOV: about 0.6 GB at 1024² and 0.8 GB at 2048²; tiles of 1024 doubled it without being faster.

### Channel reader

`_open_channels(viewer, fov, channels)` in `ueler/spatialdata_export.py` already opens any FOV at full resolution, lazily, through a fresh reader that leaves the viewer's caches alone, for folder, OME-TIFF and BIA sources. It does not depend on `spatialdata`. Move it (with `_frame_index` and `_data_source`) to a small shared module, `ueler/fov_reader.py`, and import it from both places. SpatialData sources expose FOVs through the same data-source interface, so they come for free; check this in a test.

### Where the result is stored

The annotation layer reads from one folder and is hidden when there is none (`annotations_available` in `ImageViewer.__init__`). Results go into a folder UELer owns, under the dataset's settings directory:

```
<dataset_storage_dir>/pixel_annotations/
    <fov>_<name>.tiff            class image (uint16), read by the annotation layer
    <name>/
        nodes/<fov>.tiff         node image (uint16)
        model.json               channels, all parameters, step-1/2/6 values, SOM weights,
                                 node → class map, class names, per-node profiles and counts
```

The viewer loads annotations from `annotations_folder`, from folders added while it runs, and from this folder, in that order, and shows the layer when any has files. A name found in more than one folder is taken from the first, with a warning naming the file skipped (changed from "an error" when built: refusing would hide every layer of the FOV over one clash). Writing inside the dataset folder is avoided because remote and read-only sources have none.

A run writes into `<root>/.partial-<name>/` and moves its files into place only when it succeeds (added when the panel was built: the first version cleared an earlier result of the same name before running, so a cancelled replacement lost it). Result names cannot start with `.`, so the staging folder never clashes with a result, and the loader, which reads only the top level, never shows it.

The class names go to `annotation_class_labels[<name>]`, so the legend shows them and the existing palette editor edits them. `model.json` is the record of what was run; it also allows applying the trained model to further FOVs later without retraining (later option).

### Module layout

- `ueler/pixel_clustering.py`: no widgets. `PixelClusterParams` (dataclass with the defaults above); `compute_statistics`, `draw_sample`, `train`, `assign_fov` (writes the node image, returns sums and counts), `node_profiles`, `metacluster(profiles, k, cap)`, `write_classes(name, lut, names)`. Every function takes plain arrays or the channel reader, so it is testable without a viewer.
- `ueler/viewer/plugin/pixel_clustering.py`: the panel, a `PluginBase` subclass discovered like the other plugins.
- `ueler/viewer/main_viewer.py`: load the second annotation folder; a method to reload one annotation for every cached FOV after a run or regrouping.

### The panel

- **Input:** channel picker (the shared `build_channel_picker`), FOVs (current FOV by default, or a list), result name.
- **Settings** (collapsed): blur σ, the three quantiles, SOM size, passes, subset fraction, seed, tile size.
- **Run** on a background thread (changed from "FOV by FOV between kernel turns" at the maintainer's request), with a progress bar over the four stages and FOVs, a status line, and **Cancel**. The run is refused up front for fewer than two channels, no FOV, a bad name, a name already used without **Replace**, or a name that another annotation folder already holds (that folder would win and hide the result).
- **Classes:** a result picker over every saved result, a heatmap of the **class** mean profiles (each channel scaled to its highest class mean), a name field per class with its share of pixels, **Apply names**, and **Regroup** with a number of classes. Built without the node heatmap and dendrogram of the first plan: the class heatmap is what naming needs, and a node view is only useful with moving nodes between classes by hand, which is not built (`PixelClusterResult.set_lut` exists for it).

The cell heatmap plugin is built around cell-table rows and is not reused; the panel draws its own compact heatmap with Matplotlib on an Agg canvas. Reusing the main heatmap for node profiles is a later option if the two diverge in features users ask for.

### Dependencies

`pyFlowSOM` stays optional, as for the FlowSOM plugin; the panel says so when it is missing. Version 0.1.16 has wheels for Python 3.10–3.12 on Linux, macOS arm64 and Windows. Its metadata pins `numpy<2`, so a plain install downgrades numpy and breaks opencv and the SpatialData stack; the compiled code runs on numpy 2.2 and 2.5, so the docs must say `pip install --no-deps pyFlowSOM` (also for the FlowSOM plugin). Only training uses it. No dependency on ark-analysis.

## Implementation plan

### Phase 1: the method, without UI

1. Move `_open_channels` to `ueler/fov_reader.py`; keep the export tests passing.
2. `ueler/pixel_clustering.py`, passes 1–4, metaclustering, lookup and writing.
3. Tests (`tests/test_pixel_clustering.py`):
   - a synthetic FOV with three regions of distinct channel signatures is split into three classes that match the regions;
   - tiled preprocessing equals whole-image preprocessing (halo correctness), including tiles at the image edge;
   - the preprocessing matches a direct, table-style reference implementation of the Pixie steps on a small image (order and quantiles);
   - dropped pixels are 0 in the node and class images;
   - regrouping through the lookup table changes the class image and leaves the node image alone;
   - the same seed gives the same result;
   - the panel-free functions work with the folder and OME-TIFF readers.
4. Measure assignment time and peak memory on a real FOV (1k² and 2k², 20–40 channels) and set the default tile size from it.

### Phase 2: viewer and panel

1. ~~Load annotations from the second folder; the layer appears after the first run without a restart.~~ Built, and widened (2026-12-08): annotations of any kind can be added while the viewer runs, from a folder, from arrays or from a clustering result, with `viewer.add_pixel_annotations(...)` or the **Add folder** button; the **Pixel annotations** section is always shown, so nothing has to be set up before the viewer starts. See the record below.
2. ~~The panel as described.~~ Built (2026-12-11), running in the background; see the record below.
3. ~~Tests: the second folder is loaded and shown; a name clash is refused; class names reach the legend.~~ Built with item 1.
4. ~~Docs: a new page `docs/tutorials/pixel-clustering.md`, a line in `clustering-annotation.md` and the user-interface page, FAQ entry for `pyFlowSOM`.~~ Built with item 1, for the notebook; the panel's part with item 2.

### Phase 2b: name and group the classes in the heatmap plugin (plan, 2026-12-11; built, see the record below)

**Problem.** The panel built in phase 2 draws its own class heatmap and offers **Regroup** and a name field per class. That duplicates, in a weaker form, what the **Heatmap** plugin already does for cells: one row per cluster, z-scored profiles, a dendrogram with a cut the user drags, moving a row to another meta-cluster by hand (`meta_cluster_revised`), naming and colouring meta-clusters, and saving the result. The pixel step after the SOM is the same operation with SOM nodes as the rows and pixel classes as the meta-clusters. One tool for both is less code, and users learn it once.

**What stands in the way today** (`ueler/viewer/plugin/heatmap.py`, `heatmap_layers.py`):

- the rows come only from the cell table: `prepare_heatmap_data` groups `cell_table` by the cluster column (medians), and there are about 50 other references to the cell table in the layers;
- **Save** writes a cell-table column (`save_to_cell_table`);
- clicking a row shows, highlights or traces **cells** (`display_cells`, `highlight_cells`, `trace_cluster`, scatter and histogram links);
- the plugin loads only with a cell table, and only in the footer;
- `cut_tree` gives 0-based meta-cluster ids, while a pixel annotation needs 1..k, with 0 meaning no class.

**Approach: a profile source behind the heatmap.**

1. **A small source interface**, chosen by a **Source:** control in the heatmap. Each source provides:
   - the row profiles, a channels × rows table;
   - a row count per row, shown as row size;
   - the default cut;
   - a "save" action;
   - whether rows link to cells.

   Two sources:
   - **Cell table (today's behaviour, unchanged):** grouped medians of the chosen cluster column; save to a column; cell links on.
   - **Pixel clustering result:** the rows are the result's SOM nodes, from `model.json`, with no reading of images. Nodes with no pixels are left out, and their class stays 0. Save writes the node → class lookup and the class names (`PixelClusterResult.set_lut`, which rewrites the class images), passes the colours to the annotation palette, and calls `viewer.add_pixel_annotations(result)`. Cell links are off.
2. **Match the method for the pixel source** so that its first cut reproduces `metacluster`:
   - node **means**: Pixie uses means, and medians would need another pass over every pixel;
   - z-scored per channel across nodes and capped at ±3, with a **Cap** input that only the pixel source shows;
   - average linkage and Euclidean distance (already the heatmap's defaults);
   - a first cut at the height that gives the run's number of classes, rather than the heatmap's mid-range default.

   Class numbers are 1..k by size, as now; renumbering after a manual move keeps names and colours attached to their class.
3. **Row interactions for the pixel source behave as for cells** (maintainer's decision):
   - with **Main viewer** ticked, clicking a row (a SOM node), or selecting several rows or a meta-cluster in the colour bar, highlights those pixels in the FOV on screen. This is the counterpart of `highlight_cells`, which highlights a cluster's cells through `set_mask_ids`. Pixels have no mask outline, so this needs a new highlight overlay, drawn from the FOV's node image (`node_image == node`) over the image and the pixel annotation, and cleared like the mask highlight;
   - **Trace**: clicking a pixel in the viewer selects its node's row (`trace_cluster` reads a cell's cluster from the table; the pixel source reads the node image at the clicked position);
   - the gallery, scatter and histogram links need cells; for the pixel source their checkboxes are hidden.
4. **Load the heatmap without a cell table**, with only the pixel source offered. It stays in the footer.
5. **Slim the Pixel clustering panel to the run:** channels, FOVs, settings, **Run**/**Cancel** in the background, and a saved-results list with **Open in heatmap**. A finished run opens in the heatmap too. Its own heatmap, **Regroup** and name fields are removed. The notebook API (`regroup`, `set_class_names`, `set_lut`) stays.
6. **Tests:**
   - the pixel source's rows, counts and default cut match `metacluster` for the same result;
   - a cut, a manual move and names saved through the heatmap rewrite the class images and `model.json`;
   - the cell-table source is unaffected (existing heatmap tests);
   - the heatmap loads with no cell table;
   - with **Main viewer** ticked, a row click highlights that node's pixels in the FOV on screen, and **Trace** from a clicked pixel selects its node's row;
   - **Save checkpoint** is disabled for a pixel result, and switching source with unsaved edits asks first.
7. **Docs:** the pixel-clustering page moves its naming and regrouping to the heatmap; the heatmap page gets a pixel-source section.

**Decisions (2026-12-11):**

- **Switching sources** asks before discarding unsaved cuts and edits, through the viewer's confirmation dialog (`PluginBase.confirm`); one state per source is not kept. Confirmed by the maintainer.
- **Cell-annotation checkpoints skip pixel results.** **Save checkpoint** (Cell Annotation, `export_heatmap_state`) is disabled with a note while the heatmap shows a pixel result, because every **Save** there already writes the lookup, names and colours to the result's `model.json`, and opening the result restores them. What is not kept is a history of versions; adding pixel results to checkpoints is a later option.
- **Row clicks behave as for cells** (step 3).

**Ruled out:**

- **Feeding the heatmap a fake cell table** (one row per node). It would get the plot for free, but every cell link, the save path and the checkpoint would act on rows that are not cells.
- **Keeping both heatmaps.** Two ways to name and regroup the same classes would drift apart.

### Phase 2c: per-channel smoothing and nuclear exclusion, computed while reading (plan, 2026-12-11; built, see the record below)

**Problem.** Pixie has two optional steps before clustering, which phase 1 left out (see [Method](#method)):

- `smooth_channels`: an extra Gaussian blur, with its own sigma, on channels the user names. It is meant for sparse or speckled markers;
- `filter_with_nuclear_mask`: sets a channel to zero inside nuclei (or outside them), using a nuclear segmentation. It is meant for membrane and cytoplasmic markers.

Pixie writes each result as a new channel image (`<chan>_smoothed`, `<chan>_nuc_exclude`) and clusters that. Doing the same in UELer would mean writing image data into the dataset, which is awkward for OME-TIFF and SpatialData and impossible for remote or read-only sources.

**Approach: compute them per tile, inside pixel clustering only** (maintainer's decision: no viewer-wide computed channels for now). Both steps are per channel and local, and the method already reads every FOV tile by tile with a margin, so they run on each tile as it is read. No image is written.

1. **A channel becomes a recipe.**
   - `PixelClusterParams.channels` accepts, besides a name, a `ChannelSpec(channel, smooth=0, nuclei=None)`. `nuclei` is `None`, `"exclude"` (zero inside nuclei) or `"include"` (zero outside them); the names are Pixie's (`_nuc_exclude`, `_nuc_include`). A plain name stays a raw channel, so existing calls and saved results are unchanged.
   - One nuclear definition per run, `PixelClusterParams.nuclei_source`, as Pixie uses one nuclear segmentation. Both kinds are supported (maintainer's decision):
     - **a mask:** `NucleiSource(mask="<mask name>")`, where a pixel is nuclear when its label is not 0;
     - **a nuclear channel:** `NucleiSource(channel="DNA", threshold=None, smooth=1.0)`, for data without a segmentation. A pixel is nuclear when the channel, lightly blurred, is above the threshold. The threshold is on the channel's normalised scale (divided by its 99th percentile, as in step 1). `None` means Otsu's threshold, computed on the pixel sample the statistics pass already draws, and recorded in the model.
2. **One tile function for every pass.** Each tile goes through the same steps: read raw, apply the extra blur, then zero inside or outside nuclei. Every pass (statistics, sample, assign) then applies the usual steps to the result. This matches Pixie, whose derived channel is clustered like any other. Smoothing comes before masking, so the nuclear edge stays sharp. Checked in ark before building: both steps live in `pixel_cluster_utils.py`, and each reads the raw channel. Combining them in Pixie means filtering a `<chan>_smoothed` channel, which is smooth-then-mask. Pixie's usual blur (`blur_factor`) is then applied to the derived channels like any other.
3. **Exact at tile edges.** The tile margin becomes the reach of the largest extra blur plus that of the standard blur (`int(4σ + 0.5)` each), and the mask or nuclear channel is read over the same padded window. The existing test that tiles reproduce the whole-image computation is extended to the new steps.
4. **Masks at full resolution.** The SpatialData export's `_masks` (disk read, not the viewer's display cache, so hidden labels are not lost) moves to `ueler/fov_reader.py` as `open_masks(viewer, fov, names)`, beside `open_channels`. The export uses it from there. `viewer_opener` takes the nuclear source and returns the nuclear image with the channels.
5. **Checked before the run:**
   - the mask or nuclear channel must exist for every chosen FOV;
   - a recipe that asks for nuclei needs a nuclear source;
   - an extra sigma must be positive.
6. **Recorded:**
   - `model.json` stores each recipe, the nuclear source and the threshold used. `FORMAT_VERSION` becomes 2, and a version-1 model reads as raw channels.
   - Channel labels shown in the heatmap and the panel name the steps, for example `CD45 (σ 3, nuclei excluded)`.
7. **Panel:**
   - each chosen channel gets **Smooth σ** (0 = off) and **Nuclei:** (keep / exclude / only);
   - a **Nuclei from:** control offers the loaded masks or a nuclear channel, with **Threshold** (empty = automatic) and **Blur σ**;
   - the controls appear only when a channel asks for nuclei.
8. **Tests:**
   - smoothing and masking per tile equal the whole-image result across tile edges;
   - exclude and only, from a mask and from a channel threshold;
   - Otsu's threshold recorded and reused;
   - recipes in `model.json`, and a version-1 model still loads;
   - refusals before the run;
   - the panel's per-channel controls.
9. **Docs:** the pixel-clustering page gets the two options and how they map to Pixie's steps. The note in [Method](#method) that they are left out is replaced.

**Ruled out:**

- **Writing derived channel images into the dataset**, Pixie's way. It is source-specific, doubles the storage of every channel used, and cannot be done for remote or read-only sources.
- **Viewer-wide computed channels**, which could be displayed and exported too. The viewer draws downsampled views, so a blur would have to be computed at full resolution and reduced on every pan and zoom. Later option, if wanted for viewing.

**Independent of phase 2b:** this changes the run, while 2b changes the class step. Either can go first. 2b's heatmap shows the recipe labels from item 6 when 2c is built.

### Phase 3: Pixie output

Read class names for a pixel annotation from a mapping CSV of class number → name. Recognise Pixie's `pixel_meta_cluster_mapping.csv` (`cluster_id` is the mask value; the name column is `pixel_meta_cluster_rename` when present, else `pixel_meta_cluster`; confirm the column names on a real Pixie run). Document how to point `annotations_folder` at Pixie's `pixel_masks/`.

### Later

- Per-cell class fractions in the cell table when a mask exists (`bincount` over (cell label, class) pairs).
- Apply a saved model to further FOVs without retraining.
- Map mode: show pixel classes across a slide.
- Move a node to another class by hand in the panel (a node heatmap; `set_lut` is there). Covered by phase 2b.
- Computed channels (smoothed, nuclear-filtered) available to the whole viewer for display and export, not only inside pixel clustering.

## **Update Summary: phase 1, the method without UI (commit pending)**

The method of the plan, as a module with no widgets, plus the shared channel reader.

---

### **Actions Taken**
- **Shared channel reader:**
  `_open_channels`, `_frame_index` and `_data_source` moved from `ueler/spatialdata_export.py` to `ueler/fov_reader.py` (`open_channels`, `frame_index`, `data_source`). The export imports them under the old names, so its code and tests are unchanged.
- **`ueler/pixel_clustering.py`:**
  `PixelClusterParams` (Pixie's defaults, validated), `compute_statistics` (pass 1), `preprocess_block` and the tile iterator, `draw_sample` (pass 2), `train_som`, `assign_pixels` (pass 3), `nearest_nodes`, `metacluster`, `class_profiles`, `ResultStore`, `PixelClusterResult` (`load`, `regroup`, `set_lut`, `set_class_names`, `class_image`, `profiles`), `cluster_pixels`, and for a viewer `viewer_opener`, `pixel_annotation_dir` and `cluster_viewer_pixels`.
- **Pass 1 reads each tile once for both statistics:**
  the positive values per channel for step 1 (exact up to `stats_max_pixels` per FOV, uniformly sampled beyond), and a sample of raw pixel vectors for step 2, whose threshold needs the step-1 scale averaged over all FOVs first. The vector sample is split over the FOVs (`threshold_sample`, 1 M in total, at least 10 000 per FOV), so memory does not grow with the number of FOVs.
- **Step 5 is estimated from the training sample:**
  Pixie takes the 99.9th percentile over the full row-normalised matrix; here it is taken over each FOV's 10 % sample. With `subset_fraction=1` the two are identical, which the reference test checks.
- **Assignment by matrix product instead of pyFlowSOM:**
  profiling showed `pyFlowSOM.map_data_to_nodes` taking 6.5 s of the 7.3 s assignment pass on a 1024², 40-channel FOV, and its time varied with the data: 1.7 s for a million random 40-channel rows. `argmin(|n|² − 2 x·n)` in float64, in chunks of 65 536 rows, took 0.3 s for the same million rows and agreed on every row, and it agrees exactly with pyFlowSOM in the test. Float32 was faster still but disagreed on 2 rows in a million, so it was not used.
- **Default tile size 512:**
  measured against 1024 on 1024² and 2048² FOVs with 40 channels: half the peak memory, and slightly faster.
- **Classes numbered by size:**
  `fcluster` numbers groups by dendrogram order, which changes with small input changes; numbering by pixel count makes class 1 always the largest.
- **Not done in phase 1:**
  the check against ark's `cluster_helpers.py` named in the Method section: where the second channel scale (step 6 of the Method table) is applied. The code applies it to both training and assignment, as the template notebook's text says. Consensus clustering needs no change: it is treated as the same grouping as step 10 (decided 2026-12-08).

---

### **Files Changed**
- `ueler/fov_reader.py` — new; the full-resolution channel reader.
- `ueler/spatialdata_export.py` — imports the reader instead of defining it.
- `ueler/pixel_clustering.py` — new; the method, storage and viewer helpers.
- `tests/test_pixel_clustering.py` — new; 23 tests.
- `doc/log.md` — entry at the top of v0.6.2-beta1.

---

### **Tests**
```bash
python -m unittest tests.test_pixel_clustering
python -m unittest discover -s tests -t .
```
- ✅ 23 tests OK on Python 3.10 and 3.12 with pyFlowSOM; without it, the 3 tests that need the real SOM are skipped.
- ✅ Full suite: 1757 tests OK on Python 3.12, OK with 34 skipped on 3.10.
- Timing on synthetic sparse-count FOVs, tiles of 512: 1024² × 40 channels 2.7 s (assignment 1.1 s), 2048² × 40 channels 10.3 s, four 1024² × 40-channel FOVs 9.4 s.

## **Update Summary: phase 2, first part: pixel annotations added while the viewer runs (commit pending)**

Showing a pixel annotation needed an annotation folder chosen before the viewer started; without one the section was hidden, and a SpatialData or BioImage Archive viewer could not show one at all. The maintainer asked for a way to turn pixel annotations on from the notebook, and if possible from the GUI, with the section always shown.

---

### **Actions Taken**
- **Several folders instead of one:**
  `load_annotations_for_fov` takes a list of folders; the viewer passes `annotations_folder`, then folders added at runtime, then its own `pixel_annotations/` under the dataset's settings folder (`_annotation_folders`). The first folder wins a name clash, with a warning. The dataset's own folder comes first because it is what the user passed explicitly. UELer's own folder is resolved for every data source, which is what makes stored results come back on SpatialData and BIA viewers.
- **`add_pixel_annotations(source, name=None, *, class_names=None, overwrite=False, show=True)`:**
  a folder (read in place, registered), a mapping of FOV to array (validated, then written to UELer's own folder so it persists), or a `PixelClusterResult` (its store's root is UELer's own folder, so nothing is registered; its class names are applied). It then clears the annotation caches, rereads the FOV on screen, selects and shows the first new layer and rebuilds the controls. `cluster_viewer_pixels` calls it at the end of a run.
- **Arrays are validated before anything is written,** so a bad FOV in the middle of a mapping does not leave a half-written layer: 2-D, whole non-negative numbers (booleans and whole-number floats accepted), a FOV of the dataset, and the FOV's size when the FOV is in the image cache. Unloaded FOVs are not opened to check their size, which would read every channel. For OME-TIFF, SpatialData and BIA FOVs the cache holds an `OMEFovWrapper`, whose channels come at the current downsample factor; the size is taken from its level-0 `shape` instead. The first version read the channels and would have refused a correct full-size array on a downsampled view; found while trying the call on the MIBI-TOF sample.
- **A clustering result's name cannot be overwritten with arrays:** its class images are derived from its node images and lookup, and writing arrays over them would leave `model.json` describing something else.
- **The section is always shown:** `_rebuild_controls` always adds **Pixel annotations**. Empty, it shows a short explanation and the **Add pixel annotations** box (folder picker or text field, **Add folder** button, a result line); otherwise the box follows the usual controls.
- **Two extractions for the reload:** `_load_annotations_into_cache(fov)` (from `load_fov`) and `_refresh_annotation_selector()` (from the FOV switch). The BIA annotation prefetch is now guarded on the source having annotations; it used to be unreachable for sources without them, which is no longer true.
- **Ruled out:**
  - **Keeping arrays in memory only.** It would be simpler, but they would be gone with the kernel, and the loader works on files; writing them to UELer's folder gives persistence and one code path.
  - **Hiding the section until there is something in it.** The maintainer chose to always show it, so the feature can be found from the GUI.

---

### **Files Changed**
- `ueler/data_loader.py` — `load_annotations_for_fov` reads several folders.
- `ueler/viewer/main_viewer.py` — annotation folders, `add_pixel_annotations`, the button handler, the reload, the two extractions, the always-shown section.
- `ueler/viewer/ui_components.py` — the **Add pixel annotations** box and the new empty-section text.
- `ueler/pixel_clustering.py` — `cluster_viewer_pixels` shows its result.
- `tests/test_pixel_annotations_runtime.py` — new; 15 tests.
- `docs/tutorials/pixel-clustering.md` — new page; `docs/tutorials/user-interface.md`, `docs/tutorials/clustering-annotation.md`, `docs/faq.md`, `docs/tutorials/index.md`, `mkdocs.yml` updated.
- `README.md`, `doc/log.md`.

---

### **Tests**
```bash
python -m unittest tests.test_pixel_annotations_runtime tests.test_pixel_clustering
python -m unittest discover -s tests -t .
```
- ✅ Full suite: 1772 tests OK on Python 3.12, OK with 34 skipped on 3.10.
- ✅ `mkdocs build --strict` without warnings.
- ✅ Real viewers driven by a script on a folder dataset and on an in-memory SpatialData object: section present when empty, clustering result shown and rendered, arrays with class names, FOV switch, a reopened viewer finding the stored result.

## **Update Summary: phase 2, the pixel clustering panel, run in the background (commit pending)**

Pixel clustering ran only from the notebook. The maintainer asked for the panel of the plan, with the run in the background so a long run over many FOVs does not block the kernel.

---

### **Actions Taken**
- **The panel, `PixelClusteringPlugin`** (`ueler/viewer/plugin/pixel_clustering.py`, SidePlots id `pixel_clustering_output`, title **Pixel clustering**): channels from the viewer's channel list (refreshed on FOV change), FOVs (the one on screen first, or **All FOVs**), result name, **Replace**, number of classes, a collapsed **Settings** accordion with every `PixelClusterParams` field a user would change, **Run**, **Cancel**, a progress bar and a status line; below, the **Classes** part (result picker, class heatmap, name fields, **Apply names**, **Regroup**).
- **Background run:** the click handler captures the kernel's asyncio loop (`asyncio.get_running_loop()`; ipykernel runs widget callbacks inside it) and starts a daemon `threading.Thread` that calls `cluster_pixels` directly. Progress, the finish and errors are handed back with `loop.call_soon_threadsafe`, because widgets may only be touched from the kernel's thread; showing the result on the viewer (`add_pixel_annotations`) happens in the finish callback, on that thread. Without a running loop (scripts, tests) the run is synchronous, so the same code is testable. **Regroup** uses the same runner, since it rewrites every FOV's class image.
- **Cancel** sets a `threading.Event`; the progress callback raises `RunCancelled` at the next report, which is at most one FOV of one stage away. `cluster_pixels` now cleans up on any exception, so no partial files remain.
- **Staged writes in `cluster_pixels`:** found while checking the panel with real widgets: cancelling a run with **Replace** ticked deleted the earlier result, because the store was cleared before the run. The run now writes to `<root>/.partial-<name>/` and replaces the earlier result only on success (`ResultStore.move_to`); a staging folder left by a killed kernel is removed by the next run of that name.
- **Library additions:** a `"train"` progress stage around the SOM (0 of 1 before, 1 of 1 after), so the bar does not sit still through training; `list_results(root)`; `ResultStore.clear` also finds FOVs from node images when the model was never written.
- **`add_pixel_annotations` resets a clustering result's legend labels** before applying its names, so a regroup to fewer classes does not leave names of classes that no longer exist.
- **The panel loads without a cell table** (`display_ui` allow-list), since pixel clustering is meant for data without a segmentation.
- **Ruled out:**
  - **`ThreadPoolExecutor` or `asyncio.to_thread`.** One run at a time is all the panel allows, and a plain thread with the loop captured in the handler keeps the main-thread rule explicit.
  - **Running the panel through `cluster_viewer_pixels`.** It calls `add_pixel_annotations` at the end, which would touch widgets from the worker thread.
  - **A multiprocessing worker.** It would avoid the GIL, but the expensive parts (NumPy, SciPy, BLAS, pyFlowSOM's compiled training) release it already, and a process would need the reader rebuilt from picklable state for every data source.

---

### **Files Changed**
- `ueler/viewer/plugin/pixel_clustering.py` — new; the panel.
- `ueler/pixel_clustering.py` — staged writes, cleanup on failure, the `"train"` stage, `list_results`, `ResultStore.move_to`.
- `ueler/viewer/main_viewer.py` — clustering-result labels replaced, not merged.
- `ueler/viewer/ui_components.py` — the panel loads without a cell table.
- `tests/test_pixel_clustering_panel.py` — new; 14 tests. `tests/test_pixel_clustering.py` — 3 new tests, progress test updated.
- `docs/tutorials/pixel-clustering.md`, `docs/tutorials/user-interface.md`, `README.md`, `doc/log.md`.

---

### **Tests**
```bash
python -m unittest tests.test_pixel_clustering tests.test_pixel_clustering_panel tests.test_pixel_annotations_runtime
python -m unittest discover -s tests -t .
```
- ✅ See `doc/log.md` for the suite counts.
- ✅ Real widgets, real pyFlowSOM and a real asyncio loop, outside the test stubs: `run()` returned at once, the loop kept running, the work ran on the worker thread, the bar reached its end and the heatmap was drawn; a cancelled replacement kept the earlier result.
- ✅ On the public MIBI-TOF sample (SpatialData), the panel was loaded by the plugin loader, clustered the 3 FOVs in the background, showed the result as the active pixel annotation, carried a class name to the legend, and regrouped to 3 classes.

## **Update Summary: phase 2c, per-channel smoothing and nuclear exclusion computed while reading (commit pending)**

Pixie's two optional pre-steps were missing, and Pixie's way of doing them, writing derived channel images, does not fit UELer's read-only and remote sources. The maintainer asked for both nuclear sources (a mask, or a nuclear channel for data without a segmentation), and for the steps to stay inside pixel clustering for now.

---

### **Actions Taken**
- **Checked ark first:**
  - `smooth_channels` is `gaussian_filter(raw, sigma)`, written as `<chan>_smoothed`;
  - `filter_with_nuclear_mask` reads `<fov>_nuclear.tiff`, takes `label > 0` as nuclear, and zeroes the raw channel inside (`exclude=True`, `_nuc_exclude`) or outside (`_nuc_include`) the nuclei;
  - the notebook smooths, then filters, then lists the derived channels, and `create_fov_pixel_data` applies `blur_factor` to them as well.

  UELer follows all of this. Where both steps apply to one channel, smoothing comes first, the only combination Pixie can express.
- **Recipes in the parameters:** `ChannelSpec(channel, smooth, nuclei)` and `NucleiSource(mask=… | channel=…, threshold=None, smooth=1)`. `PixelClusterParams.channels` accepts names, specs or mappings, and stores specs. Its new properties:
  - `channel_names`, the labels;
  - `inputs`, the raw channels, each read once, with the nuclear channel last;
  - `nuclear_mask`;
  - `needs_nuclei`;
  - `pre_halo`.

  A nuclear source that no channel uses is ignored.
- **One prepared reader, `_Source`:** every pass reads through it, so the statistics, sample and assign passes all see the same values. It grows the window by `pre_halo` (the furthest extra blur or nuclear blur), prepares the channels and crops back. Tiles therefore equal the whole-image computation, and a test checks this against a single-tile run. Plain channels skip all of this and read as before.
- **A nuclei pass** (`nuclear_scale`, progress stage `"nuclei"`) runs only for a nuclear channel. It reads that channel alone, blurred, and records its step-1 scale (mean per-FOV 99th percentile, like the others). It also records Otsu's threshold on a pixel sample, unless a threshold was given. Otsu is computed in NumPy (`_otsu`, identical to scikit-image's `threshold_otsu` on the same values), because scikit-image is stubbed in the tests and is not otherwise needed here.
- **Masks at full resolution:** `fov_reader.open_masks(viewer, fov, names)`, moved from the SpatialData export, which now calls it. `viewer_opener` accepts the run's parameters and appends the nuclear mask after the channels, or raises naming the FOV that lacks it.
- **Model format 2:** `model.json` stores the recipes (a channel without one is still written as its name), `nuclei`, `channel_labels`, `nuclei_norm` and `nuclei_threshold`. A version-1 model loads as plain channels.
- **Panel:** a collapsed **Channel options** section with one row per chosen channel (**Smooth σ**, **Nuclei:** keep / exclude nuclei / nuclei only). A **Nuclei from:** box appears when a row needs nuclei, listing the masks seen so far and the channels, with **Threshold** (empty means Otsu) and **Nuclear blur σ**. The progress bar counts the nuclei pass when there is one, and the class heatmap labels channels by recipe.
- **Departures from the plan:**
  - the mask or nuclear channel is not checked for every FOV before the run. That would open every FOV once more, which is slow for remote sources. A missing one fails the run at the start of the first pass, naming the FOV, and staging means nothing is kept;
  - the panel offers one version per channel; listing a channel both raw and prepared is possible from the notebook.
- **Ruled out:** as in the plan, writing derived images, and computed channels for the whole viewer (on the "Later" list).

---

### **Files Changed**
- `ueler/pixel_clustering.py` — `ChannelSpec`, `NucleiSource`, `_Source`, `nuclear_scale`, `_otsu`, the wider read window, model format 2, `viewer_opener` with masks.
- `ueler/fov_reader.py` — `open_masks`. `ueler/spatialdata_export.py` — uses it.
- `ueler/viewer/plugin/pixel_clustering.py` — **Channel options** and **Nuclei from:**.
- `tests/test_pixel_clustering.py` — 9 new tests (`RecipeTests`). `tests/test_pixel_clustering_panel.py` — 3 new tests, opener stand-in maps inputs by name.
- `docs/tutorials/pixel-clustering.md`, `README.md`, `doc/log.md`.

---

### **Tests**
```bash
python -m unittest tests.test_pixel_clustering tests.test_pixel_clustering_panel
python -m unittest discover -s tests -t .
```
- ✅ Full suite: 1800 tests OK on Python 3.12, OK with 34 skipped on 3.10.
- ✅ The public MIBI-TOF sample, through the panel in a real viewer:
  - channel `0` smoothed (σ 3), channel `1` with nuclei excluded and nuclei from channel `2` (Otsu 0.356): 3 FOVs in 2.3 s, labels recorded, the bar reaching 13 of 13;
  - nuclei from the store's `labels` mask, read by `open_masks` from the SpatialData store.

## **Update Summary: phase 2b, the classes grouped, named and coloured in the Heatmap plugin (commit pending)**

The panel's own class heatmap, **Regroup** and name fields duplicated the Heatmap plugin in a weaker form. The maintainer asked for the heatmap to take a pixel clustering result as its rows, with switching that asks before discarding edits, checkpoints that skip pixel results, and row clicks that behave as for cells.

---

### **Actions Taken**
- **A pixel source behind the heatmap** (`ueler/viewer/plugin/_heatmap_pixel_source.py`, a module of its own because `heatmap_layers.py` is already large):
  - `PixelProfileSource` reads `model.json` only. `frame()` gives the used nodes' mean profiles, z-scored per channel and capped exactly as `metacluster` does; `cut_for(Z, k)` gives a height between the merges that leave *k* groups, so the first cut is the saved partition (a test checks this against `metacluster`); `save()` numbers classes by pixel total, keeps only names the user changed (not "Meta-cluster N"), and calls `set_lut`, which rewrites the class images.
  - `PixelSourceLayer`, a mixin placed first in `HeatmapDisplay`'s bases. The layers ask it through hooks instead of branching on every cell-table use: `prepare_heatmap_data`, `generate_dendrogram` (start cut), `_heatmap_markers`, `_row_counts`, and the save, link and trace entry points. Cell-only widgets are hidden while it is shown, and the save button reads **Save to pixel result**.
  - Reopening restores the saved state: when the saved classes are a cut of the tree each class maps to its meta-cluster; otherwise (a node moved or left without a class by hand) they become `meta_cluster_revised`. Names come from the result and colours from the viewer's palette for that annotation.
- **Colours shared with the viewer (found on real data):** a new pixel annotation starts with every class in the viewer's default grey, and adopting that palette turned the heatmap grey too. Grey entries are now ignored when adopting, and filled with the heatmap's colour instead, so the image and the heatmap show the same colours from the first open.
- **Switching source:** a **Source:** dropdown and an **Open** button in the **Setup** tab, instead of switching on a dropdown change as the plan implied. The confirmation dialog has a confirm callback but no cancel callback, so a dropdown that had already changed could not be put back when the user declines. `_unsaved` is set by assignments, renames, adding or removing meta-clusters and dendrogram clicks.
- **Viewer links:** `ImageMaskViewer.set_pixel_highlight(fov, mask)` stores a boolean mask that `render_image` draws as a yellow fill (`MaskRenderSettings`, single-FOV view), and `resolve_last_clicked_pixel()` turns the last image click (`ImageDisplay.last_click_viewport`, recorded in `on_mouse_click`) into a FOV and full-resolution pixel, through `resolve_map_pixel_to_fov` in map mode. A row click with **Main viewer** ticked highlights that node's pixels; **Cluster** in the **Trace** tab selects the node under the last click. As for cells, only a single clicked row links to the image; the colour bar selects rows for assignment.
- **Without a cell table** the heatmap is loaded too (allow-list in `display_ui`) and offers only pixel results.
- **Checkpoints:** `CellAnnotationPlugin.save_checkpoint` refuses with a status note while a pixel result is shown, rather than disabling the button, which would need the annotation plugin to observe the heatmap's source.
- **Panel slimmed:** the class heatmap, **Regroup**, name fields and `_profile_png` are gone. The **Results** part keeps **Result:**, adds a summary and **Open in heatmap**, and a finished run opens in the heatmap when it is loaded. The notebook API (`regroup`, `set_class_names`, `set_lut`) is unchanged.
- **Count bars under the heatmap** (asked for after seeing the pixel heatmap, applies to cells too): the bar axis shares x with the heatmap, so its tick labels are hidden with `tick_params` (removing its ticks would clear the heatmap's); its y axis is inverted so bars start at the cluster names; the cluster axis title moved under the bars. With 100 nodes the 45° labels overlapped each other and the bars: `_cluster_tick_style` now estimates the label width (0.65 em per character), keeps 45° when labels fit, otherwise sets them upright at the column width but never below 6 pt (`_MIN_LABEL_PT`). Two attempts were dropped: labelling only every *n*-th column (neighbouring columns are only dendrogram neighbours, so a skipped node's name cannot be inferred), and shrinking without a floor (unreadable). The real cause of the tiny labels was that they were sized for the build width (5.4 in) while ipympl stretches the canvas to the footer afterwards; `_relabel_on_resize` now refits them on every `resize_event` and reruns `tight_layout`, so the plot fills the stretched canvas like the main canvas instead of keeping margins computed for 5.4 in (it also stops the row labels being clipped on the right). The canvas rebuilt after a tree cut still uses the remembered size (`layout.width='auto'`), which is the filled size unless the user dragged it, so that path is unchanged. When the footer is too narrow for 6 pt labels, `_min_figure_width_in` gives a CSS `min_width` for the canvas, and the plot output scrolls sideways (`overflow_x='auto'`); `_append_hist_axis` pads the bar axis by the labels' estimated height. An estimate, not a measured layout, because the bar axis is placed before the figure is drawn.
- **Departures from the plan:** no **Cap** input; the cap is the one the result was made with, so the first cut always matches the saved classes.

---

### **Files Changed**
- `ueler/viewer/plugin/_heatmap_pixel_source.py` — new: `PixelProfileSource`, `PixelSourceLayer`.
- `ueler/viewer/plugin/heatmap.py` — the mixin, the **Source:** controls. `ueler/viewer/plugin/heatmap_layers.py` — the hooks, pixel branches, `_mark_unsaved`.
- `ueler/viewer/main_viewer.py` — `set_pixel_highlight`, `resolve_last_clicked_pixel`, the highlight in `render_image`. `ueler/viewer/image_display.py` — `last_click_viewport`.
- `ueler/viewer/ui_components.py` — heatmap allowed without a cell table. `ueler/viewer/plugin/cell_annotation.py` — the checkpoint guard.
- `ueler/viewer/plugin/pixel_clustering.py` — **Results** with **Open in heatmap**; the class editor removed.
- `tests/test_heatmap_pixel_source.py` — new, 14 tests. `tests/test_pixel_clustering_panel.py` — the class-editor test replaced by two heatmap hand-over tests.
- `docs/tutorials/pixel-clustering.md`, `docs/tutorials/clustering-annotation.md`, `docs/develop-notes/heatmap.md`, `README.md`, `doc/log.md`.

---

### **Tests**
```bash
python -m unittest tests.test_heatmap_pixel_source tests.test_pixel_clustering_panel
python -m unittest discover -s tests -t .
```
- ✅ Full suite: 1814 tests OK on Python 3.12, OK with 34 skipped on 3.10.
- ✅ The public MIBI-TOF sample in a real viewer without a cell table: a run (1.1 s) opened in the heatmap (100 SOM nodes, 5 classes, a real clustermap); a row click highlighted its 3,512 pixels; tracing a clicked pixel selected its node; a name and colour saved, reached the viewer's palette and came back on reopening; classes not recoloured took the heatmap's colours instead of grey.

---

## **Update Summary: heatmap fitted to the footer width from Python (follow-up)**

Checked in the notebook, the heatmap did not rescale to the footer. The record above assumed ipympl stretches a figure to a canvas widget set to `layout.width='100%'`; it does not. ipympl 0.10 draws the figure at its own pixel size and only the widget box around it stretches, so no `resize_event` ever fired and `_relabel_on_resize` never ran. The stretch simulation (`set_size_inches` then a synthetic `ResizeEvent`) tested the handler, not the assumption.

---

### **Actions Taken**
- **Sized from Python, as the main image is:**
  the main canvas already solves this: the full-screen toggle (an anywidget) reports the root's width in CSS pixels through a `ResizeObserver`, and `attach_canvas_fit` calls `fig.set_size_inches(..., forward=True)`. The heatmap now observes the same toggle (`host_width`, and `viewport` while enlarged) through `_follow_footer_width`, attached once per plugin, and `fit_heatmap_to_footer` sets the figure width to that width less `FOOTER_CHROME_PX` (96 px for the footer's padding, the 99 % plot section and a scrollbar; an estimate, deliberately generous so the fitted figure does not itself trigger the sideways scroll), divided by the figure's CSS dpi (`_original_dpi`, as ipympl doubles `dpi` on high-density screens). The height is kept, the width is at least `_heatmap_min_width_in` (readable labels) and 4 in, and the relayout closure from `_relabel_on_resize` (now stored as `_heatmap_relayout`) refits the labels and reruns `tight_layout`.
- **When it runs:**
  a fresh render is fitted before it is displayed, so it never shows at 5.4 in; a rebuild after a tree cut keeps the remembered size (the size-remembering behaviour) until the footer next changes width; a vertical heatmap (no relayout closure) and a viewer without the toggle (no anywidget) are left as before.
- **Not done:** measuring the footer itself. The toggle measures the whole viewer root, and the footer spans that width, so a second width-reporting widget was not worth adding.

---

### **Files Changed**
- `ueler/viewer/plugin/heatmap_layers.py` — `FOOTER_CHROME_PX`, `_footer_width_px`, `fit_heatmap_to_footer`, `_follow_footer_width`; `_relabel_on_resize` keeps its closure as `_heatmap_relayout`; `_refresh_plot` fits a fresh render.
- `tests/test_heatmap_footer.py` — 5 tests: the reported width with the height kept, later width changes, the full-screen viewport, the label minimum, and no fit without a report or a wide heatmap.
- `docs/develop-notes/heatmap.md`, `doc/log.md`.

---

### **Tests**
```bash
python -m unittest discover -s tests -t .
```
- ✅ 1822 tests OK on Python 3.10 (34 skipped) and 3.12
- ✅ Checked in the notebook: the heatmap fills the footer and follows width changes.

---

## **Update Summary: phase 3, Pixie's class names (commit pending)**

A Pixie run's `pixel_masks/` folder could already be added as a pixel annotation, but its classes showed as numbers. Phase 3 reads their names.

---

### **Actions Taken**
- **Confirmed Pixie's conventions in the ark-analysis source** (the plan left this open):
  `data_utils.generate_and_save_pixel_cluster_masks` writes `pixel_masks/<fov>_pixel_mask.tiff` (int16, 0 for background and for pixels Pixie dropped), and each pixel holds `cluster_id`, not the meta-cluster number: the unique `pixel_meta_cluster` values are sorted and numbered 1..N. The same function rewrites `pixel_meta_cluster_mapping.csv` (columns `pixel_som_cluster`, `pixel_meta_cluster`, `pixel_meta_cluster_rename`) with a `cluster_id` column added, one row per SOM cluster. So `cluster_id` → `pixel_meta_cluster_rename` is the mapping, and the plan's guess was right. The metacluster GUI's colours are passed in memory to `save_colored_masks` in the template notebook and not written to a file, so no colours are read. Cell clustering follows the same pattern (`cell_masks/`, `cell_meta_cluster_mapping.csv` with `cluster_id`); the cell file name follows the pixel one and was not checked on a real run.
- **`ueler/class_names.py`** (new, no heavy imports):
  `read_class_names(path)` reads a Pixie mapping (any `<kind>_meta_cluster_rename`, else `<kind>_meta_cluster`, keyed by `cluster_id`) or a plain CSV (number, then name; header optional). A Pixie mapping without `cluster_id` is refused with a message: it was saved before the masks, and its meta-cluster numbers are not the mask values, so guessing the 1..N ranking from it was ruled out. `find_class_names_file(folder)` finds `<kind>_meta_cluster_mapping.csv` for a folder named `<kind>_masks`, inside it or one level up.
- **Viewer:**
  `add_pixel_annotations` takes `class_names=` as a CSV path too; for a folder with no names passed, the Pixie mapping beside it names the first layer and replaces earlier names. A folder given as `annotations_folder` at startup is named the same way: `_class_names_from_files` reads the mappings of all annotation folders once (reset when a folder is added), and the per-FOV label defaults start from them; labels already set, for example from a loaded palette, are kept. An unreadable mapping is logged and skipped.
- **Not done:** reading Pixie's colours (not saved by Pixie), and a CSV picker in the panel; the panel's **Add folder** gets the names automatically, and other CSVs go through `class_names=`.

---

### **Files Changed**
- `ueler/class_names.py` — new: `read_class_names`, `find_class_names_file`.
- `ueler/viewer/main_viewer.py` — `class_names=` as a path, the Pixie mapping for an added folder, `_class_names_from_files` for startup folders.
- `tests/test_pixie_class_names.py` — new, 10 tests.
- `docs/tutorials/pixel-clustering.md` — "Pixie results"; `doc/log.md`, `README.md`.

---

### **Tests**
```bash
python -m unittest discover -s tests -t .
```

- ✅ 1836 tests OK on Python 3.10 (34 skipped) and 3.12

## **Update Summary: pixel annotations in map mode (follow-up)**

In map mode a pixel clustering result could not be shown: it was written to `pixel_annotations/`, but **Annotation:** never offered it, so it looked as if it had not been saved.

---

### **Actions Taken**
- **Found the cause:**
  **Annotation:** listed the layers of `image_selector.value`, and `_reload_annotations` selected the new layer only if that FOV had it. In map mode the selector is disabled and keeps the FOV shown before map mode, usually not one of the map's tiles and not one the run covered. The files were fine; reopening the dataset hit the same check, and nothing refreshed the list when map mode was turned on.
- **Made the annotation list follow what is on screen:**
  `_annotation_scope_fovs` returns the active map's tiles in map mode and the selector's FOV otherwise; `_refresh_annotation_selector`, `_reload_annotations` and `_ensure_annotation_metadata` use it. In map mode the names are read from the annotation folders' file names too (`_annotation_names_in(folder, only=...)`, still matching the longest FOV name), because a tile's annotations are loaded only when it is drawn; loading every tile to list names was ruled out as too slow for large maps.
- **Refreshed at the right moments:**
  map activation, map switch and deactivation call `_refresh_annotations_for_scope`; `_reload_annotations` clears the map tile cache, whose key holds the layer's name and palette but not its pixels, so a rerun under the same name would otherwise keep old tiles.
- **Told the user when a run is off screen:**
  the panel's done message adds a note when none of the run's FOVs is the FOV shown or on the map shown. The FOV list's default (the selector's FOV) was left as it is; picking the map's tiles automatically could start a very large run.

---

### **Files Changed**
- `ueler/viewer/main_viewer.py` — `_annotation_scope_fovs`, `_annotation_names_for`, `_refresh_annotations_for_scope`; `_annotation_names_in(only=)`; the selector, reload, metadata and map toggles use the scope; `_invalidate_all_map_tiles` tolerates a viewer without a tile cache.
- `ueler/viewer/plugin/pixel_clustering.py` — `_off_screen_note` in the done message.
- `tests/test_map_mode_pixel_annotations.py` — new, 5 tests (they fail on the previous code).
- `doc/log.md`, `README.md`, `dev_note/topic_map_mode_spatial.md`, `docs/tutorials/pixel-clustering.md`.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
```
- ✅ 1844 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12

## **Update Summary: a note naming the FOVs that have pixel annotations (follow-up)**

After the map-mode fix, a run worked, but on a FOV that was not clustered **Show annotation** was still greyed out with nothing saying why, which again read as a lost result.

---

### **Actions Taken**
- **Added a location note under Show annotation:**
  `annotation_location_note` is shown when the FOV on screen (or the map shown) has no pixel annotation but the dataset has some. It names up to three layers and up to five FOVs for each, read from the file names in every annotation folder (`_annotation_files_in`, `_annotation_fovs_by_name`), so it needs no image reads.
- **Ruled out listing every layer in Annotation: whatever the FOV:**
  it would offer layers that draw nothing on the FOV shown; the list stays accurate and the note points to where the layers are.
- **Kept lightweight viewers working:**
  the controls rebuild skips the note when a UI has no such widget, as the test stand-ins do.

---

### **Files Changed**
- `ueler/viewer/ui_components.py` — `annotation_location_note`.
- `ueler/viewer/main_viewer.py` — `_annotation_files_in` (shared with `_annotation_names_in`), `_annotation_fovs_by_name`, `_annotation_location_text`; `_refresh_annotation_selector` fills the note; the note sits under the checkbox.
- `tests/test_map_mode_pixel_annotations.py` — 3 new tests.
- `doc/log.md`, `README.md`, `docs/tutorials/pixel-clustering.md`.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
```
- ✅ 1847 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12
