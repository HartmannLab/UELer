# Pixel clustering: annotate pixels without a segmentation

**Status:** phase 1 built (2026-12-08): the method in `ueler/pixel_clustering.py`, no UI. Phases 2–3 open. To ship as 0.6.2-beta2.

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

Two points to check against `ark/phenotyping/cluster_helpers.py` before building, because the summary above did not read it: where exactly step 6 is applied (training and assignment both, per the template notebook), and whether Pixie's consensus clustering (resampled hierarchical clustering) differs enough from plain average-linkage hierarchical clustering to matter. Phase 1 uses plain hierarchical clustering with `scipy.cluster.hierarchy`, as the cell heatmap does, and the docs say so; consensus resampling is a later option.

The optional Pixie pre-steps (extra smoothing of single channels, nuclear exclusion) are not part of the method; a user can do them by preparing a channel beforehand.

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

The viewer loads annotations from `annotations_folder` **and** from this folder, and shows the layer when either has files. A name used in both is an error at run time, not silently merged. Writing inside the dataset folder is avoided because remote and read-only sources have none.

The class names go to `annotation_class_labels[<name>]`, so the legend shows them and the existing palette editor edits them. `model.json` is the record of what was run; it also allows applying the trained model to further FOVs later without retraining (later option).

### Module layout

- `ueler/pixel_clustering.py`: no widgets. `PixelClusterParams` (dataclass with the defaults above); `compute_statistics`, `draw_sample`, `train`, `assign_fov` (writes the node image, returns sums and counts), `node_profiles`, `metacluster(profiles, k, cap)`, `write_classes(name, lut, names)`. Every function takes plain arrays or the channel reader, so it is testable without a viewer.
- `ueler/viewer/plugin/pixel_clustering.py`: the panel, a `PluginBase` subclass discovered like the other plugins.
- `ueler/viewer/main_viewer.py`: load the second annotation folder; a method to reload one annotation for every cached FOV after a run or regrouping.

### The panel

- **Input:** channel picker (the shared `build_channel_picker`), FOVs (current FOV by default, or a list), result name.
- **Settings** (collapsed): blur σ, the three quantiles, SOM size, passes, subset fraction, seed, tile size.
- **Run**, with progress per pass and FOV in the status bar; runs FOV by FOV so the kernel stays responsive between FOVs.
- **Classes:** a heatmap of the z-scored node profiles with the dendrogram, a "number of classes" input, the resulting class profiles, and a name field per class. **Apply** writes the class images and names and shows the layer.

The cell heatmap plugin is built around cell-table rows and is not reused; the panel draws its own compact heatmap with `scipy` and Matplotlib, as `run_flowsom.py` already imports. Reusing the main heatmap for node profiles is a later option if the two diverge in features users ask for.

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

1. Load annotations from the second folder; the layer appears after the first run without a restart.
2. The panel as described.
3. Tests: the second folder is loaded and shown; a name clash is refused; class names reach the legend.
4. Docs: a new page `docs/tutorials/pixel-clustering.md` (what it does, the method and its Pixie defaults, the scale it is meant for, where results are stored); a line in `clustering-annotation.md` and the user-interface page; FAQ entry for `pyFlowSOM`.

### Phase 3: Pixie output

Read class names for a pixel annotation from a mapping CSV of class number → name. Recognise Pixie's `pixel_meta_cluster_mapping.csv` (`cluster_id` is the mask value; the name column is `pixel_meta_cluster_rename` when present, else `pixel_meta_cluster`; confirm the column names on a real Pixie run). Document how to point `annotations_folder` at Pixie's `pixel_masks/`.

### Later

- Per-cell class fractions in the cell table when a mask exists (`bincount` over (cell label, class) pairs).
- Apply a saved model to further FOVs without retraining.
- Consensus clustering as in Pixie.
- Map mode: show pixel classes across a slide.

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
  the two checks against ark's `cluster_helpers.py` named in the Method section (where the step-5 scale is applied, and how consensus clustering differs). The code applies step 5 to both training and assignment, as the template notebook's text says.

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
