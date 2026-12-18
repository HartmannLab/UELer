# Clustering & Annotation

These three plugins — **Heatmap**, **FlowSOM**, and **Cell Annotation** — turn per-cell marker values
into named cell populations. **FlowSOM** and **Cell Annotation** are in the right-panel accordion; the
**Heatmap** is in the wide footer below the viewer. They form a pipeline:

```
FlowSOM  ──▶  cluster labels in the cell table
   │
   ▼
Heatmap  ──▶  group clusters into meta-clusters, assign colors & names
   │
   ▼
Cell Annotation  ──▶  save/restore the whole state as a checkpoint
```

All three require a [cell table](cell-table.md).

---

## FlowSOM: unsupervised clustering

The **FlowSOM** plugin runs self-organizing-map clustering on the channels you choose and writes the
resulting cluster label into a cell-table column.

1. Pick the clustering channels in **Channels:**.
2. Set **Save as:** — the output column name (default `FlowSOM_cluster`).
3. Optionally restrict the input with **Subset on:** / **Subset:**.
4. Tune the SOM parameters: **xdim:** / **ydim:** (grid size, default 10×10), **rlen:** (training
   length, default 10), **seed:** (default 42).
5. Click **Run**.

!!! note "Optional dependency"
    FlowSOM needs the `pyFlowSOM` package. If it isn't installed, the rest of UELer still works — only
    this plugin raises "pyFlowSOM is required to run the FlowSOM plugin" when you click Run.
    Install it with `pip install --no-deps pyFlowSOM`: without `--no-deps`, pip downgrades numpy to 1.x, because pyFlowSOM's metadata asks for it, which breaks other packages. pyFlowSOM itself runs on numpy 2.

To cluster **pixels** rather than cells, without a segmentation, see [Pixel Annotations and Pixel Clustering](pixel-clustering.md).

### Correct batches before clustering

When the cells come from several slides, runs or patients, a marker can read brighter in one batch than in another for technical reasons, and FlowSOM then splits cells by batch instead of by type. **Correct batches (ComBat)** removes such differences. It is set up with the dataset, under **Advanced Settings → Data mapping**, and offered once as the optional **Batches** step of the [setup dialog](setup-dialog.md):

1. Choose the **Batch key:**, the cell-table column that names each cell's batch (for example the slide). It starts empty and is never guessed.
2. Open **Correct batches (ComBat)** below it. **Markers:** lists the numeric columns and starts with the ones named like an image channel; Ctrl/Cmd-click to change the choice.
3. Tick **arcsinh(x / cofactor) first** if the values are raw intensities. ComBat works best on roughly bell-shaped values, and `arcsinh(x / 5)` is the usual transform for them; leave it off for values that are already transformed or normalised.
4. Click **Correct batches**.

Each marker gets a corrected copy named `<marker>_combat` (on the arcsinh scale if you ticked it), and the raw columns stay. They are ordinary cell-table columns, so FlowSOM's **Channels:**, the heatmap, the scatter plot and the histogram all offer them. They belong to the session: after a restart the key and the choices are restored, and one click corrects again. **Replace existing _combat columns** allows correcting again with other settings. From a notebook:

```python
ueler.correct_batches(viewer, ["CD3", "CD20", "PanCK"], "slide", arcsinh_cofactor=5)
```

ComBat (Johnson et al., *Biostatistics* 2007) estimates a shift and a scale for each marker in each batch, and pulls each batch's estimates towards their average over markers, so a small batch is not over-corrected. UELer's version gives the same values as `scanpy.pp.combat`. There is no ground truth for batch correction, and ComBat assumes that every batch holds a similar mix of cells: if one slide really has more T cells, part of that difference is removed too. Compare the clusters on raw and corrected channels, for example with the heatmap, before relying on either. Every batch needs at least two cells, and cells with a missing value get no corrected value.

---

## Heatmap: meta-clusters and colors

The **Heatmap** plugin shows a marker × cluster heatmap of z-scored median expression, with a
dendrogram, and lets you group clusters into **meta-clusters**.

### Plot it (Setup tab)

Choose **Channels:**, the **Class:** column (the cluster column to summarize — e.g. your FlowSOM
output), and the clustering **Linkage:** and **Metric:**. Toggle **Z-score across markers** to
normalize per class instead of per marker. Click **Plot**.

The heatmap is drawn in the wide footer panel below the viewer, always in its horizontal orientation — there is no layout or placement toggle. Like the main image, it fills the width of the panel and lays itself out again when the panel changes size. It remembers a figure size you set by dragging its resize handle, even after re-cutting the tree. With many clusters (for example the 100 SOM nodes of a pixel clustering result), every column keeps a readable label: the labels stand upright, and if the footer is too narrow for them the heatmap keeps a minimum width and scrolls sideways.

### Assign meta-clusters (Assign tab)

Click the dendrogram to set the tree-cut, then assign branches to a **Meta-cluster:** and click
**Apply**. The cutoff auto-locks after edits; use **Unlock once** to adjust it again.

### Name and color them (Rename tab)

Give each meta-cluster a display **Label:** (**Rename**), or **Add meta-cluster** / **Remove
selected**. Each meta-cluster gets a color, shown in the registry list as `[#hex] name (id)`. These
meta-cluster colors are used in the heatmap's color strip and can color the scatter plot.

### Save to the cell table (Save tab)

Enter a **Column Name:** (default `new_cluster`) and click **Save to Cell Table** to write the
meta-cluster labels back to the table (**Overwrite** if the column exists).

### Linking the heatmap to the image

The heatmap participates in the same [linked selection](cell-table.md#the-idea-linked-selection) as
the plots, in both directions:

- **Follow main viewer** — tick it and the cells you select in the image are highlighted in the
  heatmap continuously.
- **Trace** — the one-shot version. Two buttons trace the *cluster* or the *meta-cluster* of the
  currently selected cell, which is the fast way to answer "what population is this cell in?" without
  leaving a link switched on.

### Pixel clustering results

**Source:** in the **Setup** tab, with **Open**, switches the heatmap from the cell table to a saved [pixel clustering](pixel-clustering.md#group-name-and-colour-the-classes) result. Its rows are then SOM nodes and its meta-clusters the pixel classes; **Save to pixel result** writes them back. The heatmap opens with or without a cell table.

---

## Cell Annotation: checkpoints

The **Cell Annotation** plugin saves and restores your clustering/annotation state as `.h5ad`
**checkpoints**, so you can pause and resume a multi-step gating workflow.

- **Save checkpoint** — record the current heatmap state (meta-clusters, palette, tree-cut) together
  with the FlowSOM parameters. Tag it with a **Step:**, **Desc:**, **Parent:**, and an **Op:**
  (`initial`, `subset`, `recluster`, `finalize`).
- The **Checkpoint browser** shows the checkpoints as a tree (color-coded by op). Select one and use
  **Load selected** to restore it, or **Delete selected** to remove it — deletion asks for confirmation first, because it removes the checkpoint's `.h5ad` from disk and cannot be undone.

Checkpoints are stored under `<base_folder>/.UELer/dataset_<id>/checkpoints/`, where `<id>` is a hash
of the dataset path — so several datasets under one base folder keep separate histories, and the
checkpoints travel with the data.

!!! note
    Cell Annotation wires itself to the Heatmap and FlowSOM plugins, so saving/loading a checkpoint
    restores both the heatmap annotation state and the FlowSOM settings together.
