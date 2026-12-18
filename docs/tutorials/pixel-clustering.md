# Pixel Annotations and Pixel Clustering

A **pixel annotation** gives every pixel of a FOV a class number: tissue compartments, regions drawn in another tool, or the result of pixel clustering. UELer draws it as a filled overlay with one colour per class and a legend.

**Pixel clustering** makes such a map from the images alone, so it needs no segmentation and no cell table. It groups pixels with similar marker profiles into classes. Use it when segmentation is unavailable or unreliable, or when the structures you care about are not cells: stroma, epithelium, vessels, necrosis, collagen.

---

## Show pixel annotations

The **Pixel annotations** section of the left panel is always there. Until a FOV has an annotation, it says how to add one.

A pixel annotation is a folder of 2-D integer images named `<fov>_<name>.tiff`, one per FOV, where each pixel holds a class number and 0 means no class. All files with the same `<name>` form one annotation layer.

There are three ways to add one while the viewer runs, without restarting it.

**From the panel:** under **Add pixel annotations**, pick the folder and click **Add folder**.

**From the notebook, a folder:**

```python
viewer.add_pixel_annotations("path/to/annotations")
```

**From the notebook, arrays you made yourself:**

```python
viewer.add_pixel_annotations(
    {"fov1": classes_fov1, "fov2": classes_fov2},   # 2-D integer arrays, same size as the FOV
    name="compartments",
    class_names={1: "tumour", 2: "stroma", 3: "necrosis"},
)
```

Arrays are saved with the dataset's UELer settings, so they are there again the next time you open the dataset. Using a name again is refused unless you pass `overwrite=True`.

Once added, the layer is selected and shown. The controls are:

- **Show annotation**: turns the overlay on or off.
- **Annotation:** picks the layer.
- **Fill alpha:** sets the overlay's transparency.
- **Legend labels:** shows class numbers or class names.
- **Edit palette…** sets each class's colour and name, and saves or loads them as `.pixelannotations.json` sets.

A folder passed as `annotations_folder` when the viewer starts, or an `annotations/` folder inside the dataset folder, works the same way. If two sources hold a layer with the same name, the dataset's own folder wins.

`class_names=` also takes the path of a CSV with the class number in the first column and the name in the second.

### Pixie results

Pixie (ark-analysis) writes its pixel classes as `pixie/<prefix>_pixel_output_dir/pixel_masks/<fov>_pixel_mask.tiff`. Add that `pixel_masks` folder, from the panel, the notebook or as `annotations_folder`, and it appears as the layer **pixel_mask**:

```python
viewer.add_pixel_annotations("pixie/my_run_pixel_output_dir/pixel_masks")
```

The class names come along: UELer reads `pixel_meta_cluster_mapping.csv` from the folder above, which Pixie's metacluster step wrote and its mask step completed. The names are the ones you gave in Pixie's metacluster GUI (`pixel_meta_cluster_rename`), or the meta-cluster numbers if you gave none. Pixie numbers the classes in the mask 1, 2, 3… in meta-cluster order, so the legend's class numbers can differ from Pixie's meta-cluster numbers; the names always match. Pixie's colours are not saved to a file, so set them with **Edit palette…**. A `cell_masks` folder from Pixie's cell clustering is read the same way, with `cell_meta_cluster_mapping.csv`.

---

## Cluster pixels

### From the panel

Open **Pixel clustering** in the right-hand plugin panel. It is there with or without a cell table.

1. Under **Channels:**, choose the channels that tell your structures apart (at least two). Channels that are mostly noise blur the classes. **Channel options** can prepare a channel first; see [Prepare channels](#prepare-channels).
2. Under **FOVs:**, choose the FOVs to cluster together, or tick **All FOVs**. The FOV on screen is chosen to begin with.
3. Set **Save as:** (the name of the result and of its annotation layer) and **Classes:**. Tick **Replace a result of that name** to run again under a name already used.
4. **Settings** holds the method's settings. They start at Pixie's defaults (see [What it does](#what-it-does)).
5. Click **Run**.

The run happens in the background, so the notebook and the viewer stay usable. A bar and a status line follow its stages: finding nuclei (only when a nuclear channel is used), measuring channel ranges, drawing training pixels, training the map, and assigning pixels. **Cancel** stops it after the FOV it is on. A cancelled or failed run keeps nothing, and an earlier result of the same name stays as it was.

When the run ends, the result is shown as a pixel annotation and opened in the **Heatmap** plugin (see [Group, name and colour the classes](#group-name-and-colour-the-classes)). The **Results** part of the panel lists every result saved for this dataset under **Result:**, with a short summary; **Open in heatmap** opens the chosen one. In map mode, **Annotation:** offers the layers of the map's tiles; if none of the FOVs you clustered is on the map shown, the status line says so. On a FOV with no pixel annotation, **Show annotation** stays greyed out and a note under it names the FOVs that have one.

### Group, name and colour the classes

The **Heatmap** plugin edits a pixel clustering result the way it edits cell clusters (see [Clustering & Annotation](clustering-annotation.md#heatmap-meta-clusters-and-colors)), with one difference: its rows are the result's SOM nodes, not cell clusters. Each row is a node's mean marker profile, z-scored per channel across the nodes and capped at ±3, exactly the profiles the classes were made from. The meta-clusters are the classes.

- **Open a result.** Choose it under **Source:** in the heatmap's **Setup** tab and click **Open**, or use **Open in heatmap** in the panel. The tree starts cut at the result's number of classes, so the meta-clusters are the saved classes; names and colours saved earlier come back too. Without a cell table, **Source:** offers only pixel results; with one, it also offers **Cell table**.
- **Group, name and colour.** Move the cut, assign branches, rename and recolour meta-clusters as for cells. Nodes set to **Unassigned** give pixels with no class.
- **Save.** **Save to pixel result** in the **Save** tab writes the classes back to the result: it rewrites the class images (classes numbered by size, class 1 the largest), saves the names you gave and sets the pixel annotation's colours. Meta-clusters still called "Meta-cluster N" keep only their number. Nothing is clustered again.
- **Link to the image.** Clicking a row with **Main viewer** ticked highlights, in yellow, the pixels of that node in the FOV on screen. **Cluster** in the **Trace** tab selects the node of the pixel you last clicked in the image.
- **Switching source** with unsaved changes asks first, because the changes would be discarded.

Cell Annotation checkpoints are not written while the heatmap shows a pixel result: the result keeps its classes, names and colours in its own folder.

Names and colours can also be set with **Edit palette…** in the **Pixel annotations** section.

### From the notebook

```python
from ueler.pixel_clustering import cluster_viewer_pixels

result = cluster_viewer_pixels(
    viewer,
    channels=["CD45", "PanCK", "SMA", "Vimentin", "CD31", "Collagen1"],
    fovs=["fov1", "fov2", "fov3"],        # default: the FOV on screen
    name="tissue",
    n_classes=12,
)
```

When it finishes, the result is shown as the pixel annotation `tissue`. Choose channels that tell the structures apart; channels that are mostly noise blur the classes.

#### Name and regroup the classes in code

```python
means, counts = result.profiles()        # mean marker profile and pixel count of each class
result.set_class_names({1: "stroma", 2: "epithelium", 3: "vessels"})
result.regroup(8)                         # group into 8 classes instead; names are reset
viewer.add_pixel_annotations(result)      # show the change
```

Classes are numbered by size, class 1 being the largest. Regrouping only relabels the stored result and takes a moment; it does not cluster the pixels again.

### Prepare channels

Pixie has two optional steps that prepare a channel before clustering. UELer offers both. They are computed while each FOV is read, so no image is written and they work on every data source.

- **Smooth σ** blurs one channel with its own sigma, on top of the blur every channel gets. Use it for sparse or speckled markers, which otherwise make classes of single bright pixels. This is Pixie's `smooth_channels`.
- **Nuclei** sets a channel to 0 inside nuclei (**exclude nuclei**) or outside them (**nuclei only**). Use it for membrane or cytoplasmic markers, so that nuclei do not share their classes. This is Pixie's `filter_with_nuclear_mask`.

When a channel uses **Nuclei**, **Nuclei from:** says where the nuclei are:

- **a mask:** a pixel is nuclear where the mask's label is not 0, as in Pixie;
- **a channel** such as DNA or histone H3, for data without a segmentation: a pixel is nuclear where that channel, blurred with **Nuclear blur σ**, is above **Threshold**. The threshold is on the channel's scaled values (divided by its 99th percentile). Leave it empty to use Otsu's threshold, which is computed in the run and saved with the result.

When both steps apply to one channel, the blur comes first. The prepared channel then goes through the method below like any other, and its name in the results says what was done, for example `CD45 (σ 3, nuclei excluded)`.

In the notebook, a channel can be a recipe:

```python
from ueler.pixel_clustering import ChannelSpec, NucleiSource, cluster_viewer_pixels

result = cluster_viewer_pixels(
    viewer,
    channels=["PanCK", ChannelSpec("ECAD", smooth=6), ChannelSpec("CD163", nuclei="exclude")],
    nuclei=NucleiSource(channel="DNA"),        # or NucleiSource(mask="nuclear")
)
```

A channel can be listed both as it is and prepared, for example `"CD45"` and `ChannelSpec("CD45", smooth=3)`; the panel offers one version per channel.

### What it does

The method follows Pixie (ark-analysis), with the same default settings:

1. Each channel is divided by the 99th percentile of its non-zero pixels.
2. Pixels whose summed signal is at or below the 5th percentile are dropped (class 0).
3. Each channel is blurred (Gaussian, σ = 2 pixels).
4. Each pixel is divided by its summed signal, so pixels are compared by marker proportions, not brightness.
5. Each channel is divided by the 99.9th percentile of its values.
6. A 10 × 10 self-organising map (pyFlowSOM) is trained on 10 % of the pixels, and every pixel is assigned to its nearest node.
7. The 100 nodes are grouped into classes by hierarchical clustering of their z-scored mean profiles.

Percentiles are averaged over the FOVs you cluster together, so FOVs clustered in one run share one set of classes.

Every setting can be changed, in the panel's **Settings** or in the notebook, for example `blur_sigma=1`, `xdim=8, ydim=8`, `subset_fraction=0.2` or `seed=1`. See `ueler.pixel_clustering.PixelClusterParams`.

### Speed and size

Each FOV is read in tiles, and no table of pixels is written, so memory does not grow with the FOV's size. A 1024 × 1024 FOV with 40 channels takes a few seconds and less than 1 GB of memory. Pixel clustering is meant for exploring one to a few tens of FOVs in a session. For a whole cohort, run Pixie, then add its `pixel_masks/` folder as above.

### Where results are kept

Results are kept with the dataset's UELer settings (`.UELer/dataset_<id>/pixel_annotations/`), so they come back when you open the dataset again, whatever its format: a folder, OME-TIFF, the BioImage Archive or SpatialData. To reload one:

```python
from ueler.pixel_clustering import PixelClusterResult, pixel_annotation_dir

result = PixelClusterResult.load(pixel_annotation_dir(viewer), "tissue")
```

`model.json` in the result's folder records the channels, every setting and the trained map.

!!! note "Optional dependency"
    Pixel clustering and the FlowSOM plugin need the `pyFlowSOM` package. Install it with `pip install --no-deps pyFlowSOM`. Without `--no-deps`, pip downgrades numpy to 1.x, because pyFlowSOM's metadata asks for it, and that breaks other packages; pyFlowSOM itself runs on numpy 2.
