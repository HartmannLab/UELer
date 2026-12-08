# SpatialData and OME-Zarr

UELer opens a [SpatialData](https://spatialdata.scverse.org/) object or store, and a plain OME-Zarr (OME-NGFF) image, with `run_viewer_spatialdata`. The images stream from the Zarr store by pyramid level, the labels become masks, and the table becomes the cell table, so a Scanpy or Squidpy user can look at their data in UELer without converting it.

What you add in UELer (clusters, Cell Annotation labels, columns written from a selection, cell sets) can be written back into the store as a new table, and any dataset UELer opens, in the folder layout or as OME-TIFF too, can be exported as a new SpatialData store; see [Export](#export).

---

## Install

SpatialData support is an optional extra, and current `spatialdata` releases need **Python 3.12**. Use a separate Python 3.12 environment for it; the rest of UELer keeps working on Python 3.10 and 3.11 without the extra.

```shell
micromamba create -n ueler312 python=3.12
micromamba activate ueler312
pip install "ueler-viewer[spatialdata]"
```

On Python 3.10 or 3.11 the extra installs nothing, and `run_viewer_spatialdata` stops with a message that names the extra and the Python version.

---

## Open a store

```python
import ueler

# A SpatialData object you already have in memory
viewer = ueler.run_viewer_spatialdata(sdata)

# A .zarr store on disk
viewer = ueler.run_viewer_spatialdata("data/sample.zarr")

# A zipped store, local or on the web: downloaded and extracted once
viewer = ueler.run_viewer_spatialdata(
    "https://exampledata.scverse.org/spatialdata/spatialdata-sandbox/mibitof_spatialdata_0.9.0.zip"
)

# A plain OME-Zarr image: one FOV, no masks or table
viewer = ueler.run_viewer_spatialdata("data/image.ome.zarr")
```

The notebook `script/run_ueler_spatialdata.ipynb` runs the third example, using the public MIBI-TOF sample (about 8 MB). The image in that sample is a 3-channel RGB rendering whose channels the store itself names `0`, `1` and `2`; the 36 measured markers (CD3, CD8, Ki67, …) are in its table only, so they appear in the plots and the Gallery but not as image channels. The sample also gives no physical pixel size, so the scale bar uses UELer's default **Pixel Size (nm):** until you set it.

Useful options:

- `image_elements=["sample1", "sample2"]` opens only these image elements.
- `table="table"` picks the table when the store has several.
- `cell_table=False` opens the images and masks only.
- `layer="counts"` reads that layer of the table instead of `X`, as in `load_cell_table`.
- `local_dir=...` sets where UELer keeps its settings and extracted files (default `~/.ueler/spatialdata/<name>-<hash>/`).

---

## How the store is mapped

| In the store | In UELer |
|---|---|
| each image element | one FOV in **Select Image:**, named after the element; channel names from its `c` coordinate; its pyramid levels serve the downsampled views |
| a label element that lines up with an image | a mask layer of that FOV |
| the table annotating those labels | the cell table |

**Mask layer names.** A label element is named after its image with the shared beginning removed, so the masks of every FOV get the same layer name: `fovA_cells` on image `fovA` becomes `cells`, and `point16_labels` on image `point16_image` becomes `labels`. The **Mask key:** is set to that name.

**Which image a label belongs to.** The only image, if there is one; otherwise the image whose name starts the label's name; otherwise the only image with the same size in the same coordinate system.

**Cell table keys.** UELer adds a `fov` column (or `ueler_fov`, if the table has a `fov` column already) that says which FOV each row's label element belongs to, and sets **Fov key:** to it. **Label key:** is set to the table's `instance_key`, and **X key:** / **Y key:** to `spatial1` / `spatial2` when the table has `obsm["spatial"]`. All of these are normal [Data mapping](user-interface.md#advanced-settings) fields and can be changed. The table in the store is not modified.

---

## Export

Both functions take the viewer, so they work on whatever it has open. They need the same `spatialdata` extra.

### Write the table back

```python
result = ueler.write_spatialdata_table(viewer)
```

This writes a **new table** named `<table>_ueler` (for example `table_ueler`) into the store the viewer opened. It is the stored table with the same values, cells and keys, plus:

- every column UELer added or changed: FlowSOM clusters, heatmap meta-clusters, Cell Annotation labels, columns written from a selection;
- one `True`/`False` column per saved cell set, named `cellset_<name>`, and `cellset_<set>_favourites` for a set's ★ favourites. Each set's name, tags, note and counts are kept in `uns["ueler_cell_sets"]` (JSON).

The original table is not changed. Options:

- `name="annotations"` picks the new table's name.
- `name="table", overwrite=True` replaces the original table. A name that is already in use is refused unless you pass `overwrite=True`.
- `path="annotations.h5ad"` or `path="annotations.zarr"` writes the table on its own, as an AnnData file or as a SpatialData store with only this table, and leaves the store alone.
- `cell_sets=False` leaves the cell sets out.

SpatialData allows only letters, digits, `_`, `-` and `.` in column names, so a column such as `cell type` is written as `cell_type`; `uns["ueler_renamed_columns"]` lists every renamed column with its UELer name. An `.h5ad` file keeps the names as they are.

For a zipped store, the store UELer writes into is its extracted copy under `local_dir`; `result["path"]` says where it is.

### Export a whole dataset

```python
viewer = ueler.run_viewer("data/my_dataset")  # any layout UELer reads
result = ueler.export_spatialdata(viewer, "my_dataset.zarr")
```

The new store holds:

| In UELer | In the store |
|---|---|
| each FOV | an image element with all channels (`c, y, x`), at full resolution plus a pyramid of halved levels, in the original data type |
| each mask layer of a FOV | a label element `<fov>_<mask>`, read from disk as it is (labels hidden for display are included) |
| the cell table | the table, with the columns UELer added and the cell sets as above, annotating the **Mask key:** labels (`region_key="region"`, `instance_key` = the **Label key:**); `obsm["spatial"]` comes from **X key:** / **Y key:** |
| a FOV placed on a map | also a transformation, in µm, to a coordinate system named after its slide |

Options: `fovs=[...]` and `channels=[...]` export a subset; `masks=False`, `cell_table=False` and `cell_sets=False` leave those out; `chunk=1024` sets the tile size; `overwrite=True` replaces an existing store.

The export reads each FOV directly, so what the viewer is showing does not change. A FOV whose channels have different sizes, or a mask that does not match its image, is skipped and listed in `result["skipped"]`. Table rows of FOVs that were not exported, or with no mask or label to point to, are left out and counted in `result["notes"]`. FOV names with other characters are changed in the same way as column names; `uns["ueler_fov_names"]` maps them back. Open the result with `run_viewer_spatialdata` to check it.

---

## Limits

- **Alignment.** A label element is shown only if it lies on its image's pixel grid, or on a scaled copy of it (a lower-resolution label is enlarged to the image). A label that needs a translation, rotation or other affine transformation to line up is skipped rather than drawn in the wrong place; `viewer.data_source.skipped` lists every skipped element and why.
- **Labels that are not cells** are shown. Some segmentations label the background or other non-cell regions instead of leaving them 0, and the table has no row for them; in the MIBI-TOF sample, one such label covers half of `point16_image`. UELer keeps them by default and asks whether to hide them when the mask is shown; see [the Masks section](user-interface.md#masks).
- **Shapes and points** (polygons, circles, transcripts) are not shown.
- **Map mode** does not yet use the store's coordinate systems to place FOVs side by side.
- **Masks are extracted once per FOV.** When you first open a FOV its labels are written at full resolution to `<local_dir>/cache/masks_flat/`, which is cleared at the next start.
- **Remote stores.** A zipped store at a URL is downloaded whole before it opens. A `.zarr` URL is passed to `spatialdata.read_zarr`, which streams it, but this has not been tested against a public store yet.
- **Time axis.** For a plain OME-Zarr image with a `t` axis, only the first time point is shown. A `z` axis is shown frame by frame, as for OME-TIFF. The export writes the frame the viewer is showing.
