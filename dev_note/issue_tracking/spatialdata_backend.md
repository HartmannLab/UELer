# SpatialData and OME-Zarr support

> Status: phase 1 (read-only) built and committed 2026-12-08. Phase 2 (export) built 2026-12-08, uncommitted. Phase 3 (polish) not started.

## Problem

UELer reads its own folder layout (one folder of channel TIFFs per FOV, a masks folder, an optional annotations folder, a CSV/Parquet/AnnData cell table), OME-TIFF files, and the same two layouts streamed from the BioImage Archive. It cannot open a [SpatialData](https://spatialdata.scverse.org/) store or a plain OME-Zarr (OME-NGFF) image, and it cannot write its data or its annotations out in either format.

SpatialData is the common container of the scverse ecosystem: images and labels are OME-NGFF multiscale Zarr arrays, the cell table is an AnnData with `region` / `region_key` / `instance_key` attributes linking rows to label elements, and coordinate transformations place every element in named coordinate systems. Supporting it lets a Scanpy/Squidpy user open their object in UELer without conversion, and lets a UELer user hand their data and annotations to those tools in a standard format instead of the bespoke folder layout.

## Constraints

- **Python version.** `spatialdata` 0.8 and 0.9 require Python ≥ 3.12; the 0.7 line requires ≥ 3.11. Zarr v3 (`zarr>=3`), which recent stores use, requires ≥ 3.11. UELer supports `>=3.10,<3.13`, and the default development env and the Binder image run 3.10. The SpatialData support therefore lives behind an optional extra that installs on Python 3.12 only, and is developed and tested in a separate 3.12 env (`ueler312`).
- **The core must not change for existing users.** No new required dependency; `spatialdata` is imported lazily inside the new module only, so `import ueler` and every existing entry point work without it.
- **The viewer's data-source surface is already narrow.** `ImageMaskViewer(data_source=...)` (used by `BIADataSource`, `ueler/bia_loader.py`) needs `fov_mode`, `list_fovs`, `open_fov(fov, ds_factor)`, `load_channel(...)`, `has_masks` / `masks_folder` / `prefetch_masks(fov)`, the annotation equivalents, and the cell-table hooks. Multiscale images are served through `OMEFovWrapper` (`ueler/data_loader.py`), which picks a pyramid level from the downsample factor; the viewer checks `isinstance(..., OMEFovWrapper)` in about a dozen places. The new backend should plug into this surface, not add a third code path through the viewer.
- **The cell table is a pandas view.** Since #123, an AnnData cell table is kept on `viewer.cell_table_adata` and exposed as a DataFrame view (`obs` + `X`/layer columns + narrow `obsm`), with edits synced back. Since #141, Parquet tables fetch column values on first use. The SpatialData table reuses the #123 path and, where possible, the #141 lazy-column mechanism, rather than a new one.

## Design

### Mapping SpatialData onto UELer

| SpatialData | UELer |
|---|---|
| image element (2D, `c, y, x`; single or multiscale) | one FOV; channel names from the `c` coordinate; pyramid levels feed the downsample selection |
| label element(s) sharing the image's coordinate system | that FOV's masks, one mask layer per label element (layer name = element name, minus a `<fov>_` prefix if present) |
| table (AnnData) annotating label elements | the cell table: `region_key` column → FOV key (mapped through label element → FOV), `instance_key` → label key |
| shapes (polygons/circles) | phase 3: rasterised per FOV into a mask layer and cached, for stores with no labels |
| points | not read (`selection` excludes them) |
| plain `.ome.zarr` image (no SpatialData metadata) | one FOV, no masks or table; read through the same wrapper |

FOV discovery: each 2D image element is one FOV, whether the store holds one image or many, and whether the source is one `.zarr` store or a folder of them (the FOV name is then `<store>/<element>` only when element names collide). A single whole-slide image is one large FOV, served by its pyramid.

Coordinate systems: phase 1 follows each element's transformation to its intrinsic pixel grid and requires labels to share the image's grid (identity or pure scale between them, as written by the common readers). Elements needing translation, affine alignment or rotation to line up are reported once and skipped, not silently misaligned.

### Module layout

```mermaid
flowchart LR
    user["Notebook:<br/>SpatialData object,<br/>.zarr path or URL"]

    subgraph runner["ueler/runner.py"]
        entry["run_viewer_spatialdata()"]
    end

    subgraph backend["ueler/spatialdata_backend.py (new; needs the [spatialdata] extra)"]
        read["spatialdata.read_zarr()<br/>(imported lazily)"]
        source["SpatialDataSource"]
        wrapper["ZarrFovWrapper"]
        export["export (phase 2):<br/>table write-back,<br/>folder → .zarr converter"]
    end

    subgraph existing["Existing code, unchanged"]
        ome["OMEFovWrapper<br/>(ueler/data_loader.py)"]
        viewer["ImageMaskViewer(data_source=...)<br/>(ueler/viewer/main_viewer.py)"]
        masks["load_masks_for_fov()<br/>(ueler/data_loader.py)"]
        table["AnnData cell-table path<br/>(#123): viewer.cell_table view"]
    end

    cache[("Local cache:<br/>&lt;fov&gt;_&lt;label&gt;.tiff")]

    user --> entry
    entry -->|"path or URL"| read
    entry -->|"in-memory object"| source
    read --> source
    entry -->|"builds the viewer with"| viewer
    viewer -->|"list_fovs, open_fov,<br/>prefetch_masks"| source
    source -->|"image elements:<br/>one FOV each"| wrapper
    wrapper -.->|"subclass"| ome
    source -->|"label elements"| cache
    cache --> masks
    source -->|"table (AnnData),<br/>region_key → FOV,<br/>instance_key → label"| table
    viewer -.->|"annotations, cell sets"| export
```

- `ueler/spatialdata_backend.py` — `SpatialDataSource` (the data-source surface above) and `ZarrFovWrapper`. All `spatialdata` / `xarray` imports inside functions, with an `ImportError` that names the extra (`pip install "ueler-viewer[spatialdata]"`, Python 3.12).
- `ZarrFovWrapper` subclasses `OMEFovWrapper` (or both share a small base the viewer's `isinstance` checks target), so channel access, level selection, `set_downsample_factor` and `get_channel_names` behave the same. It holds the `DataTree` levels, chooses the level from each level's scale transformation rather than assuming powers of two, and calls `.compute()` only on the requested `(channel, level, region)` slice.
- Masks: `prefetch_masks(fov)` writes each label element at full resolution into a flat local cache as `<fov>_<label>.tiff`, the same contract `BIADataSource` uses, so `load_masks_for_fov` runs unchanged. Labels are integer arrays the size of one FOV, so this is bounded; streaming labels by level is a later optimisation if whole-slide label images make it necessary.
- `ueler/runner.py` — `run_viewer_spatialdata(sdata_or_path, *, table=None, image_elements=None, cell_table=True, auto_display=True, ...)`, modelled on `run_viewer_bia`. Accepts an in-memory `SpatialData`, a local `.zarr` path, or a URL / `UPath` passed to `spatialdata.read_zarr`. A `.zarr.zip` archive is downloaded and extracted to the cache first.
- `pyproject.toml` — extra `spatialdata = ["spatialdata>=0.8; python_version >= '3.12'"]`.

### Export

1. **Annotations back into the table.** New or edited `obs` columns (cell-set membership, Cell Annotation labels, heatmap clusters) are written into the store's table. Never overwrite an existing element without an explicit confirmation: the default writes a new table element (or new `obs` columns into a copy) and leaves the original untouched; in-place replacement asks first and uses SpatialData's delete-then-write sequence, since `write_element` refuses to overwrite.
2. **Folder layout → SpatialData.** Convert a UELer dataset (channel TIFFs, masks, cell table) into a `.zarr` store with `Image2DModel.parse` / `Labels2DModel.parse` / `TableModel.parse`, streaming through Dask, keeping the source dtype, chunking per channel at ≥ 1024² so a large dataset does not produce tens of thousands of tiny chunk files, and writing map-mode FOV positions as `Translation` transformations to a `global` coordinate system. Offer a table-only export that writes annotations without duplicating images.

### Later

- Map mode from transformations: a store whose FOVs carry translations to a shared coordinate system opens as a map without a separate map descriptor; rotation in an affine falls back to per-FOV view with a warning.
- Shapes rasterisation (see table above).
- Auto-detect FOV/label keys from `spatialdata_attrs` in the Data mapping fields and the setup dialog.

## Implementation plan

### Phase 1 — read-only

1. Environment: the `ueler312` micromamba env (Python 3.12, `pip install ".[dev]" spatialdata`). The existing test suite must pass there unchanged before any new code.
2. Test fixtures: build small stores in a temporary folder with SpatialData's own models (two FOVs, three channels, a multiscale image, one label element each, a table with `region`/`instance_key`), plus a bare OME-Zarr image. Tests skip with a reason when `spatialdata` is not importable, so the 3.10 suite stays green.
3. `ZarrFovWrapper`: channel names, level choice from scale transformations, slice-only compute; unit tests against the fixtures.
4. `SpatialDataSource`: FOV discovery, label prefetch to the flat mask cache, table → cell table via the #123 path with `region_key`/`instance_key` mapped to the FOV and label keys.
5. `run_viewer_spatialdata` + the extra in `pyproject.toml` + a demo notebook `script/run_ueler_spatialdata.ipynb` using a public SpatialData dataset.
6. One remote read (HTTP or S3) of a public store, to confirm streaming before relying on it in docs.

### Phase 2 — export

7. Table write-back as described, with tests that the original element is untouched by default.
8. Folder → SpatialData converter, with a round-trip test (convert, reopen with `run_viewer_spatialdata`, compare channels, masks and table).

#### Phase 2 design (2026-12-08)

Both exports live in a new module, `ueler/spatialdata_export.py`, and take the **viewer** as input rather than a folder path: the viewer already knows how to open every layout UELer reads (folder, OME-TIFF, BIA, SpatialData), its masks, its cell table with the plugins' columns, its data-mapping keys and its map descriptors, so the converter does not repeat any of that discovery.

- **`write_spatialdata_table(viewer, *, name=None, path=None, cell_sets=True, overwrite=False)`.** Only for a viewer opened with `run_viewer_spatialdata` on a SpatialData store. It builds a new table from the stored one: the same `X`, `var`, `obsm`, `layers`, `obs_names` and `spatialdata_attrs`, with `obs` extended by every column the viewer added or changed (`get_cell_table_adata()` already syncs the plugins' columns into `obs`). The `fov` column UELer added when opening is left out, since `region_key` already says the same thing.
  - Default target: a new table element `<table>_ueler` in the same SpatialData object, written to disk with `write_element` when the object is backed by a store. The stored table is never touched.
  - `name=<the original table>`, or any name that is already taken, is refused unless `overwrite=True`. The explicit argument is the confirmation the plan asked for.
  - `path="...h5ad"` or `path="...zarr"` writes the table on its own (as an AnnData file, or as a SpatialData store holding only the table) and leaves the store alone. This is the table-only export.
- **Cell sets as columns.** Cell sets live outside the table, in the per-dataset store, keyed by `(fov, mask, label)`. Each set becomes a boolean `obs` column `cellset_<name>`; a child is named `cellset_<parent>_<child>`, and the ★ favourites child becomes `cellset_<parent>_favourites`. Names are reduced to `[A-Za-z0-9_.-]` because a column name becomes a Zarr array name. Each set's name, tags, note, cell count and the number of its cells no row matches go into `uns["ueler_cell_sets"]` as a JSON string, which every AnnData writer stores without dtype surprises.
- **`export_spatialdata(viewer, path, *, fovs=None, channels=None, masks=True, cell_table=True, cell_sets=True, chunk=1024, overwrite=False)`.** Writes a new store:
  - Images: one element per FOV, channels at full resolution, read lazily through a fresh reader (not the viewer's caches, so the viewer's state and memory stay as they are), stacked as `(c, y, x)`, chunked `(1, chunk, chunk)`, dtype kept, with a pyramid of factor-2 levels down to about `chunk` pixels.
  - Labels: `<fov>_<mask>` for every mask layer, which the reader maps back to the layer name `<mask>`.
  - Table: the cell table (with cell-set columns), restricted to the exported FOVs, annotating the `<fov>_<mask_key>` labels, with `region_key="region"` and `instance_key` = the label key. `obsm["spatial"]` is filled from the X/Y keys when it is missing.
  - Element names are reduced to `[A-Za-z0-9_.-]` and made unique; `uns["ueler_fov_names"]` maps each element back to the original FOV name.
  - Map mode: each FOV in a map descriptor with a physical size gets a transformation to a coordinate system named after its slide, in µm: a scale by the pixel size, then a translation to the FOV's top-left corner. Every element also keeps the identity to `global` that SpatialData adds, which is the pixel grid the reader aligns labels on.
  - A FOV whose channels differ in shape, or whose mask does not match the image size, is skipped and reported; a z/t stack exports the frame the viewer is showing.

### Phase 3 — polish

9. Map mode from transformations, shapes rasterisation, key auto-detection.

### Documentation (each phase)

- `docs/`: a "SpatialData and OME-Zarr" page (install on 3.12, open, export, limits), linked from Getting Started and the data-format FAQ.
- `dev_note/topic_ome_tiff_loading.md`: the new wrapper and the level selection.
- `doc/log.md` and the README "New Update".

## **Update Summary: phase 1, read-only SpatialData and OME-Zarr input (uncommitted)**

Phase 1 steps 1–6, built as planned with the changes below. Everything plugs into `ImageMaskViewer(data_source=...)`; the viewer changes are the downsample fix and the labels-without-a-row notice below.

---

### **Actions Taken**
- **`ZarrFovWrapper(OMEFovWrapper)`:**  
  takes a list of Dask (or NumPy) levels, the axes and the channel names. It sets the state `OMEFovWrapper.__init__` would set from a TIFF and overrides only `_get_level_array`, `close` and, for images without a `c` axis, `_slice_channel`. Level scales come from the y size ratio to level 0 (not from the scale transformation, as the plan said): the shapes are what `_select_level` compares, they need no `spatialdata` call, and they give the same answer for the pyramids `Image2DModel` writes. Duplicate channel names are suffixed (`a`, `a_1`), since `_name_to_index` needs unique keys.
- **Label matching and layer names (changed after testing on real data):**  
  the plan named a layer after the label element minus a `<fov>_` prefix. The public MIBI-TOF sample names its elements `point16_image` / `point16_labels`, which gave a different layer per FOV, and the viewer has one **Mask key:**. The layer name is now the label name without the longest beginning it shares with the image name up to an `_` (`_layer_name`), with `labels` for a label named exactly like its image. A label belongs to the only image; else to the image whose name starts the label's name; else to the only image of the same size sharing a coordinate system; else it is skipped.
- **Alignment:**  
  the label-to-image relation is `inv(A_image) @ A_label` of the two (x, y) affines into a shared coordinate system (`global` when present). A pure positive scale is accepted and the label is enlarged to the image's full-resolution grid by nearest neighbour at extraction; a translation, rotation, shear or flip skips the label with the reason in `data_source.skipped`.
- **Masks:**  
  `prefetch_masks(fov)` writes `<cache>/masks_flat/<fov>_<layer>.tiff` once per session (atomic rename); the folder is cleared when a source is created, so a changed store never shows stale masks.
- **Cell table:**  
  `SpatialDataSource.cell_table()` returns a new AnnData sharing `X`, `layers`, `var` and `obsm` with the stored table and a copied `obs` plus a FOV column, and the keys to set. The runner passes it to `set_cell_table` and sets the Data-mapping widgets, then calls `refresh_data_mapping_options`, which keeps values the data has. The #141 lazy-column path is not used: a SpatialData table is an in-memory AnnData once read.
- **`run_viewer_spatialdata`:**  
  as planned, plus `layer`, `obsm_keys` and `local_dir`. A plain OME-Zarr is detected by `multiscales` metadata (NGFF 0.4 top-level or 0.5 under `ome`) and opened by `OMEZarrDataSource` without `spatialdata` (only `zarr`). Zips: `resolve_zip` downloads with the BIA `_download` helper, checks every member stays inside the target folder, extracts once (marker file) and finds the one store inside.
- **Remote read (step 6):**  
  the public samples (`https://exampledata.scverse.org/spatialdata/spatialdata-sandbox/<name>_spatialdata_0.9.0.zip`) are served only as zips, so streaming a `.zarr` URL is not tested. The MIBI-TOF zip opens end to end in a real viewer (3 FOVs, `labels`, 3309 rows, all 1023 rows of `point16_image` found in its mask, render OK).
- **Viewer fix found while testing the sample (`ueler/viewer/main_viewer.py`):**  
  `on_downsample_factor_changed` only updated cached `OMEFovWrapper`s when `_fov_mode == "ome-tiff"`; data sources run as `"bia"`, so a Zarr (or BIA OME-TIFF) wrapper kept its opening factor and served the 1/8 level into a full-resolution view (image in one corner, the rest black). The mode check is removed. This is the one viewer change in phase 1.
- **The MIBI-TOF sample's image is not the marker stack:**  
  its image element is 3-channel uint8 with `omero` labels `0`, `1`, `2`, and its coordinate units are `unit`; the 36 markers are only in the table. UELer shows what the store declares. A demo of marker channels needs another public store (open item).
- **Labels without a table row (user decision, 2026-12-08):**  
  the MIBI-TOF sample labels its background (and other large non-cell regions) as labels of their own, which the table leaves out. Filtering them out at extraction was proposed and rejected: a mask may be loaded only for display, and which labels to show is the user's call. Instead the viewer flags it when the Mask key layer is shown and offers Hide / Keep (`ueler/viewer/untabled_labels.py`). It is generic, not SpatialData-specific: any data source with a cell table gets it.
- **Tests and the bootstrap:**  
  `tests/bootstrap.py` replaces `skimage`, `dask`, `tifffile` and others with stubs, which `spatialdata` cannot import. The test module removes those stubs from `sys.modules` while importing `spatialdata`, keeps the real modules it loaded, puts the stubs back, and patches the real file modules in only for the two tests that write and read TIFFs.

---

### **Files Changed**
- `ueler/spatialdata_backend.py` — new: `ZarrFovWrapper`, `SpatialDataSource`, `OMEZarrDataSource`, `open_spatialdata`, `resolve_zip`, `is_ome_zarr`, `is_spatialdata`.
- `ueler/runner.py` — `run_viewer_spatialdata`, `_spatialdata_workspace`, `_apply_data_mapping`.
- `ueler/__init__.py` — exports `run_viewer_spatialdata`.
- `pyproject.toml` — the `spatialdata` extra.
- `tests/test_spatialdata_backend.py` — new, 26 tests.
- `ueler/viewer/main_viewer.py`, `tests/test_downsample_sync.py` — the downsample factor reaches every cached pyramid wrapper.
- `ueler/viewer/untabled_labels.py`, `ueler/viewer/main_viewer.py`, `tests/test_untabled_labels.py`, `docs/tutorials/user-interface.md` — the notice about labels without a table row.
- `script/run_ueler_spatialdata.ipynb`, `.gitignore` — demo notebook, un-ignored.
- `docs/tutorials/spatialdata.md`, `mkdocs.yml`, `docs/faq.md`, `docs/installation.md` — new page and links.
- `dev_note/topic_ome_tiff_loading.md`, `doc/log.md`, `README.md`.

---

### **Tests**
```bash
python -m unittest tests.test_spatialdata_backend   # in the Python 3.12 env with spatialdata
python -m unittest discover -s tests -t .           # both envs
```
- ✅ Python 3.12 / spatialdata 0.9: 1724 tests OK. Python 3.10: 1724 tests OK, 25 SpatialData tests skipped.

## **Update Summary: phase 2, table write-back and whole-dataset export (uncommitted)**

Phase 2 as designed above, in `ueler/spatialdata_export.py`. What follows records where the build departed from the plan or filled in what it left open.

---

### **Actions Taken**
- **The viewer as the input to both exports:**
  the plan spoke of converting "a UELer dataset". Taking a folder path would have meant repeating the viewer's discovery (folder vs OME-TIFF vs data source, mask suffixes, map descriptors, cell-table keys); taking the viewer reuses all of it, and exports BIA and SpatialData datasets for free. Channels are read through a fresh reader per FOV (a new `OMEFovWrapper` at factor 1, `data_source.open_fov(fov, 1)`, or the folder loader), never from `image_cache`, so an export does not evict, resize or reload what the viewer shows. `load_fov`'s OME-TIFF lookup became `ImageMaskViewer._ome_tiff_path` for this.
- **In-place replacement is `overwrite=True`, done as delete-then-write:**
  `SpatialData.write_element(..., overwrite=True)` refuses a target inside the store the object is backed by, which is the case for every table. The table is in memory, so `delete_element_from_disk` followed by `write_element` is safe. The explicit argument is the confirmation; a name already in use (the original's or an earlier `_ueler`) raises `FileExistsError` without it.
- **Name rules are wider than expected:**
  SpatialData 0.9 validates not only element names but every key in `obs`, `var`, `obsm`, `uns`, `layers` (letters, digits, `_`, `-`, `.`, no leading `__`, unique case-insensitively, and no `_index` column). UELer columns such as `cell type` or a heatmap's `cluster (heatmap)` would fail the write, so `safe_name` renames them and `uns["ueler_renamed_columns"]` maps them back. Columns already in the stored table are left as they are. The `.h5ad` path skips the renaming, because AnnData has no such rule.
- **Object columns made writable:**
  a column written from a selection starts as `""` and becomes `object`; with missing values mixed in, the AnnData writer refuses it. Text columns are written as `category`; all-numeric object columns are written as numbers.
- **FOV names and the FOV column:**
  a FOV name SpatialData refuses (`fov 1`) is renamed for its elements. The table's FOV column is rewritten to the element names, so the reopened store has one name per FOV everywhere; `uns["ueler_fov_names"]` keeps the originals. The reader now reuses a `fov` column whose values already match the region mapping, instead of adding `ueler_fov`; without that, every exported store reopened with a duplicate key column.
- **Cell sets resolve like the plugin:**
  `indices_from_cells` matches on `(fov, label)`, so a set's unmatched cells are counted (`missing`) rather than silently lost. The store is opened only if its `index.json` exists, because `CellSetStore` creates its folder on construction and an export should not create settings.
- **Map positions:**
  only descriptors with `fovSizeMicrons` give a pixel size, exactly as `VirtualMapLayer` requires. The transformation is `Sequence([Scale(px), Translation(top-left µm)])` to a coordinate system named after the slide. The `global` identity stays, because the reader aligns labels to images in `global`.
- **Lazy package attributes:**
  importing `spatialdata_export` from `ueler/__init__.py` loaded the image readers, and through them `six`'s meta-path importer, which `test_import_namespace_hygiene` forbids. Both functions now resolve through the package `__getattr__`, as the viewer does.
- **Test helper fix:**
  `_real_modules()` used `mock.patch.dict(sys.modules, ...)`, which on exit also removes every module imported during the block. With a whole test class inside it, lazily imported `zarr`/`fsspec` submodules were dropped and re-imported as new copies, and a later `SpatialData.write` failed (`FsspecStore() got multiple values for 'fs'`). It now swaps and restores only the stubbed entries.

---

### **Files Changed**
- `ueler/spatialdata_export.py` — new: `safe_name`, `cell_set_columns`, `build_table`, `write_spatialdata_table`, `export_spatialdata` and helpers.
- `ueler/spatialdata_backend.py` — `SpatialDataSource.fov_column`; an existing matching `fov` column is reused.
- `ueler/viewer/main_viewer.py` — `_ome_tiff_path` factored out of `load_fov`.
- `ueler/__init__.py` — lazy `export_spatialdata`, `write_spatialdata_table`.
- `tests/test_spatialdata_export.py` — new, 10 tests.
- `tests/test_spatialdata_backend.py` — `_real_modules()` swaps only the stubbed entries.
- `docs/tutorials/spatialdata.md`, `docs/faq.md`, `README.md`, `doc/log.md`, `script/run_ueler_spatialdata.ipynb` — export documented.

---

### **Tests**
```bash
micromamba run -n ueler312 python -m unittest tests.test_spatialdata_export tests.test_spatialdata_backend
micromamba run -n ueler312 python -m unittest discover -s tests -t .
micromamba run -n ueler python -m unittest discover -s tests -t .
```
- ✅ 1734 tests OK on Python 3.12; OK with 34 skipped on 3.10
- ✅ MIBI-TOF sample checked by hand:
  - write-back adds `table_ueler` and leaves the original unchanged;
  - a repeated write is refused, and `overwrite=True` replaces the table;
  - `.h5ad` and `.zarr` table-only output both write;
  - the whole-dataset export reopens with identical pixels, the same `labels` layer, 3309 rows and `fov` as the FOV key.

### **Left for later**
- A button in the UI. Both exports are notebook calls for now.
- Table write-back for a viewer opened on a folder layout; `export_spatialdata` covers that case by writing a new store.
- Masks are read whole per FOV (as the viewer does); a whole-slide label image would need streaming.

