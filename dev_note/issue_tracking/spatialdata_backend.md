# SpatialData and OME-Zarr support

> Status: phase 1 (read-only) built 2026-12-08, uncommitted. Phases 2 (export) and 3 (polish) not started.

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
