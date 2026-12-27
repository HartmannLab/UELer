# UELer
Unified Exploratory Linked Viewer: a Jupyter-based framework for interactive exploration of multiplexed imaging datasets.

📖 **[User guide and documentation](https://hartmannlab.github.io/UELer/latest/)**: installation, tutorials and the full reference.

## Try it on Binder
You can try UELer without installation on [Binder](https://mybinder.org/). Both demos stream a public study from the BioImage Archive:

- **Murine liver tumours (S-BIAD2557), with a cell table** — the full viewer: heatmap, scatter plot, cell gallery and FlowSOM on cells.
  [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/HartmannLab/UELer/develop?urlpath=%2Fdoc%2Ftree%2Fscript%2Frun_ueler_binder.ipynb)
- **Triple-negative breast cancer from the TONIC trial (S-BIAD1288), a third-party study** — images and DeepCell masks only, as the study publishes them: channels, masks and pixel clustering.
  [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/HartmannLab/UELer/develop?urlpath=%2Fdoc%2Ftree%2Fscript%2Frun_ueler_binder_tonic.ipynb)

The demo builds from the `develop` branch, so it shows the newest features — including ones not yet in the released package below.

## Installation

### Option A — install with pip (recommended)

**The install name is `ueler-viewer`; the import name is `ueler`.**

The **stable** release is on PyPI:

```shell
pip install ueler-viewer
```

This pulls in every runtime dependency. Two optional extras are available:

```shell
pip install "ueler-viewer[ark]"     # adds ark-analysis (pinned) for ark-based workflows
pip install "ueler-viewer[docs]"    # adds the mkdocs toolchain for building the docs
```

Requires Python 3.10, 3.11, or 3.12. Then, in Python:

```python
import ueler
```

#### Pre-releases (TestPyPI)

Every release also goes to **TestPyPI**, and pre-releases (`alpha`, `beta`, `rc`) go there *only* — so use this if you want a preview of a version that is not out yet. Install it in two steps: UELer alone from TestPyPI, then its dependencies from PyPI.

```shell
pip install --pre --no-deps --index-url https://test.pypi.org/simple/ ueler-viewer
pip install ueler-viewer
```

The second command keeps the pre-release just installed and only adds what it needs, from PyPI. Do not merge the two indexes into one command (`--index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/`): pip then takes each dependency from whichever index offers the higher version number, and anyone can upload any version of any project name to TestPyPI. Extras go on the second command — `pip install "ueler-viewer[ark]"` — and appending `==0.6.0rc1` to the first one pins one specific preview. Full details, including how to get back to the stable channel: [the installation page](https://hartmannlab.github.io/UELer/installation/).

#### If the install fails

- **Installing with `uv`** — the same two steps work: `uv pip install --prerelease=allow --no-deps --index-url https://test.pypi.org/simple/ ueler-viewer`, then `uv pip install ueler-viewer`. Avoid `--index-strategy unsafe-best-match`, which has the same exposure as the merged indexes above.
- **You installed an earlier release under the old `ueler` distribution name** — run `pip uninstall ueler` first. Both distributions install the same `ueler/` package, and pip does not know they are the same project, so having both leaves two installs fighting over the same files.

### Option B — install from source (for development)

Use this if you want to modify UELer or track the `develop` branch.

1. Create a compatible environment from the `env/environment.yml` file in this repository:

   ```shell
   micromamba env create --name ark-analysis-ueler --file environment.yml
   ```
2. Clone the repository and activate the environment:

   ```shell
   git clone https://github.com/HartmannLab/UELer.git
   micromamba activate ark-analysis-ueler
   ```
3. Install in editable mode from the cloned directory:

   ```shell
   cd UELer
   pip install -e .
   ```

### Upgrade UELer
If you installed the stable release from PyPI:
```shell
pip install --upgrade ueler-viewer
```
If you installed a pre-release from TestPyPI:
```shell
pip install --upgrade --pre --no-deps --index-url https://test.pypi.org/simple/ ueler-viewer
pip install ueler-viewer
```
Coming from a release installed as `ueler` rather than `ueler-viewer`? Run `pip uninstall ueler` first — see [If the install fails](#if-the-install-fails).
If you installed from source, pull the latest commits in your UELer directory. Re-run the install only when the dependencies changed — an editable install picks up code changes on its own:
```shell
git pull
pip install -e .   # only needed if env/environment.yml or pyproject.toml changed
```

## Getting started
1. Open your favorite editor that supports Jupyter notebook.
2. Open the starter notebook `script/run_ueler.ipynb`. If you installed with pip rather than cloning, download it from [the repository](https://github.com/HartmannLab/UELer/blob/main/script/run_ueler.ipynb).
3. Select the kernel for an ark-analysis compatible conda/micromamba env.
4. Change the lines according to the instructions in the notebook: when configuring the `/script/run_ueler.ipynb`, ensure that you specify the following directory paths:
  - **`base_folder`**: The directory containing the FOV (Field of View) folders with image data (e.g., `.../image_data`).
  - **`masks_folder`** (optional): The directory containing the segmentation `.tif` files for cell segmentation (e.g., `.../segmentation/cellpose_output`).
  - **`annotations_folder`** (optional): The directory containing annotation files for marking regions of interest (e.g., `.../annotations`).
  - **`cell_table_path`** (optional): The path to the file containing the cell table data (e.g., `.../segmentation/cell_table/cell_table_size_normalized.csv`).
Make sure these paths are correctly set in the notebook for the viewer to access the data correctly.

5. Run the code and you will see the viewer displayed.

### Streaming from the BioImage Archive (BIA)
You can explore a public BioImage Archive study (an `S-BIAD*` accession) without downloading the
whole dataset first:
```python
from ueler.runner import load_bia_cell_table, run_viewer_bia

viewer = run_viewer_bia(
    "S-BIAD2557",                      # accession id (or a direct HTTPS base URL)
    descriptor={                        # optional; auto-detection is attempted if omitted
        "mode": "folder",
        "fov_container": "zip",         # each FOV is a <FOV>.zip of channel TIFFs
        "base": "Files/spatial_murine_iCCAvsHCC/image_data",
        "mask_dir": "Files/spatial_murine_iCCAvsHCC/segmentation/cleaned_mask",
        "mask_glob": "{fov}_*.tiff",
        "cell_table": "Files/spatial_murine_iCCAvsHCC/cell_table/pCSL005_cell_table.parquet",
    },
)

# The study's cell table — read column by column over the network, never downloaded:
load_bia_cell_table(viewer)
```
Because BIA studies have no standard folder layout, a small JSON **descriptor** (a dict or a path
to a `.json` file) maps the study files onto FOVs / channels / masks; when omitted, UELer attempts
to auto-detect the folder-per-FOV, OME-TIFF-per-FOV, or zip-container layouts. The descriptor is
flexible enough for the variation seen across real studies:
- **Masks** accept either a single `mask_dir`/`mask_glob`, or a `masks` list of sources — each with
  an optional `name` (renames masks named `<fov>.tiff` to a clean label) or `per_fov: true` (masks
  stored in a per-FOV subfolder `<dir>/<fov>/*.tiff`). `annotations` uses the same shape.
- **Zipped FOVs**: set `"fov_container": "zip"` when each FOV is a `<FOV>.zip` of channel TIFFs —
  UELer reads a single channel straight out of the remote zip via an HTTP byte-range request rather
  than downloading the whole archive.
- **Cell table**: `"cell_table"` names the study's cell table (a path, or `{"path": ..., "fov_column": ...}` when the FOV id is not in a `fov` column). `load_bia_cell_table(viewer, fovs=...)` caches it and attaches it; `run_viewer_bia(..., cell_table=True)` does it as the viewer opens. `fovs=` keeps only those FOVs' rows and filters them while the file streams, so a large table (S-BIAD2557's is 361 MB / ~440,000 cells) never has to be downloaded or parsed whole.

Pyramidal OME-TIFFs and single zip members are streamed via HTTP byte-range requests; other files
(e.g. single-resolution MIBI TIFFs) are downloaded once into a local cache. A per-study
**workspace** at `~/.ueler/bia/<accession>/` (override with `local_dir=`) holds your persistent
`.UELer` work (ROIs, checkpoints, palettes) plus a disposable `cache/` of downloaded images.

Examples for three real studies — `S-BIAD2557` (single-dir masks), `S-BIAD2864` (two named mask
folders), and `S-BIAD2708` (zipped FOVs + per-FOV masks) — are in `script/run_ueler_BIA.ipynb`.

## User interface
![GUI_preview](https://raw.githubusercontent.com/HartmannLab/UELer/main/doc/GUI_preview.png)
The GUI can be split into four main regions (wide plugins toggle the optional footer automatically):
- left: overall settings (channel, annotation, and mask accordions)
- middle: main viewer with overlay controls and image navigation
- right: plugin tools (Mask Painter, ROI Manager, palette editors, statistics panels)
- bottom (optional): wide plugin tabs (e.g., horizontal heatmap or gallery extensions)

For more details, see the [user guide](https://hartmannlab.github.io/UELer/latest/tutorials/user-interface).

## New Update  
### **UELer v0.6.3-alpha3 Summary**

- **Selecting cells stays fast on large tables.** Turning a click or lasso into cell-table rows for the plots and the selection bar no longer scans the whole table: on a million cells it takes 2 ms instead of 70 ms, and it no longer grows with the table.
- **Adding a channel is faster in a remote browser.** Adding a channel no longer rebuilds the controls of every channel shown, only creates the new channel's; the browser had to build all of them before showing the next image, which cost 0.5–0.9 s per channel added over a remote connection.
- **Large selections and the Cell Gallery stay fast on large images.** A lasso of tens of thousands of cells draws its outline in one pass (0.5 s instead of 52 s for 47 868 cells in an 8192² px image), and the Cell Gallery decodes each field of view once per render instead of once per tile (100 tiles in 0.8 s instead of 34 s; 0.2 s instead of 0.7–0.85 s on ordinary images).
- **Batch correction for pooled cell tables.** Set **Batch key:** in **Advanced Settings → Data mapping** to the column that says which slide, run or patient a cell came from, then **Correct batches (ComBat)** writes corrected `<marker>_combat` columns beside the raw ones, for FlowSOM, the heatmap and the plots. It is also an optional step of the setup dialog, and `ueler.correct_batches(...)` in the notebook. **Run setup again** at the top of Data mapping brings the setup dialog back at any time; see [Correct batches before clustering](https://hartmannlab.github.io/UELer/latest/tutorials/clustering-annotation#correct-batches-before-clustering).

- **BioImage Archive studies load behind a proxy.** On a host that reaches the internet only through a proxy (`HTTPS_PROXY`), as some mybinder.org sessions do, every image read failed while the study index loaded; image, mask and Parquet cell-table reads now use the proxy named in the environment.
- **A second Binder demo on a third-party study.** `script/run_ueler_binder_tonic.ipynb` streams the TONIC trial's MIBI images and DeepCell masks (S-BIAD1288) from the BioImage Archive; a dropped connection while the first field of view loads now stops with one readable line.
- **Pre-releases install only UELer from TestPyPI.** The documented command now installs UELer alone from TestPyPI and its dependencies from PyPI, so an unofficial dependency on TestPyPI can no longer be picked up.
- **Messages are no longer cut off.** The left panel scrolls and wraps long text instead of clipping it, BioImage Archive network failures stop with one readable line saying what failed and why, and the Binder demo installs pinned, tested versions.

_Earlier changes (v0.6.2 and before) are in the [update log](https://github.com/HartmannLab/UELer/blob/main/doc/log.md)._

## License
UELer is released under the **BSD 3-Clause License** — see
[LICENSE.txt](https://github.com/HartmannLab/UELer/blob/main/LICENSE.txt).

You are free to use, modify and redistribute UELer, including in commercial and closed-source
work, provided you keep the copyright notice and do not use the authors' names to endorse a
derived product. This is the same license as `scikit-image`, `dask`, `bokeh`, `anndata` and
`napari`, so UELer imposes no constraints your existing scientific Python stack does not.

If you use UELer in published work, a citation is appreciated but not required.

## Issues and contact
Bug reports and feature requests: [GitHub Issues](https://github.com/HartmannLab/UELer/issues).
Maintained by Yu-Le Wu, Hartmann Lab, DKFZ Heidelberg.
