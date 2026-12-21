# Installation

There are two ways to install UELer: with `pip` from an index, or from a clone of the repository. Pick the first unless you intend to modify UELer itself.

---

## Requirements

- **Python** 3.10, 3.11, or 3.12
- [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) (recommended) or conda/mamba — needed for the development install, and still the easiest way to get the binary stack (HDF5, OpenCV) on an HPC system
- Git — development install only

---

## Which install do I want?

- **Just use UELer** → [Option A](#option-a-install-with-pip), `pip install ueler-viewer` from PyPI.
- **Try an unreleased preview** → [Option A](#option-a-install-with-pip), the [TestPyPI](#pre-releases-testpypi) command.
- **Modify UELer, run its tests, or track a branch** → [Option B](#option-b-install-from-source).

---

## Option A — Install with pip

!!! info "The install name is `ueler-viewer`, the import name is `ueler`"

UELer is published on two indexes, and which one you want depends on whether you want the stable release or a preview:

| You want | Index | Command |
| --- | --- | --- |
| the **stable** release | PyPI | `pip install ueler-viewer` |
| a **pre-release** (`alpha`, `beta`, `rc`) | TestPyPI | the longer command in [Pre-releases](#pre-releases-testpypi) below |

Every release reaches TestPyPI; only stable versions are promoted to PyPI. So TestPyPI always carries at least as much as PyPI, and a pre-release is *only* ever available there.

### Stable releases (PyPI)

```shell
pip install ueler-viewer
```

That pulls in every runtime dependency. Two optional extras are available:

```shell
pip install "ueler-viewer[ark]"     # adds ark-analysis (pinned) for ark-based workflows
pip install "ueler-viewer[docs]"    # adds the mkdocs toolchain for building these docs
pip install "ueler-viewer[spatialdata]"  # SpatialData / OME-Zarr input; needs Python 3.12 (see the SpatialData page)
```

To upgrade later, run `pip install --upgrade ueler-viewer`.

### Pre-releases (TestPyPI)

Use this only if you want to try a version that is not released yet. Install it in two steps: UELer alone from TestPyPI, then its dependencies from PyPI.

```shell
pip install --pre --no-deps --index-url https://test.pypi.org/simple/ ueler-viewer
pip install ueler-viewer
```

`--pre` is what allows pip to pick a pre-release version; without it, the resolver ignores every `alpha`, `beta` and `rc`. `--no-deps` keeps the first command from looking for dependencies on TestPyPI. The second command finds the pre-release already installed, keeps it, and installs what it needs from PyPI only. Extras go on the second command:

```shell
# adds ark-analysis (pinned) for ark-based workflows
pip install "ueler-viewer[ark]"
# adds the mkdocs toolchain for building these docs
pip install "ueler-viewer[docs]"
```

To pin one specific preview, append the version to the first command — note that PEP 440 normalises the tag spelling, so `v0.6.0-rc1` is installed as `0.6.0rc1`:

```shell
pip install --pre --no-deps --index-url https://test.pypi.org/simple/ ueler-viewer==0.6.0rc1
pip install ueler-viewer
```

To upgrade later, add `--upgrade` to the first command and run the second again. To go back to the stable channel, uninstall first (`pip uninstall ueler-viewer`), then run the plain `pip install ueler-viewer` — a plain `--upgrade` will not downgrade you from a newer pre-release to an older stable release.

!!! danger "Do not merge TestPyPI and PyPI into one command"

    A one-line install with `--index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/` lets pip take each *dependency* from whichever index offers the higher version number. Anyone can upload any version of any project name to TestPyPI, so that command can install an unofficial build of a dependency, or a malicious one. The same holds for `uv` with `--index-strategy unsafe-best-match`. With `uv`, use the two steps above: `uv pip install --prerelease=allow --no-deps --index-url https://test.pypi.org/simple/ ueler-viewer`, then `uv pip install ueler-viewer`.

!!! warning "Upgrading from a release installed as `ueler`"

    Run `pip uninstall ueler` before installing `ueler-viewer`. Both distributions install the same
    `ueler/` package and pip does not know they are the same project, so keeping both leaves two
    installs claiming the same files.

The starter notebook is not part of the package — download
[`script/run_ueler.ipynb`](https://github.com/HartmannLab/UELer/blob/main/script/run_ueler.ipynb)
from the repository, or write your own cell calling `ueler.runner.run_viewer`.

---

## Option B — Install from source

Use this if you want to modify UELer, run the test suite, or track the `develop` branch. The
remaining steps on this page describe that path.

## Step 1 — Set Up the Environment

The easiest way to create a compatible environment is using the provided `environment.yml` file.

=== "micromamba (recommended)"

    ```shell
    # Download the environment file from the repository
    # Then create the environment:
    micromamba env create --name ark-analysis-ueler --file environment.yml
    ```

=== "conda"

    ```shell
    conda env create --name ark-analysis-ueler --file environment.yml
    ```

This installs all required packages, including `ark-analysis`, `ipywidgets`, `jupyter-scatter`, `dask`, and other dependencies.

---

## Step 2 — Clone the Repository

Navigate to the directory where you want to install UELer and clone the repository:

```shell
git clone https://github.com/HartmannLab/UELer.git
cd UELer
```

---

## Step 3 — Activate the Environment

```shell
micromamba activate ark-analysis-ueler
```

---

## Step 4 — Install UELer

Install the package in editable mode so that you can update it with `git pull` without reinstalling:

```shell
pip install -e .
```

---

## Updating UELer

For a source install, navigate to your UELer directory and pull the latest changes:

```shell
cd <path-to-UELer-folder>
git pull
```

No reinstall is needed when using editable mode, unless `environment.yml` or `pyproject.toml`
changed — then re-run `pip install -e .`. For a pip install, re-run the
[Option A](#option-a-install-with-pip) command for your channel with `--upgrade` added.

---

## Updating Your Environment

If you are upgrading from **v0.1.7-alpha or earlier**, you need to install additional packages:

```shell
micromamba activate ark-analysis-ueler
micromamba install dask
micromamba install dask-image
```

---

## Installing for Development

If you plan to contribute to UELer or run the test suite, install the `dev` extras:

```shell
pip install -e ".[dev]"
```

This adds `pytest`, `pytest-cov`, `build` and `twine` to your environment.

To run the test suite:

```shell
make test-fast                      # or, equivalently:
python -m unittest discover tests
```

`tests/bootstrap.py` carries lightweight stubs for `pandas`, `matplotlib` and
`ipywidgets`, but each one installs only when the real library is missing — in a complete
`dev` environment they are inert and the suite runs against the real stack in about six
seconds. `make test-fast` also sets `UELER_TEST_BOOTSTRAP=1`, which lets
`sitecustomize.py` install the stubs at interpreter startup. That is **opt-in** — without
the variable a plain interpreter always gets the real libraries, so nothing you run outside
the tests is affected.

To run the suite the way CI does, which fails on the first **skipped** test:

```shell
make test-ci                        # or, equivalently:
python tools/run_test_suite.py --max-skips 0
```

A skipped test means an optional dependency is missing, and plain `unittest` still prints
`OK` in that case — so a partially installed environment can look green while a whole
code path goes untested. This target prints every skip with its reason instead.

---

## Installing MkDocs (for documentation contributors)

To build and preview the documentation locally:

```shell
pip install mkdocs-material
mkdocs serve
```

The documentation site is then available at `http://127.0.0.1:8000`.

---

## Troubleshooting

!!! tip "Widget not rendering"
    The interactive scatter is the default in every environment, VS Code included. If widgets do not render at all, check that `%matplotlib widget` ran in the kernel; a static Matplotlib scatter is available as an opt-in fallback. See the [FAQ](faq.md) for details.

!!! tip "`Unable to find widget 'anywidget'` in VS Code"
    The JavaScript half of `anywidget` is not where your frontend looks for it, usually because it was installed with `pip install --user` while the kernel runs from a different environment. Reinstall it into the kernel's environment (`pip install --force-reinstall anywidget`), or add `"jsdelivr.com"` to the VS Code setting `jupyter.widgetScriptSources`. See the [FAQ](faq.md#my-editor-cannot-find-the-widget-anywidget) for why JupyterLab can work while VS Code does not.

!!! tip "Shared or read-only environments (HPC clusters)"
    `pip install --user` is the usual move when the environment itself is not writable, and it is the usual cause of trouble here: the Python package lands on your path while its browser-side files land in `~/.local/share/jupyter/`, which JupyterLab searches and VS Code does not. If you can, create your own environment (see [Option B](#option-b-install-from-source)) and install into that rather than using `--user`. UELer checks this when the viewer opens and logs a warning naming the paths it actually found.

!!! tip "ModuleNotFoundError on import"
    Make sure you have activated the correct environment and that `pip install -e .` completed without errors.
