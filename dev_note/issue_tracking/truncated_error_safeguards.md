# Safeguards against cut-off error messages

**Status:** built for 0.6.3-alpha2 (commit pending). Open: a check of a real Binder build (see *Open*).

## Problem

Error messages were seen cut off inside tables of the left panel, on Binder. The report could not be reproduced (checked 2026-12-08 against the versions Binder served at the time). The most likely cause is a widget front end failing to load in an unpinned Binder environment, so that the front end's error box appeared in place of a control, and the 350 px left column, which hid its horizontal overflow, cut that box off. Since the exact cause cannot be confirmed, three independent safeguards close each part of that path.

## Decisions

- **The left panel scrolls and wraps instead of clipping.** The column and its upper section used `overflow_x='hidden'`. They now use `overflow_x='auto'`, and a stylesheet scoped to the column's class (`ueler-left-panel`) makes HTML text wrap (`overflow-wrap: anywhere`) and preformatted error text wrap (`pre-wrap`). Wrapping keeps short messages readable without a scrollbar; scrolling covers what cannot wrap (a wide table). The stylesheet is an `HTML` widget hidden with `display: none`, which still applies the `<style>`, and it is not a `ui_component` attribute, so it is not saved with the widget states.
- **BIA network failures are one line.** A failure deep in `requests`/`urllib3`/`fsspec` surfaced as a page of traceback ending in a message naming internal URLs. `bia_network_errors(action)` walks the exception's cause chain and, when it finds a network failure (refused, timed out, name not resolved, HTTP status), raises `BIAConnectionError` with one line: what was being done and why it failed. The traceback of the original is not chained (`from None`), but the original is kept in `.original`. Anything that is not a network failure passes through unchanged, so real errors (a bad descriptor, no FOVs) keep their own messages. Applied where a user waits on the network directly: opening the study in `run_viewer_bia`, and loading its cell table there and in `load_bia_cell_table`. FOV streaming while browsing is not wrapped; it goes through the viewer's own error handling.
- **Binder installs pinned versions, from PyPI only.** `pip install .` on Binder resolved every dependency anew at each build. `.binder/postBuild` now installs with `-c .binder/constraints.txt` and `--index-url https://pypi.org/simple/`. The constraints are UELer's runtime dependency closure as installed in the tested Python 3.10 environment, read from the installed metadata by `tools/binder_constraints.py`, without the Jupyter server, Lab and kernel packages that Binder installs itself (pinning those could pull them out of step with the Lab it serves). The widget front ends (`ipywidgets`, `jupyterlab_widgets`, `anywidget`, `ipympl`) are pinned, which is the point.
- **`--verify-pypi` refuses pins PyPI does not serve.** Generating the file found two in the development environment: `python-dateutil` 3.9.0 and `pooch` 1.9.0.post12, neither published on PyPI. Both were compared file by file with the official releases: the dateutil build is 2.9.0.post0's code and data under another version string; the pooch build is a development snapshot (lint-style refactors, an upstream commit id, no new network calls or code execution). They most likely came in through a TestPyPI install, where the merged index lets a TestPyPI version of a dependency win over PyPI's. A Binder build from PyPI could not satisfy such pins, so the tool stops and names them.

## Plan

1. `ui_components.build_left_panel` and the stylesheet; `overflow_x='auto'` for the upper section.
2. `bia_loader.BIAConnectionError`, `_network_reason`, `bia_network_errors`; wrap the BIA entry points in `runner.py`.
3. `tools/binder_constraints.py` (`--verify-pypi`, `--check`); `.binder/postBuild` and `environment.yml` comments.
4. Tests, FAQ, packaging notes.

## Open

- **Check a Binder build** on mybinder.org after this is committed; Binder itself cannot be exercised from the test suite.
- **Regenerate `.binder/constraints.txt`** whenever the tested environment changes: `python tools/binder_constraints.py --verify-pypi`, then `--check` before a release.

---

## **Update Summary: left panel, BIA network errors, pinned Binder build (commit pending)**

---

### **Actions Taken**
- **Left panel:**
  `build_left_panel(children, width="350px")` builds the column with `overflow_x='auto'`, the `ueler-left-panel` class and the stylesheet; `display_ui` uses it, and the upper section's `overflow_x` is `auto` too.
- **BIA errors:**
  `BIAConnectionError(ConnectionError)` with `.original`; `_network_reason` recognises `socket.gaierror`/name-resolution text, `ConnectionRefusedError`/"connection refused", timeouts, HTTP errors with a status (a hint for 404), and other connection errors by type or class name (`requests`, `aiohttp` and `urllib` ones without importing them). Checked against real failures: a refused local port and an unresolvable host both give one line.
- **Binder:**
  `tools/binder_constraints.py` walks the installed metadata from `ueler-viewer`, skipping extras and markers this Python does not meet, and writes `name==version` lines; `--check` compares with the committed file, `--verify-pypi` queries PyPI for every pin. A resolver dry run with the first generated file failed on the `python-dateutil` 3.9.0 pin, which is how the two unofficial builds were found.

---

### **Files Changed**
- `ueler/viewer/ui_components.py` — `LEFT_PANEL_CLASS`, `_LEFT_PANEL_STYLE`, `build_left_panel`; `overflow_x='auto'`.
- `ueler/bia_loader.py` — `BIAConnectionError`, `_network_reason`, `bia_network_errors`.
- `ueler/runner.py` — the BIA entry points wrapped.
- `tools/binder_constraints.py` — new.
- `.binder/postBuild`, `.binder/environment.yml` — pinned, PyPI-only install.
- `tests/test_truncation_safeguards.py` — new, 12 tests.
- `docs/faq.md`, `docs/develop-notes/packaging.md`, `dev_note/topic_packaging_and_project.md`; `doc/log.md`, `README.md`.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
```
- ✅ 1883 tests OK on Python 3.10 (34 needing 3.12, not counted) and 3.12

---

## **Update Summary: Binder constraints generated; pre-release install from TestPyPI without dependencies (commit pending)**

The two unofficial builds came from the documented pre-release install, which merged TestPyPI and PyPI into one resolver run. That command was the exposure, so it was replaced, not only the two packages.

---

### **Actions Taken**
- **Repaired the development environment:**
  `pip install --index-url https://pypi.org/simple/ python-dateutil==2.9.0.post0 pooch==1.9.0`, then the full suite again (1883 OK).
- **Generated `.binder/constraints.txt`:**
  93 pins, all served by PyPI (`--verify-pypi`). A resolver dry run of the Binder command (`pip install --dry-run --ignore-installed --index-url https://pypi.org/simple/ -c .binder/constraints.txt .`) resolves.
- **Two-step pre-release install:**
  `pip install --pre --no-deps --index-url https://test.pypi.org/simple/ ueler-viewer`, then `pip install ueler-viewer`. Checked in a clean virtual environment: the second command reports the pre-release as already satisfied, installs the dependencies from PyPI, and `pip check` is clean. Ruled out: keeping the one-line form with a warning (the safe path should be the documented one), and pinning every dependency in the command (unmaintainable). `uv` gets the same two steps; `--index-strategy unsafe-best-match` is no longer suggested. The `scikit-image` troubleshooting note went with the merged form.

---

### **Files Changed**
- `.binder/constraints.txt` — new.
- `README.md`, `docs/installation.md`, `dev_note/release_procedure.md` — the two-step install; a warning against the merged form.
- `doc/log.md`, `README.md` — 0.6.3-alpha2 entries; `pyproject.toml`, `ueler/__init__.py` — 0.6.3-alpha2.

---

### **Tests**
```bash
python tools/run_test_suite.py --max-skips 0
python tools/binder_constraints.py --check
```
- ✅ 1883 tests OK; constraints up to date
