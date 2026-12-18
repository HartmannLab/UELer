"""Pixel clustering panel: run :mod:`ueler.pixel_clustering` from the viewer.

The run happens on a background thread so the notebook stays usable while it
goes: the click handler captures the kernel's asyncio loop, the worker thread
calls :func:`~ueler.pixel_clustering.cluster_pixels`, and every widget update
-- progress, the finish, an error -- is handed back to that loop with
``call_soon_threadsafe``, because ipywidgets must only be touched from the
kernel's main thread. Only the reading and the arithmetic run on the worker;
the viewer is told about the result on the main thread.

Without a running loop (a plain script, the unit tests) the run is synchronous.

Cancel sets an event that the progress callback checks between FOVs; it then
raises; ``cluster_pixels`` removes what it had staged and leaves an earlier result of the same name as it was.
"""

from __future__ import annotations

import asyncio
import html
import logging
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from ipywidgets import (
    HTML,
    Accordion,
    BoundedFloatText,
    BoundedIntText,
    Button,
    Checkbox,
    Dropdown,
    HBox,
    IntProgress,
    Layout,
    SelectMultiple,
    Text,
    VBox,
)

from ueler.viewer.plugin.channel_picker_widget import build_channel_picker

from .plugin_base import PluginBase
from ..layout_utils import column_block_layout

_logger = logging.getLogger(__name__)

_NUCLEI_CHOICES = [("keep", ""), ("exclude nuclei", "exclude"), ("nuclei only", "include")]

_STAGES = {
    "nuclei": "Finding nuclei",
    "statistics": "Measuring channel ranges",
    "sample": "Drawing training pixels",
    "train": "Training the SOM",
    "assign": "Assigning pixels",
}


class RunCancelled(Exception):
    """Raised from the progress callback when Cancel was pressed."""


class PixelClusteringPlugin(PluginBase):
    """Side panel: choose channels and FOVs and cluster their pixels; classes are edited in the Heatmap plugin."""

    def __init__(self, main_viewer, width, height):
        super().__init__(main_viewer, width, height)
        self.SidePlots_id = "pixel_clustering_output"
        self.displayed_name = "Pixel clustering"
        self.main_viewer = main_viewer
        self.result = None
        self._running = False
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._loop = None
        self._build_widgets()
        self.initiate_ui()
        self.refresh_results()

    # ------------------------------------------------------------------
    # Widgets
    # ------------------------------------------------------------------
    def _build_widgets(self) -> None:
        auto = {"description_width": "auto"}
        self.channel_picker = build_channel_picker(
            allowed_tags=self._channel_options(),
            value=None,
            description="Channels:",
            placeholder="Type to filter channels...",
            layout=Layout(width="100%"),
        )
        self.channel_picker.observe(lambda _change: self._sync_channel_rows(), names="value")
        # Pixie's optional steps, per chosen channel (see ChannelSpec).
        self._channel_rows: Dict[str, tuple] = {}
        self.channel_rows_box = VBox([])
        self.nuclei_from = Dropdown(options=[], description="Nuclei from:", style=auto, layout=Layout(width="100%"))
        self.nuclei_threshold = Text(value="", placeholder="automatic (Otsu)", description="Threshold:", style=auto)
        self.nuclei_smooth = BoundedFloatText(value=1.0, min=0.0, max=50.0, step=0.5, description="Nuclear blur σ:", style=auto)
        self.nuclei_box = VBox([self.nuclei_from, self.nuclei_threshold, self.nuclei_smooth])
        self.nuclei_box.layout.display = "none"
        self.channel_options = Accordion(
            children=[
                VBox(
                    [
                        HTML("<small>Extra blur of a channel alone, and zeroing it inside or outside nuclei: "
                             "Pixie's optional steps, computed while reading.</small>"),
                        self.channel_rows_box,
                        self.nuclei_box,
                    ]
                )
            ]
        )
        self.channel_options.set_title(0, "Channel options")
        self.channel_options.selected_index = None
        self.fov_select = SelectMultiple(
            options=self._fov_options(),
            value=tuple(v for v in [self._current_fov()] if v),
            description="FOVs:",
            rows=5,
            style=auto,
            layout=Layout(width="100%"),
        )
        self.all_fovs = Checkbox(value=False, description="All FOVs", indent=False)
        self.all_fovs.observe(lambda change: setattr(self.fov_select, "disabled", bool(change["new"])), names="value")
        self.name_input = Text(value="pixel_clusters", description="Save as:", style=auto, layout=Layout(width="100%"))
        self.overwrite = Checkbox(value=False, description="Replace a result of that name", indent=False)
        self.n_classes = BoundedIntText(value=20, min=2, max=500, description="Classes:", style=auto, layout=Layout(width="150px"))

        self.blur_sigma = BoundedFloatText(value=2.0, min=0.0, max=50.0, step=0.5, description="Blur σ:", style=auto)
        self.channel_quantile = BoundedFloatText(value=0.99, min=0.5, max=1.0, step=0.001, description="Channel quantile:", style=auto)
        self.threshold_quantile = BoundedFloatText(value=0.05, min=0.0, max=0.99, step=0.01, description="Background quantile:", style=auto)
        self.post_quantile = BoundedFloatText(value=0.999, min=0.5, max=1.0, step=0.001, description="Final quantile:", style=auto)
        self.xdim = BoundedIntText(value=10, min=2, max=100, description="SOM x:", style=auto)
        self.ydim = BoundedIntText(value=10, min=2, max=100, description="SOM y:", style=auto)
        self.rlen = BoundedIntText(value=1, min=1, max=100, description="Passes:", style=auto)
        self.subset_fraction = BoundedFloatText(value=0.1, min=0.001, max=1.0, step=0.01, description="Training fraction:", style=auto)
        self.seed = BoundedIntText(value=42, min=0, max=2**31 - 1, description="Seed:", style=auto)
        self.tile_size = BoundedIntText(value=512, min=64, max=8192, step=64, description="Tile size:", style=auto)
        self.settings = Accordion(
            children=[
                VBox(
                    [
                        self.blur_sigma, self.channel_quantile, self.threshold_quantile, self.post_quantile,
                        HBox([self.xdim, self.ydim]), self.rlen, self.subset_fraction, self.seed, self.tile_size,
                    ]
                )
            ]
        )
        self.settings.set_title(0, "Settings (defaults follow Pixie)")
        self.settings.selected_index = None

        self.run_button = Button(description="Run", icon="play", button_style="primary", tooltip="Cluster the pixels of the chosen FOVs")
        self.cancel_button = Button(description="Cancel", icon="stop", disabled=True, tooltip="Stop the run; nothing is kept")
        self.progress_bar = IntProgress(value=0, min=0, max=1)
        self.progress_bar.layout.width = "100%"
        self.status = HTML(value="")
        self.run_button.on_click(self.run)
        self.cancel_button.on_click(self.cancel)

        self.result_dropdown = Dropdown(options=[], description="Result:", style=auto, layout=Layout(width="100%"))
        self.result_dropdown.observe(self._on_result_selected, names="value")
        self.result_summary = HTML(value="")
        self.open_heatmap_button = Button(
            description="Open in heatmap",
            icon="th",
            tooltip="Show this result's SOM nodes in the Heatmap plugin, where the classes are grouped, named and coloured",
        )
        self.open_heatmap_button.on_click(self.open_in_heatmap)
        self.classes_box = VBox(
            [self.result_dropdown, self.result_summary, self.open_heatmap_button],
            layout=column_block_layout(gap="6px"),
        )

    def initiate_ui(self):
        run_box = VBox(
            [
                HTML("<b>Run</b>"),
                self.channel_picker,
                self.channel_options,
                self.fov_select,
                self.all_fovs,
                self.name_input,
                HBox([self.n_classes, self.overwrite]),
                self.settings,
                HBox([self.run_button, self.cancel_button]),
                self.progress_bar,
                self.status,
            ],
            layout=column_block_layout(gap="6px"),
        )
        self.ui = VBox([run_box, HTML("<b>Results</b>"), self.classes_box], layout=column_block_layout(gap="8px"))

    # ------------------------------------------------------------------
    # Viewer state
    # ------------------------------------------------------------------
    def _image_selector(self):
        return getattr(getattr(self.main_viewer, "ui_component", None), "image_selector", None)

    def _fov_options(self) -> List[str]:
        selector = self._image_selector()
        return [str(o) for o in (getattr(selector, "options", None) or [])]

    def _current_fov(self) -> Optional[str]:
        selector = self._image_selector()
        value = getattr(selector, "value", None)
        return str(value) if value else None

    def _channel_options(self) -> List[str]:
        picker = getattr(getattr(self.main_viewer, "ui_component", None), "channel_selector", None)
        return [str(o) for o in (getattr(picker, "allowed_tags", None) or [])]

    def _mask_options(self) -> List[str]:
        return sorted(str(m) for m in (getattr(self.main_viewer, "mask_names_set", None) or []))

    def _sync_channel_rows(self) -> None:
        """One row per chosen channel: extra blur and nuclei; values kept by channel name."""
        chosen = [str(c) for c in (self.channel_picker.value or ())]
        rows = {}
        for name in chosen:
            row = self._channel_rows.get(name)
            if row is None:
                smooth = BoundedFloatText(value=0.0, min=0.0, max=50.0, step=0.5, description="Smooth σ:",
                                          style={"description_width": "auto"}, layout=Layout(width="150px"))
                nuclei = Dropdown(options=_NUCLEI_CHOICES, value="", description="Nuclei:",
                                  style={"description_width": "auto"}, layout=Layout(width="210px"))
                nuclei.observe(lambda _change: self._sync_nuclei_box(), names="value")
                row = (HTML(f"<b>{html.escape(name)}</b>", layout=Layout(width="110px")), smooth, nuclei)
            rows[name] = row
        self._channel_rows = rows
        self.channel_rows_box.children = tuple(HBox(list(row)) for row in rows.values())
        self._sync_nuclei_box()

    def _sync_nuclei_box(self) -> None:
        needed = any(row[2].value for row in self._channel_rows.values())
        options = [(f"mask: {m}", ("mask", m)) for m in self._mask_options()]
        options += [(f"channel: {c}", ("channel", c)) for c in self._channel_options()]
        if list(self.nuclei_from.options) != options:
            current = self.nuclei_from.value
            self.nuclei_from.options = options
            values = [v for _, v in options]
            self.nuclei_from.value = current if current in values else (values[0] if values else None)
        self.nuclei_box.layout.display = "" if needed else "none"
        is_channel = bool(self.nuclei_from.value) and self.nuclei_from.value[0] == "channel"
        self.nuclei_threshold.disabled = self.nuclei_smooth.disabled = not is_channel

    def _channel_specs(self, channels):
        from ...pixel_clustering import ChannelSpec, NucleiSource

        self._sync_channel_rows()
        specs = []
        for name in channels:
            _label, smooth, nuclei = self._channel_rows[name]
            specs.append(ChannelSpec(name, float(smooth.value or 0.0), nuclei.value or None))
        source = None
        if any(spec.nuclei for spec in specs):
            choice = self.nuclei_from.value
            if not choice:
                raise ValueError("a channel asks for nuclei; choose where nuclei come from under 'Nuclei from:'")
            kind, name = choice
            if kind == "mask":
                source = NucleiSource(mask=name)
            else:
                text = (self.nuclei_threshold.value or "").strip()
                try:
                    threshold = float(text) if text else None
                except ValueError:
                    raise ValueError(f"the nuclear threshold '{text}' is not a number") from None
                source = NucleiSource(channel=name, threshold=threshold, smooth=float(self.nuclei_smooth.value))
        return specs, source

    def _result_root(self):
        from ...pixel_clustering import pixel_annotation_dir

        return pixel_annotation_dir(self.main_viewer)

    def on_fov_change(self):
        """Keep the channel list in step with the FOV shown (channels may differ)."""
        options = self._channel_options()
        if options and list(getattr(self.channel_picker, "allowed_tags", []) or []) != options:
            chosen = [c for c in (self.channel_picker.value or ()) if c in options]
            self.channel_picker.allowed_tags = options
            self.channel_picker.value = chosen
        fovs = self._fov_options()
        if fovs and list(self.fov_select.options) != fovs:
            kept = tuple(v for v in self.fov_select.value if v in fovs)
            self.fov_select.options = fovs
            self.fov_select.value = kept
        self._sync_nuclei_box()  # mask names appear as FOVs are loaded

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def _say(self, message: str, error: bool = False) -> None:
        colour = "#b00020" if error else "inherit"
        self.status.value = f"<span style='color:{colour}'>{html.escape(message)}</span>"

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.run_button.disabled = running
        self.cancel_button.disabled = not running

    # ------------------------------------------------------------------
    # Background execution
    # ------------------------------------------------------------------
    def _post(self, fn: Callable, *args) -> None:
        """Run *fn* on the kernel's main thread (or now, when synchronous)."""
        loop = self._loop
        if loop is not None and threading.current_thread() is not threading.main_thread():
            loop.call_soon_threadsafe(fn, *args)
        else:
            fn(*args)

    def _start(self, job: Callable[[], object], on_done: Callable[[object, Optional[BaseException]], None]) -> None:
        """Run *job* on a worker thread; *on_done(result, error)* runs on the main thread."""
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._cancel.clear()
        self._set_running(True)

        def finish(result, error):
            self._set_running(False)
            self._thread = None
            on_done(result, error)

        if self._loop is None:
            try:
                result, error = job(), None
            except BaseException as exc:  # noqa: BLE001 - reported to the user
                result, error = None, exc
            finish(result, error)
            return

        def target():
            try:
                result, error = job(), None
            except BaseException as exc:  # noqa: BLE001 - reported to the user
                result, error = None, exc
            self._loop.call_soon_threadsafe(finish, result, error)

        self._thread = threading.Thread(target=target, name="ueler-pixel-clustering", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    def _chosen_fovs(self) -> List[str]:
        if self.all_fovs.value:
            return self._fov_options()
        return [str(v) for v in self.fov_select.value]

    def _params(self, channels):
        from ...pixel_clustering import PixelClusterParams

        specs, nuclei = self._channel_specs(channels)
        return PixelClusterParams(
            channels=tuple(specs),
            nuclei=nuclei,
            blur_sigma=float(self.blur_sigma.value),
            channel_quantile=float(self.channel_quantile.value),
            threshold_quantile=float(self.threshold_quantile.value),
            post_quantile=float(self.post_quantile.value),
            xdim=int(self.xdim.value),
            ydim=int(self.ydim.value),
            rlen=int(self.rlen.value),
            subset_fraction=float(self.subset_fraction.value),
            seed=int(self.seed.value),
            tile_size=int(self.tile_size.value),
        )

    def run(self, _button=None) -> None:
        """Check the inputs, then cluster on a worker thread."""
        from ...pixel_clustering import ResultStore, cluster_pixels, viewer_opener

        if self._running:
            self._say("A run is already going.", error=True)
            return
        channels = [str(c) for c in (self.channel_picker.value or ())]
        fovs = self._chosen_fovs()
        name = self.name_input.value.strip()
        try:
            if len(channels) < 2:
                raise ValueError("choose at least two channels")
            if not fovs:
                raise ValueError("choose at least one FOV")
            params = self._params(channels)
            root = self._result_root()
            store = ResultStore(root, name)
            if (store.exists() or store.folder.exists()) and not self.overwrite.value:
                raise ValueError(f"a result named '{name}' exists; choose another name or tick 'Replace'")
            if self._name_is_foreign(name):
                raise ValueError(f"'{name}' is already a pixel annotation from another folder; choose another name")
        except ValueError as exc:
            self._say(f"Not started: {exc}.", error=True)
            return

        n_fovs = len(fovs)
        # Each stage moves the bar by one step per FOV ("train" by one in all).
        stages = (["nuclei"] if params.needs_nuclei and params.nuclei.channel else []) + ["statistics", "sample", "train", "assign"]
        offsets, total = {}, 0
        for stage in stages:
            offsets[stage] = total
            total += 1 if stage == "train" else n_fovs
        self.progress_bar.max = total
        self.progress_bar.value = 0
        self._say(f"Starting on {n_fovs} FOV(s)…")
        cancel = self._cancel

        def progress(stage, done, total, fov):
            if cancel.is_set():
                raise RunCancelled()
            self._post(self._show_progress, offsets.get(stage, 0) + done, stage, done, total, fov)

        opener = viewer_opener(self.main_viewer, params)
        n_classes = int(self.n_classes.value)
        overwrite = bool(self.overwrite.value)

        def job():
            return cluster_pixels(
                fovs, opener, params, n_classes=n_classes, out_dir=root, name=name,
                overwrite=overwrite, progress=progress,
            )

        self._start(job, self._run_finished)

    def _name_is_foreign(self, name: str) -> bool:
        """True when *name* is a pixel annotation in another folder, which would hide the result.

        Folders are read in order and the first one holding a name wins, so a
        clustering result named like an annotation in the dataset's own folder
        would never be shown.
        """
        viewer = self.main_viewer
        folders = getattr(viewer, "_annotation_folders", None)
        names_in = getattr(viewer, "_annotation_names_in", None)
        if not callable(folders) or not callable(names_in):
            return False
        try:
            own = self._result_root().resolve()
        except ValueError:
            return False
        for folder in folders():
            try:
                if Path(folder).resolve() == own:
                    continue
                if name in names_in(folder):
                    return True
            except OSError:
                continue
        return False

    def _show_progress(self, value, stage, done, total, fov) -> None:
        self.progress_bar.value = min(int(value), self.progress_bar.max)
        label = _STAGES.get(stage, stage)
        suffix = f" ({done}/{total}: {fov})" if fov else ""
        self._say(f"{label}{suffix}…")

    def cancel(self, _button=None) -> None:
        if self._running:
            self._cancel.set()
            self._say("Cancelling after the current FOV…")

    def _run_finished(self, result, error) -> None:
        if isinstance(error, RunCancelled):
            self.progress_bar.value = 0
            self._say("Cancelled: nothing new was kept, and an earlier result of that name is unchanged.")
            return
        if error is not None:
            self.progress_bar.value = 0
            _logger.warning("[pixel clustering] run failed", exc_info=error)
            self._say(f"Failed: {error}", error=True)
            return
        self.progress_bar.value = self.progress_bar.max
        self.result = result
        self._show_on_viewer(result)
        self.refresh_results(select=result.store.name if result.store is not None else None)
        counts = result.profiles()[1]
        done = f"Done: {len(result.fovs)} FOV(s), {result.n_classes} classes, {int(counts.sum()):,} pixels clustered."
        shown = f"Shown as the pixel annotation '{self.result_dropdown.value}'"
        note = self._off_screen_note(result.fovs)
        self._say(f"{done} {shown}.{note}")
        if self._heatmap() is not None and self.open_in_heatmap():
            self._say(f"{done} {shown} and opened in the heatmap.{note}")

    def _off_screen_note(self, fovs) -> str:
        """A hint when none of *fovs* is on screen (the FOV shown, or the map's tiles)."""
        scope = getattr(self.main_viewer, "_annotation_scope_fovs", None)
        if not callable(scope):
            return ""
        try:
            on_screen = set(scope())
        except Exception:  # noqa: BLE001 - only a hint
            return ""
        if not on_screen or on_screen.intersection(fovs):
            return ""
        where = "on this map" if getattr(self.main_viewer, "_map_mode_active", False) else "on screen"
        return f" None of its FOVs is {where}; open one of them to see it."

    def _show_on_viewer(self, result) -> None:
        add = getattr(self.main_viewer, "add_pixel_annotations", None)
        if callable(add):
            try:
                add(result)
            except Exception as exc:  # noqa: BLE001 - the result is saved either way
                _logger.warning("[pixel clustering] could not show the result", exc_info=True)
                self._say(f"Saved, but the viewer could not show it: {exc}", error=True)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    def refresh_results(self, select: Optional[str] = None) -> None:
        from ...pixel_clustering import list_results

        try:
            names = list_results(self._result_root())
        except ValueError:
            names = []
        current = select or self.result_dropdown.value
        if current not in names:
            current = names[0] if names else None
        self.result_dropdown.options = names
        self.result_dropdown.value = current
        if current is None:
            self.result = None
            self._render_summary()
        else:
            # Called directly as well as through the observer: loading the same
            # name twice only redraws.
            self._on_result_selected({"new": current})

    def _on_result_selected(self, change) -> None:
        from ...pixel_clustering import PixelClusterResult

        name = change.get("new")
        if not name:
            return
        if self.result is not None and self.result.store is not None and self.result.store.name == name:
            self._render_summary()
            return
        try:
            self.result = PixelClusterResult.load(self._result_root(), name)
        except Exception as exc:  # noqa: BLE001 - a damaged model must not break the panel
            self.result = None
            self._say(f"Could not open '{name}': {exc}", error=True)
        self._render_summary()

    def _render_summary(self) -> None:
        result = self.result
        self.open_heatmap_button.disabled = result is None
        if result is None:
            self.result_summary.value = "<i>No clustering result yet.</i>"
            return
        named = len(result.class_names)
        channels = ", ".join(result.params.channel_names)
        self.result_summary.value = (
            f"<small>{result.n_classes} classes ({named} named) from {len(result.fovs)} FOV(s); "
            f"channels: {html.escape(channels)}. Group, name and colour the classes in the Heatmap plugin.</small>"
        )

    def _heatmap(self):
        sideplots = getattr(self.main_viewer, "SidePlots", None)
        heatmap = getattr(sideplots, "heatmap_output", None) if sideplots is not None else None
        return heatmap if callable(getattr(heatmap, "open_pixel_result", None)) else None

    def open_in_heatmap(self, _button=None) -> bool:
        """Show the selected result in the Heatmap plugin; False if it is not loaded."""
        name = self.result_dropdown.value
        if not name:
            return False
        heatmap = self._heatmap()
        if heatmap is None:
            self._say("The Heatmap plugin is not loaded, so the classes cannot be edited here.", error=True)
            return False
        try:
            heatmap.open_pixel_result(name)
        except Exception as exc:  # noqa: BLE001 - the result stays saved and shown
            _logger.warning("[pixel clustering] could not open the result in the heatmap", exc_info=True)
            self._say(f"Could not open '{name}' in the heatmap: {exc}", error=True)
            return False
        return True


__all__ = ["PixelClusteringPlugin", "RunCancelled"]
