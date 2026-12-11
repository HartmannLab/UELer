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
import io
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
    Image,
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
    """Side panel: choose channels and FOVs, cluster their pixels, name the classes."""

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
        self._name_inputs: Dict[int, Text] = {}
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
        self.regroup_classes = BoundedIntText(value=20, min=2, max=500, description="Classes:", style=auto, layout=Layout(width="150px"))
        self.regroup_button = Button(description="Regroup", icon="sitemap", tooltip="Group the SOM nodes into this many classes again; names are reset")
        self.regroup_button.on_click(self.regroup)
        self.profile_image = Image(format="png", layout=Layout(width="100%"))
        self.names_box = VBox([], layout=column_block_layout(max_height="300px", overflow_y="auto"))
        self.apply_names_button = Button(description="Apply names", icon="check", tooltip="Save the class names and show them in the legend")
        self.apply_names_button.on_click(self.apply_names)
        self.classes_box = VBox(
            [
                self.result_dropdown,
                HBox([self.regroup_classes, self.regroup_button]),
                self.profile_image,
                self.names_box,
                self.apply_names_button,
            ],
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
        self.ui = VBox([run_box, HTML("<b>Classes</b>"), self.classes_box], layout=column_block_layout(gap="8px"))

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
        self.regroup_button.disabled = running
        self.apply_names_button.disabled = running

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
        self._say(
            f"Done: {len(result.fovs)} FOV(s), {result.n_classes} classes, "
            f"{int(counts.sum()):,} pixels clustered. Shown as the pixel annotation '{self.result_dropdown.value}'."
        )

    def _show_on_viewer(self, result) -> None:
        add = getattr(self.main_viewer, "add_pixel_annotations", None)
        if callable(add):
            try:
                add(result)
            except Exception as exc:  # noqa: BLE001 - the result is saved either way
                _logger.warning("[pixel clustering] could not show the result", exc_info=True)
                self._say(f"Saved, but the viewer could not show it: {exc}", error=True)

    # ------------------------------------------------------------------
    # Classes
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
            self._render_classes()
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
            self._render_classes()
            return
        try:
            self.result = PixelClusterResult.load(self._result_root(), name)
        except Exception as exc:  # noqa: BLE001 - a damaged model must not break the panel
            self.result = None
            self._say(f"Could not open '{name}': {exc}", error=True)
        self._render_classes()

    def _render_classes(self) -> None:
        result = self.result
        self._name_inputs = {}
        if result is None:
            self.names_box.children = (HTML("<i>No clustering result yet.</i>"),)
            self.profile_image.value = b""
            return
        means, counts = result.profiles()
        total = max(int(counts.sum()), 1)
        self.regroup_classes.value = max(2, result.n_classes)
        rows = []
        for k in range(1, result.n_classes + 1):
            share = 100.0 * counts[k - 1] / total
            box = Text(
                value=result.class_names.get(k, ""),
                placeholder="class name",
                description=f"{k} ({share:.1f}%)",
                style={"description_width": "90px"},
                layout=Layout(width="100%"),
            )
            self._name_inputs[k] = box
            rows.append(box)
        self.names_box.children = tuple(rows)
        self.profile_image.value = _profile_png(means, counts, list(result.params.channel_names), result.class_names)

    def regroup(self, _button=None) -> None:
        """Group the nodes into a new number of classes; rewrites the class images."""
        result = self.result
        if result is None or self._running:
            return
        n_classes = int(self.regroup_classes.value)
        self.progress_bar.value = 0
        self._say(f"Regrouping into {n_classes} classes…")

        def done(_value, error):
            if error is not None:
                self._say(f"Regrouping failed: {error}", error=True)
                return
            self._render_classes()
            self._show_on_viewer(result)
            self._say(f"Regrouped into {result.n_classes} classes; class names were reset.")

        self._start(lambda: result.regroup(n_classes), done)

    def apply_names(self, _button=None) -> None:
        result = self.result
        if result is None or self._running:
            return
        result.set_class_names({k: box.value for k, box in self._name_inputs.items()})
        self._show_on_viewer(result)
        self._render_classes()
        self._say(f"Saved {len(result.class_names)} class name(s).")


def _profile_png(means: np.ndarray, counts: np.ndarray, channels: List[str], names: Dict[int, str]) -> bytes:
    """A heatmap of the class means, each channel scaled to its highest class mean."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception:  # pragma: no cover - matplotlib is a dependency; stubbed in tests
        return b""
    if means.size == 0:
        return b""
    top = means.max(axis=0)
    scaled = np.divide(means, top, out=np.zeros_like(means), where=top > 0)
    n_classes, n_channels = scaled.shape
    try:
        fig = Figure(figsize=(max(3.0, 0.28 * n_channels + 1.8), max(2.0, 0.24 * n_classes + 1.0)))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        image = ax.imshow(scaled, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(range(n_channels))
        ax.set_xticklabels(channels, rotation=90, fontsize=7)
        ax.set_yticks(range(n_classes))
        ax.set_yticklabels([f"{k} {names.get(k, '')}".strip() for k in range(1, n_classes + 1)], fontsize=7)
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="share of channel max")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        return buf.getvalue()
    except Exception:  # pragma: no cover - the heatmap is a convenience
        _logger.debug("[pixel clustering] could not draw the class profiles", exc_info=True)
        return b""


__all__ = ["PixelClusteringPlugin", "RunCancelled"]
