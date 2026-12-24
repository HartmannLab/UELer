"""Measure how long the viewer takes to respond, on the device you use it on.

The benchmark harness (``tools/benchmark``) times the kernel only. What a user
feels also includes sending each frame to the browser and the browser decoding
it, which depend on the network and the client device. ``LatencyTimer`` times
both ends of a live session:

* **Browser side** (a small script in the cell's output): from each input
  (press, drag, release, scroll, a widget change) until the resulting frame of
  the main canvas has been decoded, plus each frame's size and decode time.
  This is the delay the user sees.
* **Kernel side**: from each input message arriving in the kernel until the
  frame leaves it, plus the render and PNG-encode time of each frame.

The difference between the two is network transfer plus the browser's work.

Usage in a notebook::

    from ueler.viewer.latency_timer import LatencyTimer
    timer = LatencyTimer(viewer)   # shows the browser panel below the cell
    # ... pan, zoom, switch FOV, add a channel ...
    timer.report()                 # kernel-side summary (Markdown)
    timer.stop()                   # remove the hooks

Inputs are grouped into interactions: a press-to-release drag, a scroll, or a
widget change. An interaction lasts until the next press, scroll or widget
change (scroll or widget inputs less than ``merge_s`` apart count as one), so
a frame still in transit on a slow link is not cut off. Its "settled" frame is
the largest one after the release (drag) or after the input: the full-size
frame, not a later tooltip update. Mouse movement without a pressed button
(hover) is not an input. Leave a few seconds between actions.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
import uuid
from typing import Dict, List, Optional

__all__ = ["LatencyTimer", "summarise_interactions"]

MERGE_S = 0.5
#: Frames later than this after an interaction's last input are not counted.
MAX_SETTLE_S = 30.0
START_KINDS = ("press", "scroll", "widget")


def _median(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 1) if values else None


def summarise_interactions(events: List[Dict], merge_s: float = MERGE_S) -> List[Dict]:
    """Group a time-ordered event log into interactions and time each one.

    Each event is ``{"t": seconds, "type": "input" | "frame", ...}``. Inputs
    carry ``kind`` (``press``, ``drag``, ``release``, ``scroll`` or
    ``widget``); frames carry ``kb`` and may carry ``render_ms``,
    ``encode_ms`` or ``decode_ms``. A press, scroll or widget input starts a
    new interaction, except a scroll or widget input less than *merge_s* after
    an input of the same kind. Frames before the first input, or more than
    ``MAX_SETTLE_S`` after an interaction's last input, are ignored. The
    browser panel implements the same rules in JavaScript.
    """
    groups: List[List[Dict]] = []
    current: List[Dict] = []
    last_input = None
    for ev in sorted(events, key=lambda e: e["t"]):
        if ev["type"] == "input":
            starts = ev["kind"] in START_KINDS
            if starts and last_input is not None and ev["kind"] in ("scroll", "widget") \
                    and last_input["kind"] == ev["kind"] and ev["t"] - last_input["t"] < merge_s:
                starts = False
            if starts or not current:
                if current:
                    groups.append(current)
                current = []
            current.append(ev)
            last_input = ev
        elif current and ev["t"] - last_input["t"] <= MAX_SETTLE_S:
            current.append(ev)
    if current:
        groups.append(current)
    return [_summarise_group(g) for g in groups]


def _largest(frames: List[Dict]) -> Optional[Dict]:
    return max(frames, key=lambda f: f.get("kb", 0)) if frames else None


def _summarise_group(group: List[Dict]) -> Dict:
    inputs = [e for e in group if e["type"] == "input"]
    frames = [e for e in group if e["type"] == "frame"]
    kinds = [e["kind"] for e in inputs]
    t0 = inputs[0]["t"]
    out: Dict = {
        "frames": len(frames),
        "kb": round(sum(f.get("kb", 0) for f in frames), 1),
        "render_ms": _median(f.get("render_ms") for f in frames),
        "encode_ms": _median(f.get("encode_ms") for f in frames),
        "decode_ms": _median(f.get("decode_ms") for f in frames),
    }
    if "press" in kinds and "release" in kinds:
        release_t = next(e["t"] for e in inputs if e["kind"] == "release")
        steps = [f for f in frames if f["t"] <= release_t]
        after = [f for f in frames if f["t"] > release_t]
        lags = []
        answered = t0
        for f in steps:
            # Oldest drag input not yet answered by an earlier frame.
            pending = [e["t"] for e in inputs if e["kind"] == "drag" and answered <= e["t"] <= f["t"]]
            if pending:
                lags.append((f["t"] - pending[0]) * 1000)
            answered = f["t"]
        intervals = [(b["t"] - a["t"]) * 1000 for a, b in zip(steps, steps[1:])]
        out.update(
            kind="drag",
            drag_frames=len(steps),
            drag_frame_interval_ms=_median(intervals),
            drag_lag_ms=_median(lags),
            drag_frame_kb=_median(f.get("kb") for f in steps),
            release_to_frame_ms=round((_largest(after)["t"] - release_t) * 1000, 1) if after else None,
            release_frame_kb=_largest(after).get("kb") if after else None,
        )
    else:
        settled = _largest(frames)
        out.update(
            kind="scroll" if kinds[0] == "scroll" else ("widget" if kinds[0] == "widget" else "click"),
            first_frame_ms=round((frames[0]["t"] - t0) * 1000, 1) if frames else None,
            last_frame_ms=round((settled["t"] - t0) * 1000, 1) if frames else None,
            settled_frame_kb=settled.get("kb") if frames else None,
        )
    return out


_ROWS = [
    # (label, kind, key, unit)
    ("Drag: frame interval while dragging", "drag", "drag_frame_interval_ms", "ms"),
    ("Drag: input → frame while dragging", "drag", "drag_lag_ms", "ms"),
    ("Drag: frame size while dragging", "drag", "drag_frame_kb", "KB"),
    ("Drag: release → sharp frame", "drag", "release_to_frame_ms", "ms"),
    ("Drag: sharp frame size", "drag", "release_frame_kb", "KB"),
    ("Widget change: input → first frame", "widget", "first_frame_ms", "ms"),
    ("Widget change: input → full frame", "widget", "last_frame_ms", "ms"),
    ("Widget change: full frame size", "widget", "settled_frame_kb", "KB"),
    ("Scroll: input → full frame", "scroll", "last_frame_ms", "ms"),
    ("Render per frame", None, "render_ms", "ms"),
    ("PNG encode per frame", None, "encode_ms", "ms"),
]


def format_summary(interactions: List[Dict], header: str) -> str:
    """Markdown table of medians per interaction kind."""
    counts = {}
    for it in interactions:
        counts[it["kind"]] = counts.get(it["kind"], 0) + 1
    lines = [header, "", "Interactions: " + (", ".join(f"{k} × {n}" for k, n in sorted(counts.items())) or "none"), "",
             "| Measure | Median |", "| --- | --- |"]
    for label, kind, key, unit in _ROWS:
        value = _median(it.get(key) for it in interactions if kind is None or it["kind"] == kind)
        if value is not None:
            lines.append(f"| {label} | {value:g} {unit} |")
    return "\n".join(lines)


class LatencyTimer:
    """Hook a live viewer and time its interactions; see the module docstring."""

    def __init__(self, viewer, *, show_browser_panel: bool = True, merge_s: float = MERGE_S):
        self.viewer = viewer
        self.canvas = viewer.image_display.fig.canvas
        self.merge_s = merge_s
        self.events: List[Dict] = []
        self._restore = []
        self._frame_render_ms = 0.0
        self._frame_encode_ms = 0.0
        self.started = time.time()
        self._install()
        if show_browser_panel:
            self.show_browser_panel()

    # -- hooks ------------------------------------------------------------
    def _wrap_instance(self, obj, name, make):
        original = getattr(obj, name)
        had_own = name in vars(obj)
        setattr(obj, name, make(original))
        self._restore.append((obj, name, original if had_own else None))

    def _install(self):
        timer = self
        canvas = self.canvas

        def timed(original, attr):
            def wrapper(*args, **kwargs):
                t = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    setattr(timer, attr, getattr(timer, attr) + (time.perf_counter() - t) * 1000)
            return wrapper

        self._wrap_instance(self.viewer, "update_display", lambda f: timed(f, "_frame_render_ms"))
        self._wrap_instance(canvas, "get_diff_image", lambda f: timed(f, "_frame_encode_ms"))

        def on_send_binary(original):
            def wrapper(data, *args, **kwargs):
                try:
                    timer.events.append({
                        "t": time.perf_counter(), "type": "frame", "kb": round(len(data) / 1024, 1),
                        "render_ms": round(timer._frame_render_ms, 1), "encode_ms": round(timer._frame_encode_ms, 1),
                    })
                finally:
                    timer._frame_render_ms = timer._frame_encode_ms = 0.0
                return original(data, *args, **kwargs)
            return wrapper

        self._wrap_instance(canvas, "send_binary", on_send_binary)

        def on_handle_event(original):
            def wrapper(event, *args, **kwargs):
                kind = None
                etype = event.get("type") if isinstance(event, dict) else None
                if etype == "button_press":
                    kind = "press"
                elif etype == "button_release":
                    kind = "release"
                elif etype == "motion_notify" and event.get("buttons"):
                    kind = "drag"
                elif etype == "scroll":
                    kind = "scroll"
                if kind:
                    timer.events.append({"t": time.perf_counter(), "type": "input", "kind": kind})
                return original(event, *args, **kwargs)
            return wrapper

        self._wrap_instance(canvas, "handle_event", on_handle_event)

        # Widget changes (FOV, channels, sliders) arrive as comm messages to
        # other widgets; hook the comm class, which dispatches every message.
        comm = getattr(canvas, "comm", None)
        comm_cls = None
        for cls in type(comm).__mro__ if comm is not None else ():
            if "handle_msg" in vars(cls):
                comm_cls = cls
                break
        if comm_cls is not None:
            original = comm_cls.handle_msg

            def handle_msg(comm_self, msg, *args, **kwargs):
                try:
                    data = msg.get("content", {}).get("data", {})
                    if comm_self is not getattr(canvas, "comm", None) and data.get("method") == "update":
                        timer.events.append({"t": time.perf_counter(), "type": "input", "kind": "widget"})
                except Exception:
                    pass
                return original(comm_self, msg, *args, **kwargs)

            comm_cls.handle_msg = handle_msg
            self._restore.append((comm_cls, "handle_msg", original))

    def stop(self):
        """Remove every hook; the event log is kept for ``report``."""
        for obj, name, original in reversed(self._restore):
            if original is None:
                try:
                    delattr(obj, name)
                except AttributeError:
                    pass
            else:
                setattr(obj, name, original)
        self._restore = []

    # -- results ----------------------------------------------------------
    def environment(self) -> Dict:
        import matplotlib

        try:
            from ueler import __version__ as ueler_version
        except Exception:  # pragma: no cover
            ueler_version = "?"
        try:
            device_px = list(self.canvas.get_width_height(physical=True))
            css_px = list(self.canvas.get_width_height())
        except Exception:
            device_px = css_px = None
        return {
            "kernel_platform": platform.platform(),
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            "ueler": ueler_version,
            "canvas_css_px": css_px,
            "canvas_device_px": device_px,
            "device_pixel_ratio": getattr(self.canvas, "device_pixel_ratio", None),
            "drag_preview_px": getattr(self.viewer, "drag_preview_px", None),
            "frame_format": getattr(self.viewer, "frame_format", "png"),
        }

    def interactions(self) -> List[Dict]:
        return summarise_interactions(self.events, self.merge_s)

    def report(self, print_it: bool = True) -> str:
        env = self.environment()
        text = format_summary(self.interactions(), "### UELer latency — kernel side")
        text += "\n\n" + ", ".join(f"{k}: {v}" for k, v in env.items())
        if print_it:
            print(text)
        return text

    # -- browser ----------------------------------------------------------
    def show_browser_panel(self):
        from IPython.display import HTML, display

        try:
            w, h = self.canvas.get_width_height(physical=True)
        except Exception:
            w = h = 0
        panel_id = f"ueler-latency-{int(time.time() * 1000)}"
        config = {
            "mainCanvasDevicePx": [int(w), int(h)],
            "mergeMs": int(self.merge_s * 1000),
            "maxSettleMs": int(MAX_SETTLE_S * 1000),
            "timerId": uuid.uuid4().hex,
        }
        display(HTML(_BROWSER_PANEL.replace("__PANEL_ID__", panel_id).replace("__CONFIG__", json.dumps(config))))


_BROWSER_PANEL = r"""
<div id="__PANEL_ID__" style="font: 12px/1.4 sans-serif; border: 1px solid #8884; padding: 6px; max-width: 640px">
  <b>UELer latency — browser side</b> <span class="status">(waiting for input; if this never changes, scripts in outputs are disabled here)</span>
  <div class="table"></div>
  <textarea class="copy" rows="6" style="width: 100%; font: 11px monospace; margin-top: 4px" readonly></textarea>
</div>
<script>
(function () {
  const config = __CONFIG__;
  const root = document.getElementById("__PANEL_ID__");
  const T = window.__uelerLatency || (window.__uelerLatency = { events: [], pending: new Map(), panels: [] });
  // The page outlives the kernel (a restart, or VS Code keeping the notebook's
  // page): a new timer starts from no events, so one session's inputs and
  // frames never count towards the next one's report.
  if (T.timerId !== config.timerId) {
    T.timerId = config.timerId;
    T.events = [];
    T.pending = new Map();
    T.panels = [];
    T.lastBlob = null;
    T.maxFramePx = 0;
    T.maxFrame = null;
  }
  T.config = config;
  T.panels.push(root);

  if (!T.installed) {
    T.installed = true;
    const now = () => performance.now();
    // Frames: ipympl turns each PNG into a blob URL and assigns it to an Image.
    const URLs = window.URL || window.webkitURL;
    const create = URLs.createObjectURL.bind(URLs);
    URLs.createObjectURL = function (obj) {
      const url = create(obj);
      try {
        if (obj instanceof Blob && /^image\//.test(obj.type)) {
          // One frame shown by two views of the figure (VS Code can keep an
          // old view alive after re-rendering an output) arrives as two blobs
          // of the same size within milliseconds: count it once.
          const t = now(), last = T.lastBlob;
          T.lastBlob = { size: obj.size, t };
          if (!(last && last.size === obj.size && t - last.t < 40)) T.pending.set(url, { arrive: t, kb: obj.size / 1024 });
        }
      } catch (e) {}
      return url;
    };
    const desc = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, "src");
    Object.defineProperty(HTMLImageElement.prototype, "src", {
      configurable: true, enumerable: desc.enumerable,
      get() { return desc.get.call(this); },
      set(value) {
        const p = T.pending.get(value);
        if (p) {
          T.pending.delete(value);
          this.addEventListener("load", () => {
            const [w, h] = T.config.mainCanvasDevicePx || [0, 0];
            // Only frames of the main viewer canvas (other figures are smaller).
            // The canvas can grow after the timer starts (VS Code fits it to
            // the output), so the largest frame seen also sets the threshold.
            const px = this.naturalWidth * this.naturalHeight;
            if (px > (T.maxFramePx || 0)) { T.maxFramePx = px; T.maxFrame = [this.naturalWidth, this.naturalHeight]; }
            if (px < 0.5 * Math.max(w * h, T.maxFramePx)) return;
            const t = now();
            T.events.push({ t: t / 1000, type: "frame", kb: Math.round(p.kb * 10) / 10, decode_ms: Math.round((t - p.arrive) * 10) / 10 });
            T.schedule();
          }, { once: true });
        }
        desc.set.call(this, value);
      },
    });
    // Inputs, timed when the browser received them.
    // Match on the whole event path, not only e.target: where widgets render
    // inside a shadow root, a listener on the document sees the event retargeted
    // to the shadow host, and e.target alone is not the figure.
    const inPath = (e, selector) =>
      (e.composedPath ? e.composedPath() : [e.target]).some((n) => n && n.matches && n.matches(selector));
    const CANVAS = ".jupyter-matplotlib-figure, .jupyter-matplotlib-canvas-div, .jupyter-matplotlib-canvas-container";
    const WIDGET = ".jupyter-widgets, .widget-box, .lm-Widget, .p-Widget";
    const onCanvas = (e) => inPath(e, CANVAS);
    const onWidget = (e) => inPath(e, WIDGET) && !onCanvas(e);
    let pressed = false;
    const add = (e, kind) => { T.events.push({ t: e.timeStamp / 1000, type: "input", kind }); T.schedule(); };
    // ipympl listens to mouse events; pointer events come first where they
    // exist. Both are watched, and the pressed flag keeps a press from counting twice.
    // A mouse event right after the pointer event of the same action is the
    // browser's compatibility copy of it and is skipped.
    const lastPointer = { down: -1e9, move: -1e9, up: -1e9 };
    const copy = (e, phase) => {
      if (e.type.startsWith("pointer")) { lastPointer[phase] = e.timeStamp; return false; }
      return e.timeStamp - lastPointer[phase] < 100;
    };
    const down = (e) => { if (copy(e, "down")) return; if (!pressed && onCanvas(e)) { pressed = true; add(e, "press"); } };
    const move = (e) => { if (copy(e, "move")) return; if (pressed && e.buttons) add(e, "drag"); };
    const up = (e) => {
      const wasCopy = copy(e, "up");
      if (wasCopy) return;
      if (pressed) { pressed = false; add(e, "release"); }
      else if (e.type === "pointerup" && onWidget(e)) add(e, "widget");
    };
    for (const [type, f] of [["pointerdown", down], ["mousedown", down], ["pointermove", move], ["mousemove", move], ["pointerup", up], ["mouseup", up]]) {
      document.addEventListener(type, f, true);
    }
    document.addEventListener("wheel", (e) => { if (onCanvas(e)) add(e, "scroll"); }, { capture: true, passive: true });
    document.addEventListener("change", (e) => { if (onWidget(e)) add(e, "widget"); }, true);
    document.addEventListener("keydown", (e) => { if (e.key === "Enter" && onWidget(e)) add(e, "widget"); }, true);

    // Same grouping rules as ueler.viewer.latency_timer.summarise_interactions.
    const median = (xs) => {
      xs = xs.filter((x) => x !== null && x !== undefined && !Number.isNaN(x)).sort((a, b) => a - b);
      if (!xs.length) return null;
      const m = xs.length >> 1;
      return Math.round((xs.length % 2 ? xs[m] : (xs[m - 1] + xs[m]) / 2) * 10) / 10;
    };
    T.summarise = function () {
      const merge = T.config.mergeMs / 1000, maxSettle = T.config.maxSettleMs / 1000;
      const evs = T.events.slice().sort((a, b) => a.t - b.t);
      const groups = []; let cur = []; let lastIn = null;
      for (const ev of evs) {
        if (ev.type === "input") {
          let starts = ["press", "scroll", "widget"].includes(ev.kind);
          if (starts && lastIn && (ev.kind === "scroll" || ev.kind === "widget") && lastIn.kind === ev.kind && ev.t - lastIn.t < merge) starts = false;
          if (starts || !cur.length) { if (cur.length) groups.push(cur); cur = []; }
          cur.push(ev); lastIn = ev;
        } else if (cur.length && ev.t - lastIn.t <= maxSettle) {
          cur.push(ev);
        }
      }
      if (cur.length) groups.push(cur);
      const largest = (fs) => fs.reduce((m, f) => (m === null || f.kb > m.kb ? f : m), null);
      return groups.map((g) => {
        const inputs = g.filter((e) => e.type === "input"), frames = g.filter((e) => e.type === "frame");
        const kinds = inputs.map((e) => e.kind), t0 = inputs[0].t;
        const out = { frames: frames.length, kb: Math.round(frames.reduce((s, f) => s + f.kb, 0) * 10) / 10, decode_ms: median(frames.map((f) => f.decode_ms)) };
        if (kinds.includes("press") && kinds.includes("release")) {
          const rel = inputs.find((e) => e.kind === "release").t;
          const steps = frames.filter((f) => f.t <= rel), after = frames.filter((f) => f.t > rel);
          const lags = []; let answered = t0;
          for (const f of steps) {
            const p = inputs.filter((e) => e.kind === "drag" && e.t >= answered && e.t <= f.t);
            if (p.length) lags.push((f.t - p[0].t) * 1000);
            answered = f.t;
          }
          const iv = []; for (let i = 1; i < steps.length; i++) iv.push((steps[i].t - steps[i - 1].t) * 1000);
          const sharp = largest(after);
          Object.assign(out, { kind: "drag", drag_frames: steps.length, drag_frame_interval_ms: median(iv), drag_lag_ms: median(lags),
            drag_frame_kb: median(steps.map((f) => f.kb)),
            release_to_frame_ms: sharp ? Math.round((sharp.t - rel) * 10000) / 10 : null,
            release_frame_kb: sharp ? sharp.kb : null });
        } else {
          const settled = largest(frames);
          Object.assign(out, { kind: kinds[0] === "scroll" ? "scroll" : (kinds[0] === "widget" ? "widget" : "click"),
            first_frame_ms: frames.length ? Math.round((frames[0].t - t0) * 10000) / 10 : null,
            last_frame_ms: settled ? Math.round((settled.t - t0) * 10000) / 10 : null,
            settled_frame_kb: settled ? settled.kb : null });
        }
        return out;
      });
    };
    const ROWS = [
      ["Drag: frame interval while dragging", "drag", "drag_frame_interval_ms", "ms"],
      ["Drag: input → frame on screen while dragging", "drag", "drag_lag_ms", "ms"],
      ["Drag: frame size while dragging", "drag", "drag_frame_kb", "KB"],
      ["Drag: release → sharp frame on screen", "drag", "release_to_frame_ms", "ms"],
      ["Drag: sharp frame size", "drag", "release_frame_kb", "KB"],
      ["Widget change: input → first frame on screen", "widget", "first_frame_ms", "ms"],
      ["Widget change: input → full frame on screen", "widget", "last_frame_ms", "ms"],
      ["Widget change: full frame size", "widget", "settled_frame_kb", "KB"],
      ["Scroll: input → full frame on screen", "scroll", "last_frame_ms", "ms"],
      ["Browser decode per frame", null, "decode_ms", "ms"],
    ];
    T.report = function () {
      const its = T.summarise();
      const counts = {}; its.forEach((i) => (counts[i.kind] = (counts[i.kind] || 0) + 1));
      const lines = ["### UELer latency — browser side", "",
        "Interactions: " + (Object.keys(counts).sort().map((k) => k + " × " + counts[k]).join(", ") || "none"), "",
        "| Measure | Median |", "| --- | --- |"];
      for (const [label, kind, key, unit] of ROWS) {
        const v = median(its.filter((i) => kind === null || i.kind === kind).map((i) => i[key]));
        if (v !== null) lines.push("| " + label + " | " + v + " " + unit + " |");
      }
      lines.push("", "devicePixelRatio: " + window.devicePixelRatio + ", main canvas device px: " + JSON.stringify(T.config.mainCanvasDevicePx) + " at the start, largest frame: " + (T.maxFrame ? JSON.stringify(T.maxFrame) : "none") + ", browser: " + navigator.userAgent);
      return lines.join("\n");
    };
    let timer = null;
    T.schedule = function () {
      if (timer) return;
      timer = setTimeout(() => {
        timer = null;
        const text = T.report();
        for (const panel of T.panels) {
          if (!panel.isConnected) continue;
          const rows = text.split("\n").filter((l) => l.startsWith("| ") && !l.startsWith("| Measure") && !l.startsWith("| ---"));
          panel.querySelector(".table").innerHTML = "<table>" + rows.map((r) => "<tr>" + r.split("|").slice(1, -1).map((c) => "<td style='padding:0 8px'>" + c.trim() + "</td>").join("") + "</tr>").join("") + "</table>";
          const inputs = T.events.filter((e) => e.type === "input");
          panel.querySelector(".status").textContent = "(" + inputs.length + " inputs, of which " + inputs.filter((e) => e.kind === "press").length + " presses on the image; " + T.events.filter((e) => e.type === "frame").length + " frames recorded)";
          panel.querySelector(".copy").value = text;
        }
      }, 300);
    };
  }
  T.schedule();
})();
</script>
"""
