"""Measure UELer used from a browser while it runs on a remote server.

The headless harness (``run.py``, ``cells.py``) times the kernel only. When
UELer and its data run on a server (a cluster's JupyterHub, a remote VS Code
kernel) and the user works in a local browser, every frame also crosses the
network and is decoded by the browser. That part needs a real browser and a
person at it. This kit makes such sessions comparable between versions:

* :func:`use_version` puts the version to measure first on the import path,
  before ``ueler`` is imported: the working tree, or an older commit taken out
  of git as ``compare.py`` does (default 3c80506);
* :func:`attach_timer` attaches ``LatencyTimer``, loaded from this
  repository's ``ueler/viewer/latency_timer.py`` by its file path, so the same
  timer measures every version (3c80506 predates it; it hooks only
  ``viewer.image_display.fig.canvas`` and ``viewer.update_display``, which
  both have);
* :class:`LinkProbe` measures the link between the browser and the kernel
  over the same channel the frames take (widget messages): round-trip time
  and kernel → browser throughput. It works in JupyterLab, the classic
  Notebook and VS Code, which has no HTTP server the browser could time;
* :func:`save` writes one session (version, machine, kernel-side and
  browser-side timings, link) to JSON; ``remote_report.py`` turns sessions
  into a before/after table.

The notebook ``remote_session.ipynb`` walks through one session. Importing
this module does not import ``ueler`` or change matplotlib's backend.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

#: The interactions of one session, in order. Each is done by hand, a few
#: seconds apart (the timer groups inputs into interactions by their gaps).
INTERACTIONS = [
    ("pan", "Pan tool: drag the image sideways in 10 short steps, then let go. Do this 3 times."),
    ("zoom", "Zoom tool: drag a rectangle over about 40 % of the image, then Home. Do this 3 times."),
    ("add_channel", "Add the three channels the notebook printed, one at a time, in that order (6 shown afterwards)."),
    ("mask_outlines", "Tick the first mask layer's checkbox, then untick it. Do this 3 times."),
    ("fov_switch_cold", "Switch to a FOV not opened before in this session. Do this 3 times."),
    ("fov_switch_warm", "Switch back to a FOV opened before. Do this 3 times."),
]


# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------
def use_version(ref="working tree", workdir=None):
    """Put the UELer version to measure first on ``sys.path``; return its label.

    *ref* is ``"working tree"`` (this repository's ``ueler/``) or a git ref
    such as ``"3c80506"``, extracted into *workdir* (default: a folder in the
    system's temporary directory). Call it before the first ``import ueler``;
    to switch versions, restart the kernel.
    """
    if "ueler" in sys.modules:
        raise RuntimeError("ueler is already imported in this kernel: restart the kernel, then call use_version first")
    if ref in (None, "", "working tree", "current"):
        sys.path.insert(0, str(REPO))
        return "working tree"
    sys.path.insert(0, str(HERE))
    from compare import extract

    dest = Path(workdir) if workdir else Path(tempfile.gettempdir()) / f"ueler_src_{ref}"
    commit = extract(ref, dest)
    sys.path.insert(0, str(dest))
    return commit


def loaded_version():
    """``(where ueler was imported from, ueler.__version__)``, to check use_version took effect."""
    import ueler

    origin = Path(ueler.__file__).resolve()
    where = "working tree" if origin.is_relative_to(REPO) else "extracted commit" if "ueler_src_" in str(origin) else "installed package"
    return where, getattr(ueler, "__version__", "?")


# ---------------------------------------------------------------------------
# Timer
# ---------------------------------------------------------------------------
def _timer_module():
    path = REPO / "ueler" / "viewer" / "latency_timer.py"
    spec = importlib.util.spec_from_file_location("ueler_bench_latency_timer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def attach_timer(viewer, **kwargs):
    """Attach ``LatencyTimer`` (from this repository's file) to *viewer*; it shows its browser panel."""
    return _timer_module().LatencyTimer(viewer, **kwargs)


# ---------------------------------------------------------------------------
# Link probe
# ---------------------------------------------------------------------------
_PROBE_ESM = """
function render({ model, el }) {
  el.textContent = "Link probe: measuring…";
  model.on("msg:custom", (msg, buffers) => {
    if (msg.kind === "done") { el.textContent = "Link probe: " + msg.text; return; }
    const bytes = buffers && buffers.length ? buffers[0].byteLength : 0;
    model.send({ kind: "ack", seq: msg.seq, bytes: bytes });
  });
  model.send({ kind: "ready" });
}
export default { render };
"""


def _make_probe_class():
    import anywidget

    class _Probe(anywidget.AnyWidget):
        _esm = _PROBE_ESM

    return _Probe


class LinkProbe:
    """Round-trip time and kernel → browser throughput, over widget messages.

    Displaying the probe starts it: the browser says it is ready, then the
    kernel sends ``pings`` empty messages and ``payloads`` messages carrying
    ``payload_kb`` each, one at a time, each answered by a small
    acknowledgement. A payload's time minus the median round trip is its
    transfer time. Results arrive while the notebook is idle; read them in a
    later cell with :meth:`result`.
    """

    def __init__(self, pings=20, payloads=5, payload_kb=2048):
        self.pings, self.payloads, self.payload_kb = pings, payloads, payload_kb
        self.rtt_ms, self.payload_ms = [], []
        self._sent = {}
        self._seq = 0
        self._started = False
        self.widget = _make_probe_class()()
        self.widget.on_msg(self._on_msg)

    def _ipython_display_(self):
        from IPython.display import display

        display(self.widget)

    def _send_next(self):
        self._seq += 1
        n = self._seq
        if n <= self.pings:
            self._sent[n] = ("ping", time.perf_counter())
            self.widget.send({"seq": n})
        elif n <= self.pings + self.payloads:
            self._sent[n] = ("payload", time.perf_counter())
            self.widget.send({"seq": n}, buffers=[os.urandom(self.payload_kb * 1024)])
        else:
            r = self.result()
            self.widget.send({"kind": "done", "text": f"round trip {r['rtt_ms_median']} ms, throughput {r['throughput_mbit_s']} Mbit/s"})

    def _on_msg(self, _widget, content, _buffers):
        kind = content.get("kind")
        if kind == "ready" and not self._started:
            self._started = True
            self._send_next()
        elif kind == "ack":
            sent = self._sent.pop(content.get("seq"), None)
            if sent is None:  # a second view of the widget acknowledging again
                return
            what, t0 = sent
            ms = (time.perf_counter() - t0) * 1000
            (self.rtt_ms if what == "ping" else self.payload_ms).append(ms)
            self._send_next()

    def result(self):
        done = len(self.rtt_ms) == self.pings and len(self.payload_ms) == self.payloads
        rtt = statistics.median(self.rtt_ms) if self.rtt_ms else None
        mbit = None
        if rtt is not None and self.payload_ms:
            transfer = [max(ms - rtt, 1e-3) for ms in self.payload_ms]
            mbit = round(self.payload_kb * 8 / 1024 / (statistics.median(transfer) / 1000), 1)
        return {
            "complete": done,
            "rtt_ms_median": None if rtt is None else round(rtt, 1),
            "rtt_ms_max": round(max(self.rtt_ms), 1) if self.rtt_ms else None,
            "throughput_mbit_s": mbit,
            "pings": len(self.rtt_ms),
            "payloads": len(self.payload_ms),
            "payload_kb": self.payload_kb,
        }


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def machine(data=None):
    """The kernel's machine; the data's storage when *data* is given."""
    record = {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(), "python": platform.python_version()}
    try:
        import psutil

        record["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        if data:
            path = os.path.realpath(data)
            best = None
            for part in psutil.disk_partitions(all=True):
                if path.startswith(part.mountpoint) and (best is None or len(part.mountpoint) > len(best.mountpoint)):
                    best = part
            record["data_storage"] = None if best is None else {"mountpoint": best.mountpoint, "fstype": best.fstype}
    except ImportError:
        pass
    return record


def parse_browser_text(text):
    """``{measure: (value, unit)}`` from the timer's browser panel text (its copy box)."""
    rows = {}
    for line in (text or "").splitlines():
        if not line.startswith("| ") or line.startswith("| Measure") or line.startswith("| ---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 2:
            continue
        value, _, unit = cells[1].partition(" ")
        try:
            rows[cells[0]] = (float(value), unit)
        except ValueError:
            continue
    return rows


def save(path, *, version, timer, browser_text, probe=None, data=None, setup="", notes=""):
    """Write one session to *path* (JSON). *browser_text* is pasted from the timer panel's copy box.

    *setup* names the arrangement in words (for example "cluster JupyterHub,
    office Wi-Fi"); it is not derived, so sessions on the same setup can be
    grouped.
    """
    browser = parse_browser_text(browser_text)
    if not browser:
        raise ValueError("browser_text holds no measures: paste the whole text from the timer panel's copy box")
    record = {
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": version,
        "ueler": loaded_version(),
        "setup": setup,
        "notes": notes,
        "machine": machine(data),
        "timer_environment": timer.environment(),
        "kernel_interactions": timer.interactions(),
        "kernel_report": timer.report(print_it=False),
        "browser": {k: list(v) for k, v in browser.items()},
        "browser_text": browser_text,
        "link": probe.result() if probe is not None else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str))
    return path
