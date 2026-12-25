"""Benchmark UELer's cell-table operations, headless.

Builds the viewer the way ``run.py`` does (same headless session, same model
of the browser), then times what a user does with a cell table:

* **load_table**: attach the table file (``--table-format``: csv, parquet, h5ad);
* **show_viewer**: build the UI with the table attached, which is when the
  plugins that work on cells (gallery, chart, heatmap, …) are created;
* **lasso_select**: a lasso loop around the central part of the FOV, with the
  mask layer shown (the lasso searches the masks on screen);
* **gallery_20 / gallery_100**: the same cells sent to the Cell Gallery, shown
  as 20 and as 100 tiles;
* **write_back**: the table, with what the plugins added, written as h5ad.

Each scenario reports wall time, renders and frames as ``run.py`` does, plus
the process memory (RSS) before and after it, and what it sends to the
browser: the main canvas's frames plus every other widget message (the
Gallery's tiles, the plots, the selection bar), counted where ipywidgets
sends them. With a link's throughput and round trip, that is the transfer a
remote user waits for on top of the kernel time. The process's peak RSS is
reported for the whole run, so ``compare.py`` runs one process per dataset,
version and repeat. Actions go through ``compat.py``; one a version cannot do
is reported as ``n/a``.

Usage::

    python tools/benchmark/synth.py /tmp/ueler_bench/M --preset M
    python tools/benchmark/cells.py --data /tmp/ueler_bench/M --table-format parquet --out cells.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: ``--progress`` file: one JSON line when a step starts and when it ends, so a
#: run killed for memory or time (``scale.py``) still shows where it stopped.
_PROGRESS = None


def progress(event, name, **fields):
    if _PROGRESS is None:
        return
    with open(_PROGRESS, "a") as fh:
        fh.write(json.dumps({"event": event, "step": name, "t": round(time.time(), 3), **fields}) + "\n")


class WidgetTraffic:
    """Count the messages and bytes every widget sends to the browser.

    Wraps ``ipywidgets.Widget._send``, which every state sync and custom
    message of a widget goes through (anywidget's and ipympl's included), so
    it counts the same in every UELer version. The main canvas's frames are
    left out: ``run.Session`` already counts them as ``png_kb``.
    """

    def __init__(self, skip=(), widget_class=None):
        if widget_class is None:
            from ipywidgets import Widget as widget_class

        Widget = widget_class
        self.skip = [id(w) for w in skip]
        self.reset()
        original = Widget._send
        traffic = self

        def counting(widget, msg, buffers=None):
            if id(widget) not in traffic.skip:
                size = len(json.dumps(msg, default=str).encode())
                size += sum(memoryview(b).nbytes for b in (buffers or ()))
                traffic.messages += 1
                traffic.bytes += size
                name = type(widget).__name__
                traffic.by_widget[name] = traffic.by_widget.get(name, 0) + size
            return original(widget, msg, buffers)

        Widget._send = counting

    def reset(self):
        self.messages = 0
        self.bytes = 0
        self.by_widget = {}

    def record(self, rec):
        rec["widget_messages"] = self.messages
        rec["widget_kb"] = round(self.bytes / 1024, 1)
        rec["widget_kb_by_type"] = {k: round(v / 1024, 1) for k, v in sorted(self.by_widget.items(), key=lambda kv: -kv[1])[:5]}
        rec["to_browser_kb"] = round(rec.get("png_kb", 0) + self.bytes / 1024, 1)


#: Set by ``main``: the widget traffic counter of this run.
_TRAFFIC = None


#: Scenario keys, in the order they run.
SCENARIOS = ("load_table", "show_viewer", "lasso_select", "gallery_20", "gallery_100", "write_back")


def _scenario(s, name, results, action):
    """Run *action* inside ``Session.measure``; record its result, n/a or error."""
    import compat
    from run import rss_mb

    rec = {"rss_mb_before": rss_mb()}
    progress("start", name)
    if _TRAFFIC is not None:
        _TRAFFIC.reset()
    try:
        with s.measure(rec):
            t = time.perf_counter()
            detail = action()
            s.pump()
            rec["action_ms"] = round((time.perf_counter() - t) * 1000, 2)
        if isinstance(detail, dict):
            rec.update(detail)
        if _TRAFFIC is not None:
            _TRAFFIC.record(rec)
        rec["status"] = "ok"
    except compat.NotAvailable as exc:
        rec = {"status": "n/a", "reason": str(exc)}
    except Exception as exc:  # recorded, not raised: the other scenarios still run
        rec = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=6)}
    rec["rss_mb_after"] = rss_mb()
    results[name] = rec
    progress("end", name, status=rec["status"], wall_ms=rec.get("wall_ms"))
    return rec


def run_cell_scenarios(s, table_path, scratch):
    import compat

    v = s.viewer
    res = {}

    _scenario(s, "load_table", res, lambda: (compat.load_table(v, table_path), {"rows": compat.table_rows(v)})[1])
    if res["load_table"]["status"] != "ok":
        for name in SCENARIOS[1:]:
            res[name] = {"status": "skipped", "reason": "no cell table"}
        return res

    _scenario(s, "show_viewer", res, lambda: {"plugins": compat.show_viewer(v)})

    # Lasso: show the first mask layer, as a user must for the lasso to find cells.
    boxes = compat.mask_checkboxes(v)
    if boxes:
        s.set_trait(next(iter(boxes.values())), True)
    w, h = v.width, v.height
    x0, x1, y0, y1 = 0.25 * w, 0.75 * w, 0.25 * h, 0.75 * h
    loop = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    _scenario(s, "lasso_select", res, lambda: {"selected": compat.lasso(v, loop)})
    try:
        compat.clear_selection(v)
        s.pump()
    except compat.NotAvailable:
        pass

    # Gallery: cells of the FOV on screen, the order the table holds them.
    table = v.cell_table
    fov = v.ui_component.image_selector.value
    rows = list(table.index[table[compat.fov_column(v)] == fov][:500])
    for n in (20, 100):
        _scenario(s, f"gallery_{n}", res, lambda n=n: {"cells_sent": len(rows), "tiles": n, "gallery_renders": compat.gallery(v, rows, n)})

    out = Path(scratch) / "write_back.h5ad"
    _scenario(s, "write_back", res, lambda: (compat.write_back(v, out), {"file_mb": round(out.stat().st_size / 2**20, 1)})[1])
    return res


def to_markdown(result):
    env = result["environment"]
    lines = [
        f"# UELer cell-table benchmark — {result['dataset_label']} ({result['table_format']})",
        "",
        f"{env['platform']} · {env['cpu_count']} CPUs · {env['ram_gb']} GB RAM · Python {env['python']} · UELer {result.get('ueler_ref') or env['ueler_commit']}",
        f"Storage: {env['data_storage']}",
        "",
        f"Viewer construction {result['construct_ms']:.0f} ms · peak RSS {result['peak_rss_mb']} MB",
        "",
        "| Scenario | Status | Wall ms | Renders | PNG frames | KB to the browser | RSS before → after (MB) | Detail |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in SCENARIOS:
        r = result["scenarios"].get(name, {})
        if r.get("status") != "ok":
            lines.append(f"| {name} | {r.get('status')} | – | – | – | – | – | {r.get('reason') or r.get('error', '')} |")
            continue
        detail = ", ".join(f"{k} {r[k]}" for k in ("rows", "plugins", "selected", "cells_sent", "tiles", "gallery_renders", "file_mb") if k in r)
        lines.append(f"| {name} | ok | {r['wall_ms']:.0f} | {r['renders']} | {r['png_frames']} | {r.get('to_browser_kb', '–')} | {r['rss_mb_before']} → {r['rss_mb_after']} | {detail} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Benchmark UELer's cell-table operations headless.")
    p.add_argument("--data", required=True, help="dataset root from synth.py (images/, masks/, cell_table.*)")
    p.add_argument("--table-format", choices=["csv", "parquet", "h5ad"], default="csv")
    p.add_argument("--label", help="label for the report (default: data folder name)")
    p.add_argument("--out", help="write JSON here; a .md report is written next to it")
    p.add_argument("--ueler-src", help="import ueler from this checkout instead of this repository")
    p.add_argument("--ueler-ref", help="label for --ueler-src in the report")
    p.add_argument("--dpr", type=float, default=1.0)
    p.add_argument("--progress", help="append one JSON line per step start/end here (used by scale.py)")
    a = p.parse_args(argv)
    global _PROGRESS, _TRAFFIC
    _PROGRESS = a.progress

    import run  # puts this repository on sys.path

    if a.ueler_src:
        sys.path.insert(0, str(Path(a.ueler_src).resolve()))

    data = Path(a.data)
    table_path = data / f"cell_table.{a.table_format}"
    if not table_path.exists():
        p.error(f"{table_path} does not exist (run synth.py; parquet and h5ad need pyarrow and anndata)")
    images = data / "images"
    masks = str(data / "masks") if (data / "masks").is_dir() else None
    spec_file = data / "dataset.json"

    with tempfile.TemporaryDirectory() as settings, tempfile.TemporaryDirectory() as scratch:
        rss0 = run.rss_mb()
        progress("start", "construct")
        s = run.Session(str(images), masks=masks, settings=settings, dpr=a.dpr)
        progress("end", "construct", status="ok", wall_ms=round(s.construct_ms, 1))
        _TRAFFIC = WidgetTraffic(skip=[s.viewer.image_display.fig.canvas])
        scenarios = run_cell_scenarios(s, table_path, scratch)
        result = {
            "dataset_label": a.label or data.name,
            "table_format": a.table_format,
            "dataset": json.loads(spec_file.read_text()) if spec_file.exists() else str(data),
            "environment": run.environment(str(images)),
            "ueler_ref": a.ueler_ref,
            "construct_ms": round(s.construct_ms, 1),
            "rss_mb_start": rss0,
            "peak_rss_mb": run.peak_rss_mb(),
            "scenarios": scenarios,
        }
    md = to_markdown(result)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str))
        out.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
