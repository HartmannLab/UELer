"""Before/after comparison of two UELer versions with the render benchmark.

Extracts the *before* version's ``ueler/`` package from a git ref (default: the
baseline 3c80506, the v0.5.1-era nightly) and runs ``run.py`` against it and against the
working tree, on the same datasets, display settings and machine. Runs are
interleaved (before, after, before, ...) so drift in machine load or
temperature affects both versions alike, and each number is the median over
``--runs`` separate processes.

The result is a Markdown table of the latency the user waits on per operation,
plus every raw run as JSON::

    python tools/benchmark/compare.py \\
        --data /tmp/ueler_bench/small /tmp/ueler_bench/medium \\
        --dpr 1 2 --runs 3 --out /tmp/ueler_bench/compare

``--suite cells`` runs ``cells.py`` instead: loading the cell table (per
``--table-format``), showing the viewer with it, a lasso, the Cell Gallery and
the AnnData write-back, with the median wall time and peak memory per version::

    python tools/benchmark/compare.py --suite cells \\
        --data /tmp/ueler_bench/S /tmp/ueler_bench/M --table-format csv h5ad \\
        --runs 3 --out /tmp/ueler_bench/compare_cells
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tarfile
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# (label, scenario key, how to pick the record from that scenario)
OPERATIONS = [
    ("Pan, one step (whole FOV in view)", "pan_full_view", None),
    ("Pan, one step (zoomed in 4×)", "pan_zoomed_4x", None),
    ("Pan, one step (mask outlines shown)", "pan_full_view_with_masks", None),
    ("Pan, sharp frame after letting go (whole FOV)", "pan_full_view", "release"),
    ("Zoom to a rectangle", "zoom_rectangle", None),
    ("Add a marker channel", "add_channel", "median_after_first"),
    ("Show mask outlines", "mask_overlay_on", None),
    ("Switch FOV (first visit)", "fov_switch_cold", None),
    ("Switch FOV while zoomed in (first visit)", "fov_switch_cold_while_zoomed", None),
    ("Switch FOV (visited before)", "fov_switch_warm", None),
]


def extract(ref, dest):
    """Write ``ueler/`` as of *ref* into *dest* (no worktree bookkeeping)."""
    dest.mkdir(parents=True, exist_ok=True)
    blob = subprocess.run(["git", "-C", str(REPO), "archive", ref, "ueler"], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        tar.extractall(dest)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", ref], check=True, capture_output=True, text=True).stdout.strip()
    return commit


def pick(scenarios, key, how):
    r = scenarios.get(key)
    if r is None:
        return None
    if how == "median_after_first":
        # Adding a channel to an existing selection: the k-th add for k ≥ 2,
        # each the first read of that channel. Median over the adds.
        adds = [a for a in r if a.get("channels_after", 0) >= 2] or r
        return {
            "latency_ms": statistics.median(a["latency_ms"] for a in adds if a.get("latency_ms") is not None),
            "frames_until_correct": statistics.median(a["frames_until_correct"] for a in adds if a.get("frames_until_correct") is not None),
            "kb_until_correct": statistics.median(a["kb_until_correct"] for a in adds if a.get("kb_until_correct") is not None),
        }
    if how == "release":
        # Only a pan that previews coarse frames sends a frame on release.
        if r.get("release_latency_ms") is None:
            return None
        return {"latency_ms": r["release_latency_ms"], "frames_until_correct": 1, "kb_until_correct": r["release_kb"]}
    return r


def summarise(runs):
    """Median over runs of latency, frames and KB until the correct image, per operation.

    Also the median time to open the viewer, its first frame and the process's
    peak memory, under the keys starting with ``_``.
    """
    out = {}
    for key in ("construct_ms", "first_frame_ms", "peak_rss_mb"):
        values = [run[key] for run in runs if run.get(key) is not None]
        if values:
            out[f"_{key}"] = round(statistics.median(values), 1)
    for label, key, how in OPERATIONS:
        recs = [pick(run["scenarios"], key, how) for run in runs]
        recs = [r for r in recs if r and r.get("latency_ms") is not None]
        if not recs:
            continue
        out[label] = {
            "latency_ms": round(statistics.median(r["latency_ms"] for r in recs), 1),
            "latency_ms_runs": [r["latency_ms"] for r in recs],
            "frames_until_correct": statistics.median(r["frames_until_correct"] for r in recs),
            "kb_until_correct": round(statistics.median(r["kb_until_correct"] for r in recs), 1),
        }
    return out


def shown_label(shown, n_channels):
    """'3 of 40 channels shown' / 'all 40 channels shown'."""
    if not shown or (n_channels and shown >= n_channels):
        return f"all {n_channels} channels shown" if n_channels else "all channels shown"
    return f"{shown} of {n_channels} channels shown" if n_channels else f"{shown} channels shown"


def dataset_label(data):
    spec = Path(data) / "dataset.json"
    if spec.exists():
        d = json.loads(spec.read_text())
        return f"{d['n_fovs']} FOVs, {d['size']}×{d['size']} px, {d['n_channels']} channels, {d['cells_per_fov']:,} cells/FOV"
    return Path(data).name


CELL_OPERATIONS = [
    ("Load the cell table", "load_table"),
    ("Show the viewer with the table (plugins built)", "show_viewer"),
    ("Lasso around the central quarter", "lasso_select"),
    ("Cell Gallery, 20 tiles", "gallery_20"),
    ("Cell Gallery, 100 tiles", "gallery_100"),
    ("Write the table back as h5ad", "write_back"),
]


def summarise_cells(runs):
    """Median wall time per cell-table operation over runs; n/a and errors counted."""
    out = {}
    for label, key in CELL_OPERATIONS:
        recs = [run["scenarios"].get(key, {}) for run in runs]
        ok = [r for r in recs if r.get("status") == "ok"]
        entry = {"ok": len(ok), "of": len(recs), "statuses": sorted({r.get("status") for r in recs})}
        if ok:
            entry["wall_ms"] = round(statistics.median(r["wall_ms"] for r in ok), 1)
            entry["wall_ms_runs"] = [r["wall_ms"] for r in ok]
            kb = [r["to_browser_kb"] for r in ok if r.get("to_browser_kb") is not None]
            if kb:
                entry["to_browser_kb"] = round(statistics.median(kb), 1)
        out[label] = entry
    peaks = [run["peak_rss_mb"] for run in runs if run.get("peak_rss_mb") is not None]
    out["_peak_rss_mb"] = statistics.median(peaks) if peaks else None
    return out


def cells_to_markdown(result):
    env = result["environment"]
    lines = [
        f"# UELer cell-table operations, before/after — {result['before']['ref']} vs working tree",
        "",
        f"{env['platform']} · {env['cpu_count']} CPUs · {env['ram_gb']} GB RAM · Python {env['python']} · pandas {env['packages'].get('pandas')} · anndata {env['packages'].get('anndata')}",
        f"Storage: {env['data_storage']}",
        f"Median of {result['runs']} runs per version, interleaved, one process per run. Wall time in the kernel; peak RSS is the process's peak over the whole run (viewer, table, plugins). KB to the browser: the main canvas's frames plus every other widget message.",
        "",
    ]
    link = result.get("link")
    if link:
        lines[-1:-1] = [f"Transfer = the KB sent at {link['mbit_s']:g} Mbit/s plus one round trip of {link['rtt_ms']:g} ms: what a remote user waits for on top of the kernel time.", ""]

    def cell(entry):
        if not entry or "wall_ms" not in entry:
            return "n/a" if entry and entry["statuses"] == ["n/a"] else "failed"
        note = "" if entry["ok"] == entry["of"] else f" ({entry['of'] - entry['ok']} of {entry['of']} failed)"
        return f"{entry['wall_ms']:.0f}{note}"

    for block in result["blocks"]:
        lines += [f"## {block['dataset']} · table as {block['table_format']}", ""]
        extra = " KB to the browser, before → after |" + (" Transfer (ms), before → after |" if link else "")
        lines += ["| Operation | Before (ms) | After (ms) | Change |" + extra, "| --- | --- | --- | --- |" + " --- |" * (2 if link else 1)]
        for label, _key in CELL_OPERATIONS:
            b, a = block["before"].get(label), block["after"].get(label)
            change = "—"
            if b and a and "wall_ms" in b and "wall_ms" in a and b["wall_ms"]:
                change = f"{(a['wall_ms'] - b['wall_ms']) / b['wall_ms'] * 100:+.0f} %"
            kb = [(e or {}).get("to_browser_kb") for e in (b, a)]
            row = f"| {label} | {cell(b)} | {cell(a)} | {change} | " + " → ".join("–" if k is None else f"{k:.0f}" for k in kb) + " |"
            if link:
                row += " " + " → ".join("–" if k is None else f"{transfer_ms(k, link):.0f}" for k in kb) + " |"
            lines.append(row)
        lines.append(f"| Peak memory (MB) | {block['before']['_peak_rss_mb']} | {block['after']['_peak_rss_mb']} | — | — |" + (" — |" if link else ""))
        lines.append("")
    return "\n".join(lines)


def transfer_ms(kb, link):
    """Time to send *kb* over *link* (``mbit_s``, ``rtt_ms``): one round trip plus the bytes at that rate."""
    return link["rtt_ms"] + kb * 1024 * 8 / (link["mbit_s"] * 1e6) * 1000


def to_markdown(result):
    env = result["environment"]
    lines = [
        f"# UELer before/after — {result['before']['ref']} vs working tree",
        "",
        f"{env['platform']} · {env['cpu_count']} CPUs · {env['ram_gb']} GB RAM · Python {env['python']} · matplotlib {env['packages'].get('matplotlib')} · ipympl {env['packages'].get('ipympl')}",
        f"Median of {result['runs']} runs per version, interleaved. Latency = kernel time from the user's input until the PNG showing the correct image is sent; network transfer and browser decode come on top.",
        "",
    ]
    for block in result["blocks"]:
        shown = f" · {block['shown']}" if block.get("shown") else ""
        lines += [f"## {block['dataset']}{shown} · canvas {block['display']}", ""]
        lines += ["| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |", "| --- | --- | --- | --- | --- | --- |"]
        for label, _key, _how in OPERATIONS:
            b, a = block["before"].get(label), block["after"].get(label)
            if not a:
                continue
            if not b:
                # e.g. the release frame of a pan, which only a coarse drag preview sends.
                lines.append(f"| {label} | — | {a['latency_ms']:.0f} | — | — → {a['frames_until_correct']:g} | — → {a['kb_until_correct']:.0f} |")
                continue
            change = (a["latency_ms"] - b["latency_ms"]) / b["latency_ms"] * 100
            lines.append(f"| {label} | {b['latency_ms']:.0f} | {a['latency_ms']:.0f} | {change:+.0f} % | {b['frames_until_correct']:g} → {a['frames_until_correct']:g} | {b['kb_until_correct']:.0f} → {a['kb_until_correct']:.0f} |")
        for label, key, unit in OPEN_ROWS:
            b, a = block["before"].get(key), block["after"].get(key)
            if a is None or b is None:
                continue
            change = f"{(a - b) / b * 100:+.0f} %" if b else "—"
            lines.append(f"| {label} | {b:.0f} {unit} | {a:.0f} {unit} | {change} | — | — |")
        lines.append("")
    if any(block.get("shown") for block in result["blocks"]):
        lines += sweep_markdown(result["blocks"])
    return "\n".join(lines)


#: Rows below the per-operation ones: (label, summary key, unit).
OPEN_ROWS = [
    ("Open the viewer (construction)", "_construct_ms", "ms"),
    ("First frame after opening", "_first_frame_ms", "ms"),
    ("Peak memory of the process", "_peak_rss_mb", "MB"),
]

#: Columns of the sweep table: (header, operation label or summary key).
SWEEP_COLUMNS = [
    ("Add a channel (ms)", "Add a marker channel"),
    ("Pan step (ms)", "Pan, one step (whole FOV in view)"),
    ("Switch FOV, first visit (ms)", "Switch FOV (first visit)"),
    ("Open the viewer (ms)", "_construct_ms"),
    ("Peak memory (MB)", "_peak_rss_mb"),
]


def sweep_markdown(blocks):
    """One row per dataset and channels shown, before → after, for a channel sweep."""
    def value(summary, key):
        v = summary.get(key)
        return v.get("latency_ms") if isinstance(v, dict) else v

    head = "| Dataset | Shown | " + " | ".join(h for h, _ in SWEEP_COLUMNS) + " |"
    lines = ["## Across datasets, before → after", "", head, "| --- | --- | " + " | ".join("---" for _ in SWEEP_COLUMNS) + " |"]
    for block in blocks:
        cells = []
        for _h, key in SWEEP_COLUMNS:
            b, a = value(block["before"], key), value(block["after"], key)
            cells.append("—" if a is None or b is None else f"{b:.0f} → {a:.0f}")
        lines.append(f"| {block['dataset']} | {block.get('shown', '')} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare UELer render latency before/after, with tools/benchmark/run.py.")
    p.add_argument("--data", nargs="+", required=True, help="dataset roots (synth.py layout)")
    p.add_argument("--suite", choices=["render", "cells"], default="render", help="render: run.py (default); cells: cells.py")
    p.add_argument("--table-format", nargs="+", default=["csv"], choices=["csv", "parquet", "h5ad"], help="cell table formats to load (--suite cells)")
    p.add_argument("--before", default="3c80506", help="git ref of the 'before' version (default: baseline 3c80506)")
    p.add_argument("--dpr", nargs="+", type=float, default=[2.0], help="device pixel ratios to test (2 = Retina)")
    p.add_argument("--canvas-px", type=int, help="square canvas edge in CSS px (default: the viewer's 600)")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--repeats", type=int, default=3, help="drag repeats within one run (passed to run.py)")
    p.add_argument("--frame-format", choices=["png", "jpeg", "webp"], help="frame format for both versions (passed to run.py; a version without the setting ignores it)")
    p.add_argument("--link", nargs=2, type=float, metavar=("MBIT_S", "RTT_MS"), help="--suite cells: add the transfer time over a link of this throughput and round trip (e.g. from remote_kit's LinkProbe)")
    p.add_argument("--shown", nargs="+", type=int, default=[0], help="channels shown, one block per value (0 = all; passed to run.py); adds a table across datasets")
    p.add_argument("--out", required=True, help="output folder")
    a = p.parse_args(argv)

    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    src = out / f"src_{a.before}"
    commit = extract(a.before, src)

    if a.suite == "cells":
        return _main_cells(a, out, raw, src, commit)

    blocks = []
    environment = None
    for data, dpr, shown in [(d, r, n) for d in a.data for r in a.dpr for n in a.shown]:
        runs = {"before": [], "after": []}
        for i in range(a.runs):
            for side in ("before", "after"):
                tag = f"{Path(data).name}_dpr{dpr:g}" + (f"_shown{shown}" if shown else "") + f"_{side}_{i}"
                cmd = [sys.executable, str(HERE / "run.py"), "--data", data, "--repeats", str(a.repeats), "--dpr", str(dpr), "--label", tag, "--out", str(raw / f"{tag}.json")]
                if shown:
                    cmd += ["--shown", str(shown)]
                if a.canvas_px:
                    cmd += ["--canvas-px", str(a.canvas_px)]
                if a.frame_format:
                    cmd += ["--frame-format", a.frame_format]
                if side == "before":
                    cmd += ["--ueler-src", str(src), "--ueler-ref", commit]
                print("running", tag, flush=True)
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                result = json.loads((raw / f"{tag}.json").read_text())
                environment = environment or result["environment"]
                runs[side].append(result)
        disp = runs["after"][0]["display"]
        spec = runs["after"][0].get("dataset")
        n_channels = spec.get("n_channels") if isinstance(spec, dict) else None
        blocks.append({
            "dataset": dataset_label(data),
            "shown": shown_label(shown, n_channels) if a.shown != [0] else None,
            "display": f"{disp['canvas_css_px'][0]} CSS px × {disp['device_pixel_ratio']:g} = {disp['canvas_device_px'][0]} px",
            "before": summarise(runs["before"]),
            "after": summarise(runs["after"]),
        })

    result = {"before": {"ref": a.before, "commit": commit}, "runs": a.runs, "environment": environment, "blocks": blocks}
    (out / "compare.json").write_text(json.dumps(result, indent=2))
    md = to_markdown(result)
    (out / "compare.md").write_text(md + "\n")
    print(md)


def _main_cells(a, out, raw, src, commit):
    blocks = []
    environment = None
    for data in a.data:
        for fmt in a.table_format:
            runs = {"before": [], "after": []}
            for i in range(a.runs):
                for side in ("before", "after"):
                    tag = f"{Path(data).name}_{fmt}_{side}_{i}"
                    cmd = [sys.executable, str(HERE / "cells.py"), "--data", data, "--table-format", fmt, "--label", tag, "--out", str(raw / f"{tag}.json")]
                    if side == "before":
                        cmd += ["--ueler-src", str(src), "--ueler-ref", commit]
                    print("running", tag, flush=True)
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                    result = json.loads((raw / f"{tag}.json").read_text())
                    environment = environment or result["environment"]
                    runs[side].append(result)
            blocks.append({"dataset": dataset_label(data), "table_format": fmt, "before": summarise_cells(runs["before"]), "after": summarise_cells(runs["after"])})
    result = {"suite": "cells", "before": {"ref": a.before, "commit": commit}, "runs": a.runs, "environment": environment, "blocks": blocks}
    if a.link:
        result["link"] = {"mbit_s": a.link[0], "rtt_ms": a.link[1]}
    (out / "compare_cells.json").write_text(json.dumps(result, indent=2))
    md = cells_to_markdown(result)
    (out / "compare_cells.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
