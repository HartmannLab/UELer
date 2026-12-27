"""Cold and warm cache timings of UELer on a BioImage Archive study.

A study streamed from the BioImage Archive is fetched on first use: each FOV's
channels and masks are range-read from the remote archive into a local cache
(``<workspace>/cache``) and read from there afterwards. This script times the
same interactions as ``run.py`` twice on the same study:

- **cold**: the workspace is emptied first, so every first read goes over the
  network;
- **warm**: a new process on the same workspace, with the downloaded files kept
  and the saved viewer settings removed, so both passes start on the same FOV and
  channels. Images and masks come from the local disk cache; the study's file
  listing and each FOV zip's index are still read from the archive at start.

Each pass is a separate Python process. ``--runs`` cold/warm pairs are run,
interleaved, and the report gives the median of each operation per pass. Run it
on Binder (``binder_benchmark.ipynb``) and on another machine, then put the
results side by side with ``--report``::

    python tools/benchmark/bia_run.py --out bia_binder --setup "mybinder.org"
    python tools/benchmark/bia_run.py --out bia_local --setup "laptop"
    python tools/benchmark/bia_run.py --report bia_binder bia_local --out bia_compare

Times are kernel times (``run.py``'s headless harness); the browser adds the
network transfer of each frame, which ``remote_kit.LinkProbe`` measures.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: The study and layout of ``script/run_ueler_binder.ipynb``.
SOURCE = "S-BIAD2557"
DESCRIPTOR = {
    "mode": "folder",
    "fov_container": "zip",
    "base": "Files/spatial_murine_iCCAvsHCC/image_data",
    "mask_dir": "Files/spatial_murine_iCCAvsHCC/segmentation/cleaned_mask",
    "mask_glob": "{fov}_*.tiff",
    "cell_table": "Files/spatial_murine_iCCAvsHCC/cell_table/pCSL005_cell_table.parquet",
}

#: Reported operations, in report order: run.py's (via imgsize.summarise) plus the BIA-specific ones.
OPERATIONS = [
    ("open_ms", "Open the viewer, to the first image"),
    ("add_first_ms", "Show the first channel"),
    ("add_channel_ms", "Add a channel"),
    ("pan_first_ms", "Pan, first step"),
    ("pan_step_ms", "Pan, one step"),
    ("pan_release_ms", "Pan, release to sharp image"),
    ("zoom_ms", "Zoom to a rectangle"),
    ("mask_on_ms", "Show mask outlines"),
    ("pan_masks_step_ms", "Pan with mask outlines, one step"),
    ("fov_first_ms", "Switch FOV, first visit in the session"),
    ("fov_again_ms", "Switch FOV, visited before in the session"),
    ("cell_table_ms", "Attach the cell table"),
]
PASSES = ("cold", "warm")


def cache_mb(workspace):
    root = Path(workspace) / "cache"
    if not root.exists():
        return 0.0
    return round(sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 2**20, 1)


def on_binder():
    return any(k in os.environ for k in ("BINDER_SERVICE_HOST", "BINDER_LAUNCH_HOST", "BINDER_REQUEST"))


def summarise(scenarios, opened, cell_table_ms):
    from imgsize import summarise as base

    out = base(scenarios, opened)
    first = [a for a in scenarios.get("add_channel") or [] if a.get("channels_after") == 1]
    if first and first[0].get("latency_ms") is not None:
        out["add_first_ms"] = first[0]["latency_ms"]
    if cell_table_ms is not None:
        out["cell_table_ms"] = cell_table_ms
    return out


# ---------------------------------------------------------------------------
# One pass, in its own process
# ---------------------------------------------------------------------------
def run_pass(a):
    import run
    import ueler

    before = cache_mb(a.workspace)
    rss0 = run.rss_mb()
    descriptor = json.loads(Path(a.descriptor).read_text()) if a.descriptor else DESCRIPTOR

    def factory():
        return ueler.run_viewer_bia(a.source, descriptor=descriptor, local_dir=a.workspace, auto_display=False)

    s = run.Session(None, viewer_factory=factory)
    opened = {"construct_ms": round(s.construct_ms, 1), "first_frame_ms": round(s.first_frame_ms, 1)}
    scenarios = run.run_scenarios(s, None, a.repeats, a.shown)

    t = time.perf_counter()
    ueler.load_bia_cell_table(s.viewer, auto_display=False)
    cell_table_ms = round((time.perf_counter() - t) * 1000, 1)

    return {
        "pass": a.pass_name,
        "source": a.source,
        "fovs": list(s.viewer.ui_component.image_selector.options)[:3],
        "image_px": [s.viewer.width, s.viewer.height],
        "ops": summarise(scenarios, opened, cell_table_ms),
        "cache_mb_before": before,
        "cache_mb_after": cache_mb(a.workspace),
        "rss_mb_start": rss0,
        "peak_rss_mb": run.peak_rss_mb(),
        "scenarios": scenarios,
    }


def child_main(a):
    try:
        result = run_pass(a)
    except Exception as exc:  # a refused connection to the archive is common; report it, do not hide it
        result = {"pass": a.pass_name, "error": f"{type(exc).__name__}: {exc}"}
    Path(a.child_out).write_text(json.dumps(result, indent=2, default=str))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def median_ops(records):
    ops = {}
    for key, _label in OPERATIONS:
        values = [r["ops"][key] for r in records if r.get("ops", {}).get(key) is not None]
        if values:
            ops[key] = round(statistics.median(values), 1)
    return ops


def drive(a):
    import run

    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    workspace = Path(a.workspace or out / "workspace").resolve()
    runs = {p: [] for p in PASSES}
    for i in range(1, a.runs + 1):
        cold_failed = False
        for name in PASSES:
            if name == "warm" and cold_failed:
                # The cache is only partly filled: this would not be a warm pass.
                runs[name].append({"pass": name, "error": "skipped: the cold pass of this run failed"})
                continue
            target = raw / f"{name}_{i}.json"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--child-out", str(target), "--pass-name", name,
                   "--workspace", str(workspace), "--source", a.source, "--repeats", str(a.repeats), "--shown", str(a.shown or 0)]
            if a.descriptor:
                cmd += ["--descriptor", a.descriptor]
            for attempt in range(a.retries + 1):
                # A cold pass that failed half-way left part of the study cached:
                # start every attempt from an empty workspace.
                if name == "cold" and workspace.exists():
                    shutil.rmtree(workspace)
                if name == "warm":
                    # The viewer saves its widgets (FOV, channels) in the workspace and
                    # restores them at start: without this the warm pass would open on
                    # the FOV the cold pass ended on, and its first FOV switch would
                    # change nothing. Only the downloaded files are kept.
                    shutil.rmtree(workspace / ".UELer", ignore_errors=True)
                target.unlink(missing_ok=True)
                print(f"run {i}/{a.runs}, {name} cache" + (f", attempt {attempt + 1}" if attempt else "") + " …", flush=True)
                t = time.perf_counter()
                with (raw / f"{name}_{i}.log").open("a") as log:
                    subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT)
                rec = json.loads(target.read_text()) if target.exists() else {"pass": name, "error": f"no result written; see raw/{name}_{i}.log"}
                rec["wall_s"] = round(time.perf_counter() - t, 1)
                rec["attempts"] = attempt + 1
                if not rec.get("error"):
                    break
                print(f"  failed: {rec['error'][:300]}", flush=True)
                if attempt < a.retries:
                    print(f"  retrying in {a.retry_wait_s} s", flush=True)
                    time.sleep(a.retry_wait_s)
            if name == "warm" and not rec.get("error") and rec["cache_mb_after"] > rec["cache_mb_before"]:
                # A warm pass that downloads shows the cold pass missed files (a fetch that
                # failed while the viewer carried on): neither pass of this run is clean.
                fetched = rec["cache_mb_after"] - rec["cache_mb_before"]
                rec = {"pass": name, "error": f"incomplete cache: the warm pass fetched {fetched:.1f} MB, so the cold pass missed files"}
                runs["cold"][-1] = {"pass": "cold", "error": "missed files, found by the warm pass of this run"}
            runs[name].append(rec)
            cold_failed = name == "cold" and bool(rec.get("error"))
            if not rec.get("error"):
                ops = rec["ops"]
                print(f"  open {ops.get('open_ms')} ms, add a channel {ops.get('add_channel_ms')} ms, "
                      f"FOV first visit {ops.get('fov_first_ms')} ms, {rec['cache_mb_after'] - rec['cache_mb_before']:.1f} MB fetched, {rec['wall_s']} s", flush=True)
    ok = {p: [r for r in rs if not r.get("error")] for p, rs in runs.items()}
    result = {
        "setup": a.setup or ("mybinder.org" if on_binder() else "local"),
        "on_binder": on_binder(),
        "source": a.source,
        "settings": {"runs": a.runs, "repeats": a.repeats, "shown": a.shown},
        "environment": run.environment(str(workspace)),
        "image_px": next((r["image_px"] for rs in ok.values() for r in rs), None),
        "passes": {
            p: {
                "runs_ok": len(ok[p]),
                "runs_failed": len(runs[p]) - len(ok[p]),
                "retried": sum(r.get("attempts", 1) - 1 for r in runs[p]),
                "errors": [r["error"] for r in runs[p] if r.get("error")],
                "ops": median_ops(ok[p]),
                "fetched_mb": statistics.median([r["cache_mb_after"] - r["cache_mb_before"] for r in ok[p]]) if ok[p] else None,
                "peak_rss_mb": max((r["peak_rss_mb"] for r in ok[p]), default=None),
            }
            for p in PASSES
        },
    }
    (out / "bia_run.json").write_text(json.dumps(result, indent=2, default=str))
    md = to_markdown([result])
    (out / "bia_run.md").write_text(md)
    print(md)
    return result


def fmt(v):
    if v is None:
        return "–"
    return f"{v / 1000:,.2f} s" if v >= 1000 else f"{v:,.0f} ms"


def to_markdown(results):
    lines = [f"# UELer on a BioImage Archive study ({results[0]['source']}): cold and warm cache", ""]
    for r in results:
        env = r.get("environment") or {}
        st = r["settings"]
        px = r.get("image_px")
        if not px:
            lines.append(f"- **{r['setup']}**: no successful run")
            continue
        counts = []
        for name in PASSES:
            info = r["passes"][name]
            failed = f" ({info['runs_failed']} failed)" if info["runs_failed"] else ""
            counts.append(f"{name}: {info['runs_ok']} runs{failed}")
        modified = " (modified)" if env.get("ueler_dirty") else ""
        lines.append(
            f"- **{r['setup']}**: {env.get('platform')} · {env.get('cpu_count')} CPUs · {env.get('ram_gb')} GB RAM · Python {env.get('python')} · "
            f"UELer {env.get('ueler_commit')}{modified} · {st['shown'] or 'all'} channels shown · images {px[0]} × {px[1]} px · {', '.join(counts)}"
        )
    lines += [
        "",
        "Kernel times, median of the runs. *Cold*: empty cache, every first read goes to the archive. *Warm*: a new process on the filled cache, every read from local disk. Pan steps are medians over the steps of each pan.",
        "",
        "| Operation | " + " | ".join(f"{r['setup']}, {p}" for r in results for p in PASSES) + " |",
        "| --- | " + " | ".join("---" for _ in results for _p in PASSES) + " |",
    ]
    for key, label in OPERATIONS:
        lines.append(f"| {label} | " + " | ".join(fmt(r["passes"][p]["ops"].get(key)) for r in results for p in PASSES) + " |")
    lines.append("| Fetched into the cache (MB) | " + " | ".join("–" if r["passes"][p]["fetched_mb"] is None else f"{r['passes'][p]['fetched_mb']:.1f}" for r in results for p in PASSES) + " |")
    lines.append("| Peak memory (MB) | " + " | ".join("–" if r["passes"][p]["peak_rss_mb"] is None else f"{r['passes'][p]['peak_rss_mb']:,.0f}" for r in results for p in PASSES) + " |")
    errors = [(r["setup"], p, e) for r in results for p in PASSES for e in r["passes"][p]["errors"]]
    if errors:
        lines += ["", "Failed runs:", ""] + [f"- {s}, {p}: {e}" for s, p, e in errors]
    return "\n".join(lines) + "\n"


def report(dirs, out):
    results = [json.loads((Path(d) / "bia_run.json").read_text()) for d in dirs]
    md = to_markdown(results)
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "bia_compare.md").write_text(md)
    print(md)
    return md


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", help="results folder (bia_run.json, bia_run.md, raw/)")
    p.add_argument("--setup", help="label for this machine in the report (default: mybinder.org on Binder, else local)")
    p.add_argument("--source", default=SOURCE, help="BIA accession or base URL (default: the Binder demo study)")
    p.add_argument("--descriptor", help="layout descriptor JSON file (default: the Binder demo's)")
    p.add_argument("--workspace", help="study workspace, emptied before each cold pass (default: <out>/workspace)")
    p.add_argument("--runs", type=int, default=3, help="cold/warm pairs (default 3)")
    p.add_argument("--repeats", type=int, default=3, help="pans and zooms per pass (default 3)")
    p.add_argument("--shown", type=int, default=3, help="channels shown (default 3; 0 = all)")
    p.add_argument("--retries", type=int, default=3, help="attempts after a failed pass, e.g. when the archive refuses the connection (default 3)")
    p.add_argument("--retry-wait-s", type=int, default=60, help="pause before a retry (default 60)")
    p.add_argument("--report", nargs="+", metavar="DIR", help="run nothing; put the results in these folders side by side")
    p.add_argument("--child-out", help=argparse.SUPPRESS)
    p.add_argument("--pass-name", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.report:
        return report(a.report, a.out)
    if a.child_out:
        a.shown = a.shown or None
        return child_main(a)
    if not a.out:
        p.error("--out is required")
    a.shown = a.shown or None
    return drive(a)


if __name__ == "__main__":
    main()
