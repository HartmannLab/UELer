"""Find where UELer stops coping: a size ladder under a memory cap and a time limit.

Steps up the dataset size, FOVs and cells together, and runs ``cells.py`` on
each step for an older commit and the working tree (interleaved, as
``compare.py`` does). Each run is a child process watched from here:

* its memory (RSS, polled every ``--poll-s``) is checked against
  ``--mem-cap-gb``, and the run is stopped when it crosses it. Polling rather
  than ``setrlimit``, because macOS does not enforce address-space limits;
* it is stopped after ``--timeout-s``;
* an operation slower than ``--slow-s`` marks the step *too slow* but the run
  continues, so the step still has all its timings.

Per step and version the outcome is one of ``ok``, ``too slow``, ``over memory
cap``, ``timed out`` or ``crashed``, with the step the run was in when it was
stopped (``cells.py --progress``). A version that is stopped is not run on the
larger steps; ``too slow`` does not stop it.

Datasets are generated once into ``--root`` with ``synth.py`` and reused::

    python tools/benchmark/scale.py --root /tmp/ueler_bench/scale --out /tmp/ueler_bench/scale_out

The default ladder is 125, 250, 500, 1 000 and 2 000 FOVs at 2 000 cells each
(250 000 to 4 000 000 cells), images 256 × 256 px with 6 channels, so the
largest step stays near a gigabyte on disk.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: Operations from cells.py in the order they run, with their report labels.
OPERATIONS = [
    ("construct", "Open the dataset"),
    ("load_table", "Load the cell table"),
    ("show_viewer", "Show the viewer (plugins)"),
    ("lasso_select", "Lasso"),
    ("gallery_20", "Gallery, 20 tiles"),
    ("gallery_100", "Gallery, 100 tiles"),
    ("write_back", "Write back as h5ad"),
]

STOPPING = {"over memory cap", "timed out", "crashed"}


def ensure_dataset(root, n_fovs, cells_per_fov, size, channels):
    """Generate the step's dataset once; reuse it when its ``dataset.json`` matches."""
    import synth

    path = Path(root) / f"fovs{n_fovs}_cells{cells_per_fov}_{size}px_{channels}ch"
    spec_file = path / "dataset.json"
    want = dict(n_fovs=n_fovs, size=size, n_channels=channels, cells_per_fov=cells_per_fov)
    if spec_file.exists():
        spec = json.loads(spec_file.read_text())
        if all(spec.get(k) == v for k, v in want.items()):
            return path, spec
    print(f"generating {path.name}", flush=True)
    spec = synth.generate(path, **want)
    return path, spec


def watch(cmd, *, mem_cap_mb, timeout_s, poll_s):
    """Run *cmd*; stop it at the memory cap or the time limit. Returns (outcome, peak MB, seconds)."""
    import psutil

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    ps = psutil.Process(proc.pid)
    peak = 0.0
    outcome = None
    while proc.poll() is None:
        try:
            rss = ps.memory_info().rss / 2**20
        except psutil.Error:
            break
        peak = max(peak, rss)
        if rss > mem_cap_mb:
            outcome = "over memory cap"
        elif time.perf_counter() - t0 > timeout_s:
            outcome = "timed out"
        if outcome:
            proc.kill()
            proc.wait()
            break
        time.sleep(poll_s)
    # The child can exit between two polls (psutil then raises): collect its
    # exit code either way, or a clean exit would read as a missing code.
    proc.wait()
    stderr = ""
    if proc.stderr:
        stderr = proc.stderr.read()
        proc.stderr.close()
    if outcome is None and proc.returncode != 0:
        # Killed by the OS for memory (SIGKILL) counts as memory, anything else as a crash.
        outcome = "over memory cap" if proc.returncode in (-9, 137) else "crashed"
    return outcome or "ok", round(peak, 1), round(time.perf_counter() - t0, 1), stderr[-2000:]


def read_progress(path):
    steps, last_started = {}, None
    if path.exists():
        for line in path.read_text().splitlines():
            ev = json.loads(line)
            if ev["event"] == "start":
                last_started = ev["step"]
            else:
                steps[ev["step"]] = {"status": ev.get("status"), "wall_ms": ev.get("wall_ms")}
                if last_started == ev["step"]:
                    last_started = None
    return steps, last_started


def run_step(side, data, fmt, src, commit, raw, tag, a):
    out = raw / f"{tag}.json"
    prog = raw / f"{tag}.progress.jsonl"
    prog.unlink(missing_ok=True)
    cmd = [sys.executable, str(HERE / "cells.py"), "--data", str(data), "--table-format", fmt, "--label", tag, "--out", str(out), "--progress", str(prog)]
    if side == "before":
        cmd += ["--ueler-src", str(src), "--ueler-ref", commit]
    print("running", tag, flush=True)
    outcome, polled_peak, seconds, stderr = watch(cmd, mem_cap_mb=a.mem_cap_gb * 1024, timeout_s=a.timeout_s, poll_s=a.poll_s)
    steps, stopped_in = read_progress(prog)
    rec = {"outcome": outcome, "seconds": seconds, "peak_rss_mb": polled_peak, "steps": steps}
    if outcome != "ok":
        rec["stopped_in"] = stopped_in
        rec["stderr_tail"] = stderr
    if out.exists():
        full = json.loads(out.read_text())
        rec["peak_rss_mb"] = max(polled_peak, full.get("peak_rss_mb") or 0)
        rec["environment"] = full["environment"]
        for name, r in full["scenarios"].items():
            if r.get("status") not in (None, "ok"):
                rec["steps"].setdefault(name, {})["status"] = r["status"]
    slow = [name for name, r in rec["steps"].items() if (r.get("wall_ms") or 0) > a.slow_s * 1000]
    if slow:
        rec["too_slow"] = slow
        if outcome == "ok":
            rec["outcome"] = "too slow"
    return rec


def to_markdown(result):
    a = result["settings"]
    env = result.get("environment") or {}
    lines = [
        f"# UELer scaling — {result['before']['ref']} vs working tree",
        "",
        f"{env.get('platform')} · {env.get('cpu_count')} CPUs · {env.get('ram_gb')} GB RAM · Python {env.get('python')} · storage {env.get('data_storage')}",
        f"Memory cap {a['mem_cap_gb']} GB, time limit {a['timeout_s']} s per run, *too slow* above {a['slow_s']} s per operation. Table loaded as {a['table_format']}. One run per step and version.",
        "",
        "| Step | Version | Outcome | " + " | ".join(label + " (s)" for _k, label in OPERATIONS) + " | Peak memory (GB) |",
        "| --- | --- | --- | " + " | ".join("---" for _ in OPERATIONS) + " | --- |",
    ]
    for step in result["steps"]:
        for side in ("before", "after"):
            rec = step.get(side)
            if rec is None:
                lines.append(f"| {step['label']} | {side} | not run (stopped at a smaller step) | " + " | ".join("" for _ in OPERATIONS) + " | |")
                continue
            cells = []
            for key, _label in OPERATIONS:
                r = rec["steps"].get(key, {})
                if r.get("wall_ms") is not None:
                    value = f"{r['wall_ms'] / 1000:.1f}"
                    cells.append(f"**{value}**" if key in rec.get("too_slow", ()) else value)
                elif rec.get("stopped_in") == key:
                    cells.append("stopped here")
                else:
                    cells.append(r.get("status") or "")
            outcome = rec["outcome"]
            lines.append(f"| {step['label']} | {side} | {outcome} | " + " | ".join(cells) + f" | {rec['peak_rss_mb'] / 1024:.2f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    from compare import extract

    p = argparse.ArgumentParser(description="Find where UELer stops coping: a size ladder under a memory cap and a time limit.")
    p.add_argument("--root", required=True, help="folder for the generated datasets (reused across runs)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--before", default="3c80506", help="git ref of the older version (default: baseline 3c80506)")
    p.add_argument("--fovs", nargs="+", type=int, default=[125, 250, 500, 1000, 2000], help="FOV counts of the ladder")
    p.add_argument("--cells-per-fov", type=int, default=2000)
    p.add_argument("--size", type=int, default=256, help="image edge in px")
    p.add_argument("--channels", type=int, default=6)
    p.add_argument("--table-format", choices=["csv", "parquet", "h5ad"], default="csv")
    p.add_argument("--mem-cap-gb", type=float, default=12.0, help="stop a run above this RSS (default 12 GB)")
    p.add_argument("--timeout-s", type=float, default=1800.0, help="stop a run after this long (default 30 min)")
    p.add_argument("--slow-s", type=float, default=10.0, help="an operation over this marks the step too slow (default 10 s)")
    p.add_argument("--poll-s", type=float, default=0.2)
    a = p.parse_args(argv)

    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    src = out / f"src_{a.before}"
    commit = extract(a.before, src)

    stopped = set()
    steps = []
    environment = None
    for n_fovs in sorted(a.fovs):
        data, spec = ensure_dataset(a.root, n_fovs, a.cells_per_fov, a.size, a.channels)
        step = {"label": f"{n_fovs:,} FOVs, {spec['total_cells']:,} cells", "dataset": spec}
        for side in ("before", "after"):
            if side in stopped:
                continue
            rec = run_step(side, data, a.table_format, src, commit, raw, f"fovs{n_fovs}_{side}", a)
            environment = environment or rec.pop("environment", None)
            rec.pop("environment", None)
            step[side] = rec
            if rec["outcome"] in STOPPING:
                stopped.add(side)
        steps.append(step)
        if stopped >= {"before", "after"}:
            break
    # Larger steps neither version reached: listed, so the table shows the whole ladder.
    for n_fovs in sorted(a.fovs):
        if not any(st["dataset"]["n_fovs"] == n_fovs for st in steps):
            steps.append({"label": f"{n_fovs:,} FOVs, {n_fovs * a.cells_per_fov:,} cells", "dataset": {"n_fovs": n_fovs}})

    result = {"before": {"ref": a.before, "commit": commit}, "settings": {k: v for k, v in vars(a).items() if k not in ("root", "out")}, "environment": environment, "steps": steps}
    (out / "scale.json").write_text(json.dumps(result, indent=2))
    md = to_markdown(result)
    (out / "scale.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
