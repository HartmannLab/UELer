"""How large an image UELer handles: an image-size ladder at a fixed channel count.

Steps the image edge up (default 2048 to 32768 px, the last a whole-slide size)
at a fixed number of channels and FOVs, with the cell density held constant, and
runs ``run.py`` on each step for an older commit and the working tree,
interleaved, as ``compare.py`` does. Each step is run with a few channels shown
and with all of them shown (``--shown``).

Each run is a child process watched with ``scale.watch``: it is stopped at the
memory cap (``--mem-cap-gb``) or the time limit (``--timeout-s``). ``run.py
--progress`` writes each scenario as it finishes, so a stopped run keeps what it
measured. A run whose user-facing operation takes longer than ``--slow-s`` is
*too slow*. The interactive operations checked are opening the viewer (to the
first image), adding a channel, one pan step, the whole pan (press to the sharp
image after the release), zooming to a rectangle and switching the FOV.

A version that is stopped, or too slow, at one step is not run on the larger
steps of the same ``--shown`` setting: the largest size it handles is the last
step it finished within the limits.

Datasets are generated once into ``--root`` with ``synth.py`` and reused::

    python tools/benchmark/imgsize.py --root /tmp/ueler_bench/imgsize --out /tmp/ueler_bench/imgsize_out
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from scale import STOPPING, watch  # noqa: E402

#: Cells per megapixel of the 8192 × 8192 px large-image dataset (192 000 cells per FOV).
CELLS_PER_MPX = 192000 / (8192 * 8192 / 1e6)

#: (key in the summary, label) of the operations reported per step.
OPERATIONS = [
    ("open_ms", "Open the viewer, to the first image"),
    ("add_channel_ms", "Add a channel"),
    ("pan_first_ms", "Pan, first step"),
    ("pan_step_ms", "Pan, one step"),
    ("pan_release_ms", "Pan, release to sharp image"),
    ("pan_total_ms", "Pan, 10 steps, press to sharp image"),
    ("pan_masks_step_ms", "Pan with mask outlines, one step"),
    ("pan_masks_total_ms", "Pan with mask outlines, 10 steps, press to sharp image"),
    ("zoom_ms", "Zoom to a rectangle"),
    ("fov_first_ms", "Switch FOV, first visit"),
    ("fov_again_ms", "Switch FOV, visited before"),
    ("mask_on_ms", "Show mask outlines"),
]

#: Operations a user waits on; one over --slow-s makes the run too slow.
INTERACTIVE = ("open_ms", "add_channel_ms", "pan_first_ms", "pan_step_ms", "pan_release_ms", "pan_masks_step_ms", "zoom_ms", "fov_first_ms", "fov_again_ms", "mask_on_ms")


def cells_per_fov(size):
    return int(round(size * size / 1e6 * CELLS_PER_MPX))


def ensure_dataset(root, size, channels, n_fovs):
    """Generate the step's dataset once; reuse it when its ``dataset.json`` matches."""
    import synth

    cells = cells_per_fov(size)
    path = Path(root) / f"size{size}_{channels}ch_{n_fovs}fovs"
    spec_file = path / "dataset.json"
    want = dict(n_fovs=n_fovs, size=size, n_channels=channels, cells_per_fov=cells)
    if spec_file.exists():
        spec = json.loads(spec_file.read_text())
        if all(spec.get(k) == v for k, v in want.items()):
            return path, spec
    print(f"generating {path.name}", flush=True)
    return path, synth.generate(path, **want)


def summarise(scenarios, opened):
    """The reported operations (ms) from ``run.py`` scenarios, complete or partial."""
    out = {}
    if opened:
        out["open_ms"] = round(opened["construct_ms"] + opened["first_frame_ms"], 1)
    adds = [a for a in scenarios.get("add_channel") or [] if a.get("channels_after", 0) >= 2 and a.get("latency_ms") is not None]
    if adds:
        out["add_channel_ms"] = round(statistics.median(a["latency_ms"] for a in adds), 1)
    pan = scenarios.get("pan_full_view")
    if pan:
        out["pan_first_ms"] = pan.get("first_latency_ms")
        out["pan_step_ms"] = pan.get("latency_ms")
        out["pan_release_ms"] = pan.get("release_latency_ms")
        out["pan_total_ms"] = pan.get("wall_ms")
    pan = scenarios.get("pan_full_view_with_masks")
    if pan:
        out["pan_masks_step_ms"] = pan.get("latency_ms")
        out["pan_masks_total_ms"] = pan.get("wall_ms")
    for key, name in (("zoom_ms", "zoom_rectangle"), ("fov_first_ms", "fov_switch_cold"), ("fov_again_ms", "fov_switch_warm"), ("mask_on_ms", "mask_overlay_on")):
        r = scenarios.get(name)
        if r:
            out[key] = r.get("latency_ms")
    return {k: v for k, v in out.items() if v is not None}


def read_progress(path):
    scenarios, opened = {}, None
    if path.exists():
        for line in path.read_text().splitlines():
            ev = json.loads(line)
            if ev["step"] == "open":
                opened = ev["record"]
            else:
                scenarios[ev["step"]] = ev["record"]
    return scenarios, opened


def read_run(raw, tag):
    """The scenarios and opening record of one finished or stopped run.

    The full ``run.py`` output keeps each input's latency, so the summary is
    taken again from it (a report made by an older version of this script can
    be rebuilt with new columns); a stopped run has only its progress lines.
    """
    out = raw / f"{tag}.json"
    if out.exists():
        import run

        full = json.loads(out.read_text())
        scenarios = full.get("scenarios", {})
        for rec in scenarios.values():
            for r in rec if isinstance(rec, list) else [rec]:
                if isinstance(r, dict) and r.get("inputs"):
                    run.summarise_latency(r)
        return scenarios, {k: full[k] for k in ("construct_ms", "first_frame_ms") if k in full} or None
    return read_progress(raw / f"{tag}.progress.jsonl")


def rebuild(out, slow_s):
    """Recompute the operations of an earlier ladder from its raw runs; outcomes and memory stay."""
    out = Path(out)
    result = json.loads((out / "imgsize.json").read_text())
    for step in result["steps"]:
        for key, rec in step["runs"].items():
            side, shown = key.split("_shown")
            runs = []
            for i in range(rec["runs"]):
                scenarios, opened = read_run(out / "raw", f"size{step['size']}_shown{shown}_{side}_{i}")
                runs.append({"outcome": "ok", "peak_rss_mb": rec["peak_rss_mb"], "ops": summarise(scenarios, opened)})
            rec["ops"] = median_runs(runs)["ops"]
            slow = [k for k in INTERACTIVE if (rec["ops"].get(k) or 0) > slow_s * 1000]
            rec.pop("too_slow", None)
            if slow:
                rec["too_slow"] = slow
            if rec["outcome"] in ("ok", "too slow"):
                rec["outcome"] = "too slow" if slow else "ok"
    (out / "imgsize.json").write_text(json.dumps(result, indent=2))
    md = to_markdown(result)
    (out / "imgsize.md").write_text(md)
    return md


def run_one(side, data, shown, src, commit, raw, tag, a):
    out = raw / f"{tag}.json"
    prog = raw / f"{tag}.progress.jsonl"
    out.unlink(missing_ok=True)
    prog.unlink(missing_ok=True)
    cmd = [sys.executable, str(HERE / "run.py"), "--data", str(data), "--repeats", str(a.repeats), "--dpr", str(a.dpr), "--label", tag, "--out", str(out), "--progress", str(prog)]
    if shown:
        cmd += ["--shown", str(shown)]
    if side == "before":
        cmd += ["--ueler-src", str(src), "--ueler-ref", commit]
    print("running", tag, flush=True)
    outcome, polled_peak, seconds, stderr = watch(cmd, mem_cap_mb=a.mem_cap_gb * 1024, timeout_s=a.timeout_s, poll_s=a.poll_s)
    scenarios, opened = read_progress(prog)
    rec = {"outcome": outcome, "seconds": seconds, "peak_rss_mb": polled_peak}
    if out.exists():
        full = json.loads(out.read_text())
        rec["peak_rss_mb"] = max(polled_peak, full.get("peak_rss_mb") or 0)
        rec["environment"] = full["environment"]
    rec["ops"] = summarise(scenarios, opened)
    if outcome != "ok":
        done = ["open"] * bool(opened) + list(scenarios)
        rec["stopped_after"] = done[-1] if done else None
        rec["stderr_tail"] = stderr
    slow = [k for k in INTERACTIVE if (rec["ops"].get(k) or 0) > a.slow_s * 1000]
    if slow:
        rec["too_slow"] = slow
        if outcome == "ok":
            rec["outcome"] = "too slow"
    return rec


def median_runs(runs):
    """One record per step and version: the median of each operation over the runs."""
    out = {"outcome": runs[-1]["outcome"], "runs": len(runs), "peak_rss_mb": round(statistics.median(r["peak_rss_mb"] for r in runs), 1)}
    for r in runs:  # the worst outcome of the runs stands for the step
        if r["outcome"] in STOPPING or (r["outcome"] == "too slow" and out["outcome"] == "ok"):
            out["outcome"] = r["outcome"]
    ops = {}
    for key, _label in OPERATIONS:
        values = [r["ops"][key] for r in runs if r["ops"].get(key) is not None]
        if values:
            ops[key] = round(statistics.median(values), 1)
    out["ops"] = ops
    for extra in ("too_slow", "stopped_after"):
        found = [r[extra] for r in runs if r.get(extra)]
        if found:
            out[extra] = found[-1]
    return out


def to_markdown(result):
    a = result["settings"]
    env = result.get("environment") or {}
    lines = [
        f"# UELer image size — {result['before']['ref']} vs working tree",
        "",
        f"{env.get('platform')} · {env.get('cpu_count')} CPUs · {env.get('ram_gb')} GB RAM · Python {env.get('python')} · storage {env.get('data_storage')}",
        f"{a['fovs']} FOVs per step, {a['channels']} channels, {CELLS_PER_MPX:,.0f} cells per megapixel. Memory cap {a['mem_cap_gb']} GB, time limit {a['timeout_s']:.0f} s per run, *too slow* above {a['slow_s']:.0f} s per interactive operation. "
        f"Kernel times in ms, median of the runs (pan: {a['repeats']} pan(s) of 10 steps per run). Bold: slower than the limit.",
    ]
    for shown in a["shown"]:
        lines += ["", f"## {'all' if not shown else shown} of {a['channels']} channels shown", ""]
        lines += ["| Image edge (px) | Version | Outcome | Runs | " + " | ".join(label for _k, label in OPERATIONS) + " | Peak memory (GB) |"]
        lines += ["| --- | --- | --- | --- | " + " | ".join("---" for _ in OPERATIONS) + " | --- |"]
        for step in result["steps"]:
            for side in ("before", "after"):
                rec = step["runs"].get(f"{side}_shown{shown}")
                if rec is None:
                    lines.append(f"| {step['size']:,} | {side} | not run (stopped at a smaller size) | | " + " | ".join("" for _ in OPERATIONS) + " | |")
                    continue
                cells = []
                for key, _label in OPERATIONS:
                    v = rec["ops"].get(key)
                    if v is None:
                        cells.append("–")
                    else:
                        text = f"{v:,.0f}"
                        cells.append(f"**{text}**" if key in rec.get("too_slow", ()) else text)
                outcome = rec["outcome"] + (f" (after {rec['stopped_after']})" if rec.get("stopped_after") else "")
                lines.append(f"| {step['size']:,} | {side} | {outcome} | {rec['runs']} | " + " | ".join(cells) + f" | {rec['peak_rss_mb'] / 1024:.2f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    from compare import extract

    p = argparse.ArgumentParser(description="How large an image UELer handles: an image-size ladder at a fixed channel count.")
    p.add_argument("--root", required=True, help="folder for the generated datasets (reused across runs)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--before", default="3c80506", help="git ref of the older version (default: baseline 3c80506)")
    p.add_argument("--sizes", nargs="+", type=int, default=[2048, 4096, 8192, 16384, 32768], help="image edges of the ladder, px")
    p.add_argument("--channels", type=int, default=10)
    p.add_argument("--fovs", type=int, default=3, help="FOVs per step (3: the FOV switches need them)")
    p.add_argument("--shown", nargs="+", type=int, default=[3, 0], help="channels shown, one series per value (0 = all)")
    p.add_argument("--runs", type=int, default=3, help="runs per step and version")
    p.add_argument("--runs-from", type=int, default=16384, help="from this image edge on, one run per step and version (each takes minutes)")
    p.add_argument("--repeats", type=int, default=1, help="pans per run (run.py --repeats)")
    p.add_argument("--dpr", type=float, default=1.0)
    p.add_argument("--mem-cap-gb", type=float, default=12.0, help="stop a run above this RSS (default 12 GB)")
    p.add_argument("--timeout-s", type=float, default=1800.0, help="stop a run after this long (default 30 min)")
    p.add_argument("--slow-s", type=float, default=10.0, help="an interactive operation over this marks the run too slow (default 10 s)")
    p.add_argument("--poll-s", type=float, default=0.2)
    p.add_argument("--report-only", action="store_true", help="run nothing: rebuild imgsize.json and imgsize.md in --out from its raw runs")
    a = p.parse_args(argv)
    if a.report_only:
        print(rebuild(a.out, a.slow_s))
        return

    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    src = out / f"src_{a.before}"
    commit = extract(a.before, src)

    stopped = set()  # (side, shown) pairs not run on larger sizes
    steps, environment = [], None
    result = {"before": {"ref": a.before, "commit": commit}, "settings": {k: v for k, v in vars(a).items() if k not in ("root", "out")}, "environment": None, "steps": steps}
    for size in sorted(a.sizes):
        data, spec = ensure_dataset(a.root, size, a.channels, a.fovs)
        step = {"size": size, "dataset": spec, "runs": {}}
        steps.append(step)
        n_runs = 1 if size >= a.runs_from else a.runs
        for shown in a.shown:
            per_side = {"before": [], "after": []}
            for i in range(n_runs):
                for side in ("before", "after"):
                    if (side, shown) in stopped:
                        continue
                    rec = run_one(side, data, shown, src, commit, raw, f"size{size}_shown{shown}_{side}_{i}", a)
                    environment = environment or rec.pop("environment", None)
                    rec.pop("environment", None)
                    per_side[side].append(rec)
                    if rec["outcome"] in STOPPING:
                        stopped.add((side, shown))  # the remaining runs of this step would stop the same way
            for side, runs in per_side.items():
                if runs:
                    rec = median_runs(runs)
                    step["runs"][f"{side}_shown{shown}"] = rec
                    if rec["outcome"] != "ok":
                        stopped.add((side, shown))
        result["environment"] = environment
        # Written after every step, so a long ladder can be read while it runs.
        (out / "imgsize.json").write_text(json.dumps(result, indent=2))
        (out / "imgsize.md").write_text(to_markdown(result))
        if len(stopped) >= 2 * len(a.shown):
            break
    for size in sorted(a.sizes):  # sizes neither version reached stay in the table
        if not any(st["size"] == size for st in steps):
            steps.append({"size": size, "dataset": None, "runs": {}})
    (out / "imgsize.json").write_text(json.dumps(result, indent=2))
    md = to_markdown(result)
    (out / "imgsize.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
