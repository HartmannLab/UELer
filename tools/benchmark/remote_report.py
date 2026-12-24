"""Before/after table from remote sessions saved by ``remote_kit.save``.

Reads every ``*.json`` session in a folder, groups them by setup (the words
given to ``save``) and version, and reports per browser-side measure the
median over sessions, with the link (round trip, throughput) measured in the
same sessions next to it, so a difference between versions can be told apart
from a difference in the network::

    python tools/benchmark/remote_report.py <sessions folder> [--out report.md]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_sessions(folder):
    sessions = []
    for path in sorted(Path(folder).glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if "browser" in record and "version" in record:
            record["_file"] = path.name
            sessions.append(record)
    return sessions


def _median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 1) if values else None


def summarise(sessions):
    """``{setup: {version: {"n": .., "measures": {label: (median, unit)}, "link": {..}}}}``."""
    groups = defaultdict(lambda: defaultdict(list))
    for s in sessions:
        groups[s.get("setup") or "unnamed setup"][s["version"]].append(s)
    out = {}
    for setup, by_version in groups.items():
        out[setup] = {}
        for version, items in by_version.items():
            labels = []
            for s in items:
                labels += [k for k in s["browser"] if k not in labels]
            measures = {}
            for label in labels:
                values = [s["browser"][label][0] for s in items if label in s["browser"]]
                unit = next(s["browser"][label][1] for s in items if label in s["browser"])
                measures[label] = (_median(values), unit)
            links = [s.get("link") or {} for s in items]
            out[setup][version] = {
                "n": len(items),
                "measures": measures,
                "link": {"rtt_ms": _median(l.get("rtt_ms_median") for l in links), "mbit_s": _median(l.get("throughput_mbit_s") for l in links)},
            }
    return out


def to_markdown(summary):
    lines = ["# UELer from a browser, on a remote server — before/after", "", "Browser side: from the input until the frame is decoded on screen, as `LatencyTimer`'s browser panel measures it. Median over sessions.", ""]
    for setup, by_version in summary.items():
        # The older version first; each later column gets a change against it.
        versions = sorted(by_version, key=lambda v: (str(v).startswith("working tree"), v))
        later = versions[1:]
        change_heads = ["Change" if len(later) == 1 else f"Change, {v}" for v in later]
        lines += [f"## {setup}", ""]
        lines.append("| Measure | " + " | ".join(f"{v} ({by_version[v]['n']} sessions)" for v in versions) + "".join(f" | {h}" for h in change_heads) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in versions) + " | ---" * len(later) + " |")
        labels = []
        for v in versions:
            labels += [k for k in by_version[v]["measures"] if k not in labels]
        for label in labels:
            cells, values = [], []
            for v in versions:
                value, unit = by_version[v]["measures"].get(label, (None, ""))
                values.append(value)
                cells.append("–" if value is None else f"{value:g} {unit}")
            b = values[0]
            change = "".join(
                f" | {(a - b) / b * 100:+.0f} %" if b and a is not None else " | —" for a in values[1:]
            )
            lines.append(f"| {label} | " + " | ".join(cells) + change + " |")
        link_cells = []
        for v in versions:
            link = by_version[v]["link"]
            link_cells.append(f"{link['rtt_ms']} ms, {link['mbit_s']} Mbit/s" if link["rtt_ms"] is not None else "not measured")
        lines.append("| Link: round trip, throughput (kernel → browser) | " + " | ".join(link_cells) + " | —" * len(later) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Before/after table from remote UELer sessions.")
    p.add_argument("folder", help="folder of session JSON files from remote_kit.save")
    p.add_argument("--out", help="write the Markdown report here")
    a = p.parse_args(argv)
    sessions = load_sessions(a.folder)
    if not sessions:
        p.error(f"no sessions in {a.folder}")
    md = to_markdown(summarise(sessions))
    if a.out:
        Path(a.out).write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
