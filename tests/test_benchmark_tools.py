"""The benchmark toolkit in tools/benchmark: synthetic tables and the version adapters."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "tools" / "benchmark"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"bench_{name}", BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SynthTablesTests(unittest.TestCase):
    def test_presets_have_the_planned_cell_counts(self):
        synth = _load("synth")
        totals = {k: p["n_fovs"] * p["cells_per_fov"] for k, p in synth.PRESETS.items()}
        self.assertEqual(totals, {"S": 12_000, "M": 250_000, "L": 1_000_000})

    def test_every_table_format_holds_the_same_cells(self):
        # The image half of synth.generate needs the real tifffile, which the
        # test bootstrap replaces; the tables are written by _write_tables alone.
        import numpy as np
        import pandas as pd

        synth = _load("synth")
        channels = [f"marker{c:02d}" for c in range(5)]
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "fov": np.repeat(["fov0000", "fov0001"], 20),
            "label": np.tile(np.arange(1, 21), 2),
            "centroid-0": rng.uniform(0, 64, 40),
            "centroid-1": rng.uniform(0, 64, 40),
            "area": rng.integers(10, 50, 40),
            "cell_type": rng.choice(synth.CELL_TYPES, 40),
        })
        for ch in channels:
            df[ch] = rng.gamma(2.0, 10.0, 40)
        with tempfile.TemporaryDirectory() as out:
            formats = synth._write_tables(Path(out), df, channels)
            self.assertEqual(formats[0], "csv")
            csv = pd.read_csv(Path(out) / "cell_table.csv")
            pd.testing.assert_frame_equal(csv, df, check_dtype=False)
            if "parquet" in formats:
                pd.testing.assert_frame_equal(pd.read_parquet(Path(out) / "cell_table.parquet"), df, check_dtype=False)
            if "h5ad" in formats:
                import anndata

                adata = anndata.read_h5ad(Path(out) / "cell_table.h5ad")
                self.assertEqual(adata.shape, (40, 5))
                self.assertEqual(list(adata.var_names), channels)
                self.assertEqual(adata.obsm["spatial"].shape, (40, 2))
                np.testing.assert_allclose(adata.X, df[channels].to_numpy(), rtol=1e-6)


class CompatTests(unittest.TestCase):
    def setUp(self):
        sys.modules.pop("compat", None)
        self.compat = _load("compat")

    def test_a_missing_entry_point_is_not_available_rather_than_an_error(self):
        viewer = SimpleNamespace(image_display=SimpleNamespace(), SidePlots=SimpleNamespace())
        with self.assertRaises(self.compat.NotAvailable):
            self.compat.lasso(viewer, [(0, 0), (1, 0), (1, 1)])
        with self.assertRaises(self.compat.NotAvailable):
            self.compat.gallery(viewer, [1, 2], 20)
        with self.assertRaises(self.compat.NotAvailable):
            self.compat.write_back(SimpleNamespace(), "x.h5ad")

    def test_the_gallery_renders_once_whether_or_not_the_setter_renders(self):
        renders = []

        def make(renders_on_set):
            plugin = SimpleNamespace(ui_component=SimpleNamespace(max_displayed_cells_inttext=SimpleNamespace(value=0)))
            plugin.plot_gellery = lambda: renders.append(1)
            plugin.set_selected_cells = (lambda rows: plugin.plot_gellery()) if renders_on_set else (lambda rows: None)
            return SimpleNamespace(SidePlots=SimpleNamespace(cell_gallery_output=plugin)), plugin

        for renders_on_set in (True, False):
            renders.clear()
            viewer, plugin = make(renders_on_set)
            self.assertEqual(self.compat.gallery(viewer, [1, 2, 3], 100), 1)
            self.assertEqual(len(renders), 1)
            self.assertEqual(plugin.ui_component.max_displayed_cells_inttext.value, 100)

    def test_fov_column_follows_the_viewer_key(self):
        self.assertEqual(self.compat.fov_column(SimpleNamespace(fov_key="sample")), "sample")
        self.assertEqual(self.compat.fov_column(SimpleNamespace()), "fov")


class ScaleWatchTests(unittest.TestCase):
    def setUp(self):
        try:
            import psutil  # noqa: F401
        except ImportError as exc:  # pragma: no cover - a project dependency
            self.fail(f"psutil is needed: {exc}")
        sys.modules.pop("synth", None)
        self.scale = _load("scale")

    def _watch(self, code, **limits):
        settings = dict(mem_cap_mb=10_000, timeout_s=60, poll_s=0.05)
        settings.update(limits)
        return self.scale.watch([sys.executable, "-c", code], **settings)

    def test_a_clean_exit_is_ok(self):
        outcome, _peak, _s, _err = self._watch("import time; time.sleep(0.2)")
        self.assertEqual(outcome, "ok")

    def test_a_run_over_the_memory_cap_is_stopped(self):
        outcome, peak, _s, _err = self._watch("import time; b = bytearray(400 * 2**20); b[::4096] = b'x' * len(b[::4096]); time.sleep(30)", mem_cap_mb=150)
        self.assertEqual(outcome, "over memory cap")
        self.assertGreater(peak, 150)

    def test_a_run_over_the_time_limit_is_stopped(self):
        outcome, _peak, seconds, _err = self._watch("import time; time.sleep(30)", timeout_s=0.5)
        self.assertEqual(outcome, "timed out")
        self.assertLess(seconds, 10)

    def test_a_failing_run_is_a_crash(self):
        outcome, _peak, _s, err = self._watch("raise SystemExit('boom')")
        self.assertEqual(outcome, "crashed")
        self.assertIn("boom", err)

    def test_progress_names_the_step_a_run_was_stopped_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.jsonl"
            path.write_text(
                '{"event": "start", "step": "construct"}\n'
                '{"event": "end", "step": "construct", "status": "ok", "wall_ms": 1200}\n'
                '{"event": "start", "step": "show_viewer"}\n'
            )
            steps, stopped_in = self.scale.read_progress(path)
        self.assertEqual(steps, {"construct": {"status": "ok", "wall_ms": 1200}})
        self.assertEqual(stopped_in, "show_viewer")


BROWSER_TEXT = """### UELer latency — browser side

Interactions: drag × 6, widget × 9

| Measure | Median |
| --- | --- |
| Drag: input → frame on screen while dragging | 180 ms |
| Widget change: input → full frame on screen | 640.5 ms |
| Browser decode per frame | 12 ms |

devicePixelRatio: 2, main canvas device px: [1200,1200], browser: test"""


class RemoteKitTests(unittest.TestCase):
    def setUp(self):
        sys.modules.pop("compare", None)
        self.kit = _load("remote_kit")

    def test_browser_text_is_parsed_into_measures(self):
        rows = self.kit.parse_browser_text(BROWSER_TEXT)
        self.assertEqual(rows["Widget change: input → full frame on screen"], (640.5, "ms"))
        self.assertEqual(len(rows), 3)
        self.assertEqual(self.kit.parse_browser_text("nothing pasted"), {})

    def test_the_probe_pings_then_sends_payloads_and_reports_the_link(self):
        sent = []

        class FakeWidget:
            def on_msg(self, cb):
                self.cb = cb

            def send(self, content, buffers=None):
                sent.append((content, buffers))

        self.kit._make_probe_class = lambda: FakeWidget
        probe = self.kit.LinkProbe(pings=3, payloads=2, payload_kb=4)
        widget = probe.widget
        widget.cb(widget, {"kind": "ready"}, [])
        widget.cb(widget, {"kind": "ready"}, [])  # a second view: no second run
        while sent and sent[-1][0].get("kind") != "done":
            content, buffers = sent[-1]
            widget.cb(widget, {"kind": "ack", "seq": content["seq"]}, [])
            widget.cb(widget, {"kind": "ack", "seq": content["seq"]}, [])  # duplicate ack ignored
        self.assertEqual([len(b[0]) for c, b in sent if b], [4096, 4096])
        result = probe.result()
        self.assertTrue(result["complete"])
        self.assertEqual((result["pings"], result["payloads"]), (3, 2))
        self.assertIsNotNone(result["rtt_ms_median"])
        self.assertIn("round trip", sent[-1][0]["text"])

    def test_saved_sessions_make_a_before_after_report(self):
        report = _load("remote_report")

        class FakeTimer:
            def environment(self):
                return {"ueler": "x"}

            def interactions(self):
                return []

            def report(self, print_it=True):
                return "kernel side"

        self.kit.loaded_version = lambda: ("working tree", "x")
        with tempfile.TemporaryDirectory() as out:
            for version, scale in (("3c80506", 2.0), ("working tree", 1.0), ("3c80506", 2.0)):
                text = BROWSER_TEXT.replace("640.5", str(640.5 * scale))
                self.kit.save(Path(out) / f"{version}_{scale}_{len(list(Path(out).iterdir()))}.json", version=version, timer=FakeTimer(), browser_text=text, setup="test setup")
            with self.assertRaises(ValueError):
                self.kit.save(Path(out) / "empty.json", version="x", timer=FakeTimer(), browser_text="")
            summary = report.summarise(report.load_sessions(out))
        md = report.to_markdown(summary)
        self.assertEqual(summary["test setup"]["3c80506"]["n"], 2)
        self.assertEqual(summary["test setup"]["3c80506"]["measures"]["Widget change: input → full frame on screen"], (1281.0, "ms"))
        self.assertIn("| Widget change: input → full frame on screen | 1281 ms | 640.5 ms | -50 % |", md)

    def test_report_with_two_frame_formats_compares_each_to_the_older_version(self):
        report = _load("remote_report")
        measures = lambda ms: {"measures": {"Widget change: input → full frame on screen": (ms, "ms")}, "n": 1, "link": {"rtt_ms": None, "mbit_s": None}}
        md = report.to_markdown({"s": {"working tree, jpeg": measures(250.0), "3c80506, png": measures(1000.0), "working tree, png": measures(500.0)}})
        self.assertIn("| Measure | 3c80506, png (1 sessions) | working tree, jpeg (1 sessions) | working tree, png (1 sessions) | Change, working tree, jpeg | Change, working tree, png |", md)
        self.assertIn("| 1000 ms | 250 ms | 500 ms | -75 % | -50 % |", md)


class CompareChannelSweepTests(unittest.TestCase):
    def setUp(self):
        self.compare = _load("compare")

    def test_shown_label_names_the_part_shown(self):
        self.assertEqual(self.compare.shown_label(3, 40), "3 of 40 channels shown")
        self.assertEqual(self.compare.shown_label(0, 40), "all 40 channels shown")
        self.assertEqual(self.compare.shown_label(80, 40), "all 40 channels shown")

    def test_summary_carries_opening_time_and_peak_memory(self):
        runs = [{"scenarios": {}, "construct_ms": c, "first_frame_ms": 50.0, "peak_rss_mb": m} for c, m in ((100.0, 500.0), (300.0, 700.0), (200.0, 600.0))]
        summary = self.compare.summarise(runs)
        self.assertEqual((summary["_construct_ms"], summary["_first_frame_ms"], summary["_peak_rss_mb"]), (200.0, 50.0, 600.0))

    def test_sweep_table_has_one_row_per_block(self):
        side = lambda ms, mb: {"Add a marker channel": {"latency_ms": ms, "frames_until_correct": 1, "kb_until_correct": 300.0}, "_peak_rss_mb": mb}
        blocks = [
            {"dataset": "d5", "shown": "3 of 5 channels shown", "display": "x", "before": side(100.0, 500.0), "after": side(50.0, 400.0)},
            {"dataset": "d5", "shown": "all 5 channels shown", "display": "x", "before": side(200.0, 520.0), "after": side(60.0, 410.0)},
        ]
        md = "\n".join(self.compare.sweep_markdown(blocks))
        self.assertIn("| d5 | 3 of 5 channels shown | 100 → 50 | — | — | — | 500 → 400 |", md)
        self.assertIn("| d5 | all 5 channels shown | 200 → 60 | — | — | — | 520 → 410 |", md)
        full = self.compare.to_markdown({"before": {"ref": "3c80506"}, "runs": 1, "environment": {"platform": "p", "cpu_count": 1, "ram_gb": 1, "python": "3", "packages": {}}, "blocks": blocks})
        self.assertIn("## d5 · 3 of 5 channels shown · canvas x", full)
        self.assertIn("| Peak memory of the process | 500 MB | 400 MB | -20 % | — | — |", full)


class BrowserTrafficTests(unittest.TestCase):
    def test_widget_traffic_counts_every_widget_but_the_skipped_one(self):
        class FakeWidget:
            def _send(self, msg, buffers=None):
                pass

        class Counted(FakeWidget):
            pass

        cells = _load("cells")
        skipped, counted = FakeWidget(), Counted()
        traffic = cells.WidgetTraffic(skip=[skipped], widget_class=FakeWidget)
        counted._send({"method": "update", "state": {"value": 5}})
        skipped._send({"method": "update", "state": {"value": 7}})
        counted._send({"x": 1}, buffers=[b"\0" * 4096])
        rec = {"png_kb": 10.0}
        traffic.record(rec)
        self.assertEqual(rec["widget_messages"], 2)
        self.assertEqual(list(rec["widget_kb_by_type"]), ["Counted"])
        self.assertEqual(traffic.bytes, len(b'{"method": "update", "state": {"value": 5}}') + len(b'{"x": 1}') + 4096)
        self.assertAlmostEqual(rec["to_browser_kb"], 10.0 + rec["widget_kb"], delta=0.11)
        traffic.reset()
        self.assertEqual((traffic.messages, traffic.bytes), (0, 0))

    def test_cell_table_report_adds_kb_and_transfer_over_a_link(self):
        compare = _load("compare")
        self.assertAlmostEqual(compare.transfer_ms(1000.0, {"mbit_s": 8.192, "rtt_ms": 50.0}), 1050.0)
        runs = [{"scenarios": {"gallery_100": {"status": "ok", "wall_ms": 900.0, "to_browser_kb": kb}}, "peak_rss_mb": 500.0} for kb in (2400.0, 2500.0, 2600.0)]
        side = compare.summarise_cells(runs)
        self.assertEqual(side["Cell Gallery, 100 tiles"]["to_browser_kb"], 2500.0)
        env = {"platform": "p", "cpu_count": 1, "ram_gb": 1, "python": "3", "packages": {}, "data_storage": "ssd"}
        result = {"before": {"ref": "3c80506"}, "runs": 3, "environment": env, "link": {"mbit_s": 8.192, "rtt_ms": 50.0}, "blocks": [{"dataset": "d", "table_format": "csv", "before": side, "after": side}]}
        md = compare.cells_to_markdown(result)
        self.assertIn("| Cell Gallery, 100 tiles | 900 | 900 | +0 % | 2500 → 2500 | 2550 → 2550 |", md)
        self.assertIn("8.192 Mbit/s plus one round trip of 50 ms", md)


class ImageSizeLadderTests(unittest.TestCase):
    """imgsize.py: the image-size ladder, and the tiled generation it needs for whole-slide sizes."""

    def setUp(self):
        sys.modules.pop("synth", None)
        sys.modules.pop("scale", None)
        self.imgsize = _load("imgsize")
        self.synth = _load("synth")

    def test_cell_density_is_that_of_the_large_image_dataset(self):
        self.assertEqual(self.imgsize.cells_per_fov(8192), 192000)
        self.assertEqual(self.imgsize.cells_per_fov(16384), 4 * 192000)

    def test_tiled_labels_are_the_labels_of_the_whole_image(self):
        import numpy as np

        rng = np.random.default_rng(0)
        size, n = 300, 1500
        seeds = self.synth._cell_seeds(rng, size, n)
        radius = max(3.0, 0.6 * size / np.sqrt(n))
        whole = self.synth._label_mask(seeds, size, radius)
        tiled = self.synth._label_mask_tiled(seeds, size, radius, tile=70)
        np.testing.assert_array_equal(whole, tiled)

    def test_tiled_image_matches_the_whole_image_up_to_its_noise(self):
        import numpy as np

        rng = np.random.default_rng(0)
        size, n = 200, 800
        labels = self.synth._label_mask(self.synth._cell_seeds(rng, size, n), size, 4.0)
        expression = rng.gamma(4.0, 40.0, n)
        whole = self.synth._channel_image(np.random.default_rng(1), labels, n, expression, size).astype(float)
        tiled = self.synth._channel_image_tiled(np.random.default_rng(1), labels, n, expression, size, tile=64).astype(float)
        self.assertEqual(tiled.shape, whole.shape)
        self.assertAlmostEqual(tiled.mean(), whole.mean(), delta=0.02 * whole.mean())
        self.assertGreater(np.corrcoef(whole.ravel(), tiled.ravel())[0, 1], 0.9)

    def test_summary_takes_the_whole_pan_and_its_parts(self):
        scenarios = {
            "add_channel": [{"channels_after": 1, "latency_ms": 500.0}, {"channels_after": 2, "latency_ms": 80.0}, {"channels_after": 3, "latency_ms": 90.0}],
            "pan_full_view": {"latency_ms": 35.0, "release_latency_ms": 57.0, "wall_ms": 412.0},
            "fov_switch_cold": {"latency_ms": 190.0},
        }
        ops = self.imgsize.summarise(scenarios, {"construct_ms": 1000.0, "first_frame_ms": 50.0})
        self.assertEqual(ops, {"open_ms": 1050.0, "add_channel_ms": 85.0, "pan_step_ms": 35.0, "pan_release_ms": 57.0, "pan_total_ms": 412.0, "fov_first_ms": 190.0})

    def test_summary_takes_the_first_step_and_the_pan_with_masks(self):
        scenarios = {
            "pan_full_view": {"first_latency_ms": 1300.0, "latency_ms": 38.0, "release_latency_ms": 60.0, "wall_ms": 1700.0},
            "pan_full_view_with_masks": {"first_latency_ms": 330.0, "latency_ms": 308.0, "wall_ms": 3500.0},
        }
        ops = self.imgsize.summarise(scenarios, None)
        self.assertEqual(ops["pan_first_ms"], 1300.0)
        self.assertEqual(ops["pan_masks_step_ms"], 308.0)
        self.assertEqual(ops["pan_masks_total_ms"], 3500.0)

    def test_first_step_is_kept_beside_the_median_step(self):
        run = _load("run")

        def pan(first):
            steps = [{"kind": "motion_notify", "latency_ms": v, "frames": 1, "frames_until_correct": 1, "kb_until_correct": 5} for v in (first, 38, 39, 40)]
            rec = {"inputs": [{"kind": "button_press", "latency_ms": 0, "frames": 0, "frames_until_correct": 0, "kb_until_correct": 0}] + steps
                   + [{"kind": "button_release", "latency_ms": 60, "frames": 1, "frames_until_correct": 1, "kb_until_correct": 50}], "wall_ms": first + 177.0}
            run.summarise_latency(rec)
            return rec

        first, again = pan(1300), pan(41)
        self.assertEqual(first["first_latency_ms"], 1300)
        self.assertEqual(first["latency_ms"], 39.5)
        self.assertEqual(run.median_record([first, again])["first_latency_ms"], 1300)

    def test_report_is_rebuilt_from_the_raw_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "raw").mkdir()
            inputs = [{"kind": "motion_notify", "latency_ms": v, "frames": 1, "frames_until_correct": 1, "kb_until_correct": 5} for v in (900, 40, 40)]
            inputs.append({"kind": "button_release", "latency_ms": 55, "frames": 1, "frames_until_correct": 1, "kb_until_correct": 50})
            full = {"construct_ms": 1000.0, "first_frame_ms": 50.0, "scenarios": {"pan_full_view": {"inputs": inputs, "wall_ms": 1035.0, "latency_ms": 40.0}}}
            (out / "raw" / "size256_shown3_after_0.json").write_text(json.dumps(full))
            result = {"before": {"ref": "abc"}, "environment": {}, "settings": {"fovs": 3, "channels": 10, "mem_cap_gb": 12, "timeout_s": 60, "slow_s": 10, "repeats": 1, "shown": [3]},
                      "steps": [{"size": 256, "runs": {"after_shown3": {"outcome": "ok", "runs": 1, "peak_rss_mb": 500.0, "ops": {"pan_step_ms": 40.0}}}}]}
            (out / "imgsize.json").write_text(json.dumps(result))
            md = self.imgsize.rebuild(out, 0.5)
            rec = json.loads((out / "imgsize.json").read_text())["steps"][0]["runs"]["after_shown3"]
        self.assertEqual(rec["ops"]["pan_first_ms"], 900)
        self.assertEqual(rec["ops"]["open_ms"], 1050.0)
        self.assertEqual(rec["outcome"], "too slow")
        self.assertEqual(rec["too_slow"], ["open_ms", "pan_first_ms"])
        self.assertIn("Pan, first step", md)

    def test_a_stopped_run_stands_for_its_step(self):
        runs = [
            {"outcome": "ok", "peak_rss_mb": 900.0, "ops": {"pan_step_ms": 40.0}},
            {"outcome": "over memory cap", "peak_rss_mb": 12300.0, "ops": {"pan_step_ms": 44.0}, "stopped_after": "pan_full_view"},
        ]
        rec = self.imgsize.median_runs(runs)
        self.assertEqual(rec["outcome"], "over memory cap")
        self.assertEqual(rec["ops"]["pan_step_ms"], 42.0)
        self.assertEqual(rec["stopped_after"], "pan_full_view")

    def test_progress_lines_give_the_finished_scenarios(self):
        run = _load("run")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.jsonl"
            note = run.progress_writer(path)
            res = run._Noted(note)
            note("open", {"construct_ms": 900.0, "first_frame_ms": 40.0})
            res["pan_full_view"] = {"latency_ms": 35.0, "inputs": [{"kind": "motion_notify"}], "stages": {}}
            scenarios, opened = self.imgsize.read_progress(path)
        self.assertEqual(opened, {"construct_ms": 900.0, "first_frame_ms": 40.0})
        self.assertEqual(scenarios, {"pan_full_view": {"latency_ms": 35.0}})


class BiaColdWarmTests(unittest.TestCase):
    def setUp(self):
        self.bia = _load("bia_run")

    def test_summary_adds_the_first_channel_and_the_cell_table(self):
        scenarios = {"add_channel": [{"channels_after": 1, "latency_ms": 900.0}, {"channels_after": 2, "latency_ms": 60.0}, {"channels_after": 3, "latency_ms": 70.0}]}
        ops = self.bia.summarise(scenarios, {"construct_ms": 5000.0, "first_frame_ms": 40.0}, 7000.0)
        self.assertEqual(ops["add_first_ms"], 900.0)
        self.assertEqual(ops["add_channel_ms"], 65.0)
        self.assertEqual(ops["open_ms"], 5040.0)
        self.assertEqual(ops["cell_table_ms"], 7000.0)

    def _drive(self, outcomes, retries):
        """Run the driver with each child pass replaced by the next entry of *outcomes*."""
        import subprocess
        from unittest import mock

        calls = []
        workspace_seen = []
        settings_seen = []
        self.settings_seen = settings_seen
        real_run = subprocess.run

        def fake_run(cmd, **kwargs):
            if "--child-out" not in cmd:  # platform and git calls made while recording the environment
                return real_run(cmd, **kwargs)
            target = Path(cmd[cmd.index("--child-out") + 1])
            name = cmd[cmd.index("--pass-name") + 1]
            workspace = Path(cmd[cmd.index("--workspace") + 1])
            workspace_seen.append((name, workspace.exists()))
            calls.append(name)
            ok = outcomes.pop(0)
            settings_seen.append((name, (workspace / ".UELer").exists()))
            if ok:
                (workspace / "cache").mkdir(parents=True, exist_ok=True)
                (workspace / ".UELer").mkdir(parents=True, exist_ok=True)  # the viewer saves its widgets here
                fetched = ok if isinstance(ok, float) else (48.0 if name == "cold" else 0.0)
                rec = {"pass": name, "image_px": [1024, 1024], "ops": {"open_ms": 5000.0 if name == "cold" else 400.0}, "cache_mb_before": 0.0, "cache_mb_after": fetched, "peak_rss_mb": 600.0}
            else:
                (workspace / "cache").mkdir(parents=True, exist_ok=True)  # a failed cold pass leaves part of the study cached
                rec = {"pass": name, "error": "ConnectionError: refused"}
            target.write_text(json.dumps(rec))
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(self.bia.subprocess, "run", fake_run):
            args = SimpleNamespace(out=tmp, workspace=None, runs=1, repeats=1, shown=3, descriptor=None, source="S-X", setup="test", retries=retries, retry_wait_s=0)
            result = self.bia.drive(args)
            md = (Path(tmp) / "bia_run.md").read_text()
        return result, md, calls, workspace_seen

    def test_a_failed_cold_pass_is_retried_from_an_empty_cache(self):
        result, md, calls, seen = self._drive([False, True, True], retries=2)
        self.assertEqual(calls, ["cold", "cold", "warm"])
        self.assertEqual([exists for name, exists in seen if name == "cold"], [False, False])
        self.assertEqual(result["passes"]["cold"]["ops"]["open_ms"], 5000.0)
        self.assertEqual(result["passes"]["cold"]["retried"], 1)
        self.assertEqual(result["passes"]["warm"]["fetched_mb"], 0.0)
        self.assertIn("| Open the viewer, to the first image | 5.00 s | 400 ms |", md)

    def test_the_warm_pass_starts_without_the_cold_pass_settings(self):
        self._drive([True, True], retries=0)
        self.assertEqual(self.settings_seen, [("cold", False), ("warm", False)])

    def test_a_warm_pass_that_downloads_rejects_the_run(self):
        result, md, _calls, _seen = self._drive([True, 12.0], retries=0)
        self.assertEqual(result["passes"]["cold"]["runs_ok"], 0)
        self.assertEqual(result["passes"]["warm"]["runs_ok"], 0)
        self.assertIn("the warm pass fetched 12.0 MB", md)

    def test_no_warm_pass_follows_a_cold_pass_that_failed(self):
        result, md, calls, _seen = self._drive([False, False], retries=1)
        self.assertEqual(calls, ["cold", "cold"])
        self.assertEqual(result["passes"]["warm"]["runs_ok"], 0)
        self.assertIn("skipped: the cold pass of this run failed", md)


if __name__ == "__main__":
    unittest.main()
