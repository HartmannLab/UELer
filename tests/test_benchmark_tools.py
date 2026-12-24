"""The benchmark toolkit in tools/benchmark: synthetic tables and the version adapters."""
from __future__ import annotations

import importlib.util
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


if __name__ == "__main__":
    unittest.main()
