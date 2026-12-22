"""Safeguards against messages cut off or buried: the left panel, BIA network errors, the pinned Binder build."""
from __future__ import annotations

import importlib.util
import socket
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

from ueler.bia_loader import BIAConnectionError, _network_reason, bia_network_errors

ROOT = Path(__file__).resolve().parents[1]


class LeftPanelTests(unittest.TestCase):
    def test_the_panel_scrolls_and_wraps_instead_of_clipping(self):
        from ueler.viewer import ui_components as uc

        panel = uc.build_left_panel([uc.HTML(value="x")])
        self.assertEqual(panel.layout.overflow, "auto")
        self.assertEqual(panel.layout.width, "350px")
        if callable(getattr(panel, "add_class", None)):  # the test stand-in widgets have no classes
            self.assertIn(uc.LEFT_PANEL_CLASS, panel._dom_classes)
        style = panel.children[-1]
        self.assertIn("overflow-wrap: break-word", style.value)
        # ``anywhere`` lowers min-content width: table cells shrink to one letter per line.
        self.assertNotIn("anywhere", style.value)
        # ipywidgets 8's error box, which gets a fixed inline size when opened.
        self.assertIn(".jupyter-widgets-error-widget pre", style.value)
        self.assertIn("height: auto !important", style.value)
        self.assertEqual(style.layout.display, "none")

    def test_no_left_panel_container_hides_its_overflow(self):
        source = (ROOT / "ueler/viewer/ui_components.py").read_text()
        display_ui = source[source.index("def display_ui"):source.index("    left_panel = build_left_panel")]
        self.assertNotIn("overflow_x='hidden'", display_ui)

    def test_left_panel_layouts_use_traits_ipywidgets_8_has(self):
        # ipywidgets 8 has no ``overflow_x``/``overflow_y`` and drops them silently; the
        # test stand-in widgets accept anything, so check the source instead.
        source = (ROOT / "ueler/viewer/ui_components.py").read_text()
        builder = source[source.index("def build_left_panel"):source.index("def _bounded_panel_layout")]
        display_ui = source[source.index("def display_ui"):source.index("    left_panel = build_left_panel")]
        for block in (builder, display_ui[display_ui.index("top_part_widgets"):]):
            self.assertNotRegex(block, r"overflow_[xy]\s*=")


class NetworkReasonTests(unittest.TestCase):
    def test_common_failures_are_named(self):
        self.assertIn("refused", _network_reason(ConnectionRefusedError(61, "Connection refused")))
        self.assertIn("timed out", _network_reason(TimeoutError("timed out")))
        self.assertIn("could not be resolved", _network_reason(socket.gaierror(8, "nodename nor servname provided")))

    def test_the_cause_chain_is_followed(self):
        try:
            try:
                raise ConnectionRefusedError(111, "Connection refused")
            except ConnectionRefusedError as inner:
                raise RuntimeError("Max retries exceeded with url: /info") from inner
        except RuntimeError as outer:
            self.assertIn("refused", _network_reason(outer))

    def test_http_errors_report_the_status(self):
        error = type("HTTPError", (Exception,), {})("404 Client Error")
        error.response = SimpleNamespace(status_code=404)
        self.assertIn("HTTP 404 (not found", _network_reason(error))
        error.response = SimpleNamespace(status_code=503)
        self.assertEqual(_network_reason(error), "the server answered HTTP 503")

    def test_other_errors_are_not_network_errors(self):
        self.assertIsNone(_network_reason(ValueError("No FOVs found in the BIA study")))
        self.assertIsNone(_network_reason(KeyError("fov")))


class BiaNetworkErrorsTests(unittest.TestCase):
    def test_a_network_failure_becomes_one_line(self):
        original = ConnectionRefusedError(111, "Connection refused")
        with self.assertRaises(BIAConnectionError) as caught:
            with bia_network_errors("opening the study 'S-BIAD2557'"):
                raise original
        message = str(caught.exception)
        self.assertNotIn("\n", message)
        self.assertTrue(message.startswith("Could not reach the BioImage Archive while opening the study 'S-BIAD2557': the connection was refused."))
        self.assertIs(caught.exception.original, original)
        self.assertTrue(caught.exception.__suppress_context__)
        self.assertIsInstance(caught.exception, ConnectionError)

    def test_other_errors_pass_through(self):
        with self.assertRaises(ValueError):
            with bia_network_errors("opening"):
                raise ValueError("No FOVs found in the BIA study for the resolved layout.")

    def test_run_viewer_bia_reports_an_unreachable_archive(self):
        from ueler.runner import run_viewer_bia

        def refuse(*_args, **_kwargs):
            raise ConnectionRefusedError(111, "Connection refused")

        with patch("ueler.runner._load_display_helpers") as load_display:
            load_display.return_value = (MagicMock(), MagicMock())
            import tempfile

            with tempfile.TemporaryDirectory() as workspace:
                with self.assertRaisesRegex(BIAConnectionError, "while opening the study 'S-BIAD2557': the connection was refused"):
                    run_viewer_bia(
                        "S-BIAD2557",
                        local_dir=workspace,
                        viewer_factory=MagicMock(),
                        data_source_factory=refuse,
                    )

    def test_a_dropped_connection_during_the_first_fov_is_one_line(self):
        # Seen on a real study: the connection dropped while the viewer, being
        # built, read the first FOV's zip; zipfile raised BadZipFile with the
        # network error as its context.
        import tempfile
        import zipfile

        from ueler.runner import run_viewer_bia

        def build_viewer(*_args, **_kwargs):
            try:
                raise ConnectionRefusedError(111, "Connection refused")
            except ConnectionRefusedError:
                raise zipfile.BadZipFile("File is not a zip file")

        with patch("ueler.runner._load_display_helpers") as load_display:
            load_display.return_value = (MagicMock(), MagicMock())
            with tempfile.TemporaryDirectory() as workspace:
                with self.assertRaisesRegex(BIAConnectionError, "while loading its first field of view: the connection was refused"):
                    run_viewer_bia(
                        "S-BIAD1288",
                        local_dir=workspace,
                        viewer_factory=build_viewer,
                        data_source_factory=MagicMock(),
                    )

    def test_a_bad_zip_without_a_network_cause_is_not_relabelled(self):
        import tempfile
        import zipfile

        from ueler.runner import run_viewer_bia

        def build_viewer(*_args, **_kwargs):
            raise zipfile.BadZipFile("File is not a zip file")

        with patch("ueler.runner._load_display_helpers") as load_display:
            load_display.return_value = (MagicMock(), MagicMock())
            with tempfile.TemporaryDirectory() as workspace:
                with self.assertRaises(zipfile.BadZipFile):
                    run_viewer_bia(
                        "S-BIAD1288",
                        local_dir=workspace,
                        viewer_factory=build_viewer,
                        data_source_factory=MagicMock(),
                    )


class BinderConstraintsTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("binder_constraints", ROOT / "tools/binder_constraints.py")
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)

    def test_requirements_are_parsed_and_filtered(self):
        tool = self.tool
        self.assertEqual(tool._requirement_name("fsspec[http]>=2023; python_version>'3'"), "fsspec")
        self.assertFalse(tool._applies("pytest; extra == 'dev'"))
        self.assertTrue(tool._applies("numpy>=1.24"))
        self.assertTrue(tool.EXCLUDED.match("jupyterlab"))
        self.assertTrue(tool.EXCLUDED.match("jupyter_server"))
        self.assertFalse(tool.EXCLUDED.match("jupyterlab_widgets"))
        self.assertFalse(tool.EXCLUDED.match("ipywidgets"))

    def test_the_closure_follows_installed_metadata(self):
        pins = self.tool.closure()
        for name in ("numpy", "ipywidgets", "anywidget"):
            self.assertIn(name, {n.lower() for n in pins})
        self.assertNotIn("ueler-viewer", {n.lower() for n in pins})
        self.assertNotIn("jupyterlab", {n.lower() for n in pins})

    def test_postbuild_installs_with_the_constraints_from_pypi_only(self):
        post_build = (ROOT / ".binder/postBuild").read_text()
        self.assertIn("--index-url https://pypi.org/simple/ -c .binder/constraints.txt .", post_build)


if __name__ == "__main__":
    unittest.main()
