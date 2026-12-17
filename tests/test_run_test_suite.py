"""The skip gate of ``tools/run_test_suite.py``: which skips count against ``--max-skips``."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "tools" / "run_test_suite.py"
_SPEC = importlib.util.spec_from_file_location("run_test_suite", _PATH)
run_test_suite = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_test_suite)


class SkipIsExpectedTests(unittest.TestCase):
    REASON = "spatialdata is not installed (needs Python 3.12+)"

    def test_a_newer_python_requirement_is_expected_on_an_older_python(self):
        self.assertTrue(run_test_suite.skip_is_expected(self.REASON, (3, 10)))
        self.assertTrue(run_test_suite.skip_is_expected(self.REASON, (3, 11)))

    def test_it_counts_where_the_dependency_can_be_installed(self):
        self.assertFalse(run_test_suite.skip_is_expected(self.REASON, (3, 12)))
        self.assertFalse(run_test_suite.skip_is_expected(self.REASON, (3, 13)))

    def test_other_skips_always_count(self):
        self.assertFalse(run_test_suite.skip_is_expected("needs tifffile", (3, 10)))
        self.assertFalse(run_test_suite.skip_is_expected("bokeh is not installed", (3, 10)))


if __name__ == "__main__":
    unittest.main()
