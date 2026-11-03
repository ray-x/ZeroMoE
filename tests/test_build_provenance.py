import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "build_provenance", Path(__file__).resolve().parent.parent / "tools" / "build_provenance.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

FULL = "8baabd53b77d1c48c6ef8d3b620436292f3f6231"


class ReconcileGgmlBase(unittest.TestCase):
    def test_abbreviated_matches_full(self):
        self.assertEqual(mod.reconcile_ggml_base("8baabd53b", FULL), FULL)
        self.assertEqual(mod.reconcile_ggml_base(FULL, "8baabd53b"), FULL)
        self.assertEqual(mod.reconcile_ggml_base("8BAABD53B", FULL), FULL)

    def test_different_commit_is_not_reconciled(self):
        self.assertEqual(mod.reconcile_ggml_base("8baabd53c", FULL), "8baabd53c")
        self.assertEqual(mod.reconcile_ggml_base("deadbeef1", FULL), "deadbeef1")

    def test_too_short_or_not_hex_is_not_reconciled(self):
        self.assertEqual(mod.reconcile_ggml_base("8baab", FULL), "8baab")          # under 7 characters
        self.assertEqual(mod.reconcile_ggml_base("unknown", FULL), "unknown")
        self.assertEqual(mod.reconcile_ggml_base("8baabd5zz", FULL), "8baabd5zz")

    def test_equal_is_unchanged(self):
        self.assertEqual(mod.reconcile_ggml_base(FULL, FULL), FULL)


if __name__ == "__main__":
    unittest.main()
