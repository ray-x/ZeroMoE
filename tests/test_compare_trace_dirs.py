import array
import importlib.util
import io
import contextlib
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "compare_trace_dirs", Path(__file__).resolve().parent.parent / "tools" / "compare_trace_dirs.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def put(d, name, values):
    (Path(d) / name).write_bytes(array.array("f", values).tobytes())


def run(a, b, *extra):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = mod.main([str(a), str(b), *extra])
    return rc, out.getvalue()


class CompareTraceDirs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.a, self.b = Path(self.tmp.name, "a"), Path(self.tmp.name, "b")
        self.a.mkdir(); self.b.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def both(self, name, values):
        put(self.a, name, values); put(self.b, name, values)

    def test_identical(self):
        self.both("l00-p0-input.f32", [1, 2, 3])
        self.both("l01-p0-moe-out.f32", [4, 5])
        rc, out = run(self.a, self.b)
        self.assertEqual(rc, 0)
        self.assertIn("2 identical, 0 different", out)

    def test_first_difference_is_in_computation_order(self):
        for layer in range(3):
            self.both(f"l{layer:02d}-p0-input.f32", [1, 2, 3])
        put(self.a, "l02-p0-moe-out.f32", [1, 2]); put(self.b, "l02-p0-moe-out.f32", [1, 3])
        put(self.a, "l01-p0-moe-out.f32", [1, 2]); put(self.b, "l01-p0-moe-out.f32", [1, 2.5])
        rc, out = run(self.a, self.b)
        self.assertEqual(rc, 1)
        self.assertIn("first difference in computation order: p0 l01 moe-out", out)
        self.assertIn("1/2 values differ", out)

    def test_extra_boundary_files_ignored_only_when_asked(self):
        self.both("l00-p0-input.f32", [1])
        put(self.b, "l24-p0-boundary-streams.f32", [1, 2])
        self.assertEqual(run(self.a, self.b)[0], 1)
        self.assertEqual(run(self.a, self.b, "--ignore-extra", "boundary")[0], 0)

    def test_missing_in_candidate_fails(self):
        self.both("l00-p0-input.f32", [1])
        put(self.a, "l01-p0-input.f32", [1])
        rc, out = run(self.a, self.b)
        self.assertEqual(rc, 1)
        self.assertIn("MISSING in candidate", out)

    def test_nan_in_both_is_equal_bytes(self):
        nan = float("nan")
        self.both("l00-p0-final-hidden.f32", [nan, 1.0])
        self.assertEqual(run(self.a, self.b)[0], 0)

    def test_size_mismatch_and_empty_dir(self):
        put(self.a, "l00-p0-input.f32", [1, 2]); put(self.b, "l00-p0-input.f32", [1])
        rc, out = run(self.a, self.b)
        self.assertEqual(rc, 1)
        self.assertIn("sizes differ", out)
        empty = Path(self.tmp.name, "empty"); empty.mkdir()
        self.assertEqual(run(self.a, empty)[0], 2)

    def test_final_hidden_sorts_after_layers(self):
        self.both("l00-p0-input.f32", [1])
        put(self.a, "l-1-p0-final-hidden.f32", [1]); put(self.b, "l-1-p0-final-hidden.f32", [2])
        put(self.a, "l39-p0-moe-out.f32", [1]); put(self.b, "l39-p0-moe-out.f32", [3])
        rc, out = run(self.a, self.b)
        self.assertIn("first difference in computation order: p0 l39 moe-out", out)


if __name__ == "__main__":
    unittest.main()
