import struct
import subprocess
import sys
import tempfile
import unittest
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from compare_inkling2_trace import STAGES


class CompareInklingTraceTest(unittest.TestCase):
    def test_loop_order_and_route_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher, graph = root / "teacher", root / "graph"
            teacher.mkdir()
            graph.mkdir()
            for layer in range(6):
                for ref, actual in STAGES:
                    dtype = "i32" if actual == "router_ids" else "f32"
                    code = "<i" if dtype == "i32" else "<f"
                    value = struct.pack(code, 1)
                    size = 4
                    shape = 1
                    if actual == "router_probs":
                        value = struct.pack("<ff", 1.0, 0.5)
                        size = 8
                        shape = 2
                    refbase = teacher / f"frame-0-{ref}-{layer}-0"
                    Path(str(refbase) + ".meta").write_text(
                        f"name {ref}-{layer}\ntype {dtype}\nshape {shape} 1 1 1\n"
                        f"strides 4 {size} {size} {size}\nbytes {size}\n"
                    )
                    Path(str(refbase) + ".bin").write_bytes(value)
                    graphbase = graph / f"L{layer}.{actual}"
                    Path(str(graphbase) + ".meta").write_text(
                        f"type={dtype}\nne={shape},1,1,1\nnb=4,{size},{size},{size}\nnbytes={size}\n"
                    )
                    if actual == "q" and layer in (3, 4):
                        value = struct.pack("<f", 2)
                    if actual == "router_ids" and layer == 5:
                        value = struct.pack("<i", 2)
                    Path(str(graphbase) + ".bin").write_bytes(value)
            command = [
                sys.executable, str(ROOT / "tools/compare_inkling2_trace.py"),
                str(teacher), str(graph), "--frames", "1", "--layers", "6",
                "--physical-layers", "4", "--loop-start", "1", "--loop-end", "3",
                "--passes", "2",
            ]
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("first=(0, 4, 'q')", result.stdout)
            self.assertIn("layer=5 stage=router_ids mismatched=1", result.stdout)
            self.assertIn("topk_margins=[0.5]", result.stdout)
            positioned_root = root / "positioned"
            positioned_root.mkdir()
            shutil.copytree(graph, positioned_root / "pos-0")
            positioned_command = command.copy()
            positioned_command[3] = str(positioned_root)
            positioned = subprocess.run(positioned_command + ["--graph-by-position", "--prefill-tokens", "2"],
                                        text=True, capture_output=True, check=False)
            self.assertEqual(positioned.returncode, 1, positioned.stdout + positioned.stderr)
            self.assertIn("first=(0, 4, 'q')", positioned.stdout)
            (teacher / "frame-0-logits.bin").write_bytes(struct.pack("<f", 1.0))
            logits = root / "logits.bin"
            logits.write_bytes(struct.pack("<IIf", 0, 1, 2.0))
            logits_result = subprocess.run(command + ["--logits", str(logits)],
                                           text=True, capture_output=True, check=False)
            self.assertEqual(logits_result.returncode, 1, logits_result.stdout + logits_result.stderr)
            self.assertIn("frame=0 stage=logits rel_rms=1", logits_result.stdout)
            Path(str(graph / "L0.q") + ".bin").write_bytes(b"")
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected 1 frames", result.stderr)


if __name__ == "__main__":
    unittest.main()
