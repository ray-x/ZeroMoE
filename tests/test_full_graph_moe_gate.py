import subprocess
import sys
import tempfile
import unittest
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools" / "check_full_graph_moe_run.py"
PERF_GATE = ROOT / "tools" / "check_full_graph_moe_perf.py"


class FullGraphMoeGateTests(unittest.TestCase):
    def run_gate(self, log_text, mode, *extra_args):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "run.log"
            log_path.write_text(log_text)
            return subprocess.run(
                [sys.executable, str(GATE), str(log_path), mode, *extra_args],
                text=True,
                capture_output=True,
                check=False,
            )

    def test_qwen_full_fit_requires_every_expert_layer_on_device(self):
        prefix = (
            "[GRAPH-CAPS] qwen35moe-full-graph: prefill=0 decode=1 cpu_lane=0\n"
            "[MOE-GRAPH-GATE] family=qwen35moe-full-graph policy=required "
            "memory_plan=fits graph_decode_runs=8 layered_s1_forwards=0 "
            "legacy_s1_expert_dispatches=0\n"
        )
        complete = prefix + (
            "[QWEN35MOE-GRAPH] decode ready: expert_layers_on_gpu=40/40 "
            "experts_per_layer=256 expert_arena_bytes=9000000000 "
            "dense_arena_bytes=2000000000 kv_capacity=4096\n"
        )
        args = ("--full-fit", "--require-all-expert-layers-on-device")
        self.assertEqual(self.run_gate(complete, *args).returncode, 0)
        partial = complete.replace("expert_layers_on_gpu=40/40",
                                   "expert_layers_on_gpu=25/40")
        self.assertNotEqual(self.run_gate(partial, *args).returncode, 0)

    def test_full_fit_requires_graph_execution_and_zero_layered_dispatch(self):
        log = (
            "[GRAPH-CAPS] qwen35moe: prefill=1 decode=1 cpu_lane=0\n"
            "[MOE-GRAPH-GATE] family=qwen35moe policy=required memory_plan=fits "
            "graph_decode_runs=31 layered_s1_forwards=0 "
            "legacy_s1_expert_dispatches=0\n"
        )
        result = self.run_gate(log, "--full-fit")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_inkling_perf_gate_uses_live_kv_capacity(self):
        log = (
            "[CONFIG] Model: /model.gguf\n"
            "[CONFIG] OMP max threads (process-wide default): 8\n"
            "[INKLING2-GRAPH] loaded 743 weights, 48 virtual state slots, KV capacity=256\n"
            '[STATS] {"status":"ok","generated_tokens":255,"prompt_tokens":1}\n'
            "[MOE-GRAPH-GATE] policy=required memory_plan=fits graph_decode_runs=255 "
            "graph_decode_run_ms=4250 layered_s1_forwards=0 legacy_s1_expert_dispatches=0\n"
        )
        reference = [{"model_filename": "/model.gguf", "n_prompt": 1, "n_gen": 255,
                      "n_depth": 0, "n_threads": 8, "devices": "CUDA0",
                      "n_gpu_layers": 99, "n_cpu_moe": 0, "avg_ts": 60}]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            (path / "run.log").write_text(log)
            (path / "llama.json").write_text(json.dumps(reference))
            args = [sys.executable, str(PERF_GATE), str(path / "run.log"),
                    str(path / "llama.json"), "--n-prompt", "1", "--n-gen", "255",
                    "--context", "256", "--n-threads", "8", "--device", "CUDA0",
                    "--n-gpu-layers", "99", "--n-cpu-moe", "0"]
            result = subprocess.run(args, text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            (path / "run.log").write_text(log.replace("KV capacity=256", "KV capacity=512"))
            result = subprocess.run(args, text=True, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)

    def test_full_fit_rejects_legacy_layered_execution(self):
        log = (
            "[GRAPH-CAPS] qwen35moe: prefill=1 decode=1 cpu_lane=0\n"
            "[MOE-GRAPH-GATE] family=qwen35moe policy=required memory_plan=fits "
            "graph_decode_runs=31 layered_s1_forwards=1 "
            "legacy_s1_expert_dispatches=8\n"
        )
        result = self.run_gate(log, "--full-fit")
        self.assertNotEqual(result.returncode, 0)

    def test_full_fit_requires_explicit_memory_fit(self):
        log = (
            "[GRAPH-CAPS] qwen35moe: prefill=1 decode=1 cpu_lane=0\n"
            "[MOE-GRAPH-GATE] family=qwen35moe policy=required memory_plan=unknown "
            "graph_decode_runs=31 layered_s1_forwards=0 "
            "legacy_s1_expert_dispatches=0\n"
        )
        result = self.run_gate(log, "--full-fit")
        self.assertNotEqual(result.returncode, 0)

    def test_full_fit_can_require_graph_prefill(self):
        log = (
            "[GRAPH-CAPS] qwen35moe: prefill=1 decode=1 cpu_lane=0\n"
            "[MOE-GRAPH-GATE] family=qwen35moe policy=required memory_plan=fits "
            "graph_prefill_runs=2 graph_decode_runs=31 layered_s1_forwards=0 "
            "legacy_s1_expert_dispatches=0\n"
        )
        args = ("--full-fit", "--require-full-graph-prefill")
        self.assertEqual(self.run_gate(log, *args).returncode, 0)
        self.assertNotEqual(
            self.run_gate(log.replace("prefill=1", "prefill=0"), *args).returncode,
            0,
        )
        self.assertNotEqual(
            self.run_gate(log.replace("graph_prefill_runs=2", "graph_prefill_runs=0"),
                          *args).returncode,
            0,
        )

    def test_memory_fallback_requires_explicit_capacity_reason(self):
        log = (
            "[GRAPH-CAPS] qwen35moe: prefill=1 decode=1 cpu_lane=1\n"
            "[MOE-GRAPH-GATE] family=qwen35moe policy=memory-fallback "
            "memory_plan=insufficient graph_decode_runs=0 layered_s1_forwards=31 "
            "legacy_s1_expert_dispatches=248\n"
            "[MOE-GRAPH-FALLBACK] planner_reason=required_vram_exceeds_available\n"
        )
        result = self.run_gate(log, "--allow-memory-fallback")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
