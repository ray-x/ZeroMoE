#!/usr/bin/env python3
"""Gate full-fit MoE onboarding on measured steady decode vs llama-bench."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path


def fail(message: str) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line))


def same_gguf_dataset(zero_model: str, llama_model: str) -> bool:
    zero_path = Path(zero_model).resolve()
    llama_path = Path(llama_model).resolve()
    if zero_path == llama_path:
        return True
    if not zero_path.is_dir() or llama_path.parent != zero_path:
        return False
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})", llama_path.stem)
    if not match or match.group(2) != "00001":
        return False
    prefix, total_s = match.group(1), match.group(3)
    total = int(total_s)
    expected = [zero_path / f"{prefix}-{index:05d}-of-{total:05d}.gguf"
                for index in range(1, total + 1)]
    return llama_path == expected[0] and all(path.is_file() for path in expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zeromoe_log", type=Path, help="full-fit ZeroMoE run log")
    parser.add_argument("llama_bench_json", type=Path,
                        help="llama-bench JSON for the matching active prompt/decode workload")
    parser.add_argument("--llama-context-log", type=Path,
                        help="verbose llama-bench log proving active context and automatic device selection")
    parser.add_argument("--n-prompt", type=int, required=True,
                        help="active ZeroMoE prompt length; llama-bench may represent cached prompt tokens as n_depth")
    parser.add_argument("--n-gen", type=int, required=True)
    parser.add_argument("--context", type=int, required=True,
                        help="active context size in both engines")
    parser.add_argument("--n-threads", type=int, required=True,
                        help="effective decode CPU thread count in both engines")
    parser.add_argument("--n-gpu-layers", type=int, required=True,
                        help="llama.cpp dense layers on the GPU")
    parser.add_argument("--device", required=True,
                        help="llama-bench device name, e.g. CUDA1")
    parser.add_argument(
        "--n-cpu-moe",
        type=int,
        required=True,
        help="expected llama-bench leading CPU-resident MoE layers",
    )
    parser.add_argument(
        "--minimum-ratio", type=float, default=0.90,
        help="minimum ZeroMoE steady-state decode / llama.cpp decode rate (default: 0.90)",
    )
    parser.add_argument(
        "--minimum-tps", type=float,
        help="optional absolute minimum ZeroMoE steady-state decode rate in tokens/s",
    )
    args = parser.parse_args()

    try:
        lines = args.zeromoe_log.read_text(errors="replace").splitlines()
    except OSError as error:
        return fail(f"cannot read ZeroMoE log: {error}")
    gate_lines = [line for line in lines if "[MOE-GRAPH-GATE]" in line]
    if not gate_lines:
        return fail("no [MOE-GRAPH-GATE] summary in ZeroMoE log")
    gate = fields(gate_lines[-1])
    model_lines = [line for line in lines if "[CONFIG] Model:" in line]
    if not model_lines:
        return fail("ZeroMoE log has no model path")
    zero_model = model_lines[-1].split("[CONFIG] Model:", 1)[1].strip()
    decode_prompt_lengths: list[int] = []
    for line in lines:
        marker = "[STATS] "
        if marker not in line:
            continue
        try:
            sample = json.loads(line.split(marker, 1)[1])
            if sample.get("status") == "ok" and int(sample.get("generated_tokens", 0)) >= args.n_gen:
                decode_prompt_lengths.append(int(sample["prompt_tokens"]))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    if not decode_prompt_lengths:
        return fail(
            f"ZeroMoE log has no successful decode request with at least "
            f"{args.n_gen} generated tokens"
        )
    if any(prompt != args.n_prompt for prompt in decode_prompt_lengths):
        return fail(
            f"ZeroMoE decode prompt lengths {sorted(set(decode_prompt_lengths))} "
            f"do not match --n-prompt {args.n_prompt}"
        )
    contexts = set()
    backend_threads = set()
    process_threads = set()
    for line in lines:
        context_match = re.search(r"\b(?:kv_capacity|context_size|n_ctx|KV capacity)=([0-9]+)\b", line)
        if context_match:
            contexts.add(int(context_match.group(1)))
        thread_match = re.search(r"CPU backend configured(?: with)? ([0-9]+) threads\b", line)
        if thread_match:
            backend_threads.add(int(thread_match.group(1)))
        omp_match = re.search(r"OMP max threads \(process-wide default\): ([0-9]+)\b", line)
        if omp_match:
            process_threads.add(int(omp_match.group(1)))
    if not contexts:
        return fail("ZeroMoE log has no active context/capacity value to match")
    if contexts != {args.context}:
        return fail(f"ZeroMoE context values {sorted(contexts)} do not match --context {args.context}")
    effective_threads = backend_threads or process_threads
    if not effective_threads:
        return fail("ZeroMoE log has no effective CPU thread count to match")
    if effective_threads != {args.n_threads}:
        return fail(
            f"ZeroMoE effective CPU thread counts {sorted(effective_threads)} "
            f"do not match --n-threads {args.n_threads}"
        )
    try:
        if gate.get("policy") != "required" or gate.get("memory_plan") != "fits":
            return fail("performance acceptance requires policy=required and memory_plan=fits")
        graph_runs = int(gate["graph_decode_runs"])
        graph_run_ms = float(gate["graph_decode_run_ms"])
        layered = int(gate["layered_s1_forwards"])
        legacy = int(gate["legacy_s1_expert_dispatches"])
    except (KeyError, ValueError):
        return fail("MOE-GRAPH-GATE is missing valid full-fit execution timing/counters")
    if graph_runs <= 0 or graph_run_ms <= 0:
        return fail("ZeroMoE recorded no graph decode time")
    if layered or legacy:
        return fail("full-fit performance run entered layered/per-expert decode")
    zeromoe_tps = graph_runs * 1000.0 / graph_run_ms

    try:
        llama_data = json.loads(args.llama_bench_json.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return fail(f"cannot parse llama-bench JSON: {error}")
    rows = llama_data if isinstance(llama_data, list) else [llama_data]
    reference_devices = set()
    if args.llama_context_log:
        try:
            reference_log = args.llama_context_log.read_text(errors="replace")
        except OSError as error:
            return fail(f"cannot read llama-bench context log: {error}")
        reference_contexts = {
            int(value) for value in re.findall(r"^llama_context: n_ctx\s*=\s*(\d+)", reference_log, re.M)
        }
        reference_devices = set(re.findall(
            r"^llama_prepare_model_devices: using device (\S+)", reference_log, re.M
        ))
        if reference_contexts != {args.context} or len(rows) != 1:
            return fail("padded context requires one llama-bench row and the matching logged active context")
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            row_prompt = int(row.get("n_prompt", 0))
            row_depth = int(row.get("n_depth", 0))
            row_gen = int(row.get("n_gen", 0))
        except (TypeError, ValueError):
            continue
        if row_prompt + row_depth != args.n_prompt or row_gen != args.n_gen:
            continue
        workload_context = row_prompt + row_depth + row_gen
        if workload_context > args.context or (workload_context != args.context and not args.llama_context_log):
            continue
        if int(row.get("n_threads", 0)) != args.n_threads:
            continue
        try:
            avg_ts = float(row.get("avg_ts", 0.0))
        except (TypeError, ValueError):
            continue
        if not row.get("model_filename") or not math.isfinite(avg_ts):
            continue
        devices = str(row.get("devices", ""))
        if devices == "auto":
            if reference_devices != {args.device}:
                continue
        elif args.device not in devices:
            continue
        if int(row.get("n_gpu_layers", 0)) != args.n_gpu_layers:
            continue
        if int(row.get("n_cpu_moe", 0)) != args.n_cpu_moe:
            continue
        candidates.append(row)
    if not candidates:
        return fail(
            f"no llama-bench active-prompt{args.n_prompt}+tg{args.n_gen} "
            f"context={args.context} threads={args.n_threads} device={args.device} "
            f"n_gpu_layers={args.n_gpu_layers} n_cpu_moe={args.n_cpu_moe} row found"
        )
    model_paths = {str(Path(row["model_filename"]).resolve()) for row in candidates}
    if len(model_paths) != 1:
        return fail("matching llama-bench rows use different GGUF paths")
    if not same_gguf_dataset(zero_model, next(iter(model_paths))):
        return fail("ZeroMoE and llama-bench paths do not resolve to the same GGUF file set")
    reference_tps = float(candidates[-1]["avg_ts"])
    if reference_tps <= 0:
        return fail("llama-bench reported a non-positive decode rate")
    ratio = zeromoe_tps / reference_tps
    print(
        f"ZeroMoE full-graph steady decode: {zeromoe_tps:.2f} tok/s; "
        f"llama.cpp: {reference_tps:.2f} tok/s; ratio={ratio:.3f} "
        f"(required >= {args.minimum_ratio:.3f}; matched context={args.context}, "
        f"threads={args.n_threads}, n_gpu_layers={args.n_gpu_layers}, "
        f"n_cpu_moe={args.n_cpu_moe})"
    )
    if args.minimum_tps is not None:
        if args.minimum_tps <= 0:
            return fail("--minimum-tps must be positive")
        if zeromoe_tps < args.minimum_tps:
            return fail(
                f"ZeroMoE steady-state decode {zeromoe_tps:.2f} tok/s is below "
                f"the absolute target {args.minimum_tps:.2f} tok/s"
            )
    if ratio < args.minimum_ratio:
        return fail("performance bar not met; keep model onboarding in progress")
    print("PASS: full-fit steady decode meets the llama.cpp performance bar")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
