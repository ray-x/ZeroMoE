#!/usr/bin/env python3
"""Compare a ZeroMoE graph-logit dump with llama.cpp teacher frame logits.

`comparer_inkling2_trace.py` needs per-boundary taps; a long prompt's relative
bias makes those too large to dump. This compares only the logits, which stay
small at any prompt length, and still catches any mid-stack difference because
the head reads the whole hidden state.

usage: compare_inkling2_logits.py TEACHER_TRACE_DIR ZEROMOE_LOGITS_BIN

The teacher directory is the one `inkling2_reference_trace` writes
(`frame-<step>-logits.bin`). The ZeroMoE file is the record stream produced by
the `graph_decode_logits_dump` setting: for each generation step a
`<uint32 step><uint32 n><n floats>` record. A frame passes only when its bytes
are identical; differences are reported with relative RMS and max absolute
delta.
"""
import argparse
import struct
import sys
from pathlib import Path


def graph_frames(path: Path):
    data = path.read_bytes()
    frames = []
    offset = 0
    while offset + 8 <= len(data):
        step, n = struct.unpack_from("<II", data, offset)
        offset += 8
        if n == 0 or offset + 4 * n > len(data):
            raise ValueError(f"{path}: truncated record for step {step}")
        frames.append((step, n, data[offset:offset + 4 * n]))
        offset += 4 * n
    if offset != len(data):
        raise ValueError(f"{path}: trailing bytes after the last record")
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path, help="teacher trace directory")
    parser.add_argument("graph", type=Path, help="ZeroMoE graph-logit dump")
    args = parser.parse_args()

    failures = 0
    frames = graph_frames(args.graph)
    if not frames:
        print("FAIL: the graph logit dump has no frames", file=sys.stderr)
        return 1
    for step, n, payload in frames:
        reference = args.teacher / f"frame-{step}-logits.bin"
        if not reference.exists():
            print(f"frame={step} FAIL: teacher logits are missing")
            failures += 1
            continue
        ref = reference.read_bytes()
        if len(ref) != len(payload):
            print(f"frame={step} FAIL: teacher {len(ref)} bytes, graph {len(payload)} bytes")
            failures += 1
            continue
        if ref == payload:
            print(f"frame={step} logits bitwise equal ({n} floats)")
            continue
        a = struct.unpack(f"<{n}f", ref)
        b = struct.unpack(f"<{n}f", payload)
        err = sum((x - y) ** 2 for x, y in zip(a, b))
        ref_sq = sum(x * x for x in a)
        rel = (err / max(ref_sq, 1e-30)) ** 0.5
        max_abs = max(abs(x - y) for x, y in zip(a, b))
        differing = sum(1 for x, y in zip(a, b) if x != y)
        argmax_same = max(range(n), key=lambda i: a[i]) == max(range(n), key=lambda i: b[i])
        print(f"frame={step} logits DIFFER rel_rms={rel:.6g} max_abs={max_abs:.6g} "
              f"differing={differing}/{n} same_argmax={argmax_same}")
        failures += 1
    if failures:
        print(f"FAIL: {failures} frame(s) differ")
        return 1
    print("PASS: every compared frame is bitwise equal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
