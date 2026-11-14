#!/usr/bin/env python3
"""Compare two DeepSeek-V4.1 trace directories tensor by tensor, in the order the model computes them.

Used by the layer-split check (docs/design/cluster-pipeline.md): run the same prompt and the same forced tokens
once unsplit and once with --cluster-split-layer N, each with --trace-dir, then

    tools/compare_trace_dirs.py unsplit_dir split_dir --ignore-extra boundary

The split run must reproduce every tensor of the unsplit run bit for bit. The report lists the FIRST differing tensor in
computation order (position, then layer, then the stage within the layer), which is where to start debugging.
Files are named l<LL>-p<POS>-<label>.f32 (dsv41_trace.hpp), raw little-endian float32.

Exit status: 0 all compared tensors identical, 1 any difference or missing tensor, 2 usage / empty input.
"""
import argparse
import array
import math
import re
import sys
from pathlib import Path

NAME = re.compile(r"^l(-?\d+)-p(\d+)-(.+)\.f32$")

# Order of the stages inside one layer as the graph computes them (labels not listed sort after, alphabetically).
STAGE_ORDER = ["input", "post-input-hook", "attn-out-projected", "hc-ffn-pre", "route-ids", "route-weights",
               "moe-out", "route-ids-seq", "route-weights-seq", "moe-out-seq", "post-ffn-streams",
               "final-hidden", "boundary-streams", "boundary-carry"]


def stage_key(label):
    return (STAGE_ORDER.index(label), "") if label in STAGE_ORDER else (len(STAGE_ORDER), label)


def entries(directory):
    out = {}
    for p in Path(directory).iterdir():
        m = NAME.match(p.name)
        if m:
            layer, pos, label = int(m.group(1)), int(m.group(2)), m.group(3)
            out[(pos, layer if layer >= 0 else 10**6, stage_key(label), label)] = p
    return out


def load(path):
    a = array.array("f")
    data = Path(path).read_bytes()
    if len(data) % 4:
        raise ValueError(f"{path}: size {len(data)} is not a multiple of 4")
    a.frombytes(data)
    if sys.byteorder == "big":
        a.byteswap()
    return a


def stats(a, b):
    n = len(a)
    max_abs = 0.0
    dot = na = nb = sq_err = 0.0
    first = -1
    ndiff = 0
    for i in range(n):
        x, y = a[i], b[i]
        if x != y and not (x != x and y != y):  # NaN == NaN counts as equal; payload differences are caught by bytes
            ndiff += 1
            if first < 0:
                first = i
        d = x - y
        if d == d:
            max_abs = max(max_abs, abs(d))
            sq_err += d * d
        dot += x * y
        na += x * x
        nb += y * y
    rel_rms = math.sqrt(sq_err / na) if na > 0 else float("inf") if sq_err > 0 else 0.0
    cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else float("nan")
    return ndiff, first, max_abs, rel_rms, cos


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", help="trace dir of the unsplit run")
    ap.add_argument("candidate", help="trace dir of the split run")
    ap.add_argument("--ignore-extra", action="append", default=[], metavar="PREFIX",
                    help="label prefix allowed to exist only in the candidate (e.g. 'boundary'); repeatable")
    ap.add_argument("--max-report", type=int, default=10, help="differing tensors to print in detail")
    args = ap.parse_args(argv)

    ref, cand = entries(args.reference), entries(args.candidate)
    if not ref or not cand:
        print("error: a trace directory has no l??-p?-*.f32 files", file=sys.stderr)
        return 2

    identical = missing = extra = 0
    diffs = []
    for key in sorted(set(ref) | set(cand)):
        pos, layer, _, label = key
        layer_s = layer if layer < 10**6 else -1
        if key not in cand:
            missing += 1
            print(f"MISSING in candidate: l{layer_s:02d} p{pos} {label}")
            continue
        if key not in ref:
            if any(label.startswith(p) for p in args.ignore_extra):
                continue
            extra += 1
            print(f"EXTRA in candidate:   l{layer_s:02d} p{pos} {label}")
            continue
        rb, cb = ref[key].read_bytes(), cand[key].read_bytes()
        if rb == cb:
            identical += 1
        else:
            diffs.append((key, ref[key], cand[key], len(rb), len(cb)))

    for key, rp, cp, rn, cn in diffs[: args.max_report]:
        pos, layer, _, label = key
        layer_s = layer if layer < 10**6 else -1
        if rn != cn:
            print(f"DIFF l{layer_s:02d} p{pos} {label}: sizes differ ({rn} vs {cn} bytes)")
            continue
        ndiff, first, max_abs, rel_rms, cos = stats(load(rp), load(cp))
        print(f"DIFF l{layer_s:02d} p{pos} {label}: {ndiff}/{rn // 4} values differ, first at {first}, "
              f"max|d|={max_abs:.3e} relRMS={rel_rms:.3e} cos={cos:.9f}")
    if len(diffs) > args.max_report:
        print(f"... and {len(diffs) - args.max_report} more differing tensors")
    if diffs:
        key = diffs[0][0]
        print(f"first difference in computation order: p{key[0]} l{key[1] if key[1] < 10**6 else -1:02d} {key[3]}")

    total = identical + len(diffs)
    print(f"compared {total} tensors: {identical} identical, {len(diffs)} different, {missing} missing, {extra} extra")
    return 0 if not diffs and not missing and not extra else 1


if __name__ == "__main__":
    sys.exit(main())
