#!/usr/bin/env python3
"""Compare teacher-forced boundary taps (MiniCPM5, NemoChonk): ZeroMoE against llama.cpp.

REFERENCE  output directory of tools/inkling2_reference_trace.cpp (frame 0 = prompt, frame n = nth forced token)
GRAPH      ZEROMOE_FULL_GRAPH_PROBE_DIR of the ZeroMoE run (pos-<position>/L<layer>.<stage>)
Expert ids are compared exactly; for a mismatch the router margin between ranks k and k+1 is printed.
"""

import argparse
import math
import os
from array import array
from multiprocessing import Pool
from pathlib import Path

STAGES = (
    ("attn_norm", "attn_norm"), ("attn_out", "attn_out"), ("ffn_inp", "ffn_inp"), ("ffn_norm", "pre_moe"),
    ("ffn_moe_logits", "router_logits"), ("ffn_moe_probs", "router_probs"), ("ffn_moe_topk", "router_ids"),
    ("ffn_moe_weights_scaled", "router_weights"), ("ffn_moe_out", "moe_out"), ("ffn_out", "ffn_out"),
    ("indexer_top_k", "indexer_top_k"), ("conv_state", "conv_state"),
    ("delta_state", "delta_state"), ("l_out", "layer_out"),
)


def load(base, sep):
    meta = dict(line.split(sep, 1) for line in Path(f"{base}.meta").read_text().splitlines())
    shape = [int(x) for x in meta["ne" if sep == "=" else "shape"].replace(",", " ").split()]
    strides = [int(x) for x in meta["nb" if sep == "=" else "strides"].replace(",", " ").split()]
    kind = meta["type"]
    data = array("i" if kind == "i32" else "f", Path(f"{base}.bin").read_bytes())
    if strides[0] != 4 or strides[2] != strides[1] * shape[1]:
        raise ValueError(f"{base}: unsupported layout {shape} {strides}")
    if strides[1] != 4 * shape[0]:  # rows of a wider tensor (top-k ids are a view of the full argsort)
        step = strides[1] // 4
        rows = shape[1] * shape[2] * shape[3]
        packed = array(data.typecode)
        for r in range(rows):
            packed.extend(data[r * step:r * step + shape[0]])
        data = packed
    return kind, shape, data


def metrics(a, b):
    aa, bb, ab = math.sumprod(a, a), math.sumprod(b, b), math.sumprod(a, b)
    if not (math.isfinite(aa) and math.isfinite(bb)):
        raise ValueError("non-finite value")
    err = math.fsum((x - y) ** 2 for x, y in zip(a, b))
    return (math.sqrt(err / max(aa, 1e-30)), max(abs(x - y) for x, y in zip(a, b)),
            ab / math.sqrt(max(aa * bb, 1e-30)))


def compare_layer(job):
    """All stages of one layer in one frame: ("text", line), ("ids", total, bad), ("picks", total, bad), ("values", ...)."""
    args, frame, layer = job
    out = []
    position = 0 if frame == 0 else args.prompt_tokens + frame - 1
    for ref_name, name in STAGES:
        ref_base = args.reference / f"frame-{frame}-{ref_name}-{layer}-0"
        got_base = args.graph / f"pos-{position}" / f"L{layer}.{name}"
        if not Path(f"{ref_base}.meta").exists() and not Path(f"{got_base}.meta").exists():
            continue  # a layer without this stage
        if not Path(f"{ref_base}.meta").exists() and name in args.graph_only:
            continue
        kind, shape, a = load(ref_base, " ")
        kind2, shape2, b = load(got_base, "=")
        same = len(a) == len(b) if name.endswith("_state") else [n for n in shape if n > 1] == [n for n in shape2 if n > 1]
        if kind != kind2 or not same:
            raise ValueError(f"frame {frame} layer {layer} {name}: {kind}{shape} vs {kind2}{shape2}")
        if kind != "i32":
            out.append(("values", name, a == b, *((0.0, 0.0, 1.0) if a == b else metrics(a, b))))
            continue
        k = shape[0]
        rows = range(0, len(a), k)
        if name != "router_ids":  # attention index picks: the same set per token and head
            bad = sum(sorted(a[i:i + k]) != sorted(b[i:i + k]) for i in rows)
            out.append(("picks", name, len(rows), bad))
            if bad:
                out.append(("text", f"INDEX frame={frame} layer={layer} rows_differ={bad}/{len(rows)}"))
            continue
        # The bias is added to the probabilities or, with router_bias_space = logit, to the logits.
        biased = [args.reference / f"frame-{frame}-ffn_moe_{space}_biased-{layer}-0" for space in ("probs", "logits")]
        bias = load(next(p for p in biased if Path(f"{p}.meta").exists()), " ")
        experts, bad = bias[1][0], 0
        for row, i in enumerate(rows):
            x, y = a[i:i + k], b[i:i + k]
            if sorted(x) == sorted(y):
                continue
            bad += 1
            order = sorted(bias[2][row * experts:(row + 1) * experts], reverse=True)
            out.append(("text", f"ROUTE frame={frame} layer={layer} row={row} only_ref={sorted(set(x) - set(y))} "
                                f"only_graph={sorted(set(y) - set(x))} margin={order[k - 1] - order[k]:.3g}"))
        out.append(("ids", name, len(rows), bad))
    return frame, layer, out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--max-relative-rms", type=float, default=1e-3)
    parser.add_argument("--graph-only", nargs="*", default=[], help="stages the reference does not name (skipped)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    worst, first, exact, compared = {}, None, 0, 0
    counts = {"ids": [0, 0], "picks": [0, 0]}
    jobs = [(args, frame, layer) for frame in range(args.frames) for layer in range(args.layers)]
    with Pool(args.jobs) as pool:
        for frame, layer, results in pool.imap(compare_layer, jobs):
            for kind, name, *rest in results:
                if kind == "text":
                    print(name)
                elif kind in counts:
                    counts[kind][0] += rest[0]
                    counts[kind][1] += rest[1]
                    if rest[1]:
                        first = first or (frame, layer, name)
                else:
                    same, rel, peak, cosine = rest
                    compared += 1
                    exact += same
                    if args.verbose:
                        print(f"frame={frame} layer={layer} {name} rel_rms={rel:.3g} max_abs={peak:.3g} cos={cosine:.9f}")
                    if rel > worst.get(name, (-1,))[0]:
                        worst[name] = (rel, peak, cosine, frame, layer)
                    if rel > args.max_relative_rms and first is None:
                        first = (frame, layer, name)
    if compared == 0:
        print("FAIL: nothing to compare")
        return 1
    for name, (rel, peak, cosine, frame, layer) in worst.items():
        print(f"worst {name:14s} rel_rms={rel:.3g} max_abs={peak:.3g} cos={cosine:.9f} (frame {frame}, layer {layer})")
    (ids_total, ids_bad), (picks_total, picks_bad) = counts["ids"], counts["picks"]
    print(f"tensors bitwise equal: {exact}/{compared}; route rows with a different expert set: {ids_bad}/{ids_total}"
          + (f"; index rows that differ: {picks_bad}/{picks_total}" if picks_total else ""))
    if first:
        print(f"FAIL: first boundary beyond the limit: frame={first[0]} layer={first[1]} stage={first[2]}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
