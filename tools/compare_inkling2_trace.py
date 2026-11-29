#!/usr/bin/env python3
"""Compare single-token Inkling full-graph taps against llama.cpp teacher frames."""

import argparse
import itertools
import math
import struct
from pathlib import Path

STAGES = (
    ("Qcur", "q"), ("Kcur", "k"), ("Vcur", "v"), ("Rcur", "relative"),
    ("ffn_inp", "pre_moe"), ("ffn_moe_logits", "router_logits"),
    ("ffn_moe_probs", "router_probs"), ("ffn_moe_topk", "router_ids"),
    ("ffn_moe_weights_scaled", "router_weights"), ("ffn_out", "ffn_out"),
    ("l_out", "layer_out"),
)


def teacher_tensor(directory, frame, stage, layer):
    base = directory / f"frame-{frame}-{stage}-{layer}-0"
    fields = {}
    for line in Path(str(base) + ".meta").read_text().splitlines():
        key, *values = line.split()
        fields[key] = values
    shape = tuple(map(int, fields["shape"]))
    strides = tuple(map(int, fields["strides"]))
    size = int(fields["bytes"][0])
    data = Path(str(base) + ".bin").read_bytes()
    if len(data) != size:
        raise ValueError(f"{base}: unexpected teacher tensor size")
    return fields["type"][0], shape, strides, data


def graph_tensor(directory, frame, frames, stage, layer):
    base = directory / f"L{layer}.{stage}"
    fields = {}
    for line in Path(str(base) + ".meta").read_text().splitlines():
        key, value = line.split("=", 1)
        fields[key] = value
    shape = tuple(map(int, fields["ne"].split(",")))
    strides = tuple(map(int, fields["nb"].split(",")))
    size = int(fields["nbytes"])
    data = Path(str(base) + ".bin").read_bytes()
    if len(data) != size * frames:
        raise ValueError(f"{base}: expected {frames} frames, found {len(data)} bytes")
    return fields["type"], shape, strides, data[frame * size:(frame + 1) * size]


def values(tensor):
    dtype, shape, strides, data = tensor
    fmt = {"f32": "<f", "f16": "<e", "i32": "<i"}.get(dtype)
    if fmt is None:
        raise ValueError(f"unsupported tensor type {dtype}")
    result = []
    for i3, i2, i1, i0 in itertools.product(*(range(shape[i]) for i in (3, 2, 1, 0))):
        offset = i0 * strides[0] + i1 * strides[1] + i2 * strides[2] + i3 * strides[3]
        result.append(struct.unpack_from(fmt, data, offset)[0])
    return result


def float_metrics(a, b):
    if not all(math.isfinite(x) for x in a + b):
        raise ValueError("non-finite value")
    ref_sq = sum(x * x for x in a)
    got_sq = sum(x * x for x in b)
    err_sq = sum((x - y) ** 2 for x, y in zip(a, b))
    rel = math.sqrt(err_sq / max(ref_sq, 1e-30))
    max_abs = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
    cosine = sum(x * y for x, y in zip(a, b)) / math.sqrt(max(ref_sq * got_sq, 1e-30))
    return rel, max_abs, cosine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True, help="number of virtual layer slots")
    parser.add_argument("--physical-layers", type=int, default=24)
    parser.add_argument("--loop-start", type=int, default=6)
    parser.add_argument("--loop-end", type=int, default=18)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--compare-conv-state", action="store_true")
    parser.add_argument("--graph-by-position", action="store_true",
                        help="read graph taps from pos-<position> subdirectories")
    parser.add_argument("--prefill-tokens", type=int, default=1)
    parser.add_argument("--logits", type=Path, help="ZeroMoE decode-logits binary records")
    parser.add_argument("--max-relative-rms", type=float, default=1e-3)
    args = parser.parse_args()
    if args.frames < 1 or args.layers < 1 or args.prefill_tokens < 1 or args.max_relative_rms <= 0:
        parser.error("frames, layers and max-relative-rms must be positive")
    linear = args.loop_start == args.loop_end == 0 and args.passes == 1
    if not linear and not (0 < args.loop_start < args.loop_end <= args.physical_layers and args.passes > 0):
        parser.error("invalid loop topology")
    width = args.loop_end - args.loop_start
    order = list(range(args.loop_end))
    for pass_index in range(1, args.passes):
        order.extend(range(args.physical_layers + (pass_index - 1) * width,
                           args.physical_layers + pass_index * width))
    order.extend(range(args.loop_end, args.physical_layers))
    if len(order) != args.layers:
        parser.error("virtual layer count does not match loop topology")
    failures = 0
    first = None
    for frame in range(args.frames):
        graph_dir = args.graph
        graph_frame, graph_frames = frame, args.frames
        if args.graph_by_position:
            position = 0 if frame == 0 else args.prefill_tokens + frame - 1
            graph_dir = args.graph / f"pos-{position}"
            graph_frame, graph_frames = 0, 1
        for layer_index, layer in enumerate(order):
            for ref_name, graph_name in STAGES:
                ref = teacher_tensor(args.teacher, frame, ref_name, layer)
                got = graph_tensor(graph_dir, graph_frame, graph_frames, graph_name, layer)
                if ref[:2] != got[:2]:
                    raise ValueError(f"frame {frame} layer {layer} {graph_name}: tensor type/shape mismatch")
                a, b = values(ref), values(got)
                if ref[0] == "i32":
                    different = sum(x != y for x, y in zip(a, b))
                    biased_path = args.teacher / f"frame-{frame}-ffn_moe_probs_biased-{layer}-0.meta"
                    scores_name = "ffn_moe_probs_biased" if biased_path.exists() else "ffn_moe_probs"
                    scores_tensor = teacher_tensor(args.teacher, frame, scores_name, layer)
                    scores = values(scores_tensor)
                    experts, topk = scores_tensor[1][0], ref[1][0]
                    if experts <= topk or len(scores) * topk != len(a) * experts:
                        raise ValueError(f"frame {frame} layer {layer}: invalid router score or ID shapes")
                    margins = []
                    for offset in range(0, len(scores), experts):
                        ordered = sorted(scores[offset:offset + experts], reverse=True)
                        margins.append(ordered[topk - 1] - ordered[topk])
                    print(f"frame={frame} layer={layer} stage={graph_name} mismatched={different} topk_margins={margins} teacher={a} graph={b}")
                    bad = different != 0
                else:
                    rel, max_abs, cosine = float_metrics(a, b)
                    print(f"frame={frame} layer={layer} stage={graph_name} rel_rms={rel:.9g} max_abs={max_abs:.9g} cosine={cosine:.9f}")
                    bad = rel > args.max_relative_rms
                if bad:
                    failures += 1
                    if first is None:
                        first = (frame, layer, graph_name)
            if args.compare_conv_state:
                for index, name in enumerate(("conv_k_state", "conv_v_state", "conv_attn_state", "conv_ffn_state")):
                    ref = teacher_tensor(args.teacher, frame, "conv-write", layer_index * 4 + index)
                    got = graph_tensor(graph_dir, graph_frame, graph_frames, name, layer)
                    if ref[:2] != got[:2]:
                        raise ValueError(f"frame {frame} layer {layer} {name}: tensor type/shape mismatch")
                    rel, max_abs, cosine = float_metrics(values(ref), values(got))
                    print(f"frame={frame} layer={layer} stage={name} rel_rms={rel:.9g} max_abs={max_abs:.9g} cosine={cosine:.9f}")
                    if rel > args.max_relative_rms:
                        failures += 1
                        if first is None:
                            first = (frame, layer, name)
    if args.logits:
        with args.logits.open("rb") as stream:
            for frame in range(args.frames):
                header = stream.read(8)
                if len(header) != 8:
                    raise ValueError(f"logits frame {frame} is missing")
                step, n = struct.unpack("<II", header)
                if step != frame or n == 0:
                    raise ValueError(f"invalid logits frame {frame}")
                actual = stream.read(4 * n)
                reference = (args.teacher / f"frame-{frame}-logits.bin").read_bytes()
                if len(actual) != 4 * n or len(reference) != len(actual):
                    raise ValueError(f"logits frame {frame} has unexpected size")
                a = list(struct.unpack(f"<{n}f", reference))
                b = list(struct.unpack(f"<{n}f", actual))
                rel, max_abs, cosine = float_metrics(a, b)
                print(f"frame={frame} stage=logits rel_rms={rel:.9g} max_abs={max_abs:.9g} cosine={cosine:.9f}")
                if rel > args.max_relative_rms:
                    failures += 1
                    if first is None:
                        first = (frame, "logits")
            if stream.read(1):
                raise ValueError("unexpected extra logits data")
    if failures:
        print(f"FAIL: {failures} boundaries exceeded diagnostic limits; first={first}")
        return 1
    print("PASS: checked boundaries satisfy diagnostic limits; review provenance and remaining onboarding gates")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, struct.error) as error:
        raise SystemExit(f"FAIL: {error}")
