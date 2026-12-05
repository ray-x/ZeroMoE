#!/usr/bin/env python3
"""Build a compact per-expert store for an oQ MLX checkpoint.

The safetensors checkpoint stores one routed expert as five scattered tensor
rows (w13, its scales, w2, its scales, and optional biases/global scales).
This tool writes one aligned record per expert so the runtime can load an
expert with a single `pread`.

Usage:
  python3 tools/build_mlx_expert_store.py --model <dir> --out <dir>

Output:
  <out>/experts.bin   ~12.8 GiB for Inkling 2 Mini oQ4e
  <out>/manifest.json component offsets, shapes and dtypes

The model directory is never modified.
"""
import argparse
import json
import os
import struct
import sys

DTYPE_BYTES = {
    "U32": 4, "U8": 1, "BF16": 2, "F16": 2, "F32": 4,
    "I32": 4, "I64": 8, "I16": 2, "U16": 2, "I8": 1,
}


def align(value: int, boundary: int) -> int:
    return (value + boundary - 1) // boundary * boundary


def read_header(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--align", type=int, default=64)
    ap.add_argument("--record-align", type=int, default=4096)
    args = ap.parse_args()

    model = os.path.abspath(args.model)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    cfg = json.load(open(os.path.join(model, "config.json")))
    text = cfg["text_config"]
    layers = int(text["num_hidden_layers"])
    experts = int(text["n_routed_experts"])
    inter = int(text["intermediate_size"])
    hidden = int(text["hidden_size"])

    index = {}
    for name in sorted(os.listdir(model)):
        if not name.endswith(".safetensors"):
            continue
        path = os.path.join(model, name)
        header = read_header(path)
        base = 8 + struct.unpack("<Q", open(path, "rb").read(8))[0]
        for key, value in header.items():
            if key == "__metadata__":
                continue
            index[key] = {
                "path": path,
                "base": base,
                "dtype": value["dtype"],
                "shape": value["shape"],
                "start": base + value["data_offsets"][0],
                "end": base + value["data_offsets"][1],
            }

    def tensor(name):
        if name not in index:
            raise SystemExit(f"missing tensor {name}")
        return index[name]

    out_path = os.path.join(out, "experts.bin")
    manifest_layers = []
    with open(out_path, "wb") as f:
        for layer in range(layers):
            pre = f"model.layers.{layer}.mlp.experts."
            w13 = tensor(pre + "w13.weight")
            s13 = tensor(pre + "w13.scales")
            w2 = tensor(pre + "w2.weight")
            s2 = tensor(pre + "w2.scales")
            b13 = index.get(pre + "w13.biases")
            b2 = index.get(pre + "w2.biases")
            g13 = index.get(pre + "w13.global_scale")
            g2 = index.get(pre + "w2.global_scale")
            components = [
                ("w13", w13, [2 * inter, w13["shape"][2]]),
                ("s13", s13, [2 * inter, s13["shape"][2]]),
                ("w2", w2, [hidden, w2["shape"][2]]),
                ("s2", s2, [hidden, s2["shape"][2]]),
            ]
            if b13 is not None:
                components.append(("b13", b13, [2 * inter, b13["shape"][2]]))
            if b2 is not None:
                components.append(("b2", b2, [hidden, b2["shape"][2]]))
            if g13 is not None:
                components.append(("g13", g13, [1]))
            if g2 is not None:
                components.append(("g2", g2, [1]))

            layout = {}
            cursor = 0
            for name, info, shape in components:
                cursor = align(cursor, args.align)
                count = 1
                for d in shape:
                    count *= d
                nbytes = count * DTYPE_BYTES[info["dtype"]]
                layout[name] = {
                    "offset": cursor,
                    "bytes": nbytes,
                    "shape": shape,
                    "dtype": info["dtype"],
                }
                cursor += nbytes
            record_size = align(cursor, args.record_align)
            layer_offset = f.tell()
            if layer_offset % args.record_align:
                f.write(b"\0" * (args.record_align - layer_offset % args.record_align))
                layer_offset = f.tell()

            # Pre-open the source shards for this layer.
            fds = {}
            try:
                for e in range(experts):
                    record_start = layer_offset + e * record_size
                    for name, info, style in components:
                        src = info["start"] + e * (info["end"] - info["start"]) // info["shape"][0]
                        nbytes = layout[name]["bytes"]
                        if name not in fds:
                            fds[name] = os.open(info["path"], os.O_RDONLY)
                        fd = fds[name]
                        f.seek(record_start + layout[name]["offset"])
                        remaining = nbytes
                        offset = src
                        while remaining:
                            chunk = min(remaining, 8 << 20)
                            data = os.pread(fd, chunk, offset)
                            if not data:
                                raise SystemExit(f"short read {name} layer {layer} expert {e}")
                            f.write(data)
                            offset += len(data)
                            remaining -= len(data)
                    # Fill the record tail so the last record is readable at
                    # its declared record_size, including the final layer.
                    tail = record_start + record_size - f.tell()
                    if tail > 0:
                        f.write(b"\0" * tail)
            finally:
                for fd in fds.values():
                    os.close(fd)
            manifest_layers.append({
                "layer": layer,
                "offset": layer_offset,
                "record_size": record_size,
                "components": layout,
            })
            print(f"layer {layer}: offset={layer_offset} record={record_size}", flush=True)

    manifest = {
        "version": 1,
        "n_layers": layers,
        "n_experts": experts,
        "hidden": hidden,
        "intermediate": inter,
        "layers": manifest_layers,
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"wrote {out_path} ({os.path.getsize(out_path)/2**30:.2f} GiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
