#!/usr/bin/env python3
"""Add full-precision router biases to a MiniCPM5-15B-A2.5B MLX checkpoint.

Some conversions store mlp.gate.e_score_correction_bias as bfloat16. The values sit near 200 and differ by about
0.02, so bfloat16 collapses them and the router selects wrong experts. This reads the float32 values from the
official MLX checkpoint with HTTP range requests (about 0.1 MB) and writes MODEL_DIR/zeromoe_router_bias.safetensors.
The checkpoint's own files are not changed. Python standard library only.
"""
import argparse
import json
import struct
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX/resolve/"
       "233b013dd0f63b6797f6df964957da157bc35287/model.safetensors")
OUTPUT = "zeromoe_router_bias.safetensors"


def fetch(start, size):
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + size - 1}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise SystemExit("the server ignored the range request")
        data = response.read(size)
    if len(data) != size:
        raise SystemExit("short read")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", type=Path)
    model_dir = parser.parse_args().model_dir
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("model_type") != "minicpm5_moe" or config.get("num_hidden_layers") != 28:
        raise SystemExit("not a MiniCPM5-15B-A2.5B checkpoint")
    header_size = struct.unpack("<Q", fetch(0, 8))[0]
    if header_size > 1 << 20:
        raise SystemExit("unexpected safetensors header")
    source = json.loads(fetch(8, header_size))
    header, body = {}, b""
    for layer in range(config["first_k_dense_replace"], config["num_hidden_layers"]):
        entry = source[f"model.layers.{layer}.mlp.gate.e_score_correction_bias"]
        if entry["dtype"] != "F32" or entry["shape"] != [config["n_routed_experts"]]:
            raise SystemExit(f"unexpected bias tensor in layer {layer}")
        begin, end = entry["data_offsets"]
        data = fetch(8 + header_size + begin, end - begin)
        header[f"zeromoe.router_bias.{layer}"] = {
            "dtype": "F32", "shape": entry["shape"], "data_offsets": [len(body), len(body) + len(data)]}
        body += data
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    output = model_dir / OUTPUT
    temporary = output.with_suffix(".tmp")
    temporary.write_bytes(struct.pack("<Q", len(text)) + text + body)
    temporary.replace(output)
    print(f"wrote {output} ({len(header)} layers)")


if __name__ == "__main__":
    main()
